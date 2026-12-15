"""Batched torch operations and CUDA-graph capturable Qwen4 decode."""

from collections.abc import Callable
from functools import cache, wraps

import torch
import torch.nn.functional as F

from mega_decode.qwen4 import ref
from mega_decode.qwen4.spec import check_rewind, verify_block

# Timing can change reduction order. Even without timing, Inductor uses the first row count
# to tile persistent reductions unless batch_invariant canonicalizes their size hint.
PREFILL_COMPILE_OPTIONS = {
    "emulate_precision_casts": True,
    "deterministic": True,
    "batch_invariant": True,
    "triton.autotune_pointwise": False,
    "max_autotune": False,
    "max_autotune_pointwise": False,
    "max_autotune_gemm": False,
    "coordinate_descent_tuning": False,
    "benchmark_kernel": False,
    "benchmark_fusion": False,
}


def compile_rows(fn: Callable) -> Callable:
    """Compile GEMMs and pointwise ops with fixed model geometry and a dynamic token axis.

    Tensor arguments are token-major activations; weights are passed in the model dataclasses.
    Separate model widths should not consume each other's Dynamo recompilation budget.
    """

    @cache
    def region(row_shapes):
        return torch.compile(
            fn, fullgraph=True, isolate_recompiles=True, options=PREFILL_COMPILE_OPTIONS
        )

    @wraps(fn)
    def call(*args):
        rows = [arg for arg in args if isinstance(arg, torch.Tensor)]
        for arg in rows:
            torch._dynamo.maybe_mark_dynamic(arg, 0)
        return region(tuple(arg.shape[1:] for arg in rows))(*args)

    return call


# Fuse FP8 conversion, block scaling and BF16 rounding without a full FP32 layer.
expand_experts = torch.compile(ref.expert_matrix, fullgraph=True, dynamic=False)


def grouped_moe(
    config: ref.Qwen4Config, w: ref.Moe, x: torch.Tensor, *, grouped_mm: Callable = F.grouped_mm
) -> torch.Tensor:
    """Run routed experts. Only eager FP8 prefill compacts the active weight set."""
    weights, experts = ref.route(config, w, x)
    tokens, k = experts.shape
    # Radix-sort IDs, not wide integers: one byte covers the checkpoint's 256 experts.
    key_dtype = torch.uint8 if config.num_experts <= 256 else torch.int32
    sorted_experts, order = experts.flatten().to(key_dtype).sort()
    eager_fp8 = w.gate_up_scale is not None and not torch.compiler.is_compiling()
    ids = None
    if (
        eager_fp8
        and tokens * k < config.num_experts
        and x.is_cuda
        and torch.cuda.get_device_capability(x.device) == (12, 1)
    ):
        # GB10 short suffixes touch few experts. The dynamic count cannot run in a CUDA graph.
        active, counts = sorted_experts.unique_consecutive(return_counts=True)
        ids = active.long()
        offsets = counts.cumsum(0, dtype=torch.int32)
    else:
        # The end row of each expert's group (empty groups repeat the preceding offset).
        offsets = torch.searchsorted(
            sorted_experts,
            torch.arange(config.num_experts, device=x.device, dtype=key_dtype),
            right=True,
            out_int32=True,
        )
    # In the compiled MoE the outer graph already fuses block scaling and BF16 rounding.
    expand = expand_experts if eager_fp8 and ids is None else ref.expert_matrix
    gate_up = expand(w.gate_up, w.gate_up_scale, ids)
    gate, up = grouped_mm(x[order // k], gate_up.transpose(1, 2), offs=offsets).chunk(2, dim=-1)
    down_proj = expand(w.down, w.down_scale, ids)
    down = grouped_mm(F.silu(gate) * up, down_proj.transpose(1, 2), offs=offsets)
    # HF rounds each contribution and adds them in ascending expert order. Sort the k
    # slots of each token, not the expanded activation matrix, and fuse the gathers/sum.
    if tokens == 1:
        contributions = (down * weights.flatten()[order, None]).view(1, k, -1).unbind(1)
    else:
        inverse = torch.empty_like(order).scatter_(
            0, order, torch.arange(order.numel(), device=x.device)
        )
        # The row order within each token is also its expert order in the grouped GEMM.
        rows, slots = inverse.view_as(experts).sort(dim=1)
        gates = weights.gather(1, slots)
        contributions = [down[rows[:, i]] * gates[:, i, None] for i in range(k)]
    routed = contributions[0]
    for contribution in contributions[1:]:
        routed = routed + contribution
    return routed + ref.shared_expert(w, x)


def gathered_moe(config: ref.Qwen4Config, w: ref.Moe, x: torch.Tensor) -> torch.Tensor:
    """Single-token decode on GB10, where grouped_mm reads offsets on the host."""
    weights, experts = ref.route(config, w, x)
    ids, slots = experts[0].sort()
    gate_up = ref.expert_matrix(w.gate_up, w.gate_up_scale, ids)
    gate, up = (gate_up @ x[0]).chunk(2, dim=-1)
    down_proj = ref.expert_matrix(w.down, w.down_scale, ids)
    down = torch.bmm(down_proj, (F.silu(gate) * up).unsqueeze(-1)).squeeze(-1)
    # Preserve the oracle's ascending expert order and bf16 rounding after every add.
    routed = torch.zeros_like(x)
    for contribution in (down * weights[0, slots, None]).unbind():
        routed.add_(contribution)
    return routed + ref.shared_expert(w, x)


FAST = ref.Kernels(moe=grouped_moe)


class TorchTargetBlock:
    """CUDA-graph capturable T-token verify, retaining every GDN state for partial acceptance."""

    def __init__(self, weights: ref.Qwen4Weights, cache: ref.Qwen4Cache, tokens: int):
        if tokens < 2:
            raise ValueError(f"verify needs at least two tokens, got {tokens}")
        check_rewind(weights.config, tokens - 1)
        self.weights, self.cache, self.tokens = weights, cache, tokens

    def __call__(
        self, tokens: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tokens.numel() != self.tokens:
            raise ValueError(f"expected {self.tokens} verify inputs, got {tokens.numel()}")
        return verify_block(self.weights, tokens, pos, self.cache, FAST)


def decode_step(
    weights: ref.Qwen4Weights, token: torch.Tensor, pos: torch.Tensor, cache: ref.Qwen4Cache
) -> torch.Tensor:
    """Feed one token at the one-element device position ``pos``; returns fp32 logits
    ``(vocab,)``."""
    return ref.forward_tokens(weights, token, pos, cache, kernels=FAST)

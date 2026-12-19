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


def _combine(down: torch.Tensor, rows: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
    # HF rounds each weighted contribution and each addition in expert order.
    routed = down[rows[:, 0]] * gates[:, 0, None]
    for i in range(1, rows.shape[1]):
        routed = routed + down[rows[:, i]] * gates[:, i, None]
    return routed


_combine_rows = compile_rows(_combine)


def _swiglu(pair: torch.Tensor) -> torch.Tensor:
    gate, up = pair.chunk(2, dim=-1)
    return F.silu(gate) * up


_swiglu_rows = compile_rows(_swiglu)


def grouped_moe(
    config: ref.Qwen4Config, w: ref.Moe, x: torch.Tensor, *, grouped_mm: Callable | None = None
) -> torch.Tensor:
    """Run routed experts in expert order, then combine in token order."""
    weights, experts = ref.route(config, w, x)
    tokens, k = experts.shape
    # Radix-sort IDs, not wide integers: one byte covers the checkpoint's 256 experts.
    key_dtype = torch.uint8 if config.num_experts <= 256 else torch.int32
    sorted_experts, order = experts.flatten().to(key_dtype).sort()
    offsets = torch.searchsorted(
        sorted_experts,
        torch.arange(config.num_experts, device=x.device, dtype=key_dtype),
        right=True,
        out_int32=True,
    )
    source = order // k
    if grouped_mm is not None:
        pair = grouped_mm(x, w.gate_up, w.gate_up_scale, offsets, source.int())
        down = grouped_mm(_swiglu_rows(pair), w.down, w.down_scale, offsets)
    else:
        # The outer compiled graph already fuses block scaling and BF16 rounding.
        eager_fp8 = w.gate_up_scale is not None and not torch.compiler.is_compiling()
        expand = expand_experts if eager_fp8 else ref.expert_matrix

        def project(rows, weight, scale):
            matrix = expand(weight, scale)
            return F.grouped_mm(rows, matrix.transpose(1, 2), offs=offsets)

        pair = project(x[source], w.gate_up, w.gate_up_scale)
        down = project(_swiglu(pair), w.down, w.down_scale)
    if tokens == 1:
        contributions = (down * weights.flatten()[order, None]).view(1, k, -1).unbind(1)
        routed = contributions[0]
        for contribution in contributions[1:]:
            routed = routed + contribution
    else:
        inverse = torch.empty_like(order).scatter_(
            0, order, torch.arange(order.numel(), device=x.device)
        )
        # Grouped row indices also encode expert order within each token.
        rows, slots = inverse.view_as(experts).sort(dim=1)
        combine = _combine_rows if grouped_mm is not None else _combine
        routed = combine(down, rows, weights.gather(1, slots))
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

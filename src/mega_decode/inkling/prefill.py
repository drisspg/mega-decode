"""Parallel prompt chunks for Inkling's quantized speculative backend.

Reuse the PyTorch decoder with decode's weights and caches. Replace the oracle's Python
loop over experts with two batched GEMMs sharing a device-side routing permutation, and
its dense attention with FlexAttention. Compile the repeated operations, not the loop of
48 visits.
"""

import math
from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch

from mega_decode.inkling import act_quant, quant, ref
from mega_decode.inkling.prefill_attention import flex_attend
from mega_decode.megakernel.formats import NVFP4

if TYPE_CHECKING:
    from mega_decode.inkling.chat import MegakernelSpec

# Avoid unpacking every expert for a short tool result. Bound the attention and MoE temporaries.
MIN_PREFILL = 512
CHUNK = 2048
# >= 128 so FlexAttention compiles the prefill kernel (not flex_decoding), and != 128 so Dynamo
# does not duck-size q_len against head_dim; 2 * WARM_CHUNK + 1 fits inside MIN_PREFILL.
WARM_CHUNK = 160

# Rounding the two NVFP4 candidate scales to e4m3 *before* measuring their errors matters.
quantize = torch.compile(
    act_quant.quantize_dequantize,
    fullgraph=True,
    dynamic=True,
    options={"emulate_precision_casts": True, "eager_numerics.division_rounding": True},
)


@torch.compile(fullgraph=True, dynamic=False)
def block_values(packed: quant.QuantExperts) -> torch.Tensor:
    """Unpack a projection into bf16 without expanding the entire model or the routed rows."""
    codes, scales, _, _ = packed.checkpoint_tensors()
    if packed.format == NVFP4:
        return act_quant.nvfp4_block_values(codes, scales)
    return act_quant.mxfp8_block_values(codes, scales)


def grouped_experts(
    config: ref.InklingConfig,
    w: ref.LayerWeights,
    x: torch.Tensor,
    experts: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Group routed rows into uniform tiles for two bf16 BMMs with fp32 outputs.

    grouped_mm rounds the dot to bf16 *before* NVFP4's row scale. This extra rounding
    changes which 4-bit codes the down projection sees. bmm accepts out_dtype=float32.
    """
    # For global sorted index i and expert e, slot i + e * tile leaves a tile-sized
    # gap at each expert boundary. No tile mixes experts. The extra tiles fit all
    # routed rows; the other tiles cover the gaps, independent of routing skew.
    # One extra tile per four experts limits unpacked weights to 1.25x for Inkling.
    flat = experts.flatten()
    sorted_experts, order = flat.sort()
    extra = math.ceil(config.num_experts / 4)
    tile = 32 * math.ceil(flat.numel() / (32 * extra))
    tiles = config.num_experts + extra
    slots = torch.arange(flat.numel(), device=x.device) + tile * sorted_experts
    first = torch.searchsorted(slots, torch.arange(tiles, device=x.device) * tile)
    owners = sorted_experts[first.clamp_max(flat.numel() - 1)]  # arbitrary for empty tiles
    rows = torch.empty_like(slots).index_copy_(0, order, slots)

    def project(
        values: torch.Tensor,
        amax: torch.Tensor | None,
        packed: quant.QuantExperts,
        numerics: ref.ExpertQuant,
    ) -> torch.Tensor:
        padded = values.new_zeros(tiles * tile, values.shape[1])
        padded.index_copy_(0, rows, values)
        matrix = block_values(packed.select(owners))
        dots = torch.bmm(
            padded.view(tiles, tile, -1), matrix.transpose(1, 2), out_dtype=torch.float32
        )
        out = dots.flatten(0, 1)[rows]
        if amax is not None:
            factors = numerics.row_factors(packed.experts, values.device)
            out = out * ((amax * factors[flat]) * factors[-1])[:, None]
        return out.to(torch.bfloat16)

    # Quantize the input once per token and the SwiGLU output once per routed row.
    values, amax = quantize(w.w13_quant.activation, x)
    k = config.experts_per_token
    gate_up = project(
        values.repeat_interleave(k, dim=0),
        None if amax is None else amax.repeat_interleave(k),
        w.w13,
        w.w13_quant,
    )
    # In checkpoint order, gate and up alternate. Reorder the small output, not the weights.
    gate_up = gate_up.unflatten(-1, (-1, 2)).transpose(1, 2).flatten(1)
    act = ref.swiglu(config, gate_up, weights.reshape(-1, 1)).to(torch.bfloat16)
    values, amax = quantize(w.w2_quant.activation, act)
    out = project(values, amax, w.w2, w.w2_quant)
    return out.view(*experts.shape, -1).sum(1, dtype=torch.float32).to(torch.bfloat16)


PARALLEL = ref.Kernels(experts=grouped_experts, attend=flex_attend)


def prefill_chunk(backend: "MegakernelSpec", ids: torch.Tensor, start: int) -> None:
    """Populate the target and drafter caches without doing a vocabulary projection."""
    device = ids.device
    positions = torch.arange(start, start + ids.numel(), device=device)
    visits = backend.drafter.config.target_visits
    features = []

    def observe(visit: int, h: torch.Tensor) -> None:
        if visit in visits:
            features.append(h)

    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        ref.hidden_states(backend.weights, ids, positions, backend.cache, start, PARALLEL, observe)
        backend.drafter.commit_rows(torch.stack(features, dim=1), start)


@torch.no_grad()
def warm_prefill(backend: "MegakernelSpec") -> torch.Tensor:
    """Compile parallel prefill's Torch ops for zero-prefix and cached-prefix chunks, returning
    final logits so startup also warms sampling."""
    backend.reserve_steps(2 * WARM_CHUNK + 1)
    tokens = torch.zeros(WARM_CHUNK, device=backend.weights.embed.device, dtype=torch.long)
    prefill_chunk(backend, tokens, 0)
    prefill_chunk(backend, tokens, WARM_CHUNK)
    return backend.prefill_blocks([0], 2 * WARM_CHUNK)


@torch.no_grad()
def prefill_prompt(backend: "MegakernelSpec", ids: list[int], start: int) -> torch.Tensor:
    """Prefill the uncached suffix ``ids`` and return its last token's logits.

    Leave the final full or padded verify block to decode so a retry after ``Server.rewind``
    recomputes it with the same kernels.
    """
    if len(ids) < MIN_PREFILL:
        return backend.prefill_blocks(ids, start)
    k = backend.tokens_per_step
    prefix = (len(ids) - 1) // k * k
    tokens = torch.tensor(ids[:prefix], device=backend.weights.embed.device)
    # Balance chunks instead of unpacking all experts again for a short remainder.
    for chunk in tokens.chunk(math.ceil(prefix / CHUNK)):
        prefill_chunk(backend, chunk, start)
        start += chunk.numel()
    return backend.prefill_blocks(ids[prefix:], start)

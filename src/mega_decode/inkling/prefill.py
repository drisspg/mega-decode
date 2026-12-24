"""Parallel prompt chunks for Inkling's quantized speculative backend.

Reuse the PyTorch decoder with decode's weights and caches. Replace the oracle's Python
loop over experts with two batched GEMMs sharing a device-side routing permutation, and
quantization, expert unpacking and attention with persistent Warpdrive CuTeDSL kernels
precompiled alongside decode.
"""

import math
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from mega_decode.inkling import quant, ref
from mega_decode.inkling.prefill_attention import flex_attend
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.dynamic import Reserve, prefill_parts
from mega_decode.megakernel.formats import MXFP8, NVFP4

if TYPE_CHECKING:
    from mega_decode.inkling.chat import MegakernelSpec

# Avoid unpacking every expert for a short tool result. Bound the attention and MoE temporaries.
MIN_PREFILL = 512
CHUNK = 2048
WARM_CHUNK = 1


def prefill_kernels(device: torch.device | str) -> list[tuple]:
    """Warpdrive ``jit_cache`` compile calls for parallel prefill on ``device``."""
    from mega_decode.inkling.prefill_act_quant_kernel import compile_act_quant
    from mega_decode.inkling.prefill_attn_kernel import compile_attention
    from mega_decode.inkling.prefill_weight_kernel import compile_block_values

    gpu_arch = hardware(device).gpu_arch
    return [
        (compile_act_quant, NVFP4, gpu_arch),
        (compile_act_quant, MXFP8, gpu_arch),
        (compile_block_values, NVFP4, gpu_arch),
        (compile_block_values, MXFP8, gpu_arch),
        (compile_attention, gpu_arch),
    ]


def quantize(quant_spec, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Quantize and decode expert activations with the cached Warpdrive kernel."""
    from mega_decode.inkling.prefill_act_quant_kernel import quantize_dequantize

    return quantize_dequantize(quant_spec, x)


def block_values(packed: quant.QuantExperts, owners: torch.Tensor | None = None) -> torch.Tensor:
    """Gather and unpack quantized expert weights into bf16 with the cached Warpdrive kernel."""
    from mega_decode.inkling.prefill_weight_kernel import unpack_block_values

    return unpack_block_values(packed, owners)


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
    if w.w13.experts != config.num_experts or w.w2.experts != config.num_experts:
        raise ValueError(
            f"expert count mismatch: config has {config.num_experts}, "
            f"got w13={w.w13.experts}, w2={w.w2.experts}"
        )
    router = getattr(w, "router", None)
    router_bias = getattr(w, "router_bias", None)
    if (router is not None and router.shape[0] != config.num_experts) or (
        router_bias is not None and tuple(router_bias.shape) != (config.num_experts,)
    ):
        raise ValueError(f"router shape does not match config.num_experts={config.num_experts}")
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
        matrix = block_values(packed, owners)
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


# A short suffix needs only its routed experts, but may still attend to a long prefix.
ROUTED = ref.Kernels(experts=quant.experts_out, attend=flex_attend)
PARALLEL = ref.Kernels(experts=grouped_experts, attend=flex_attend)


def chunk_kernels(start: int, positions: torch.Tensor, kernel: int) -> ref.Kernels:
    """Share the ring indices across the chunk's short convolutions."""
    read = torch.arange(start - kernel + 1, start, device=positions.device) % ref.CONV_RING
    write = positions[-ref.CONV_RING :] % ref.CONV_RING

    def short_conv(
        ring: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        positions: torch.Tensor,
        kernel: int,
    ) -> torch.Tensor:
        # conv1d takes the sequence in position order, not per-token windows.
        past = ring[read]
        if start < kernel - 1:
            past[: kernel - 1 - start].zero_()
        ring[write] = x[-ref.CONV_RING :]
        sequence = torch.cat([past, x]).float().T[None]
        return ref.short_conv_output(sequence, x, weight, kernel)

    return replace(PARALLEL, short_conv=short_conv)


def prefill_chunk(backend: "MegakernelSpec", ids: torch.Tensor, start: int) -> None:
    """Populate the target and drafter caches without doing a vocabulary projection."""
    device = ids.device
    positions = torch.arange(start, start + len(ids), device=device)
    visits = backend.drafter.config.target_visits
    features = []

    def observe(visit: int, h: torch.Tensor) -> None:
        if visit in visits:
            features.append(h)

    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        kernels = chunk_kernels(start, positions, backend.weights.config.conv_kernel)
        ref.hidden_states(backend.weights, ids, positions, backend.cache, start, kernels, observe)
        backend.drafter.commit_rows(torch.stack(features, dim=1), start)


@torch.no_grad()
def warm_prefill(backend: "MegakernelSpec") -> torch.Tensor:
    """Load cached parallel-prefill kernels and warm cuBLAS before the first prompt, returning
    final logits so startup also warms sampling."""
    backend.reserve_steps(WARM_CHUNK + 1)
    tokens = torch.zeros(WARM_CHUNK, device=backend.weights.embed.device, dtype=torch.long)
    prefill_chunk(backend, tokens, 0)
    return backend.prefill_blocks([0], WARM_CHUNK)


@torch.no_grad()
def prefill_prompt(
    backend: "MegakernelSpec", ids: list[int], start: int, *, reserve: Reserve | None = None
) -> torch.Tensor:
    """Prefill the uncached suffix ``ids`` and return its last token's logits.

    Leave the final full or padded verify block to decode so a retry after ``Server.rewind``
    recomputes it with the same kernels.
    """
    if len(ids) < MIN_PREFILL:
        if reserve is not None:
            reserve(start, start + len(ids))
        return backend.prefill_blocks(ids, start)
    k = backend.tokens_per_step
    prefix = (len(ids) - 1) // k * k
    # Balance chunks instead of unpacking all experts again for a short remainder.
    size = math.ceil(prefix / math.ceil(prefix / CHUNK))
    chunks = ref.prompt_chunks(backend.weights, ids[:prefix], size)
    for offset, chunk in prefill_parts(chunks, start, reserve):
        prefill_chunk(backend, chunk, offset)
    if reserve is not None:
        reserve(start + prefix, start + len(ids))
    return backend.prefill_blocks(ids[prefix:], start + prefix)

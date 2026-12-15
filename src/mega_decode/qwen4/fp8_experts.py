"""Torch oracle for the routed W8A8 experts in Qwen4's SM100 decode kernels.

HF's finegrained-fp8 v4 (6986dbf9, ``utils.fp8_act_quant_inline``) dynamically quantizes
both the expert input and the SwiGLU output per token and K block. The checkpoint scales
multiply the raw FP8 values; unlike MXFP8, neither scale has to be a power of two. HF's
FP8Experts accumulates the BF16 weighted contributions in FP32 and rounds once before adding
the shared expert. ``ref.moe`` stays the W8A16 oracle; select this one with ``KERNELS``.
"""

import torch
import torch.nn.functional as F

from mega_decode.qwen4 import ref
from mega_decode.qwen4.ref import FP8_BLOCK as BLOCK


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E4M3 codes and float scales in (rows, K blocks, 128) and (rows, K blocks)."""
    blocks = x.float().unflatten(-1, (-1, BLOCK))
    scales = blocks.abs().amax(-1) * (1.0 / 448.0)
    # HF floors the divisor, not the scale used to reconstruct the dot product.
    codes = (blocks / scales.clamp_min(1e-12).unsqueeze(-1)).to(torch.float8_e4m3fn)
    return codes, scales


def linear(x: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """One expert projection: accumulate raw-code dots per K block, scale in FP32, round once."""
    codes, act_scales = quantize_rows(x)
    # Raw E4M3 values are exactly representable in FP16. On CUDA use tensor-core dots
    # with FP32 output, like HF; CPU bmm has no separate accumulation/output dtype.
    dtype = torch.float16 if x.is_cuda else torch.float32
    a = codes.to(dtype).transpose(0, 1)
    b = weight.to(dtype).unflatten(-1, (-1, BLOCK)).permute(1, 2, 0)
    dots = torch.bmm(a, b, out_dtype=torch.float32) if x.is_cuda else torch.bmm(a, b)
    dots = (dots * act_scales.T.unsqueeze(-1)).unflatten(-1, (-1, BLOCK))
    # HF's Triton kernel rounds dot * act_scale, then fuses * weight_scale + accumulator
    # in increasing K-block order. A tree sum of pre-scaled dots rounds differently.
    out = torch.zeros_like(dots[0])
    for dot, scale in zip(dots, scales.T, strict=True):
        out.addcmul_(dot, scale[:, None])
    return out.flatten(-2).to(x.dtype)


def moe(config: ref.Qwen4Config, w: ref.Moe, x: torch.Tensor) -> torch.Tensor:
    """``ref.moe`` with W8A8 experts: BF16 contributions summed in FP32 in expert order,
    rounded once, then the shared expert. Syncs to find active experts."""
    weights, experts = ref.route(config, w, x)
    out = torch.zeros_like(x, dtype=torch.float32)
    for e in experts.unique().tolist():  # ascending
        slot, token = torch.where(experts.T == e)
        gate, up = linear(x[token], w.gate_up[e], w.gate_up_scale[e]).chunk(2, -1)
        down = linear(F.silu(gate) * up, w.down[e], w.down_scale[e])
        out.index_add_(0, token, (down * weights[token, slot, None]).float())
    return out.to(x.dtype) + ref.shared_expert(w, x)


KERNELS = ref.Kernels(moe=moe)

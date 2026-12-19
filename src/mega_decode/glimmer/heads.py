"""Embedding, RMSNorm, softcap and greedy draft selection for Glimmer's B200 T16 block.

Both BF16 and NVFP4 vocabulary projections share the fused RMSNorm. It uses one
CTA per row but preserves ATen's FP32 reduction order and each model's BF16 rounding.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from mega_decode.glimmer.dims import H
from mega_decode.glimmer.modelopt import NVFP4, VOCAB, Projection


def supported(
    fixed_tokens: int | None, tokens: int, lm_head: Projection, *, slots: int = 1
) -> bool:
    # A shorter verifier still sends all 16 noise rows through the assistant layers.
    if not fixed_tokens == tokens == 16 * slots or not 1 <= slots <= 4:
        return False
    if isinstance(lm_head, NVFP4):
        return (
            lm_head.input_scale is None
            and lm_head.weight.shape == (VOCAB, H // 2)
            and lm_head.has_valid_storage()
            and lm_head.weight.data_ptr() % 16 == 0
            and lm_head.weight_scale.data_ptr() % 16 == 0
        )
    return (
        isinstance(lm_head, torch.Tensor)
        and lm_head.shape == (VOCAB, H)
        and lm_head.dtype == torch.bfloat16
    )


def embedding(ids: torch.Tensor, table: torch.Tensor | NVFP4) -> torch.Tensor:
    """Parallelize across both tokens and columns instead of looping over the IDs."""
    if isinstance(table, NVFP4):
        return table.embedding(ids)
    return table.gather(0, ids[:, None].expand(-1, table.size(1)))


@triton.jit
def _rms_norm(X, Weight, Out, eps, H: tl.constexpr, DRAFT: tl.constexpr):
    row = tl.program_id(0) * H
    # ATen 2.15 Reduce.cuh vectorized FP32 mean packs 8 or 16 rows into
    # 512 threads. Each lane sums four independent streams, then folds left.
    LANES: tl.constexpr = 64 if DRAFT else 32
    STEP: tl.constexpr = 4 * LANES
    lanes = tl.arange(0, STEP)
    acc = tl.full((STEP,), 0.0, tl.float32)
    for start in tl.static_range(0, H, STEP):
        x = tl.load(X + row + start + lanes).to(tl.float32)
        acc += x * x
    even, odd = tl.split(tl.reshape(acc, (LANES, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    sums = a + b + c + d
    if DRAFT:
        left, right = tl.split(tl.trans(tl.reshape(sums, (2, 32))))
        sums = left + right
    scale = tl.rsqrt(tl.sum(sums, 0) * (1.0 / H) + eps)

    col = tl.arange(0, triton.next_power_of_2(H))
    valid = col < H
    y = tl.load(X + row + col, valid, 0.0).to(tl.float32) * scale
    if Weight is not None:
        if DRAFT:
            # HF's assistant rounds before applying the scale; the target doesn't.
            y = y.to(tl.bfloat16).to(tl.float32)
        y *= tl.load(Weight + col, valid, 0.0).to(tl.float32)
    tl.store(Out + row + col, y, valid)


def rms_norm(x: torch.Tensor, eps: float, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Normalize the 15 assistant mask rows or one to four 16-row target blocks."""
    rows, h = x.shape
    assert (
        rows in (15, 16, 32, 48, 64) and h == H and x.dtype == torch.bfloat16 and x.is_contiguous()
    )
    assert weight is None or (weight.shape == (h,) and weight.is_contiguous())
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _rms_norm[(rows,)](x, weight, out, eps, h, rows == 15, enable_fp_fusion=False)
    return out


@triton.jit
def _softcap(X, Out, n, multiplier, inv_cap, cap, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < n, 0.0).to(tl.float32)
    scaled = (x * multiplier).to(tl.bfloat16).to(tl.float32)
    normalized = (scaled * inv_cap).to(tl.bfloat16).to(tl.float32)
    y = libdevice.tanh(normalized).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + i, (y * cap).to(tl.bfloat16).to(tl.float32), i < n)


def softcap(raw: torch.Tensor, multiplier: float, cap: float) -> torch.Tensor:
    """Preserve all four BF16 rounding points, including ties before greedy selection."""
    assert raw.dtype == torch.bfloat16 and raw.is_contiguous()
    out = torch.empty_like(raw, dtype=torch.float32)
    n = raw.numel()
    # ATen BinaryDivTrueKernel uses the FP32 cast of a host double reciprocal.
    # Four elements per lane avoid a shared-memory shuffle on the wider output.
    block = 512
    with torch.cuda.device(raw.device):
        _softcap[(triton.cdiv(n, block),)](
            raw, out, n, multiplier, 1.0 / cap, cap, block, enable_reflect_ftz=False
        )
    return out

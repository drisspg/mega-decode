"""Lossless side buffers for Spark's solo W4A16 draft. The FP4 codes stay in place.

The Glimmer 1.5 assistant uses only 6 bits of range in each E4M3 scale and
5 exponent bits in each BF16 convolution projection. Check *all* layers once
at bind time. A different checkpoint need not have either property. Packing
reduces the unique weight payload by 78 MB, not necessarily DRAM transfers.
The 289 MB of side buffers supplement the original weights used for prefill,
other batch sizes and the reference model.

Both layouts group four fields per compute lane. The first three hold their
own values and low bits of the fourth. The 13-bit format also needs one
4-bit field per quartet. Four tiles share the fourth TMA box, but each tile
still requests it: the stage remains 16 KiB per 256 columns.
"""

import cutlass
import torch
from cutlass import Int32, Int64, cute

from mega_decode.megakernel.constants import BOX, COMPUTE_THREADS, ROWS, TILE_K
from mega_decode.megakernel.regmath import load_frag, load_words16
from mega_decode.megakernel.ring import EVICT_FIRST

SCALE_BASE = 64
EXP_BASE = 95


def fits(layers: list) -> bool:
    """One device readback before compilation, never during a proposal."""
    valid = []
    for ((_, scales), deltas), *_ in layers:
        for blocks, _ in scales:
            lo, hi = torch.aminmax(blocks)
            valid.append((lo >= SCALE_BASE) & (hi < SCALE_BASE + 64))
        for weight in deltas:
            # Strip just the sign. Positive BF16 bit patterns sort by exponent,
            # including zeros below the range and all nonfinite values above it.
            lo, hi = torch.aminmax(weight.view(torch.int16) & 0x7FFF)
            valid.append((lo >= EXP_BASE << 7) & (hi < (EXP_BASE + 32) << 7))
    return bool(torch.stack(valid).all())


def scale_shape(n: int, k: int) -> tuple[int, ...]:
    return (k // (2 * TILE_K) * (n // ROWS), 3, COMPUTE_THREADS)


def delta_shape(n: int, k: int) -> tuple[int, int]:
    return (k // TILE_K * (13 * n // 4), BOX)


def _scales(blocks: torch.Tensor) -> torch.Tensor:
    n = blocks.shape[0]
    # Each lane needs rows g and g+8 in two adjacent 256-column chunks.
    fields = (blocks - SCALE_BASE).view(n // ROWS, 2, 2, 8, -1, 2, 16)
    a, b, c, d = fields.permute(4, 0, 2, 5, 1, 3, 6).reshape(-1, 4, COMPUTE_THREADS).unbind(1)
    return torch.stack((a | (d << 6), b | ((d >> 2) << 6), c | ((d >> 4) << 6)), dim=1)


def _delta(weight: torch.Tensor) -> torch.Tensor:
    n, k = weight.shape
    nt, nk = n // ROWS, k // TILE_K
    # BF16 bits: sign | 000 | biased exponent | mantissa. Gather in MMA order:
    # K stage, output tile, thread, (unit, row), word, half of the word.
    bits = (weight.view(torch.int16) - (EXP_BASE << 7)).view(nt, 2, 2, 8, nk, 4, 4, 2, 4, 2)
    lanes = bits.permute(4, 0, 5, 1, 3, 6, 7, 2, 8, 9).reshape(nk, nt, COMPUTE_THREADS, 4, 4, 2)
    last = lanes[:, :, :, 3]
    low = torch.stack(
        [lanes[:, :, :, i] | (((last >> (3 * i)) & 7) << 12) for i in range(3)], dim=1
    )
    top = ((last >> 9) & 7) | ((last >> 12) & 8)
    high = sum(top[:, :, :, i] << (4 * i) for i in range(4))
    boxes = torch.cat(
        (low.reshape(nk, 3 * nt, ROWS, BOX), high.reshape(nk, nt // 4, ROWS, BOX)), dim=1
    )
    return boxes.view(torch.bfloat16).view(delta_shape(n, k))


def try_pack(layers: list) -> list | None:
    """Bind the entire stack or leave the original weights and ABI intact."""
    try:
        if fits(layers):
            return [(_pack(weights), *rest) for weights, *rest in layers]
    except torch.OutOfMemoryError:
        # The extra buffers are optional. Release partial copies before allocating scratch.
        pass
    return None


def _pack(weights: tuple) -> tuple:
    (matrices, scales), deltas = weights
    return (matrices, tuple((_scales(b), s) for b, s in scales)), tuple(_delta(w) for w in deltas)


@cute.jit
def load_scales(blocks, tile, k, row, unit, tiles: cutlass.Constexpr):
    lane = (row // 16 * 8 + row % 8) * 16 + unit // 2
    scales = []
    for p in cutlass.range_constexpr(2):
        # The final two chunks of a stage can be TMA zero fill.
        pair = cutlass.min(k * 2 + p, blocks.shape[0] // tiles - 1)
        a, b, c = [Int32(blocks[pair * tiles + tile, i, lane]) for i in range(3)]
        d = (a >> 6) | ((b >> 6) << 2) | ((c >> 6) << 4)
        scales.append([(a & 63) + SCALE_BASE, (c & 63) + SCALE_BASE])
        scales.append([(b & 63) + SCALE_BASE, d + SCALE_BASE])
    return scales


@cute.jit
def load_delta(w, atom, src, tile, k, tiles: cutlass.Constexpr):
    start = k * (13 * tiles // 4)
    with w.produce() as stage:
        for i in cutlass.range_constexpr(4):
            row = start + i * tiles + (tile if cutlass.const_expr(i < 3) else tile // 4)
            cute.copy(
                atom,
                src[None, row, 0],
                stage.view("WS")[None, i],
                tma_bar_ptr=stage.barrier,
                cache_policy=Int64(EVICT_FIRST),
            )
    return w


@cute.jit
def delta_words(boxes, tile, me):
    """Restore both BF16 halves in parallel. The exponent addition cannot carry."""
    low = [load_words16(boxes[me.tid // 8, None, b], me.tid % 8 * 8) for b in range(3)]
    top = load_frag(boxes[8 * (tile % 4) + me.warp, None, 3], me.lane * 2, 2)
    high = cute.recast_tensor(top, Int32)[0]
    bias = (EXP_BASE << 7) * 0x10001
    values = [[(words[i] & ~0x70007000) + bias for i in range(4)] for words in low]
    last = []
    for i in cutlass.range_constexpr(4):
        word = high >> (4 * i)
        bits = ((word & 0x00080008) << 12) | ((word & 0x00070007) << 9)
        for b in cutlass.range_constexpr(3):
            bits = bits | ((low[b][i] & 0x70007000) >> (12 - 3 * b))
        last.append(bits + bias)
    values.append(last)
    return values

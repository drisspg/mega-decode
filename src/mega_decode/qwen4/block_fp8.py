"""W8A8 routed experts for the SM100 streamed schedules: E4M3 weights with FP32
128 x 128 block scales (``ref.FP8_BLOCK``) against activations dynamically quantized per token
and 128-column block, as HF's finegrained-fp8 experts and the torch oracle
(``qwen4.fp8_experts.quantize_rows``) do, bit for bit: ``s = max |x| * fp32(1 / 448)``
(``mul.rn``), codes ``e4m3(x / max(s, 1e-12))`` (``div.rn``, ``cvt.rn.satfinite``). HF's
Triton kernel computes the same expressions with its approximate fp32 division, so it can differ
by one code at a rounding boundary. A block's ``max`` drops NaNs, unlike torch's ``amax``.

Both weight rings move two codes per BF16 cell. ``fp8_tile`` is ``gemv.gemv_tile`` for one
token: a 16 KiB stage holds 32 rows x ``STAGE_K`` (512) codes and lane l reads columns
16l .. 16l + 15, all in K block l // 8. Codes of both operands decode exactly to bf16
(``cvt.rn.bf16x2.e4m3x2``). Each product is exact in fp32; ``fma.rn.f32.bf16`` rounds each
addition in the lane's even and odd chains. Each lane scales its stage partial by the
activation and then the weight block scale before the warp reduction; the oracle reduces the
128-column dot first, so the fp32 sums differ only in rounding order.

``multiply_fp8`` is the multi-token verify GEMV: each of a stage's four 32-row TMA boxes holds
128 codes. Warps 2q and 2q+1 own box q, 16 rows each. Four E4M3-operand PTX warp MMAs form one
128-K partial; each accumulator gets its token and weight scales before the four quarters are
combined by the same ``finish`` as the BF16 GEMV.
"""

import cutlass
from cutlass import Float8E4M3FN, Float32, Int32, cute
from cutlass.cute.nvgpu.warp import MmaFP8Op
from cutlass.cutlass_dsl import T, dsl_user_op

from mega_decode.megakernel.act_quant import block_max, f32_op, round_pair
from mega_decode.megakernel.constants import ROWS, ROWS_PER_WARP, STAGE_BYTES
from mega_decode.megakernel.multi_gemv import finish, tile_rows
from mega_decode.megakernel.quant_gemv import fma_bf16x2
from mega_decode.megakernel.regmath import (
    fp32,
    inline_asm,
    load_frag,
    load_words16,
    warp_transpose_reduce,
)
from mega_decode.qwen4.ref import FP8_BLOCK as BLOCK_K

STAGE_K = STAGE_BYTES // ROWS  # E4M3 columns of one weight stage row
LANE_K = STAGE_K // 32
INV_E4M3_MAX = fp32(1.0 / 448.0)
SCALE_FLOOR = fp32(1e-12)  # the divisor's floor; the scale itself stays unfloored


def fp8_block(x, lanes: int = 16) -> tuple:
    """``(values, codes, scale)`` of a 128-column block of fp32 values (bf16 activations)
    quantized to E4M3: ``x`` holds the lane's ``128 / lanes`` consecutive columns, the block's
    ``lanes`` neighbouring lanes of an aligned group in column order (every lane of the warp
    must call it). Returns the lane's bf16x2 words of the exact, unscaled code values, its code
    pairs (two e4m3 bytes in the low 16 bits, the even column low) and the block's fp32 scale."""
    n = BLOCK_K // lanes
    scale = f32_op("mul.rn", block_max(x, n, lanes), Float32(INV_E4M3_MAX))
    divisor = f32_op("max", scale, Float32(SCALE_FLOOR))
    values, codes = [], []
    for j in range(n // 2):
        word, code = round_pair(
            "e4m3", f32_op("div.rn", x[2 * j], divisor), f32_op("div.rn", x[2 * j + 1], divisor)
        )
        values.append(word)
        codes.append(code)
    return values, codes, scale


@dsl_user_op
def e4m3x4_bf16x4(word, *, loc=None, ip=None) -> list:
    """The values of a word of four e4m3 codes as two bf16x2 words (columns 0, 1 and 2, 3; the
    lower column in the low half), each an exact ``cvt``."""
    out = inline_asm(
        [T.i32()] * 2,
        [Int32(word)],
        "{\n"
        ".reg .b16 a, b;\n"
        "mov.b32 {a, b}, $2;\n"
        "cvt.rn.bf16x2.e4m3x2 $0, a;\n"
        "cvt.rn.bf16x2.e4m3x2 $1, b;\n"
        "}",
        "=r,=r,r",
        loc,
        ip,
    )
    return [Int32(v) for v in out]


def lane_block(stage, lane, k: int):
    """The K block that ``lane`` reads in weight stage ``stage`` of a ``k``-column row. The
    upper lanes of a half-full last stage read TMA zero fill; they reuse the last block."""
    block = stage * (STAGE_K // BLOCK_K) + lane // (BLOCK_K // LANE_K)
    if k - stage * STAGE_K < STAGE_K:
        block = cutlass.min(block, k // BLOCK_K - 1)
    return block


@cute.jit
def fp8_tile(w, xs, xrow, x_scales, w_scales, k: cutlass.Constexpr, warp, lane):
    """``gemv.gemv_tile`` of an E4M3 row tile (``k`` columns, a multiple of ``BLOCK_K``)
    against row ``xrow`` of ``xs``, which holds the input's code values (``fp8_block``), with
    the input's block scales ``x_scales`` (fp32, one per ``BLOCK_K`` columns) and the lane's
    weight block scales ``w_scales`` (``(ROWS_PER_WARP, ceil(k / STAGE_K))`` fp32: its rows' scales
    of block ``lane_block(stage, lane, k)``). Consumes ``ceil(k / STAGE_K)`` stages of ``w`` (bf16
    view ``"W"``); returns ``(value, row, w)`` as ``gemv_tile`` does."""
    xrow_values = xs[xrow, None]
    acc = cute.make_rmem_tensor((ROWS_PER_WARP,), Float32)
    acc.fill(0.0)
    for st in cutlass.range_constexpr(-(-k // STAGE_K)):
        live = k - st * STAGE_K  # columns of this stage; the rest is TMA zero fill
        col = st * STAGE_K + lane * LANE_K
        if cutlass.const_expr(live < STAGE_K):
            # TMA zero-fills weight tails, but xs contains only k initialized inputs.
            col = cutlass.min(col, k - LANE_K)
        halves = [load_words16(xrow_values, col + 8 * half) for half in range(2)]
        x = [words[i] for words in halves for i in range(4)]
        x_scale = x_scales[lane_block(st, lane, k)]
        # Release the stage once its codes are in registers, as ``common.project_up`` does.
        with w.consume() as handle:
            stage = handle.view("W")
            weights = [
                load_words16(stage[warp * ROWS_PER_WARP + r, None], lane * 8)
                for r in range(ROWS_PER_WARP)
            ]
        for r in cutlass.range_constexpr(ROWS_PER_WARP):
            lo, hi = Float32(0.0), Float32(0.0)
            for j in cutlass.range_constexpr(4):
                pair = e4m3x4_bf16x4(weights[r][j])
                lo, hi = fma_bf16x2(lo, hi, pair[0], x[2 * j])
                lo, hi = fma_bf16x2(lo, hi, pair[1], x[2 * j + 1])
            part = ((lo + hi) * x_scale) * w_scales[r, st]
            if cutlass.const_expr(live < STAGE_K):
                # A zero-filled weight lane has no dot term, even with a nonfinite input.
                part = cutlass.select_(lane * LANE_K < live, part, Float32(0.0))
            acc[r] = acc[r] + part
    v = warp_transpose_reduce(acc, lane, ROWS_PER_WARP)
    return v, warp * ROWS_PER_WARP + lane // (32 // ROWS_PER_WARP), w


@cute.jit
def store_fp8_chunk(qx, sx, token, col, values, lane):
    """Store eight contiguous E4M3 codes per lane; each half-warp owns one scale."""
    _, pairs, scale = fp8_block(values)
    words = cute.make_rmem_tensor(2, Int32)
    for i in cutlass.range_constexpr(2):
        words[i] = pairs[2 * i] | (pairs[2 * i + 1] << 16)
    cute.autovec_copy(words, cute.local_tile(qx[token, None], (2,), (col // 8,)))
    if lane % 16 == 0:
        sx[token, col // BLOCK_K] = scale


@cute.jit
def box_dot(boxes, qx, block, warp, lane):
    """The lane's four unscaled C elements for a single 16 x 8 x 128 dot."""
    mma = cute.make_mma_atom(MmaFP8Op(Float8E4M3FN, Float32, (16, 8, 32)))
    a = cute.make_rmem_tensor((4, 1, 1), Int32)
    b = cute.make_rmem_tensor((2, 1, 1), Int32)
    acc = cute.make_rmem_tensor((4, 1, 1), Float32)
    acc.fill(0)
    quarter = warp // 2
    r0, r1 = tile_rows(warp, lane)
    xrow = cutlass.min(lane // 4, qx.shape[0] - 1)
    for step in cutlass.range_constexpr(2):
        # Match the K permutation of A and B: lanes 0..3 each take 16 consecutive
        # bytes, 8 per MMA. Each code appears exactly once in its row's dot.
        chunk = step * 4 + lane % 4
        w0 = load_words16(boxes[r0, None, quarter], chunk * 8)
        w1 = load_words16(boxes[r1, None, quarter], chunk * 8)
        x = load_frag(qx[xrow, None], block * (BLOCK_K // 4) + chunk * 4, 4)
        for i in cutlass.range_constexpr(2):
            a[0], a[1] = w0[2 * i], w1[2 * i]
            a[2], a[3] = w0[2 * i + 1], w1[2 * i + 1]
            b[0], b[1] = x[2 * i], x[2 * i + 1]
            cute.gemm(
                mma,
                acc,
                cute.recast_tensor(a, Float8E4M3FN),
                cute.recast_tensor(b, Float8E4M3FN),
                acc,
            )
    return acc


@cute.jit
def multiply_fp8(w, qx, sx, sw, columns: cutlass.Constexpr, db, sync, me):
    """One routed tile for every token: ``qx``/``sx`` hold the quantized inputs
    (``store_fp8_chunk``), ``sw`` the tile's weight scales per K block."""
    acc = cute.make_rmem_tensor(4, Float32)
    acc.fill(0)
    quarter = me.warp // 2
    for stage in cutlass.range_constexpr(cute.ceil_div(columns, STAGE_K)):
        with w.consume() as h:
            boxes = h.view("WS")
            block = stage * 4 + quarter
            if block < columns // BLOCK_K:
                partial = box_dot(boxes, qx, block, me.warp, me.lane)
                for i in cutlass.range_constexpr(4):
                    token = cutlass.min(2 * (me.lane % 4) + i % 2, qx.shape[0] - 1)
                    acc[i] += partial[i] * sx[token, block] * sw[block]
    return finish(acc, db, sync, me.warp, me.lane, me.tid), w

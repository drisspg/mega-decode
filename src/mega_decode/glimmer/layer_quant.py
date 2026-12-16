"""ModelOpt tiles for the portable Glimmer weight ring.

One 16 KiB stage holds 32 rows of 512 FP8 or 1024 NVFP4 columns. The
producer moves the original bytes as 128-byte boxes, including TMA zero
fill for a partial last stage. Compute warps work in the same 256-column
quarters as dense_tile. FP8 uses native E4M3 warp MMAs. NVFP4 weights
decode to exact BF16 block values for W4A16. Both apply the tensor scales
after the FP32 K reduction.
"""

import cutlass
import torch
from attn_gym.warpdrive.cache import make_fake_compact_tensor
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Uint8, cute
from cutlass.cute.nvgpu.warp import MmaFP8Op

from mega_decode.glimmer import modelopt
from mega_decode.megakernel.act_quant import f32_op, halves, round_pair
from mega_decode.megakernel.constants import COMPUTE_THREADS, MMA_N, ROWS, TILE_K
from mega_decode.megakernel.formats import MXFP8, NVFP4
from mega_decode.megakernel.multi_gemv import e4m3_scale, finish, lane_units, mma_unit, tile_rows
from mega_decode.megakernel.quant_gemv import nvfp4_bf16x8
from mega_decode.megakernel.regmath import load_frag, load_words16, swiglu


class UnsupportedRecipe(ValueError):
    """The layer needs independent input rounding or a different SwiGLU schedule."""


def bind(matrices: tuple[modelopt.Projection, ...], shapes: tuple, device: torch.device) -> tuple:
    """Use BF16 storage views for TMA only. Never cast or expand checkpoint weights."""
    weights, scales, packing = [], [], []
    for matrix, shape in zip(matrices, shapes, strict=True):
        if isinstance(matrix, modelopt.NVFP4):
            n, k = shape
            weight = matrix.weight.view(torch.bfloat16)
            block = matrix.weight_scale.view(torch.uint8)
            if block.data_ptr() % 16:
                raise ValueError("expected aligned NVFP4 block scales")
            params = block, matrix.weight_scale_2.view(1)
            factor = 4
            shape = n, k // factor
        elif isinstance(matrix, modelopt.FP8):
            n, k = shape
            weight = matrix.weight.view(torch.bfloat16)
            params = matrix.input_scale.view(1), matrix.weight_scale.view(1)
            factor = 2
            shape = n, k // factor
        else:
            weight, factor, params = matrix, 1, ()
        if (
            weight.shape != shape
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
            or weight.data_ptr() % 16
            or weight.device != device
        ):
            raise ValueError(f"expected aligned contiguous BF16 projection {shape} on {device}")
        weights.append(weight)
        scales.append(params)
        packing.append(factor)
    if not any(scales):
        return (), matrices
    # Q/K/V/gate reuse the same scratch. Gate and up also interleave
    # stages, so they need the same number of columns per stage.
    if packing[5] != packing[6]:
        raise UnsupportedRecipe("gate and up must have the same weight format")
    for group in (matrices[:4], matrices[5:7]):
        fp8 = [m for m in group if isinstance(m, modelopt.FP8)]
        if fp8 and (
            len(fp8) != len(group)
            or any(not torch.equal(m.input_scale, fp8[0].input_scale) for m in fp8[1:])
        ):
            raise UnsupportedRecipe("shared FP8 projections need one input scale")
    return tuple(packing), (tuple(weights), tuple(scales))


def signature(shapes: tuple, packing: tuple[int, ...]) -> tuple:
    scalar = make_fake_compact_tensor(Float32, (1,), assumed_align=4)
    weights, scales = [], []
    for (n, k), factor in zip(shapes, packing, strict=True):
        weights.append(make_fake_compact_tensor(BFloat16, (n, k // factor)))
        if factor == 4:
            scales.append((make_fake_compact_tensor(Uint8, (n, k // 16)), scalar))
        else:
            scales.append((scalar, scalar) if factor == 2 else ())
    return tuple(weights), tuple(scales)


def fp8_view(x):
    """Packed bytes in the first half of every BF16 scratch row, retaining its pitch."""
    return cute.local_tile(cute.recast_tensor(x, Float8E4M3FN), x.shape, (0, 0))


@cute.jit
def fp8_value(x, scale):
    return Float8E4M3FN(f32_op("div.rn", Float32(x), scale[0]))


@cute.jit
def store_fp8(dst, values, scale):
    codes = cute.make_rmem_tensor(values.shape, Float32)
    for i in cutlass.range_constexpr(cute.size(values.shape)):
        codes[i] = f32_op("div.rn", Float32(values[i]), scale[0])
    dst.store(codes.load().to(Float8E4M3FN))


@cute.jit
def round_input(x, scale, me):
    # Reuse the BF16 scratch in place. Each thread packs 16 values into the
    # first 16 bytes of its own 32-byte stripe, never another lane's input.
    row = cute.arch.block_idx()[0]
    if row < x.shape[0]:
        words = cute.recast_tensor(x[row, None], Int32)
        for i in cutlass.range(me.tid, x.shape[1] // 16, COMPUTE_THREADS, unroll=1):
            packed = cute.make_rmem_tensor(4, Int32)
            for j in cutlass.range_constexpr(4):
                codes = []
                for k in cutlass.range_constexpr(2):
                    lo, hi = halves(words[8 * i + 2 * j + k])
                    _, pair = round_pair(
                        "e4m3", f32_op("div.rn", lo, scale[0]), f32_op("div.rn", hi, scale[0])
                    )
                    codes.append(pair)
                packed[j] = codes[0] | (codes[1] << 16)
            cute.autovec_copy(packed, cute.local_tile(words, (4,), (2 * i,)))


@cute.jit
def fp8_dot(acc, w0, w1, x):
    """Two m16n8k32 MMAs. A and B use the same 8 bytes per lane per instruction."""
    mma = cute.make_mma_atom(MmaFP8Op(Float8E4M3FN, Float32, (16, 8, 32)))
    a = cute.make_rmem_tensor((4, 1, 1), Int32)
    b = cute.make_rmem_tensor((2, 1, 1), Int32)
    c = cute.make_rmem_tensor((4, 1, 1), Float32)
    for j in cutlass.range_constexpr(4):
        c[j] = acc[j]
    for i in cutlass.range_constexpr(2):
        a[0], a[1] = w0[2 * i], w1[2 * i]
        a[2], a[3] = w0[2 * i + 1], w1[2 * i + 1]
        b[0], b[1] = x[2 * i], x[2 * i + 1]
        cute.gemm(
            mma, c, cute.recast_tensor(a, Float8E4M3FN), cute.recast_tensor(b, Float8E4M3FN), c
        )
    return [c[j] for j in range(4)]


@cute.jit
def quant_tile(
    w,
    x,
    out,
    tile,
    groups: cutlass.Constexpr,
    params,
    factor: cutlass.Constexpr,
    db,
    sync,
    me,
):
    # MXFP8 selects the row permutation for byte-wide weights, not its scale recipe.
    fmt = NVFP4 if factor == 4 else MXFP8
    quarter = me.warp // 2
    r0, r1 = tile_rows(me.warp, me.lane, fmt)
    units = lane_units(quarter, me.lane)
    tokens = x.shape[0]
    rows = [cutlass.min(g * MMA_N + me.lane // 4, tokens - 1) for g in range(groups)]
    acc = [[[Float32(0)] * 4 for _ in rows] for _ in params]
    chunks = x.shape[1] // TILE_K
    for k in cutlass.range(cute.ceil_div(chunks, factor), unroll=1):
        # TMA zero-fills the last partial stage. Clamp its activation and scale reads.
        indices = [cutlass.min(k * factor + j, chunks - 1) for j in range(factor)]
        for i in cutlass.range_constexpr(len(params)):
            with w.consume() as stage:
                # Keep the swizzled BF16 address map until after the shared load.
                boxes = stage.view("WS")
                for j in cutlass.range_constexpr(factor):
                    chunk = indices[j]
                    if cutlass.const_expr(factor == 2):
                        box = 2 * j + units[0] // 16
                        col = 4 * (units[0] % 16)
                        w0 = load_words16(boxes[r0, None, box], col)
                        w1 = load_words16(boxes[r1, None, box], col)
                        for g in cutlass.range_constexpr(groups):
                            b = load_words16(x[rows[g], None], chunk * TILE_K + units[0] * 8)
                            acc[i][g] = fp8_dot(acc[i][g], w0, w1, b)
                    else:
                        a = [[], []]
                        for ri in cutlass.range_constexpr(2):
                            r = (r0, r1)[ri]
                            byte = params[i][0][tile * ROWS + r, chunk * 16 + units[0] // 2]
                            scale = e4m3_scale(byte)
                            raw = cute.recast_tensor(
                                load_frag(boxes[r, None, j], units[0] * 2, 4), Int32
                            )
                            for u in cutlass.range_constexpr(2):
                                a[u].append(nvfp4_bf16x8(raw[u], scale))
                        for u in cutlass.range_constexpr(2):
                            for g in cutlass.range_constexpr(groups):
                                b = load_words16(x[rows[g], None], chunk * TILE_K + units[u] * 8)
                                acc[i][g] = mma_unit(acc[i][g], a[u][0], a[u][1], b)
    col = tile * ROWS + me.tid // MMA_N
    for g in cutlass.range_constexpr(groups):
        values = []
        for i in cutlass.range_constexpr(len(params)):
            v = finish(acc[i][g], db, sync, me.warp, me.lane, me.tid, fmt)
            if cutlass.const_expr(factor == 2):
                v = v * params[i][0][0]
            values.append(v * params[i][1][0])
        t = g * MMA_N + me.tid % MMA_N
        if t < tokens:
            if cutlass.const_expr(len(params) == 2):
                out[t, col] = swiglu(values[0], values[1])
            else:
                out[t, col] = BFloat16(values[0])
    return w

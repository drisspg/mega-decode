"""ModelOpt tiles for the portable Glimmer weight ring.

One 16 KiB stage holds 32 rows of 512 FP8 or 1024 NVFP4 columns. The
producer moves the original bytes as 128-byte boxes, including TMA zero
fill for a partial last stage. Compute warps work in the same 256-column
quarters as dense_tile. FP8 uses native E4M3 warp MMAs. NVFP4 weights
decode to exact BF16 block values. W4A4 inputs arrive already rounded in place
(round_nvfp4_input, once per shared input). Both apply the tensor scales
after the FP32 K reduction.
"""

import cutlass
import torch
from attn_gym.warpdrive.cache import make_fake_compact_tensor
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Uint8, cute
from cutlass.cute.nvgpu.warp import MmaFP8Op

from mega_decode.glimmer import draft_packing, modelopt
from mega_decode.megakernel.act_quant import (
    E4M3_MAX,
    FP32_MAX,
    abs_f32,
    block_max,
    f32_op,
    halves,
    mul_bf16x2,
    round_pair,
    store_block_values,
)
from mega_decode.megakernel.constants import COMPUTE_THREADS, MMA_N, ROWS, TILE_K
from mega_decode.megakernel.formats import MXFP8, NVFP4
from mega_decode.megakernel.multi_gemv import finish, lane_units, mma_unit, tile_rows
from mega_decode.megakernel.quant_gemv import e4m3_scale, nvfp4_bf16x8
from mega_decode.megakernel.regmath import load_frag, load_words16, swiglu
from mega_decode.megakernel.ring import swizzled_atom


def projection_atom(weight: cute.Tensor) -> tuple:
    """Pad the TMA coordinate space to whole stages, not the weight descriptor.

    A packed K=256 row is exactly one box. Partitioning the unpadded coordinates
    gives that singleton box mode stride zero, repeating it four times instead
    of letting TMA zero-fill boxes 1..3.
    """
    atom, coords = swizzled_atom(weight)
    rows, cols = coords.shape
    padded = cute.ceil_div(cols, TILE_K) * TILE_K
    layout = cute.make_layout((rows, padded), stride=coords.stride)
    return atom, cute.make_tensor(coords.iterator, layout)


class UnsupportedRecipe(ValueError):
    """The layer needs independent input rounding or a different SwiGLU schedule."""


def is_w4(factor: int) -> bool:
    """Whether ``factor`` uses packed 4-bit NVFP4 weights (W4A16 = 4, W4A4 = 5)."""
    return factor in (4, 5)


def weight_packing(factor: int) -> int:
    """Logical weights per BF16 storage word in TMA weight tiles."""
    return 4 if is_w4(factor) else factor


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
            if matrix.input_scale is not None:
                params = (block, matrix.weight_scale_2.view(1), matrix.input_scale.view(1))
                factor = 5
            else:
                params = block, matrix.weight_scale_2.view(1)
                factor = 4
            shape = n, k // 4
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
    # Q/K/V[/gate] reuse the same scratch. Gate and up also interleave stages, so
    # they need the same weight and activation format. Index from the end to cover
    # both 7-matrix draft layers and 8-matrix target layers.
    gate, up = len(matrices) - 3, len(matrices) - 2
    if packing[gate] != packing[up]:
        raise UnsupportedRecipe("gate and up must have the same weight format")
    for group in (matrices[: len(matrices) - 4], matrices[gate : up + 1]):
        for kind, match in (
            ("FP8", lambda m: isinstance(m, modelopt.FP8)),
            ("W4A4", lambda m: isinstance(m, modelopt.NVFP4) and m.input_scale is not None),
        ):
            quant = [m for m in group if match(m)]
            if quant and (
                len(quant) != len(group)
                or any(not torch.equal(m.input_scale, quant[0].input_scale) for m in quant[1:])
            ):
                raise UnsupportedRecipe(f"shared {kind} projections need one input scale")
    return tuple(packing), (tuple(weights), tuple(scales))


def signature(shapes: tuple, packing: tuple[int, ...], *, packed_draft: bool = False) -> tuple:
    scalar = make_fake_compact_tensor(Float32, (1,), assumed_align=4)
    weights, scales = [], []
    for (n, k), factor in zip(shapes, packing, strict=True):
        weights.append(make_fake_compact_tensor(BFloat16, (n, k // weight_packing(factor))))
        if factor == 4:
            shape = draft_packing.scale_shape(n, k) if packed_draft else (n, k // 16)
            scales.append((make_fake_compact_tensor(Uint8, shape), scalar))
        elif factor == 5:
            scales.append((make_fake_compact_tensor(Uint8, (n, k // 16)), scalar, scalar))
        else:
            scales.append((scalar, scalar) if factor == 2 else ())
    return tuple(weights), tuple(scales)


def fp8_view(x):
    """Packed bytes in the first half of every BF16 scratch row, retaining its pitch."""
    return cute.local_tile(cute.recast_tensor(x, Float8E4M3FN), x.shape, (0, 0))


@cute.jit
def store_fp8(dst, values, scale):
    codes = cute.make_rmem_tensor(values.shape, Float32)
    for i in cutlass.range_constexpr(cute.size(values.shape)):
        codes[i] = f32_op("div.rn", Float32(values[i]), scale[0])
    dst.store(codes.load().to(Float8E4M3FN))


@cute.jit
def _nvfp4_global_scale(input_scale) -> Float32:
    return f32_op("min", f32_op("div.rn", Float32(1.0), input_scale[0]), Float32(FP32_MAX))


@cute.jit
def _nvfp4_raw_scale(amax, global_scale) -> Float32:
    return f32_op(
        "min",
        f32_op("div.rn", f32_op("mul.rn", global_scale, amax), Float32(6.0)),
        Float32(E4M3_MAX),
    )


@cute.jit
def _nvfp4_scaled(x, global_scale, block_scale) -> Float32:
    """``x * global_scale / block_scale``, rounded after each operation like modelopt's
    reference, or +0 in a block whose scale rounds to zero."""
    scaled = f32_op("div.rn", f32_op("mul.rn", x, global_scale), block_scale)
    return cutlass.select_(block_scale == 0.0, Float32(0.0), scaled)


@cute.jit
def quantize_nvfp4_block(b0, b1, global_scale, *, packed: cutlass.Constexpr = False) -> tuple:
    """Quantize one 16-element BF16 block (two 4-word bf16x2 halves in one lane).

    Return either eight E2M1 code bytes and the E4M3 scale byte, or two halves
    of exact BF16 block values, both before multiplying by ``input_scale``.
    """
    xs = []
    for j in cutlass.range_constexpr(4):
        lo, hi = halves(b0[j])
        xs.append(lo)
        xs.append(hi)
    for j in cutlass.range_constexpr(4):
        lo, hi = halves(b1[j])
        xs.append(lo)
        xs.append(hi)
    amax = block_max(xs, 16)
    raw = _nvfp4_raw_scale(amax, global_scale)
    scale_word, scales = round_pair("e4m3", raw, raw)
    s_block, _ = halves(scale_word)
    words = []
    for j in cutlass.range_constexpr(8):
        q, code = round_pair(
            "e2m1",
            _nvfp4_scaled(xs[2 * j], global_scale, s_block),
            _nvfp4_scaled(xs[2 * j + 1], global_scale, s_block),
        )
        words.append(code if cutlass.const_expr(packed) else mul_bf16x2(q, scale_word))
    if cutlass.const_expr(packed):
        return words, Uint8(scales)
    else:
        return words[:4], words[4:]


@cute.jit
def quantize_nvfp4_inplace(row, col, input_scale):
    """Quantize one 16-element BF16 block at ``row[col : col + 16]`` in place."""
    global_scale = _nvfp4_global_scale(input_scale)
    b0 = load_words16(row, col)
    b1 = load_words16(row, col + 8)
    q0, q1 = quantize_nvfp4_block(b0, b1, global_scale)
    store_block_values(row, col // 8, q0)
    store_block_values(row, col // 8 + 1, q1)


@cute.jit
def store_nvfp4(dst, values, input_scale, offsets: cutlass.Constexpr):
    """Quantize an even number of BF16 elements per lane where each element's 16-element NVFP4
    block is held across the 16 warp lanes connected by butterfly XOR ``offsets``, storing exact
    ``e2m1 * e4m3`` BF16 block values to ``dst``."""
    n = cute.size(values.shape)
    assert n % 2 == 0
    global_scale = _nvfp4_global_scale(input_scale)
    words = cute.make_rmem_tensor((n // 2,), Int32)
    for k in cutlass.range_constexpr(n // 2):
        x0, x1 = Float32(values[2 * k]), Float32(values[2 * k + 1])
        m0, m1 = abs_f32(x0), abs_f32(x1)
        for offset in offsets:
            m0 = f32_op("max", m0, cute.arch.shuffle_sync_bfly(m0, offset=offset))
            m1 = f32_op("max", m1, cute.arch.shuffle_sync_bfly(m1, offset=offset))
        raw0 = _nvfp4_raw_scale(m0, global_scale)
        raw1 = _nvfp4_raw_scale(m1, global_scale)
        scale_word, _ = round_pair("e4m3", raw0, raw1)
        s0, s1 = halves(scale_word)
        q_word, _ = round_pair(
            "e2m1", _nvfp4_scaled(x0, global_scale, s0), _nvfp4_scaled(x1, global_scale, s1)
        )
        words[k] = mul_bf16x2(q_word, scale_word)
    bf = cute.recast_tensor(words, BFloat16)
    out = cute.make_rmem_tensor(values.shape, BFloat16)
    for j in cutlass.range_constexpr(n):
        out[j] = bf[j]
    dst.store(out.load())


@cute.jit
def round_nvfp4_input(x, scale, me):
    # Each lane owns a complete block. Spread the compact scratch across the
    # whole grid even when there are only a few token rows.
    flat = cute.make_tensor(x.iterator, cute.make_layout(cute.size(x)))
    first = cute.arch.block_idx()[0] * COMPUTE_THREADS + me.tid
    stride = cute.arch.grid_dim()[0] * COMPUTE_THREADS
    for block in cutlass.range(first, cute.size(x) // 16, stride, unroll=1):
        quantize_nvfp4_inplace(flat, block * 16, scale)


@cute.jit
def round_input(x, scale, me):
    # Reuse the BF16 scratch in place. Each thread packs 16 values into the
    # first 16 bytes of its own 32-byte stripe, never another lane's input.
    for row in cutlass.range(
        cute.arch.block_idx()[0], x.shape[0], cute.arch.grid_dim()[0], unroll=1
    ):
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
    *,
    prefetch_scales: cutlass.Constexpr = False,
):
    # MXFP8 selects the row permutation for byte-wide weights, not its scale recipe.
    wp = weight_packing(factor)
    fmt = NVFP4 if is_w4(factor) else MXFP8
    quarter = me.warp // 2
    r0, r1 = tile_rows(me.warp, me.lane, fmt)
    units = lane_units(quarter, me.lane)
    tokens = x.shape[0]
    # Only LayerKernel uses W4A4 (factor 5), with exactly ceil(tokens / MMA_N) groups and x
    # already rounded by round_nvfp4_input.
    # Keep the complete groups at constant offsets from one base row.
    rows = []
    for g in cutlass.range_constexpr(groups):
        row = g * MMA_N + me.lane // 4
        if cutlass.const_expr(factor != 5 or g == groups - 1):
            row = cutlass.min(row, tokens - 1)
        rows.append(row)
    acc = [[[Float32(0)] * 4 for _ in rows] for _ in params]
    chunks = x.shape[1] // TILE_K
    for k in cutlass.range(cute.ceil_div(chunks, wp), unroll=1):
        # TMA zero-fills the last partial stage. Clamp its activation and scale reads.
        indices = [cutlass.min(k * wp + j, chunks - 1) for j in range(wp)]
        for i in cutlass.range_constexpr(len(params)):
            # On Spark's two-stage ring, overlap the independent scale loads with
            # the weight wait. Keep only this projection's eight bytes live.
            if cutlass.const_expr(prefetch_scales and is_w4(factor)):
                blocks = params[i][0]
                if cutlass.const_expr(cute.rank(blocks) == 3):
                    scales = draft_packing.load_scales(
                        blocks, tile, k, r0, units[0], out.shape[1] // ROWS
                    )
                else:
                    scales = [
                        [blocks[tile * ROWS + r, chunk * 16 + units[0] // 2] for r in (r0, r1)]
                        for chunk in indices
                    ]
            with w.consume() as stage:
                # Keep the swizzled BF16 address map until after the shared load.
                boxes = stage.view("WS")
                for j in cutlass.range_constexpr(wp):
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
                            if cutlass.const_expr(prefetch_scales):
                                byte = scales[j][ri]
                            else:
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
            if cutlass.const_expr(factor == 5):
                v = v * (params[i][1][0] * params[i][2][0])
            else:
                v = v * params[i][1][0]
            values.append(v)
        t = g * MMA_N + me.tid % MMA_N
        if t < tokens:
            if cutlass.const_expr(len(params) == 2):
                out[t, col] = swiglu(values[0], values[1])
            else:
                out[t, col] = BFloat16(values[0])
    return w

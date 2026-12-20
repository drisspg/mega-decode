"""ModelOpt activation rounding shared by Glimmer prefill and decode."""

import cutlass
from cutlass import Float32, Uint8, cute

from mega_decode.megakernel.act_quant import (
    E4M3_MAX,
    FP32_MAX,
    block_max,
    f32_op,
    halves,
    mul_bf16x2,
    round_pair,
)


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

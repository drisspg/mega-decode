"""DFlash-2's grouped depthwise convolutions inside both persistent layer schedules.

Each sublayer projects its normalized input to a BF16 delta row ordered as
(input/output, current/previous, group of 16). Both convolutions read this row;
the residual update finishes before the next sublayer may reuse delta.
"""

import cutlass
from attn_gym.warpdrive import Local
from cutlass import BFloat16, Float32, Int32, cute

from mega_decode.megakernel.act_quant import f32_op
from mega_decode.megakernel.constants import COMPUTE_THREADS

BLOCK = 16
GROUP = 16
# Two BF16 matrices bound separately from the seven possibly packed projections.
ATTENTION, MLP = 7, 8
ORDER = (ATTENTION, 0, 1, 2, 3, MLP, 4, 6)  # Gate (4) streams Up (5) with it.


def width(hidden: int) -> int:
    return 4 * (hidden // GROUP)


@cute.jit
def apply(
    src: cute.Tensor,
    dst: cute.Tensor,
    base: cute.Tensor,
    delta: cute.Tensor,
    token: Int32,
    me: Local,
    finish: cutlass.Constexpr,
    vectorized: cutlass.Constexpr = False,
):
    """One token CTA; preserve src for the next token. Round each product separately.

    The scalar path owns the same columns as the FFN norm. The vector path
    shares each delta across eight columns and needs a barrier before that norm.
    """
    if cutlass.const_expr(vectorized):
        _apply8(src, dst, base, delta, token, me, finish)
    else:
        groups = src.shape[1] // GROUP
        half = 1 if finish else 0
        for j in cutlass.range(src.shape[1] // COMPUTE_THREADS, unroll=4):
            col = me.tid + COMPUTE_THREADS * j
            i = half * 2 * groups + col // GROUP
            a = Float32(base[half, 0, col]) + Float32(delta[token, i])
            value = f32_op("mul.rn", a, src[token, col])
            if token % BLOCK != 0:
                b = Float32(base[half, 1, col]) + Float32(delta[token, i + groups])
                value += f32_op("mul.rn", b, src[token - 1, col])
            result = BFloat16(value)
            if cutlass.const_expr(finish):
                result = BFloat16(Float32(dst[token, col]) + Float32(result))
            dst[token, col] = result


@cute.jit
def _apply8(src, dst, base, delta, token, me, finish: cutlass.Constexpr):
    width = 8
    tiles = src.shape[1] // width
    groups = src.shape[1] // GROUP
    half = 1 if finish else 0
    for j in cutlass.range(cute.ceil_div(tiles, COMPUTE_THREADS), unroll=2):
        tile = me.tid + COMPUTE_THREADS * j
        if cutlass.const_expr(tiles % COMPUTE_THREADS == 0) or tile < tiles:
            i = half * 2 * groups + tile // (GROUP // width)
            a = cute.local_tile(base[half, 0, None], (width,), (tile,)).load().to(Float32)
            x = cute.local_tile(src[token, None], (width,), (tile,)).load().to(Float32)
            a = a + Float32(delta[token, i])
            value = cute.make_rmem_tensor((width,), Float32)
            for e in cutlass.range_constexpr(width):
                value[e] = f32_op("mul.rn", a[e], x[e])
            if token % BLOCK != 0:
                b = cute.local_tile(base[half, 1, None], (width,), (tile,)).load().to(Float32)
                z = cute.local_tile(src[token - 1, None], (width,), (tile,)).load().to(Float32)
                b = b + Float32(delta[token, i + groups])
                for e in cutlass.range_constexpr(width):
                    value[e] += f32_op("mul.rn", b[e], z[e])
            result = value.load().to(BFloat16)
            dest = cute.local_tile(dst[token, None], (width,), (tile,))
            if cutlass.const_expr(finish):
                result = (dest.load().to(Float32) + result.to(Float32)).to(BFloat16)
            dest.store(result)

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
):
    """One token CTA; ``src`` remains raw for the next token. Finish adds to ``dst``.

    Own the same columns as layer_norm.normalize so FFN norm can immediately
    read its own updated residual. Round the products separately, as in the oracle.
    """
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

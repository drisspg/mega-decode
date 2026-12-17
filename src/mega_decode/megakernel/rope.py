"""One component of rotate-half RoPE. ``x`` is the local component and ``partner``
the one in the other half. The upper half adds the cross term, the lower subtracts
it. Keeping the two outputs independent lets callers store one before computing
the other, or select the component owned by a lane. Callers round the result to bf16.
"""

import cutlass
from cutlass import Float32, cute

from .regmath import bf16_round


@cute.jit
def hf_bf16_angle(pos: Float32, inv_freq: Float32):
    angle = pos * inv_freq
    return bf16_round(cute.math.cos(angle)), bf16_round(cute.math.sin(angle))


@cute.jit
def hf_bf16_rotate(x, partner, c, s, *, upper: cutlass.Constexpr):
    """HF rounds each product to bf16 before adding or subtracting."""
    direct, cross = bf16_round(x * c), bf16_round(partner * s)
    return direct + cross if cutlass.const_expr(upper) else direct - cross


@cute.jit
def fp32_rotate(x, partner, c, s, *, upper: cutlass.Constexpr):
    """vLLM's DSpark uses an fp32 table and fp32 products."""
    direct, cross = x * c, partner * s
    return direct + cross if cutlass.const_expr(upper) else direct - cross

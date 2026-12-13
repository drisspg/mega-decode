"""Four-stream hyper-connection epilogues shared by the scalar and block kernels.

The projections and stream reductions use different lane layouts. Their bf16 rounding
boundaries, including rounding the scaled residual before adding it, are the same.
"""

from cutlass import BFloat16, cute

from mega_decode.megakernel.regmath import bf16_round

STREAMS = 4


@cute.jit
def down_activation(dot):
    z = bf16_round(bf16_round(dot) / STREAMS)
    return z / (1.0 + cute.math.exp(-z))


@cute.jit
def gate(logit):
    return bf16_round(1.0 / (1.0 + cute.math.exp(-logit)))


@cute.jit
def inject_scale(dot):
    return 2.0 * gate(bf16_round(dot) / STREAMS)


@cute.jit
def inject_residual(residual, output, scale):
    return BFloat16(residual + bf16_round(output * scale))

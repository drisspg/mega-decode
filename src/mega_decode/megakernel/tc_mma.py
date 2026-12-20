"""Single-CTA tcgen05 BF16 products with tokens along N and FP32 accumulation."""

from cutlass import BFloat16, Float32, cute
from cutlass.cute.nvgpu import OperandMajorMode, tcgen05


def token_mma(rows: int, tokens: int, source, major=OperandMajorMode.K) -> cute.TiledMma:
    return cute.make_tiled_mma(
        tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (rows, tokens, 16),
            tcgen05.CtaGroup.ONE,
            source,
            major,
            OperandMajorMode.K,
        )
    )

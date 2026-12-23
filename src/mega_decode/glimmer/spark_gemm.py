"""GB10 prefill: QuACK projections for BF16 and Warpdrive-encoded W4A4."""

import torch
import torch.nn.functional as F
from torch._higher_order_ops.flex_gemm import flex_gemm

from mega_decode.megakernel.constants import STRICT_CHECKS

from . import modelopt, prefill_gemm, prefill_rows, ref
from .dims import MLP as INTERMEDIATE
from .dims import H
from .prefill_config import CAPACITY

# Each scale swizzle tile spans 128 rows.
TILE_ROWS = 128


@torch.compile(fullgraph=True, dynamic=False)
def _gate_or_up(x, weight):
    return flex_gemm(torch.mm, (x, weight.T), lambda y: y, kernel_options={"backend": "QUACK"})


def bf16_linear(x: torch.Tensor, weight: modelopt.Projection) -> torch.Tensor:
    # Only gate/up beat cuBLAS, and only on a full chunk. Keep down and tails on linear.
    if (
        len(x) == CAPACITY
        and isinstance(weight, torch.Tensor)
        and weight.shape == (INTERMEDIATE, H)
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
    ):
        return _gate_or_up(x, weight)
    return ref.linear(x, weight)


def blocked(scales: torch.Tensor) -> torch.Tensor:
    """SWIZZLE_32_4_4 stores each 128 × 4 scale tile by row % 32, row // 32, column."""
    m, k = scales.shape
    tiles = scales.view(torch.uint8).view(m // 128, 4, 32, k // 4, 4)
    return tiles.permute(0, 3, 2, 1, 4).flatten().view(torch.float8_e4m3fn)


@torch.compile(fullgraph=True, dynamic=True)
def project(a, b, sa, sb, input_scale, weight_scale):
    recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
    swizzle = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
    return flex_gemm(
        F.scaled_mm,
        (a, b, [sa, input_scale], [sb, weight_scale]),
        lambda y: y,
        gemm_kwargs={
            "scale_recipe_a": recipe,
            "scale_recipe_b": recipe,
            "swizzle_a": swizzle,
            "swizzle_b": swizzle,
            "output_dtype": torch.bfloat16,
            "use_fast_accum": False,
        },
        kernel_options={"backend": "QUACK"},
    )


class MLP:
    """Encode live rows only; pad the packed GEMM operands to whole scale tiles."""

    def __init__(self, rows: prefill_rows.Rows, scales: dict[modelopt.NVFP4, float]):
        self.rows = rows
        self.scales = scales
        self.encoders = tuple(
            prefill_gemm.Activations.get_or_build(native=True, swiglu=fused, **STRICT_CHECKS)
            for fused in (False, True)
        )

    def kernels(self) -> list[tuple]:
        return [(prefill_gemm.compile_activations, op, self.rows.arch) for op in self.encoders]

    def encode(self, inputs, weight):
        fused = isinstance(inputs, tuple)
        x = inputs[0] if fused else inputs
        self.rows._check(x)
        m, k = x.shape
        padded = (m + TILE_ROWS - 1) // TILE_ROWS * TILE_ROWS
        codes = x.new_empty((padded, k // 2), dtype=torch.uint8)
        scales = x.new_empty((padded, k // 16), dtype=torch.uint8)
        if padded != m:
            codes[m:].zero_()
            scales[m:].zero_()
        prefill_gemm.compile_activations(self.encoders[fused], self.rows.arch)(
            inputs,
            weight.input_scale.view(1),
            self.rows.meta[1:],
            (codes[:m].view(torch.bfloat16), scales[:m]),
        )
        return codes.view(torch.float4_e2m1fn_x2), blocked(scales)

    def __call__(self, x: torch.Tensor, layer: ref.Layer) -> torch.Tensor:
        def linear(encoded, w):
            a, sa = encoded
            # Swizzle on demand rather than keeping another 1.2 GiB of weight scales.
            return project(
                a,
                w.weight.view(torch.float4_e2m1fn_x2).T,
                sa,
                blocked(w.weight_scale),
                w.input_scale.view(1),
                w.weight_scale_2.view(1),
            )[: len(x)]

        g, u, d = layer.gate_proj, layer.up_proj, layer.down_proj
        a = self.encode(x, g)
        gate = linear(a, g)
        up = linear(a if self.scales[g] == self.scales[u] else self.encode(x, u), u)
        return linear(self.encode((gate, up), d), d)

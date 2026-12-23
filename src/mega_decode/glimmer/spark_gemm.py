"""GB10 prefill: Warpdrive packs W4A4 operands for QuACK's native FP4 GEMM."""

import torch
import torch.nn.functional as F
from torch._higher_order_ops.flex_gemm import flex_gemm

from mega_decode.megakernel.constants import STRICT_CHECKS

from . import modelopt, prefill_gemm, prefill_rows, ref
from .prefill_config import CAPACITY


def blocked(scales: torch.Tensor) -> torch.Tensor:
    """SWIZZLE_32_4_4 stores each 128 × 4 scale tile by row % 32, row // 32, column."""
    m, k = scales.shape
    tiles = scales.view(torch.uint8).view(m // 128, 4, 32, k // 4, 4)
    return tiles.permute(0, 3, 2, 1, 4).flatten().view(torch.float8_e4m3fn)


@torch.compile(fullgraph=True, dynamic=False)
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
    """Only full chunks use the two static GEMM shapes. Tails never trigger compilation."""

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
        assert m == CAPACITY
        codes = x.new_empty((m, k // 2), dtype=torch.uint8)
        scales = x.new_empty((m, k // 16), dtype=torch.uint8)
        prefill_gemm.compile_activations(self.encoders[fused], self.rows.arch)(
            inputs,
            weight.input_scale.view(1),
            self.rows.meta[1:],
            (codes.view(torch.bfloat16), scales),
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
            )

        g, u, d = layer.gate_proj, layer.up_proj, layer.down_proj
        a = self.encode(x, g)
        gate = linear(a, g)
        up = linear(a if self.scales[g] == self.scales[u] else self.encode(x, u), u)
        return linear(self.encode((gate, up), d), d)

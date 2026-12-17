"""Glimmer's mixed ModelOpt projections. Only the FP8 layers quantize activations."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

VOCAB, H = 202_048, 6656


@triton.jit
def _w4a16(
    X,
    W,
    Scales,
    Global,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tl.static_assert(N % BN == 0 and K % BK == 0)
    # Full-prompt logits can exceed 2**31 elements with the 202,048-word head.
    m = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    n = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for i in range(K // BK):
        k = i * BK + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * K + k[None, :], m[:, None] < M, 0.0)
        pairs = i * (BK // 2) + tl.arange(0, BK // 2)
        codes = tl.load(W + n[:, None] * (K // 2) + pairs[None, :])
        groups = i * (BK // 16) + tl.arange(0, BK // 16)
        scales = tl.load(Scales + n[:, None] * (K // 16) + groups[None, :])
        even, odd = tl.inline_asm_elementwise(
            "{ .reg .b8 b; .reg .b32 v; cvt.u8.u16 b, $2; "
            "cvt.rn.bf16x2.e2m1x2 v, b; mov.b32 {$0, $1}, v; }",
            constraints="=h,=h,h",
            args=[codes.to(tl.uint16)],
            dtype=(tl.bfloat16, tl.bfloat16),
            is_pure=True,
            pack=1,
        )
        values = tl.reshape(tl.join(even, odd), (BN, BK // 16, 16))
        # E2M1 times E4M3 fits exactly in BF16. Keep the tensor scale out of the K loop.
        w = values * scales.to(tl.bfloat16)[:, :, None]
        acc = tl.dot(x, tl.trans(tl.reshape(w, (BN, BK))), acc)
    tl.store(Y + m[:, None] * N + n[None, :], acc * tl.load(Global), m[:, None] < M)


@dataclass(frozen=True)
class NVFP4:
    weight: torch.Tensor
    weight_scale: torch.Tensor
    weight_scale_2: torch.Tensor

    def __post_init__(self):
        w = self.weight
        if w.ndim != 2 or w.shape[0] % 64 or w.shape[1] % 64:
            raise ValueError("NVFP4 requires complete 64 x 128 weight tiles")
        if not self.has_valid_storage():
            raise ValueError("expected contiguous NVFP4 codes and matching scales on one device")

    def has_valid_storage(self) -> bool:
        w, blocks, scale = self.weight, self.weight_scale, self.weight_scale_2
        return (
            w.dtype == torch.uint8
            and blocks.dtype == torch.float8_e4m3fn
            and blocks.shape == (w.shape[0], w.shape[1] // 8)
            and scale.dtype == torch.float32
            and scale.ndim == 0
            and w.is_contiguous()
            and blocks.is_contiguous()
            and w.device == blocks.device == scale.device
        )

    def linear(self, x: torch.Tensor) -> torch.Tensor:
        m, k = x.shape
        n, pairs = self.weight.shape
        if k != pairs * 2 or x.dtype != torch.bfloat16:
            raise ValueError(f"W4A16 requires BF16 [M, {pairs * 2}] activations")
        if x.device != self.weight.device:
            raise ValueError("NVFP4 activations and weights must share a device")
        y = x.new_empty((m, n))
        bm = 16 if m <= 16 else 64
        if m <= 16 and (n, k) == (VOCAB, H):
            # The vocabulary already fills the grid at N64. Reuse X across more
            # words and halve K to keep more CTAs resident.
            bn, bk, warps, stages = 64, 256, 4, 3
        elif m <= 16 and k % 512 == 0:
            # For smaller grids expose more parallelism and read a full 32-byte
            # sector of scales per weight row.
            bn, bk, warps, stages = 16, 512, 2, 4
        else:
            bn, bk, warps, stages = 64, 128, 4, 3
        with torch.cuda.device(x.device):
            _w4a16[triton.cdiv(m, bm), n // bn](
                x.contiguous(),
                self.weight,
                self.weight_scale,
                self.weight_scale_2,
                y,
                m,
                n,
                k,
                bm,
                bn,
                bk,
                num_warps=warps,
                num_stages=stages,
            )
        return y


@dataclass(frozen=True)
class FP8:
    weight: torch.Tensor
    weight_scale: torch.Tensor
    input_scale: torch.Tensor

    def __post_init__(self):
        w = self.weight
        if w.ndim != 2 or w.dtype != torch.float8_e4m3fn or not w.is_contiguous():
            raise ValueError("expected a contiguous E4M3FN weight matrix")
        for scale in (self.weight_scale, self.input_scale):
            if scale.ndim != 0 or scale.dtype != torch.float32 or scale.device != w.device:
                raise ValueError("expected scalar FP32 scales on the FP8 weight device")

    def linear(self, x: torch.Tensor) -> torch.Tensor:
        # E4M3FN casts alone produce NaNs outside the calibration range.
        a = (x.float() / self.input_scale).clamp_(-448, 448).to(torch.float8_e4m3fn)
        return torch._scaled_mm(
            a,
            self.weight.T,
            scale_a=self.input_scale,
            scale_b=self.weight_scale,
            out_dtype=torch.bfloat16,
        )


Projection = torch.Tensor | NVFP4 | FP8
FP8_RECIPE = {"quant_algo": "FP8"}  # with a static per-tensor input scale
W4A16_RECIPE = {"quant_algo": "W4A16_NVFP4", "group_size": 16}  # BF16 activations


def checkpoint_recipes(metadata: object) -> dict[str, dict] | None:
    """The per-projection recipes of a ModelOpt mixed checkpoint's config.json, or None for BF16.

    Raise ValueError for any other quantization, such as NVFP4 activations (W4A4) or a
    quantized KV cache, rather than run it with other numerics, and TypeError for a malformed
    config.
    """
    if not isinstance(metadata, dict):
        raise TypeError("config.json must hold a JSON object")
    q = metadata.get("quantization_config")
    if q is None and isinstance(text := metadata.get("text_config"), dict):
        q = text.get("quantization_config")
    if q is None:
        return None
    if not isinstance(q, dict):
        raise TypeError("quantization_config must be a JSON object")
    if q.get("quant_method") != "modelopt" or q.get("quant_algo") != "MIXED_PRECISION":
        found = " ".join(str(q[key]) for key in ("quant_method", "quant_algo") if q.get(key))
        raise ValueError(
            "Glimmer supports BF16 or ModelOpt MIXED_PRECISION checkpoints, not "
            + (found or "an unnamed quantization")
        )
    if q.get("kv_cache_quant_algo") or q.get("kv_cache_scheme"):
        raise ValueError("Glimmer requires a BF16 KV cache")
    recipes = q.get("quantized_layers")
    if not isinstance(recipes, dict) or not recipes:
        raise ValueError("ModelOpt requires per-layer recipes")
    for name, recipe in recipes.items():
        if recipe not in (FP8_RECIPE, W4A16_RECIPE):
            raise ValueError(f"{name}: unsupported ModelOpt recipe {recipe}")
    return recipes


def projection(
    state: dict[str, torch.Tensor], name: str, rows: int, cols: int, recipe: dict
) -> NVFP4 | FP8:
    def get(suffix: str, dtype: torch.dtype, *shape: int) -> torch.Tensor:
        key = f"{name}.{suffix}"
        tensor = state.get(key)
        if tensor is None or tensor.dtype != dtype or tensor.shape != shape:
            raise ValueError(f"{key}: expected {dtype} {shape}")
        if not tensor.is_contiguous():
            raise ValueError(f"{key}: expected contiguous checkpoint storage")
        return tensor

    if recipe == FP8_RECIPE:
        return FP8(
            get("weight", torch.float8_e4m3fn, rows, cols),
            get("weight_scale", torch.float32),
            get("input_scale", torch.float32),
        )
    if recipe == W4A16_RECIPE:
        if cols % 2:
            raise ValueError(f"{name}: NVFP4 requires pairs of weights")
        return NVFP4(
            get("weight", torch.uint8, rows, cols // 2),
            get("weight_scale", torch.float8_e4m3fn, rows, cols // 16),
            get("weight_scale_2", torch.float32),
        )
    raise ValueError(f"{name}: unsupported ModelOpt recipe {recipe}")

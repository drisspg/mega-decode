"""Glimmer's mixed ModelOpt projections (FP8, W4A16 NVFP4 and W4A4 NVFP4)."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from mega_decode.glimmer import dims
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.kv_cache import NVFP4Planes, dequantize_nvfp4_kv

from .prefill_config import WIDE_ROWS

VOCAB = 202_048


@triton.jit(do_not_specialize=["num_groups"], do_not_specialize_on_alignment=["num_groups"])
def _quantize_nvfp4(X, InputScale, Out, num_groups, G: tl.constexpr):
    g = tl.program_id(0).to(tl.int64) * G + tl.arange(0, G)
    valid = g < num_groups
    offs = g[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(X + offs, valid[:, None], 0.0).to(tl.float32)
    global_scale = tl.div_rn(1.0, tl.load(InputScale))
    amax = tl.max(tl.abs(x), axis=1)
    s_block = tl.clamp(tl.div_rn(global_scale * amax, 6.0), 0.0, 448.0).to(tl.float8e4nv)
    s_f = s_block.to(tl.float32)
    safe_s = tl.where(s_f == 0.0, 1.0, s_f)
    scaled = tl.clamp(tl.div_rn(x * global_scale, safe_s[:, None]), -6.0, 6.0)
    a = tl.abs(scaled)
    q_abs = tl.where(
        a <= 0.25,
        0.0,
        tl.where(
            a < 0.75,
            0.5,
            tl.where(
                a <= 1.25,
                1.0,
                tl.where(
                    a < 1.75,
                    1.5,
                    tl.where(
                        a <= 2.5,
                        2.0,
                        tl.where(a < 3.5, 3.0, tl.where(a <= 5.0, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    q = tl.where(scaled < 0.0, -q_abs, q_abs)
    x_q = tl.where(s_f[:, None] == 0.0, 0.0, q * s_f[:, None]).to(tl.bfloat16)
    tl.store(Out + offs, x_q, valid[:, None])


def quantize_nvfp4_activations(x: torch.Tensor, input_scale: torch.Tensor) -> torch.Tensor:
    """Quantize BF16 activations to exact NVFP4 block-scaled BF16 values (before input_scale)."""
    if x.dtype != torch.bfloat16 or x.shape[-1] % 16:
        raise ValueError("NVFP4 activation quantization requires BF16 tensors with K % 16 == 0")
    if (
        input_scale.dtype != torch.float32
        or input_scale.ndim != 0
        or input_scale.device != x.device
    ):
        raise ValueError("expected scalar FP32 input_scale on the activation device")
    if x.numel() == 0:
        return torch.empty_like(x)
    x_contig = x.contiguous()
    if x_contig.is_cuda:
        out = torch.empty_like(x_contig)
        num_groups = x_contig.numel() // 16
        g = 16
        with torch.cuda.device(x_contig.device):
            _quantize_nvfp4[(triton.cdiv(num_groups, g),)](
                x_contig, input_scale, out, num_groups, g
            )
        return out
    xf = x_contig.reshape(-1, 16).float()
    global_scale = 1.0 / input_scale
    amax = xf.abs().amax(dim=-1)
    s_block = (global_scale * amax / 6.0).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    s_f = s_block.float()
    safe_s = torch.where(s_f == 0.0, 1.0, s_f)
    scaled = (xf * global_scale / safe_s[:, None]).clamp(-6.0, 6.0)
    a = scaled.abs()
    q_abs = torch.where(
        a <= 0.25,
        0.0,
        torch.where(
            a < 0.75,
            0.5,
            torch.where(
                a <= 1.25,
                1.0,
                torch.where(
                    a < 1.75,
                    1.5,
                    torch.where(
                        a <= 2.5,
                        2.0,
                        torch.where(a < 3.5, 3.0, torch.where(a <= 5.0, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    q = torch.where(scaled < 0.0, -q_abs, q_abs)
    x_q = torch.where(s_f[:, None] == 0.0, 0.0, q * s_f[:, None]).to(torch.bfloat16)
    return x_q.reshape(x.shape)


@triton.jit
def _nvfp4_embedding(
    Ids,
    W,
    Scales,
    Global,
    Out,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tl.static_assert(H % BLOCK_H == 0 and BLOCK_H % 16 == 0)
    m = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1).to(tl.int64)
    token_id = tl.load(Ids + m).to(tl.int64)

    pairs = block * (BLOCK_H // 2) + tl.arange(0, BLOCK_H // 2)
    codes = tl.load(W + token_id * (H // 2) + pairs)
    groups = block * (BLOCK_H // 16) + tl.arange(0, BLOCK_H // 16)
    scales = tl.load(Scales + token_id * (H // 16) + groups)

    even, odd = tl.inline_asm_elementwise(
        "{ .reg .b8 b; .reg .b32 v; cvt.u8.u16 b, $2; "
        "cvt.rn.bf16x2.e2m1x2 v, b; mov.b32 {$0, $1}, v; }",
        constraints="=h,=h,h",
        args=[codes.to(tl.uint16)],
        dtype=(tl.bfloat16, tl.bfloat16),
        is_pure=True,
        pack=1,
    )
    values = tl.reshape(tl.join(even, odd), (BLOCK_H // 16, 16))
    w = (values * scales.to(tl.bfloat16)[:, None]).to(tl.float32) * tl.load(Global)
    cols = block * BLOCK_H + tl.arange(0, BLOCK_H)
    tl.store(Out + m * H + cols, tl.reshape(w, (BLOCK_H,)).to(tl.bfloat16))


# M only masks rows. Keep the short/long tiles, not separate binaries for M == 1 or M % 16.
@triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
def _w4a16(
    X,
    W,
    Scales,
    Global,
    InputScale,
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
    scale = tl.load(Global)
    if InputScale is not None:
        scale = scale * tl.load(InputScale)
    tl.store(Y + m[:, None] * N + n[None, :], acc * scale, m[:, None] < M)


@dataclass(frozen=True)
class NVFP4:
    weight: torch.Tensor
    weight_scale: torch.Tensor
    weight_scale_2: torch.Tensor
    input_scale: torch.Tensor | None = None

    def __post_init__(self):
        w = self.weight
        if w.ndim != 2 or w.shape[0] % 64 or w.shape[1] % 64:
            raise ValueError("NVFP4 requires complete 64 x 128 weight tiles")
        if not self.has_valid_storage():
            raise ValueError("expected contiguous NVFP4 codes and matching scales on one device")

    @property
    def device(self) -> torch.device:
        return self.weight.device

    def block_values(self, rows: torch.Tensor | slice = slice(None)) -> torch.Tensor:
        """BF16 [rows, K]: each code's E2M1 value times its block scale, exact, without the
        tensor scale. The codes and scales are NVFP4 KV storage's (``kv_cache``) with a
        nonunit global scale."""
        if isinstance(rows, slice):
            planes = NVFP4Planes(self.weight[rows], self.weight_scale[rows])
        else:  # index_select raises on the negative ids that indexing would wrap around
            planes = NVFP4Planes(
                self.weight.index_select(0, rows), self.weight_scale.index_select(0, rows)
            )
        return dequantize_nvfp4_kv(planes)

    def has_valid_storage(self) -> bool:
        w, blocks, scale, act = (
            self.weight,
            self.weight_scale,
            self.weight_scale_2,
            self.input_scale,
        )
        return (
            w.dtype == torch.uint8
            and blocks.dtype == torch.float8_e4m3fn
            and blocks.shape == (w.shape[0], w.shape[1] // 8)
            and scale.dtype == torch.float32
            and scale.ndim == 0
            and w.is_contiguous()
            and blocks.is_contiguous()
            and w.device == blocks.device == scale.device
            and (
                act is None
                or (act.dtype == torch.float32 and act.ndim == 0 and act.device == w.device)
            )
        )

    def embedding(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.device != self.weight.device:
            raise ValueError("NVFP4 embedding ids and weights must share a device")
        # CPU raises IndexError for out-of-range ids. CUDA reads rows unchecked;
        # chat.check_vocabulary checks only the tokenizer's largest id at startup.
        if ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"NVFP4 embedding ids must be int32 or int64, not {ids.dtype}")
        h = self.weight.shape[1] * 2
        out_shape = (*ids.shape, h)
        m = ids.numel()
        if m == 0:
            return torch.empty(out_shape, dtype=torch.bfloat16, device=self.weight.device)
        flat_ids = ids.reshape(-1)
        if self.weight.is_cuda:
            out = torch.empty((m, h), dtype=torch.bfloat16, device=self.weight.device)
            block_h = 512 if h % 512 == 0 else 128
            with torch.cuda.device(self.weight.device):
                _nvfp4_embedding[(m, h // block_h)](
                    flat_ids.contiguous(),
                    self.weight,
                    self.weight_scale,
                    self.weight_scale_2,
                    out,
                    h,
                    block_h,
                )
            return out.reshape(out_shape)
        rows = self.block_values(flat_ids).float() * self.weight_scale_2
        return rows.to(torch.bfloat16).reshape(out_shape)

    def _validate_input(self, x: torch.Tensor) -> None:
        width = self.weight.shape[1] * 2
        if x.ndim != 2 or x.shape[1] != width or x.dtype != torch.bfloat16:
            raise ValueError(f"NVFP4 requires BF16 [M, {width}] activations")
        if x.device != self.weight.device:
            raise ValueError("NVFP4 activations and weights must share a device")

    def linear(self, x: torch.Tensor, *, wide: bool = False) -> torch.Tensor:
        self._validate_input(x)
        if self.input_scale is not None:
            x = quantize_nvfp4_activations(x, self.input_scale)
        if not x.is_cuda:  # for the oracles: the kernel's operands and scaling, in FP32
            scale = self.weight_scale_2
            if self.input_scale is not None:
                scale = scale * self.input_scale
            return (F.linear(x.float(), self.block_values().float()) * scale).to(torch.bfloat16)
        return self.project(x, wide=wide)

    def project(self, x: torch.Tensor, *, wide: bool = False) -> torch.Tensor:
        """Project CUDA block values with tensor scaling after the FP32 dot."""
        self._validate_input(x)
        m, k = x.shape
        n = self.weight.shape[0]
        y = x.new_empty((m, n))
        bm = 16 if m <= 16 else 64
        if wide and m >= WIDE_ROWS:
            # Spark MLP: reuse decoded weights across twice as many rows.
            bm, bn, bk, warps, stages = 128, 64, 64, 4, 3
        elif m <= 16 and (n, k) == (VOCAB, dims.H) and not hardware(x.device).gb10:
            # Datacenter Blackwell: reuse X across more words and halve K for occupancy.
            bn, bk, warps, stages = 64, 256, 4, 3
        elif m <= 16 and k % 512 == 0:
            # Read a full 32-byte sector of scales per weight row. On Spark this
            # also wins for the 15-row draft and 16-row target vocabulary heads.
            bn, bk, warps, stages = 16, 512, 2, 4
        else:
            bn, bk, warps, stages = 64, 128, 4, 3
        with torch.cuda.device(x.device):
            _w4a16[triton.cdiv(m, bm), n // bn](
                x.contiguous(),
                self.weight,
                self.weight_scale,
                self.weight_scale_2,
                self.input_scale,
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

    @property
    def device(self) -> torch.device:
        return self.weight.device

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
W4A4_RECIPE = {"quant_algo": "NVFP4", "group_size": 16}  # NVFP4 activations + weights


def embedding(ids: torch.Tensor, table: torch.Tensor | NVFP4) -> torch.Tensor:
    if isinstance(table, NVFP4):
        return table.embedding(ids)
    return F.embedding(ids, table)


def checkpoint_recipes(metadata: object) -> dict[str, dict] | None:
    """The per-projection text recipes of a ModelOpt mixed checkpoint's config.json, or None.

    Vision-tower entries (``model.vision_*``) are ignored. Raise ValueError for any
    unsupported text quantization or a quantized KV cache, and TypeError for a malformed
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
    text_recipes = {}
    for name, recipe in recipes.items():
        if name.startswith("model.vision_"):
            continue
        if recipe not in (FP8_RECIPE, W4A16_RECIPE, W4A4_RECIPE):
            raise ValueError(f"{name}: unsupported ModelOpt recipe {recipe}")
        text_recipes[name] = recipe
    return text_recipes


KV_SPEC = "qat_quantization_spec.json"
# What its kv_cache section must say for megakernel.kv_cache's storage and Glimmer's use of it:
# the fields with one spelling, and the leading word of those that carry a remark.
KV_SPEC_FORMAT = {
    "format": "nvfp4",
    "bits": 4,
    "element_format": "fp4_e2m1",
    "block_size": 16,
    "block_scale_format": "fp8_e4m3fn",
    "placement": "post qk_norm for K; post v_proj for V",
}
KV_SPEC_LEADING = {"global_scale": "unit", "axis": "head_dim", "layer_scope": "global_nope_only"}


def kv_cache_spec(checkpoint: Path, config) -> str | None:
    """The KV storage a checkpoint was trained for other than BF16: ``"nvfp4"`` if its
    qat_quantization_spec.json declares ``megakernel.kv_cache``'s format (E2M1 codes, an E4M3
    scale per 16 channels of a head, a unit global scale, on K after its norm and V as projected)
    for exactly ``config``'s full-attention layers, none of which rotates its keys. None without
    the file or its kv_cache section. Raise ValueError for any other declaration and TypeError
    for a malformed file."""
    path = checkpoint / KV_SPEC
    if not path.is_file():
        return None
    spec = json.loads(path.read_text())
    if not isinstance(spec, dict):
        raise TypeError(f"{KV_SPEC} must hold a JSON object")
    kv = spec.get("kv_cache")
    if kv is None:
        return None
    if not isinstance(kv, dict):
        raise TypeError(f"{KV_SPEC}: kv_cache must be a JSON object")
    for key, expected in KV_SPEC_FORMAT.items():
        found = kv.get(key)
        # JSON true equals 1 in Python, so compare the types too.
        if type(found) is not type(expected) or found != expected:
            raise ValueError(f"{KV_SPEC}: kv_cache {key} must be {expected!r}, not {found!r}")
    for key, expected in KV_SPEC_LEADING.items():
        found = kv.get(key)
        if not isinstance(found, str) or found.split()[:1] != [expected]:
            raise ValueError(f"{KV_SPEC}: kv_cache {key} must start with {expected!r}: {found!r}")
    layers = spec.get("global_nope_layer_indices")
    if not isinstance(layers, list) or not layers or any(type(i) is not int for i in layers):
        raise ValueError(
            f"{KV_SPEC}: global_nope_layer_indices must list the NVFP4 layers, not {layers!r}"
        )
    full = [i for i, kind in enumerate(config.layer_types) if kind == "full_attention"]
    if layers != full:
        raise ValueError(
            f"{KV_SPEC}: global_nope_layer_indices {layers} are not the model's full-attention "
            f"layers {full}"
        )
    if rotated := [i for i in full if config.layer_rope_theta[i] != 0]:
        raise ValueError(
            f"{KV_SPEC}: the NVFP4 KV cache is for layers without RoPE, but the model's "
            f"layer_rope_theta is not 0 on layers {rotated}"
        )
    return "nvfp4"


def check_scale(key: str, scale: torch.Tensor) -> None:
    """Reject a scalar checkpoint scale that is not finite and positive, or an input scale
    below the smallest normal FP32 number, whose reciprocal (the NVFP4 global scale) can
    overflow."""
    value = scale.item()
    if not 0 < value < math.inf:
        raise ValueError(f"{key}: expected a finite positive scale")
    if key.endswith(".input_scale") and value < torch.finfo(torch.float32).tiny:
        raise ValueError(f"{key}: expected a normal FP32 input scale, not {value}")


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

    def get_scalar(suffix: str) -> torch.Tensor:
        key = f"{name}.{suffix}"
        tensor = state.get(key)
        if tensor is None or tensor.dtype != torch.float32 or tensor.shape not in ((), (1,)):
            raise ValueError(f"{key}: expected {torch.float32} () or (1,)")
        if not tensor.is_contiguous():
            raise ValueError(f"{key}: expected contiguous checkpoint storage")
        return tensor.reshape(())

    if recipe == FP8_RECIPE:
        return FP8(
            get("weight", torch.float8_e4m3fn, rows, cols),
            get_scalar("weight_scale"),
            get_scalar("input_scale"),
        )
    if recipe in (W4A16_RECIPE, W4A4_RECIPE):
        if cols % 2:
            raise ValueError(f"{name}: NVFP4 requires pairs of weights")
        return NVFP4(
            get("weight", torch.uint8, rows, cols // 2),
            get("weight_scale", torch.float8_e4m3fn, rows, cols // 16),
            get_scalar("weight_scale_2"),
            get_scalar("input_scale") if recipe == W4A4_RECIPE else None,
        )
    raise ValueError(f"{name}: unsupported ModelOpt recipe {recipe}")

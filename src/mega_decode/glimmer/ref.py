"""Muse Glimmer's text oracle, chunked prefill and unfused block verifier.

The eager path follows Transformers' BF16 score and probability rounding for short
comparisons. CUDA prefill uses FlashAttention's native lower-right causal and sliding
windows instead: it normalizes online and never materializes a prompt-sized score matrix.
Both paths write the same position-indexed cache layout as block decode.
"""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Self

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor
from torch.nn.attention.varlen import varlen_attn
from transformers import MuseGlimmerTextConfig

from mega_decode.glimmer import modelopt
from mega_decode.glimmer.dflash_config import DFlash2Config
from mega_decode.glimmer.packing import pack_projection, packed_shape, unpack_projection
from mega_decode.megakernel.device import can_parallel_h2d, load_safetensors_cuda
from mega_decode.megakernel.dynamic import DynamicPool, mark_append_only
from mega_decode.megakernel.formats import BF16, KV_FORMATS, NVFP4
from mega_decode.megakernel.kv_cache import (
    KVGroup,
    KVStore,
    LayeredKV,
    NVFP4Planes,
    dequantize_nvfp4_kv,
    planes,
    quantize_nvfp4_kv,
)
from mega_decode.megakernel.paging import current_pool, kv_pair

TEXT_PREFIX = "model.language_model."
# A whole MLP matrix fits, without retaining a multi-GiB pinned block for the embedding.
STAGE_ELEMENTS = 1 << 27  # 256 MiB of BF16
DEQUANT_ROWS = 4096  # positions dequantized at a time, which bounds the FP32 temporaries


@dataclass(frozen=True)
class Layer:
    """BF16 or ModelOpt projections. Sublayer RMS scales are offsets from one."""

    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    pre_ffn_norm: torch.Tensor
    post_ffn_norm: torch.Tensor
    q: modelopt.Projection
    k: modelopt.Projection
    v: modelopt.Projection
    o: modelopt.Projection
    gate: modelopt.Projection
    gate_proj: modelopt.Projection
    up_proj: modelopt.Projection
    down_proj: modelopt.Projection


@dataclass(frozen=True)
class Weights:
    config: MuseGlimmerTextConfig
    embed: torch.Tensor | modelopt.NVFP4
    lm_head: modelopt.Projection
    layers: tuple[Layer, ...]
    norm: torch.Tensor

    @property
    def packed(self) -> bool:
        """Whether the BF16 projections are panels only the fixed target can read."""
        return (
            bool(self.layers)
            and isinstance(self.layers[0].q, torch.Tensor)
            and self.layers[0].q.ndim == 4
        )


def _projections(config: MuseGlimmerTextConfig) -> dict[str, tuple[str, int, int]]:
    """Map packable checkpoint names to their Layer fields and logical shapes."""
    h, m = config.hidden_size, config.intermediate_size
    q = config.num_attention_heads * config.head_dim
    kv = config.num_key_value_heads * config.head_dim
    return {
        "self_attn.q_proj": ("q", q, h),
        "self_attn.k_proj": ("k", kv, h),
        "self_attn.v_proj": ("v", kv, h),
        "self_attn.o_proj": ("o", h, q),
        "self_attn.gate_proj": ("gate", q, h),
        "mlp.gate_proj": ("gate_proj", m, h),
        "mlp.up_proj": ("up_proj", m, h),
        "mlp.down_proj": ("down_proj", h, m),
    }


def _projection_names(config: MuseGlimmerTextConfig) -> set[str]:
    """Every projection ``weights_from_state_dict`` reads, as ModelOpt recipes name them."""
    layers = (f"{TEXT_PREFIX}layers.{i}." for i in range(config.num_hidden_layers))
    return {prefix + name for prefix in layers for name in _projections(config)} | {
        TEXT_PREFIX + "embed_tokens",
        "lm_head",
    }


@dataclass(frozen=True)
class Checkpoint:
    """What a target checkpoint's config.json declares, read once for the loader and the
    choices that depend on its weights."""

    path: Path
    config: MuseGlimmerTextConfig
    recipes: dict[str, dict] | None  # modelopt.checkpoint_recipes
    legacy: bool = False  # Glimmer 1.0's target, whatever chat template sits beside it

    @classmethod
    def read(cls, path: Path) -> "Checkpoint":
        """Raise OSError if config.json is unreadable, TypeError if it is malformed and
        ValueError for an unsupported quantization (``modelopt.checkpoint_recipes``)."""
        metadata = json.loads((path / "config.json").read_text())
        recipes = modelopt.checkpoint_recipes(metadata)
        text = metadata.get("text_config")
        if not isinstance(text, dict):
            raise TypeError("config.json needs a text_config object")
        # Both Glimmer 1.0 30B targets declare 131072 positions and no padding token, the 1.5
        # ones 1048576 and one. Read the file's own values: the config class fills in defaults.
        legacy = (
            text.get("hidden_size") == 6656
            and text.get("num_hidden_layers") == 52
            and text.get("max_position_embeddings") == 131072
            and text.get("pad_token_id") is None
        )
        return cls(path, MuseGlimmerTextConfig.from_dict(text), recipes, legacy)

    @property
    def precision(self) -> str:
        """The weights' precision as far as the projections the loader reads tell: ``nvfp4`` if
        each one quantized is NVFP4, ``fp8`` if any is FP8 and ``bf16`` if none is quantized.
        Recipes for other modules, the vision tower's included, do not count."""
        names = _projection_names(self.config)
        read = [recipe for name, recipe in (self.recipes or {}).items() if name in names]
        if not read:
            return BF16
        return "fp8" if modelopt.FP8_RECIPE in read else NVFP4


def weights_from_state_dict(
    config: MuseGlimmerTextConfig,
    state: dict[str, torch.Tensor],
    *,
    packed: bool = False,
    recipes: dict[str, dict] | None = None,
) -> Weights:
    """Share the text tensors of a MuseGlimmerForConditionalGeneration state dict."""
    if config.attention_bias or config.hidden_activation != "silu":
        raise ValueError("Glimmer requires bias-free attention and a SiLU MLP")
    if config.rope_parameters["rope_type"] != "default":
        raise ValueError("Glimmer requires default RoPE")
    if set(config.layer_types) - {"sliding_attention", "full_attention"}:
        raise ValueError("Glimmer supports only sliding and full attention")
    if "sliding_attention" in config.layer_types and (config.sliding_window or 0) <= 0:
        raise ValueError("Glimmer sliding attention requires a positive window")
    if config.num_attention_heads % config.num_key_value_heads or config.head_dim % 2:
        raise ValueError("Glimmer requires integral GQA groups and an even head dimension")

    if recipes is not None and packed:
        raise ValueError("cannot combine ModelOpt recipes with BF16 packing")

    def weight(name: str, *shape: int) -> torch.Tensor:
        key = name + ".weight"
        tensor = state.get(key)
        if tensor is None or tensor.dtype != torch.bfloat16 or tensor.shape != shape:
            raise ValueError(f"{key}: expected BF16 {shape}")
        return tensor

    def projection(name: str, rows: int, cols: int) -> modelopt.Projection:
        if recipes is not None and name in recipes:
            return modelopt.projection(state, name, rows, cols, recipes[name])
        shape = packed_shape(rows, cols) if packed and name != "lm_head" else (rows, cols)
        return weight(name, *shape)

    h = config.hidden_size
    projections = _projections(config)

    def layer(i: int) -> Layer:
        p = f"{TEXT_PREFIX}layers.{i}."
        return Layer(
            input_norm=weight(p + "input_layernorm", h),
            post_attn_norm=weight(p + "post_attention_layernorm", h),
            pre_ffn_norm=weight(p + "pre_feedforward_layernorm", h),
            post_ffn_norm=weight(p + "post_feedforward_layernorm", h),
            **{
                field: projection(p + name, rows, cols)
                for name, (field, rows, cols) in projections.items()
            },
        )

    embed_name = TEXT_PREFIX + "embed_tokens"
    if recipes is not None and embed_name in recipes:
        embed = modelopt.projection(state, embed_name, config.vocab_size, h, recipes[embed_name])
        if not isinstance(embed, modelopt.NVFP4) or embed.input_scale is not None:
            raise ValueError(f"{embed_name}: expected W4A16_NVFP4 embedding recipe")
    else:
        embed = weight(embed_name, config.vocab_size, h)

    return Weights(
        config=config,
        embed=embed,
        lm_head=projection("lm_head", config.vocab_size, h),
        layers=tuple(layer(i) for i in range(config.num_hidden_layers)),
        norm=weight(TEXT_PREFIX + "norm", h),
    )


def _transfer(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type != "cuda":
        return tensor.to(device)
    out = torch.empty_like(tensor, device=device)
    src = tensor.view(-1).split(STAGE_ELEMENTS)
    dst = out.view(-1).split(STAGE_ELEMENTS)
    for host, target in zip(src, dst, strict=True):
        target.copy_(host.pin_memory(), non_blocking=True)
    return out


def load_weights(
    checkpoint: Path | Checkpoint,
    *,
    device: str | torch.device,
    pack_if: Callable[[MuseGlimmerTextConfig], bool] | None = None,
) -> Weights:
    """Load one copy of each text weight, shared by prefill and decode.

    config.json's quantization_config selects BF16 or ModelOpt mixed weights
    (`modelopt.checkpoint_recipes`). The BF16 megakernel may reorder one projection
    at a time during transfer. ModelOpt projections keep the checkpoint layout for
    both prefill and decode.
    """
    if not isinstance(checkpoint, Checkpoint):
        checkpoint = Checkpoint.read(checkpoint)
    config, recipes = checkpoint.config, checkpoint.recipes
    device = torch.device(device)
    mixed = recipes is not None
    packed = not mixed and pack_if is not None and pack_if(config)
    # A local checkpoint may also contain adapters ending in _proj.weight.
    pack_keys = set()
    if packed:
        pack_keys = {
            f"{TEXT_PREFIX}layers.{i}.{name}.weight"
            for name in _projections(config)
            for i in range(config.num_hidden_layers)
        }
    shards = sorted(checkpoint.path.glob("*.safetensors"))
    scale_suffixes = (".weight_scale", ".weight_scale_2", ".input_scale")

    def is_scalar_scale(key: str, shape: tuple[int, ...]) -> bool:
        return key.endswith(scale_suffixes) and shape in ((), (1,))

    state = {}
    if can_parallel_h2d(device):

        def select_bulk(source) -> list[str]:
            selected = []
            for key in source.offset_keys():
                if not key.startswith((TEXT_PREFIX, "lm_head.")):
                    continue
                if mixed and is_scalar_scale(key, tuple(source.get_slice(key).get_shape())):
                    continue
                selected.append(key)
            return selected

        state = load_safetensors_cuda(shards, select_bulk, device)
        if mixed:
            for path in shards:
                with safe_open(path, framework="pt", device="cpu") as source:
                    for key in source.offset_keys():
                        if key.startswith((TEXT_PREFIX, "lm_head.")) and is_scalar_scale(
                            key, tuple(source.get_slice(key).get_shape())
                        ):
                            tensor = source.get_tensor(key)
                            modelopt.check_scale(key, tensor)
                            state[key] = _transfer(tensor, device)
        for key in pack_keys:
            if key in state:
                if state[key].ndim != 2:
                    raise ValueError(f"{key}: expected a checkpoint matrix")
                state[key] = pack_projection(state[key])
    else:
        for path in shards:
            with safe_open(path, framework="pt", device="cpu") as source:
                for key in source.offset_keys():
                    if key.startswith((TEXT_PREFIX, "lm_head.")):
                        tensor = source.get_tensor(key)
                        if mixed and is_scalar_scale(key, tuple(tensor.shape)):
                            modelopt.check_scale(key, tensor)
                        tensor = _transfer(tensor, device)
                        if key in pack_keys:
                            if tensor.ndim != 2:
                                raise ValueError(f"{key}: expected a checkpoint matrix")
                            tensor = pack_projection(tensor)
                        state[key] = tensor
    return weights_from_state_dict(config, state, packed=packed, recipes=recipes)


class Cache(LayeredKV):
    """Rotated keys and raw values, [layer, (sequence), position, KV head, channel]. Dynamic
    paging can release old sliding rows without changing absolute position indices.

    ``Cache(k, v)`` is one BF16 group, whose tensors ``k`` and ``v`` return. A hybrid target
    can instead keep its full-attention layers in NVFP4 (``empty(kv="nvfp4")``), which only
    ``layer`` reads. A batch keeps each layer compact. Prefill sees the same storage one sequence
    at a time.
    """

    def __init__(self, k: torch.Tensor, v: torch.Tensor):
        group = KVGroup(BF16, k.shape[-3], k, v)
        self._init((group,), tuple((0, i) for i in range(group.layers)), [])

    def _init(
        self,
        groups: tuple[KVGroup, ...],
        where: tuple[tuple[int, int], ...],
        scratch: list[torch.Tensor],
    ) -> None:
        super().__init__(groups, where)
        # Holds the BF16 workspace once allocated. Slot views share the list.
        object.__setattr__(self, "scratch", scratch)

    @property
    def max_len(self) -> int:
        return self.groups[0].rows

    @property
    def kv_format(self) -> str:
        """``nvfp4`` if any layer stores it, else ``bf16``."""
        return NVFP4 if any(group.fmt == NVFP4 for group in self.groups) else BF16

    def slot(self, index: int | slice) -> "Cache":
        view = super().slot(index)
        cache = Cache.__new__(Cache)
        cache._init(view.groups, view.where, self.scratch)
        return cache

    def workspace(self) -> torch.Tensor:
        """BF16 [K or V, position, KV head, channel] for one NVFP4 layer of one sequence at a
        time. Allocate it before capturing a CUDA graph that reads such a layer."""
        if not self.scratch:
            k = next(group.k for group in self.groups if group.fmt == NVFP4)
            rows, heads = k.codes.shape[-3:-1]
            shape = (2, rows, heads, k.head_dim)
            self.scratch.append(torch.empty(shape, dtype=torch.bfloat16, device=k.codes.device))
        return self.scratch[0]

    def dequantized(
        self, k: NVFP4Planes, v: NVFP4Planes, rows: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The first ``rows`` positions of one sequence's NVFP4 layer as BF16 keys and values of
        the full capacity, in the workspace: valid until the next call."""
        out = self.workspace()
        for dst, src in zip(out, (k, v), strict=True):
            for first in range(0, rows, DEQUANT_ROWS):
                span = slice(first, min(rows, first + DEQUANT_ROWS))
                dst[span] = dequantize_nvfp4_kv(src.map(lambda t: t[span]))  # noqa: B023
        return out[0], out[1]

    @classmethod
    def empty(
        cls,
        config: MuseGlimmerTextConfig | DFlash2Config,
        max_len: int,
        *,
        device: str | torch.device,
        sequences: int | None = None,
        kv: str = BF16,
    ) -> "Cache":
        """``kv="nvfp4"`` stores the full-attention layers in NVFP4, zeroed, and leaves the sliding
        ones in BF16: a model without full-attention layers stays one BF16 group."""
        if kv not in KV_FORMATS:
            raise ValueError(f"KV format {kv!r} is not one of {KV_FORMATS}")
        pool = current_pool.get()
        batch = () if sequences is None else (sequences,)
        axis = 1 + len(batch)
        heads = config.num_key_value_heads, config.head_dim
        if isinstance(pool, DynamicPool) and isinstance(config, DFlash2Config):
            # The scheduler reserves for 16 noise rows, and a checkpoint must be
            # able to split a row at a whole token. Keep other assistants dense.
            row = math.prod(heads) * torch.bfloat16.itemsize
            if config.block_size > 16 or pool.size % row:
                shape = (config.num_hidden_layers, *batch, max_len, *heads)
                token = current_pool.set(None)
                try:
                    return cls(*kv_pair(shape, device, axis=axis))
                finally:
                    current_pool.reset(token)
            # A short verifier adds noise rows beyond the target capacity. Pad the
            # draft stride so adjacent slots never share a physical page.
            alignment = pool.size // row
            max_len = math.ceil(max_len / alignment) * alignment
        tail = (*batch, max_len, *heads)
        formats = [BF16] * config.num_hidden_layers
        if kv == NVFP4:
            formats = [NVFP4 if t == "full_attention" else BF16 for t in config.layer_types]
        order = [fmt for fmt in KV_FORMATS if fmt in formats]
        groups = []
        for fmt in order:
            shape = (formats.count(fmt), *tail)
            if fmt == BF16:
                k, v = kv_pair(shape, device, axis=axis, zero=False)
            else:
                k, v = (NVFP4Planes.empty(shape, device, axis=axis) for _ in range(2))
            if isinstance(pool, DynamicPool):
                # DFlash also rewrites only rejected and noise rows, not the committed prefix.
                windows = tuple(
                    config.sliding_window if kind == "sliding_attention" else 0
                    for kind, storage in zip(config.layer_types, formats, strict=True)
                    if storage == fmt
                )
                mark_append_only((*planes(k), *planes(v)), windows=windows)
            groups.append(KVGroup(fmt, max_len, k, v))
        cache = cls.__new__(cls)
        cache._init(
            tuple(groups),
            tuple((order.index(fmt), formats[:i].count(fmt)) for i, fmt in enumerate(formats)),
            [],
        )
        return cache


def rms_norm(x: torch.Tensor, eps: float, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Uncentered RMSNorm for embeddings, Q/K and the final residual stream."""
    y = x.float()
    y = y * (y.square().mean(-1, keepdim=True) + eps).pow(-0.5)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def centered_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    return (y * (1 + weight.float())).to(x.dtype)


def logits(weights: Weights, x: torch.Tensor) -> torch.Tensor:
    """Apply the final norm and LM head, including BF16 scaling and tanh softcap."""
    config = weights.config
    x = rms_norm(x, config.rms_norm_eps, weights.norm)
    raw = linear(x, weights.lm_head)
    return softcap(raw, config.output_multiplier, config.final_logit_softcapping)


def softcap(raw: torch.Tensor, multiplier: float, cap: float) -> torch.Tensor:
    return (torch.tanh((raw * multiplier) / cap) * cap).float()


def inverse_frequency(
    config: MuseGlimmerTextConfig | DFlash2Config, device: str | torch.device
) -> torch.Tensor:
    """Initialize frequencies in FP32 on CPU like the HF rotary embedding buffer."""
    exponent = torch.arange(0, config.head_dim, 2, device="cpu", dtype=torch.float32)
    inv = 1 / (config.rope_parameters["rope_theta"] ** (exponent / config.head_dim))
    return inv.to(device, non_blocking=True)


def _rotary(
    config: MuseGlimmerTextConfig, start: int, end: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    positions = torch.arange(start, end, device=device, dtype=torch.float32)
    return _angles(positions, inverse_frequency(config, device))


def _angles(positions: torch.Tensor, inv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    phase = positions[:, None] * inv
    phase = torch.cat((phase, phase), dim=-1)[:, None]
    return phase.cos().bfloat16(), phase.sin().bfloat16()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


def _eager_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, left: int) -> torch.Tensor:
    """HF eager attention for short oracle comparisons, including the BF16 softmax cast."""
    rows, heads, d = q.shape
    groups = heads // k.shape[1]
    keys = k.repeat_interleave(groups, dim=1).transpose(0, 1)
    values = v.repeat_interleave(groups, dim=1).transpose(0, 1)
    scores = (q.transpose(0, 1) @ keys.transpose(1, 2)) * d**-0.5
    pos = torch.arange(k.shape[0], device=q.device)
    age = pos[-rows:, None] - pos
    masked = age < 0
    if left >= 0:
        masked |= age > left
    scores.masked_fill_(masked, -torch.inf)
    probs = scores.softmax(dim=-1, dtype=torch.float32).to(q.dtype)
    return (probs @ values).transpose(0, 1)


def _write(store: KVStore, rows: slice | torch.Tensor, new: KVStore) -> None:
    """Store ``new`` at ``rows`` of one layer: a slice, or device positions a CUDA graph replays."""
    for dst, src in zip(planes(store), planes(new), strict=True):
        if dst.dtype == torch.float8_e4m3fn:  # which index_copy_ does not implement
            dst, src = dst.view(torch.uint8), src.view(torch.uint8)
        if isinstance(rows, slice):
            dst[rows] = src
        else:
            dst.index_copy_(0, rows, src)


@dataclass(frozen=True)
class Chunk:
    """Device positions and cumulative lengths shared by every layer of a replay.

    The verifier clips the sliding prefix. Prefill uses the same key origin
    for both windows, and masks inactive rows with the query length.
    """

    positions: torch.Tensor
    cu_q: torch.Tensor
    full: torch.Tensor
    sliding: torch.Tensor


def kv(
    cache: Cache, layer: int, start: int | Chunk, k: Tensor, v: Tensor
) -> tuple[Tensor, Tensor]:
    """Append the projected rows and attend to the values actually stored."""
    fmt, keys, values = cache.layer(layer)
    end = cache.max_len if isinstance(start, Chunk) else start + len(k)
    rows = start.positions if isinstance(start, Chunk) else slice(start, end)
    if fmt == NVFP4:
        k, v = quantize_nvfp4_kv(k), quantize_nvfp4_kv(v)
    _write(keys, rows, k)
    _write(values, rows, v)
    if fmt == NVFP4:
        return cache.dequantized(keys, values, end)
    return keys, values


def linear(x: torch.Tensor, weight: modelopt.Projection) -> torch.Tensor:
    if isinstance(weight, torch.Tensor):
        return F.linear(x, unpack_projection(weight) if weight.ndim == 4 else weight)
    return weight.linear(x)


def post_norm(
    residual: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    return residual + centered_norm(x, weight, eps)


def post_pre(
    residual: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    next_weight: torch.Tensor,
    next_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = post_norm(residual, x, weight, eps)
    return x, centered_norm(x, next_weight, next_eps)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def attention_gate(out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return out * gate.sigmoid()


Linear = Callable[[Tensor, modelopt.Projection], Tensor]
Activation = Callable[[Tensor, Tensor], Tensor]
Attention = Callable[[Tensor, Tensor, Tensor, int], Tensor]
Tap = tuple[Callable[[int, Tensor], None], Callable[[Tensor], Tensor]]
DraftAppend = Callable[[int, Tensor, Tensor, Tensor], None]


def tap(layers: tuple[int, ...]) -> Tap:
    hidden = {}

    def save(layer: int, x: Tensor) -> None:
        hidden[layer] = x

    def stack(x: Tensor) -> Tensor:
        if not layers:
            return x.new_empty((len(x), 0, x.shape[-1]))
        return torch.stack([hidden[i] for i in layers], dim=1)

    return save, stack


def context_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Assistant RMSNorm rounds normalized activations before applying the weight."""
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return weight * y.to(x.dtype)


def draft_kv(cache: Cache, positions: Tensor | Chunk, inv: Tensor, eps: float) -> DraftAppend:
    if isinstance(positions, Chunk):
        positions = positions.positions
    cos, sin = _angles(positions.float(), inv)

    def append(layer: int, k: Tensor, v: Tensor, weight: Tensor) -> None:
        k = context_norm(k, weight, eps)
        cache.k[layer].index_copy_(0, positions, rotate(k, cos, sin))
        cache.v[layer].index_copy_(0, positions, v)

    return append


def attention_inputs(
    x: Tensor, layer: Layer, *, linear: Linear = linear
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return linear(x, layer.q), linear(x, layer.k), linear(x, layer.v), linear(x, layer.gate)


def mlp(
    x: Tensor, layer: Layer, *, linear: Linear = linear, swiglu: Activation = swiglu
) -> Tensor:
    gate, up = linear(x, layer.gate_proj), linear(x, layer.up_proj)
    return linear(swiglu(gate, up), layer.down_proj)


@dataclass(frozen=True)
class Kernels:
    """Target rows and attention, plus projections shared with the DFlash context encoder.

    A bound Q/K kernel owns its own rotary table. Otherwise use the eager
    angles for this chunk or the verifier's device positions.
    """

    embed: Callable[[Tensor, Tensor | modelopt.NVFP4], Tensor] = modelopt.embedding
    rms_norm: Callable[[Tensor, float], Tensor] = rms_norm
    kv: Callable[[Cache, int, int | Chunk, Tensor, Tensor], tuple[Tensor, Tensor]] = kv
    tap: Callable[[tuple[int, ...]], Tap] = tap
    logits: Callable[[Weights, Tensor], Tensor] = lambda weights, x: logits(weights, x[-1:])
    context_norm: Callable[[Tensor, Tensor, float], Tensor] = context_norm
    draft_kv: Callable[[Cache, Tensor | Chunk, Tensor, float], DraftAppend] = draft_kv
    linear: Linear = linear
    attention_inputs: Callable[[Tensor, Layer], tuple[Tensor, Tensor, Tensor, Tensor]] = (
        attention_inputs
    )
    mlp: Callable[[Tensor, Layer], Tensor] = mlp
    attention: Attention | None = None
    centered_norm: Callable[[Tensor, Tensor, float], Tensor] = centered_norm
    post_norm: Callable[[Tensor, Tensor, Tensor, float], Tensor] = post_norm
    post_pre: Callable[[Tensor, Tensor, Tensor, float, Tensor, float], tuple[Tensor, Tensor]] = (
        post_pre
    )
    qk: Callable[[Tensor, Tensor, float, float, bool], tuple[Tensor, Tensor]] | None = None
    attention_gate: Callable[[Tensor, Tensor], Tensor] = attention_gate

    def compose_projections(self, swiglu: Activation = swiglu) -> Self:
        """Use this binding's linear for each projection in the two reference compositions."""
        return replace(
            self,
            attention_inputs=partial(attention_inputs, linear=self.linear),
            mlp=partial(mlp, linear=self.linear, swiglu=swiglu),
        )


REFERENCE = Kernels()


def attention(
    config: MuseGlimmerTextConfig,
    layer_idx: int,
    cache: Cache,
    start: int | Chunk,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    *,
    rotary: tuple[torch.Tensor, torch.Tensor] | None = None,
    eager: bool = False,
    kernels: Kernels = REFERENCE,
) -> torch.Tensor:
    """Write projected KV and return gated attention, before the output projection.

    An NVFP4 layer stores the keys and values as its cache holds them (``kv_cache``: K after its
    norm and any rotation, V as projected) and attends over the stored values, the new rows
    included."""
    rows, d = q.shape[0], config.head_dim
    rope = bool(config.layer_rope_theta[layer_idx])
    if kernels.qk is not None:
        q, k = kernels.qk(q, k, config.rms_norm_eps, config.qk_scale_factor, rope)
    else:
        q = rms_norm(q.view(rows, -1, d), config.rms_norm_eps) * config.qk_scale_factor
        k = rms_norm(k.view(rows, -1, d), config.rms_norm_eps)
        if rope:
            if rotary is None:
                assert isinstance(start, int)  # Replay supplies the angles for the entire block.
                rotary = _rotary(config, start, start + rows, q.device)
            q, k = rotate(q, *rotary), rotate(k, *rotary)
    keys, values = kernels.kv(cache, layer_idx, start, k, v.view_as(k))

    # Flash's left extent excludes the query itself.
    local = config.layer_types[layer_idx] == "sliding_attention"
    left = config.sliding_window - 1 if local else -1
    if kernels.attention is not None and q.is_cuda and not eager:
        # The chunk kernel owns the live lengths and takes full-capacity K/V.
        out = kernels.attention(q, keys, values, left)
        return kernels.attention_gate(out.flatten(1), gate)
    if isinstance(start, Chunk):
        cu_q = start.cu_q
        cu_k = start.sliding if local else start.full
        n = min(cache.max_len, left + rows) if local else cache.max_len
    else:
        end = start + rows
        # The reference clips the prefix at the first row's oldest key.
        first = max(0, start - left) if local else 0
        keys, values = keys[first:end], values[first:end]
        if eager or not q.is_cuda:
            out = _eager_attention(q, keys, values, left)
            return kernels.attention_gate(out.flatten(1), gate)
        cu = torch.arange(2, dtype=torch.int32, device=q.device)
        n = end - first
        cu_q, cu_k = cu * rows, cu * n
    out = varlen_attn(q, keys, values, cu_q, cu_k, rows, n, window_size=(left, 0), enable_gqa=True)
    return kernels.attention_gate(out.flatten(1), gate)


@torch.no_grad()
def forward_tokens(
    weights: Weights,
    cache: Cache,
    ids: torch.Tensor,
    start: int,
    *,
    taps: tuple[int, ...] = (),
    last_only: bool = False,
    eager: bool = False,
    kernels: Kernels = REFERENCE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Append or overwrite one nonempty chunk starting at absolute position ``start``.

    Return FP32 logits for every token (only the last row if ``last_only``) and BF16
    [rows, taps, hidden] residuals *after* the requested zero-based layers. The caller
    chunks long prompts. Use ``eager`` for short comparisons with Transformers.
    """
    end = start + ids.numel()
    if ids.ndim != 1 or not 0 <= start < end <= cache.max_len:
        raise ValueError(f"expected a nonempty token vector within cache length {cache.max_len}")
    return _forward(
        weights, cache, ids, start, None, taps, last_only=last_only, eager=eager, kernels=kernels
    )


class ReferenceTarget:
    """Unfused CUDA verifier for SpecStep. The caller reserves room for the full block."""

    fast_head = False
    vocab = None

    def kernels(self) -> list[tuple]:
        return []

    def __init__(self, weights: Weights, cache: Cache, tokens: int, taps: tuple[int, ...]):
        self.weights, self.cache = weights, cache
        self.tokens, self.taps = tokens, taps
        device = weights.embed.device
        self.offsets = torch.arange(tokens, device=device)
        self.cu_q = torch.tensor([0, tokens], dtype=torch.int32, device=device)
        self.inv = inverse_frequency(weights.config, device)
        if cache.kv_format == NVFP4:
            cache.workspace()  # before a CUDA graph captures the first call

    @torch.no_grad()
    def __call__(self, ids: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        positions = pos + self.offsets
        end = (pos.reshape(1) + self.tokens).int()
        full = torch.cat((self.cu_q[:1], end))
        left = (self.weights.config.sliding_window or 1) - 1
        sliding = torch.cat(((positions[:1] - left).clamp_min(0).int(), end))
        block = Chunk(positions, self.cu_q, full, sliding)
        rotary = _angles(positions.float(), self.inv)
        return _forward(self.weights, self.cache, ids, block, rotary, self.taps)


def _forward(
    weights: Weights,
    cache: Cache,
    ids: torch.Tensor,
    start: int | Chunk,
    rotary: tuple[torch.Tensor, torch.Tensor] | None,
    taps: tuple[int, ...],
    *,
    last_only: bool = False,
    eager: bool = False,
    kernels: Kernels = REFERENCE,
) -> tuple[torch.Tensor, torch.Tensor]:
    config = weights.config
    if rotary is None and kernels.qk is None:
        assert isinstance(start, int)  # The verifier supplies angles, bound Q/K owns its table.
        rotary = _rotary(config, start, start + len(ids), ids.device)
    x = kernels.rms_norm(kernels.embed(ids, weights.embed), config.rms_norm_eps)
    save, features = kernels.tap(taps)
    if weights.layers:
        y = kernels.centered_norm(x, weights.layers[0].input_norm, config.rms_norm_eps)
    for i, layer in enumerate(weights.layers):
        out = attention(
            config,
            i,
            cache,
            start,
            *kernels.attention_inputs(y, layer),
            rotary=rotary,
            eager=eager,
            kernels=kernels,
        )
        x, y = kernels.post_pre(
            x,
            kernels.linear(out, layer.o),
            layer.post_attn_norm,
            config.post_norm_eps,
            layer.pre_ffn_norm,
            config.rms_norm_eps,
        )
        y = kernels.mlp(y, layer)
        if i + 1 < len(weights.layers):
            x, y = kernels.post_pre(
                x,
                y,
                layer.post_ffn_norm,
                config.post_norm_eps,
                weights.layers[i + 1].input_norm,
                config.rms_norm_eps,
            )
        else:
            x = kernels.post_norm(x, y, layer.post_ffn_norm, config.post_norm_eps)
        if i in taps:
            save(i, x)

    project = kernels.logits if last_only else logits
    return project(weights, x), features(x)

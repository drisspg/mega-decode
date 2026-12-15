"""Muse Glimmer's BF16 text oracle and chunked prompt prefill.

The eager path follows Transformers' BF16 score and probability rounding for short
comparisons. CUDA prefill uses FlashAttention's native lower-right causal and sliding
windows instead: it normalizes online and never materializes a prompt-sized score matrix.
Both paths write the same position-indexed cache layout as block decode.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.nn.attention.varlen import varlen_attn
from transformers import MuseGlimmerAssistantConfig, MuseGlimmerTextConfig

from mega_decode.glimmer.packing import pack_projection, packed_shape, unpack_projection

TEXT_PREFIX = "model.language_model."
# A whole MLP matrix fits, without retaining a multi-GiB pinned block for the embedding.
STAGE_ELEMENTS = 1 << 27  # 256 MiB of BF16


@dataclass(frozen=True)
class Layer:
    """Projection weights may be tiled for B200. Sublayer RMS scales are offsets from one."""

    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    pre_ffn_norm: torch.Tensor
    post_ffn_norm: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    o: torch.Tensor
    gate: torch.Tensor
    gate_proj: torch.Tensor
    up_proj: torch.Tensor
    down_proj: torch.Tensor


@dataclass(frozen=True)
class Weights:
    config: MuseGlimmerTextConfig
    embed: torch.Tensor
    lm_head: torch.Tensor
    layers: tuple[Layer, ...]
    norm: torch.Tensor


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


def weights_from_state_dict(
    config: MuseGlimmerTextConfig, state: dict[str, torch.Tensor], *, packed: bool = False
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

    def weight(name: str, *shape: int) -> torch.Tensor:
        key = name + ".weight"
        tensor = state.get(key)
        if tensor is None or tensor.dtype != torch.bfloat16 or tensor.shape != shape:
            raise ValueError(f"{key}: expected BF16 {shape}")
        return tensor

    def projection(name: str, rows: int, cols: int) -> torch.Tensor:
        shape = packed_shape(rows, cols) if packed else (rows, cols)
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

    return Weights(
        config=config,
        embed=weight(TEXT_PREFIX + "embed_tokens", config.vocab_size, h),
        lm_head=weight("lm_head", config.vocab_size, h),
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
    checkpoint: Path,
    device: str | torch.device = "cuda",
    *,
    pack_if: Callable[[MuseGlimmerTextConfig], bool] | None = None,
) -> Weights:
    """Load one copy of each text weight, shared by decode and F.linear prefill.

    Reorder projections at transfer time so temporary GPU storage is bounded
    by one matrix. Embeddings and the vocabulary head stay row-major.
    """
    metadata = json.loads((checkpoint / "config.json").read_text())
    config = MuseGlimmerTextConfig.from_dict(metadata["text_config"])
    device = torch.device(device)
    packed = pack_if is not None and pack_if(config)
    # A local checkpoint may also contain adapters ending in _proj.weight.
    pack_keys = set()
    if packed:
        pack_keys = {
            f"{TEXT_PREFIX}layers.{i}.{name}.weight"
            for name in _projections(config)
            for i in range(config.num_hidden_layers)
        }
    state = {}
    for path in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as source:
            for key in source.offset_keys():
                if key == "lm_head.weight" or key.startswith(TEXT_PREFIX):
                    tensor = _transfer(source.get_tensor(key), device)
                    if key in pack_keys:
                        if tensor.ndim != 2:
                            raise ValueError(f"{key}: expected a checkpoint matrix")
                        tensor = pack_projection(tensor)
                    state[key] = tensor
    return weights_from_state_dict(config, state, packed=packed)


@dataclass
class Cache:
    """BF16 rotated keys and raw values, [layer, absolute position, KV head, channel]."""

    k: torch.Tensor
    v: torch.Tensor

    @property
    def max_len(self) -> int:
        return self.k.shape[1]

    @classmethod
    def empty(
        cls,
        config: MuseGlimmerTextConfig | MuseGlimmerAssistantConfig,
        max_len: int,
        device: str | torch.device = "cuda",
    ) -> "Cache":
        shape = (config.num_hidden_layers, max_len, config.num_key_value_heads, config.head_dim)
        k = torch.empty(shape, device=device, dtype=torch.bfloat16)
        return cls(k, torch.empty_like(k))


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
    raw = F.linear(x, weights.lm_head)
    return softcap(raw, config.output_multiplier, config.final_logit_softcapping)


def softcap(raw: torch.Tensor, multiplier: float, cap: float) -> torch.Tensor:
    return (torch.tanh((raw * multiplier) / cap) * cap).float()


def inverse_frequency(
    config: MuseGlimmerTextConfig | MuseGlimmerAssistantConfig, device: str | torch.device
) -> torch.Tensor:
    """Initialize frequencies in FP32 on CPU like the HF rotary embedding buffer."""
    exponent = torch.arange(0, config.head_dim, 2, device="cpu", dtype=torch.float32)
    inv = 1 / (config.rope_parameters["rope_theta"] ** (exponent / config.head_dim))
    return inv.to(device, non_blocking=True)


def _rotary(
    config: MuseGlimmerTextConfig, start: int, end: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    positions = torch.arange(start, end, device=device, dtype=torch.float32)
    phase = positions[:, None] * inverse_frequency(config, device)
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


def attention(
    config: MuseGlimmerTextConfig,
    layer_idx: int,
    cache: Cache,
    start: int,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    *,
    rotary: tuple[torch.Tensor, torch.Tensor] | None = None,
    eager: bool = False,
) -> torch.Tensor:
    """Write projected KV and return gated attention, before the output projection."""
    rows, d = q.shape[0], config.head_dim
    end = start + rows
    q = rms_norm(q.view(rows, -1, d), config.rms_norm_eps) * config.qk_scale_factor
    k = rms_norm(k.view(rows, -1, d), config.rms_norm_eps)
    if config.layer_rope_theta[layer_idx]:
        if rotary is None:
            rotary = _rotary(config, start, end, q.device)
        q, k = rotate(q, *rotary), rotate(k, *rotary)
    cache.k[layer_idx, start:end] = k
    cache.v[layer_idx, start:end] = v.view_as(k)

    # Flash's left extent excludes the query itself. Clip the prefix at the first
    # row's oldest key and let the kernel advance the window for successive rows.
    local = config.layer_types[layer_idx] == "sliding_attention"
    left = config.sliding_window - 1 if local else -1
    first = max(0, start - left) if local else 0
    keys = cache.k[layer_idx, first:end]
    values = cache.v[layer_idx, first:end]
    if eager or not q.is_cuda:
        out = _eager_attention(q, keys, values, left)
    else:
        cu = torch.arange(2, dtype=torch.int32, device=q.device)
        n = end - first
        out = varlen_attn(
            q, keys, values, cu * rows, cu * n, rows, n, window_size=(left, 0), enable_gqa=True
        )
    return out.flatten(1) * gate.sigmoid()


def _linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.linear(x, unpack_projection(weight) if weight.ndim == 4 else weight)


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Append or overwrite one nonempty chunk starting at absolute position ``start``.

    Return FP32 logits for every token (only the last row if ``last_only``) and BF16
    [rows, taps, hidden] residuals *after* the requested zero-based layers. The caller
    chunks long prompts. Use ``eager`` for short comparisons with Transformers.
    """
    config = weights.config
    end = start + ids.numel()
    if ids.ndim != 1 or not 0 <= start < end <= cache.max_len:
        raise ValueError(f"expected a nonempty token vector within cache length {cache.max_len}")
    x = rms_norm(F.embedding(ids, weights.embed), config.rms_norm_eps)
    rotary = _rotary(config, start, end, x.device)
    hidden = {}
    for i, layer in enumerate(weights.layers):
        y = centered_norm(x, layer.input_norm, config.rms_norm_eps)
        out = attention(
            config,
            i,
            cache,
            start,
            _linear(y, layer.q),
            _linear(y, layer.k),
            _linear(y, layer.v),
            _linear(y, layer.gate),
            rotary=rotary,
            eager=eager,
        )
        x = x + centered_norm(_linear(out, layer.o), layer.post_attn_norm, config.post_norm_eps)
        y = centered_norm(x, layer.pre_ffn_norm, config.rms_norm_eps)
        y = F.silu(_linear(y, layer.gate_proj)) * _linear(y, layer.up_proj)
        y = _linear(y, layer.down_proj)
        x = x + centered_norm(y, layer.post_ffn_norm, config.post_norm_eps)
        if i in taps:
            hidden[i] = x

    features = (
        torch.stack([hidden[i] for i in taps], dim=1)
        if taps
        else x.new_empty((len(ids), 0, config.hidden_size))
    )
    return logits(weights, x[-1:] if last_only else x), features

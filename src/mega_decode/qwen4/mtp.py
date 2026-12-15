"""Qwen4-35B-A3B's one-layer multi-token predictor, in torch.

At position t the MTP model consumes the target's *pre-final-mixer* HC streams at t and the
shared embedding of token t+1. Its own pre-final-mixer streams can replace the target's for
another draft; its final mixer and the shared LM head predict token t+2. The decoder is an
ordinary Qwen4 indexed-attention/MoE layer with independent weights, KV and QSA index.

The input fusion follows SGLang 56ef8661, ``python/sglang/srt/models/qwen4_exp_mtp.py:78-120``;
the two outputs and chained reuse follow vLLM 5f0284c6, ``vllm/models/qwen4_exp/nvidia/mtp.py:
332-416``. That revision's ``vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:
463-501`` shifts the token IDs but not the positions. This is the torch eager math, not bit
parity with either runtime's fused kernels. Draft rounding affects acceptance, not verification.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from mega_decode.megakernel.sampling import Sampling, sample_logits
from mega_decode.qwen4 import fast, ref


@dataclass(frozen=True)
class MTPWeights:
    """The MTP input projections and one indexed decoder sharing the target's embed and head."""

    decoder: ref.Qwen4Weights
    pre_fc_norm_embedding: torch.Tensor  # (hidden,)
    pre_fc_norm_hidden: torch.Tensor  # (hc_count * hidden,), one norm over all streams
    fc_embedding: torch.Tensor  # (hidden, hidden)
    fc_hidden: torch.Tensor  # (hidden, hidden), shared across streams


def check_draft_token_ids(ids: Sequence[int], vocab_size: int) -> None:
    if not isinstance(ids, Sequence) or not ids:
        raise ValueError("draft vocabulary must be a nonempty sequence of token IDs")
    if any(type(i) is not int or not 0 <= i < vocab_size for i in ids):
        raise ValueError(f"draft token IDs must be integers in [0, {vocab_size})")
    if len(set(ids)) != len(ids):
        raise ValueError("draft vocabulary must contain distinct token IDs")


def load_mtp_weights(checkpoint: Path, target: ref.Qwen4Weights) -> MTPWeights:
    """Read only ``mtp.*`` tensors from the local checkpoint onto the target's device."""
    cfg = json.loads((checkpoint / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    mtp = text.get("mtp", {})
    if (
        mtp.get("hybrid") is not True
        or mtp.get("num_hidden_layers") != 1
        or text.get("mtp_num_hidden_layers") != 1
        or mtp.get("layer_types") != ["full_attention"]
        or mtp.get("mtp_use_hidden_state_from_layer") is not None
        or text.get("mtp_use_dedicated_embeddings", False)
        or target.config.hc_count < 2
    ):
        raise ValueError(
            "expected one Qwen4 MTP indexed layer using final HC streams and shared embeddings"
        )
    config = replace(
        target.config, layer_types=(ref.INDEXED,), ple_layers=(), rope_theta=mtp["rope_theta"]
    )
    state = _load_mtp_state(
        checkpoint, config, target.embed.device, fp8=bool(cfg.get("quantization_config"))
    )
    state["embed_tokens.weight"] = target.embed
    state["lm_head.weight"] = target.lm_head
    return MTPWeights(
        ref.weights_from_state_dict(config, state),
        state["pre_fc_norm_embedding.weight"],
        state["pre_fc_norm_hidden.weight"],
        state["fc_embedding.weight"],
        state["fc_hidden.weight"],
    )


def _load_mtp_state(
    checkpoint: Path, config: ref.Qwen4Config, device: torch.device, *, fp8: bool
) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        names = json.loads(index.read_text())["weight_map"]
        shards = [
            checkpoint / f for f in sorted({v for k, v in names.items() if k.startswith("mtp.")})
        ]
    else:
        shards = sorted(checkpoint.glob("*.safetensors"))
    state = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt") as source:
            for key in ref.checkpoint_keys(source):
                if key.startswith("mtp."):
                    value = source.get_tensor(key)
                    state[key.removeprefix("mtp.")] = (
                        value if fp8 and ".mlp.experts." in key else value.to(device)
                    )
    if fp8:
        # Only the routed experts are FP8. Expand this one layer once for BF16 MlpHalf.
        prefix = "layers.0.mlp.experts."
        ref._pack_fp8_experts(state, prefix, config, device)
        for key in (prefix + "gate_up_proj", prefix + "down_proj"):
            state[key] = ref.expert_matrix(state[key], state.pop(key + "_scale_inv"))
    return state


def fuse_inputs(weights: MTPWeights, hidden: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    config = weights.decoder.config
    embed = F.embedding(tokens.reshape(-1), weights.decoder.embed)
    embed = ref.rms_norm(embed, weights.pre_fc_norm_embedding, config.rms_eps)
    hidden = ref.rms_norm(hidden, weights.pre_fc_norm_hidden, config.rms_eps)
    streams = F.linear(
        hidden.unflatten(-1, (config.hc_count, config.hidden_size)), weights.fc_hidden
    )
    return (F.linear(embed, weights.fc_embedding).unsqueeze(-2) + streams).flatten(-2)


@torch.no_grad()
def forward_tokens(
    weights: MTPWeights,
    hidden: torch.Tensor,
    tokens: torch.Tensor,
    pos: int | torch.Tensor,
    cache: ref.Qwen4Cache,
    *,
    kernels: ref.Kernels = ref.REFERENCE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict from consecutive features ``hidden`` at ``pos ..`` and successor ``tokens``.
    Return fp32 logits and bf16 next-draft HC streams, one row per token. A device position
    takes one row over the full masked KV cache; a host position runs the eager block oracle.
    """
    config = weights.decoder.config
    if isinstance(pos, torch.Tensor):
        if tokens.numel() != 1:
            raise ValueError("a device MTP position feeds one token")
        start, positions = None, pos.reshape(1).long()
    else:
        if pos < 0 or pos + tokens.numel() > cache.max_len:
            raise ValueError("MTP positions out of bounds")
        start, positions = pos, pos + torch.arange(tokens.numel(), device=tokens.device)
    h = fuse_inputs(weights, hidden, tokens)
    cos, sin = ref.rope_cos_sin(config, positions)
    h = ref.decoder_layer(weights.decoder, 0, cache, h, positions, start, cos, sin, kernels)
    mixed, _ = ref.hyper_connection(config, weights.decoder.final_mixer, h)
    return F.linear(mixed, weights.decoder.lm_head).float(), h


def project_context(
    weights: MTPWeights,
    hidden: torch.Tensor,
    tokens: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project true target features and successor tokens to MTP K, V and raw index keys."""
    cfg = weights.decoder.config
    layer = weights.decoder.layers[0]
    x, _ = ref.hyper_connection(cfg, layer.attn_hc, fuse_inputs(weights, hidden, tokens))
    attn = layer.mixer
    head_shape = (-1, cfg.num_kv_heads, cfg.head_dim)
    k = ref.rms_norm(F.linear(x, attn.k).view(head_shape), attn.k_norm, cfg.rms_eps)
    k = ref.rope(k.transpose(0, 1), cos, sin)
    v = F.linear(x, attn.v).view(head_shape).transpose(0, 1)
    return k, v, F.linear(x, attn.index_qk[-cfg.index_head_dim :])


prefill_projection = fast.compile_rows(project_context)


class MTPDrafter:
    """The MTP ``DraftModel`` for ``megakernel.spec.SpecStep``. Reads ``target_tokens`` from
    the target's position-indexed cache after every verify or prefill. Its own cache stores
    position t's KV for (feature[t], token[t+1]); rewinding and proposing overwrite rejected
    rows before use. A ring keeps recent target features for the pending pair at a block or
    chat-turn boundary (as far back as the target's convolution rings permit).
    """

    def __init__(
        self,
        weights: MTPWeights,
        target_tokens: torch.Tensor,
        num_drafts: int,
        *,
        kernels: ref.Kernels = ref.REFERENCE,
    ):
        if not 1 <= num_drafts < ref.CONV_RING:
            raise ValueError(f"num_drafts must be in 1 .. {ref.CONV_RING - 1}")
        self.weights, self.target_tokens = weights, target_tokens
        self.num_drafts, self.kernels = num_drafts, kernels
        config = weights.decoder.config
        self.cache = ref.Qwen4Cache.empty(config, target_tokens.numel(), target_tokens.device)
        self.features = weights.decoder.embed.new_zeros((ref.CONV_RING, config.hc_size))

    def prefill_commit(self, features: torch.Tensor, positions: torch.Tensor) -> None:
        """Use the row-batched projection on prompt chunks, not on decode/oracle commits."""
        self._commit(features, positions, prefill_projection)

    def commit(
        self, features: torch.Tensor, positions: torch.Tensor, last: torch.Tensor | None = None
    ) -> None:
        """Refresh MTP KV from true target features. Since there is just one MTP layer, this
        only needs the layer input, not the attention output, MoE or logits. All rows may be
        written regardless of ``last``: the next proposal starts at the first pending pair.
        """
        self._commit(features, positions, project_context)

    @torch.no_grad()
    def _commit(self, features: torch.Tensor, positions: torch.Tensor, project: Callable) -> None:
        positions = positions.long()
        cfg = self.weights.decoder.config
        # At the first token there is no preceding target feature. Write that dummy pair to
        # the final KV slot; it is masked until a future real row overwrites it.
        predecessor = self.features[(positions[:1] - 1) % self.features.shape[0]]
        hidden = torch.cat([predecessor, features[:-1]])
        rows = (positions - 1) % self.cache.max_len
        cos, sin = ref.rope_cos_sin(cfg, rows)
        k, v, index_k = project(self.weights, hidden, self.target_tokens[positions], cos, sin)
        ref.write_ring(self.features, positions, features)
        self.cache.k[0][:, rows] = k
        self.cache.v[0][:, rows] = v
        self.cache.index_k[0, rows] = index_k
        group = cfg.index_group
        groups = ref.touched_groups(rows, group, self.cache.max_len // group)
        ref.pool_index_groups(cfg, self.weights.decoder.layers[0].mixer, self.cache, 0, groups)

    def propose(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        drafts, _ = self._draft(anchor, pos, None)
        return drafts

    def sample(
        self, anchor: torch.Tensor, pos: torch.Tensor, sampling: Sampling
    ) -> tuple[torch.Tensor, torch.Tensor]:
        drafts, rows = self._draft(anchor, pos, sampling)
        return drafts, torch.stack(rows)

    @torch.no_grad()
    def _draft(
        self, anchor: torch.Tensor, pos: torch.Tensor, sampling: Sampling | None
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Draft after the unfed ``anchor`` at target position ``pos``. The first MTP row is
        one position earlier. Later rows consume the preceding MTP streams and token draw."""
        pos = pos.reshape(1).long() - 1
        h = self.features[pos % self.features.shape[0]]
        token = anchor.reshape(1)
        drafts, rows = [], []
        for i in range(self.num_drafts):
            logits, h = forward_tokens(
                self.weights, h, token, pos + i, self.cache, kernels=self.kernels
            )
            if sampling is None:
                token = logits.argmax(-1)
            else:
                token, q = sample_logits(logits[0], sampling)
                token = token.reshape(1)
                rows.append(q)
            drafts.append(token)
        return torch.cat(drafts), rows

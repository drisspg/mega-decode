"""Muse Glimmer's block-diffusion assistant for ``megakernel.spec.SpecStep``.

Separate the HF model's context projection from its bidirectional denoising pass.
Each noise layer sees the committed prefix and the current bidirectional block.
"""

from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention.varlen import varlen_attn
from transformers import MuseGlimmerAssistantConfig, MuseGlimmerAssistantModel

from mega_decode.megakernel.sampling import Sampling, sample_logits

from . import ref
from .modelopt import NVFP4


def _argmax(raw: torch.Tensor) -> torch.Tensor:
    return raw.float().argmax(-1)


def _write_kv(
    model: MuseGlimmerAssistantModel,
    cache: ref.Cache,
    i: int,
    x: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> None:
    attn = model.layers[i].self_attn
    shape = (len(x), attn.num_key_value_heads, attn.head_dim)
    k = attn.k_norm(attn.k_proj(x).view(shape))
    cache.k[i].index_copy_(0, positions, ref.rotate(k, cos, sin))
    cache.v[i].index_copy_(0, positions, attn.v_proj(x).view(shape))


def prefill_context(
    model: MuseGlimmerAssistantModel,
    cache: ref.Cache,
    features: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """Commit a variable-length prompt chunk to one sequence's cache."""
    context = model.encoder(features.flatten(1))
    cos, sin = model.rotary_emb(context, positions[:, None])
    for i in range(len(model.layers)):
        _write_kv(model, cache, i, context, positions, cos, sin)


class ReferenceDFlash:
    """Propose a prefix of the full diffusion block, sharing the raw target embed and head.

    ``taps`` are zero-based layer *outputs*: HF's DFlashTokenCandidateGenerator reads
    hidden_states[i + 1] for each configured i because index zero holds embeddings.
    ``pos`` is the first uncommitted position, occupied by the anchor.
    """

    def __init__(self, checkpoint: Path, weights: ref.Weights, max_len: int, tokens: int):
        config = MuseGlimmerAssistantConfig.from_pretrained(checkpoint, local_files_only=True)
        if type(tokens) is not int or not 2 <= tokens <= config.block_size:
            raise ValueError(f"DFlash requires 2 .. {config.block_size} verify tokens")
        if not tokens <= max_len <= config.max_position_embeddings:
            raise ValueError(
                f"DFlash requires max_len in {tokens} .. {config.max_position_embeddings}"
            )
        if config.hidden_act != "silu":
            raise ValueError("DFlash requires SiLU")
        if set(config.layer_types) != {"sliding_attention"} or (config.sliding_window or 0) <= 0:
            raise ValueError("DFlash requires sliding attention in every layer")
        if config.rope_parameters["rope_type"] != "default":
            raise ValueError("DFlash requires default RoPE")
        if config.head_dim % 2 or config.num_attention_heads % config.num_key_value_heads:
            raise ValueError("DFlash requires integral GQA groups and an even head dimension")
        self.taps = tuple(config.target_layer_ids)
        target = weights.config
        if (
            config.hidden_size != target.hidden_size
            or not 0 <= config.mask_token_id < target.vocab_size
            or not self.taps
            # HF replaces the last hidden state with the final norm, not the raw residual.
            or any(not 0 <= i < target.num_hidden_layers - 1 for i in self.taps)
        ):
            raise ValueError(
                "DFlash hidden size, mask token or layer taps incompatible with target"
            )

        # Transformers would place an unmapped model on the default device, not the weights'.
        with torch.device("cpu"):
            model, info = MuseGlimmerAssistantModel.from_pretrained(
                checkpoint,
                config=config,
                dtype=torch.bfloat16,
                local_files_only=True,
                output_loading_info=True,
            )
        if any(info.values()):
            raise ValueError(f"incomplete DFlash checkpoint: {info}")
        device = weights.embed.device
        self.model = model.to(device).eval()
        self.embed, self.lm_head = weights.embed, weights.lm_head
        self._embedding, self._norm, self._argmax = F.embedding, self.model.norm, _argmax
        self.vocab = None  # Only DFlash can fuse NVFP4 projection and greedy selection.
        self.num_drafts = tokens - 1
        self.offsets = torch.arange(config.block_size, device=device)
        self.masks = torch.full((config.block_size - 1,), config.mask_token_id, device=device)
        # Even the shortest verifier needs all noise rows: the masks attend to one another.
        self.cache = ref.Cache.empty(config, max_len + config.block_size - tokens, device=device)
        # Chat warms up from position one before any prefill.
        self.cache.k[:, 0].zero_()
        self.cache.v[:, 0].zero_()
        self._init_layers(config, device)

    def _init_layers(self, config, device):
        self.cu_q = torch.tensor([0, config.block_size], dtype=torch.int32, device=device)

    @torch.no_grad()
    def commit(
        self, features: torch.Tensor, positions: torch.Tensor, last: torch.Tensor | None = None
    ) -> None:
        """Project BF16 [rows, taps, hidden] at absolute positions, including rejected rows.

        No frontier to rewind: the next proposal writes its own noise KV starting just
        after ``last``, and its attention interval ends at the end of that noise block.
        """
        prefill_context(self.model, self.cache, features, positions)

    def _attention(self, i: int, q: torch.Tensor, cu_k: torch.Tensor) -> torch.Tensor:
        k, v = self.cache.k[i], self.cache.v[i]
        window = self.model.config.sliding_window
        # Unlike causal target attention, HF's bidirectional mask includes distance W.
        if q.is_cuda:
            return varlen_attn(
                q,
                k,
                v,
                self.cu_q,
                cu_k,
                len(q),
                min(window + len(q), len(k)),
                window_size=(window, window),
                enable_gqa=True,
            )
        start, end = cu_k.tolist()
        keys = torch.arange(start, end, device=q.device)
        distance = (end - len(q) + self.offsets[:, None]) - keys
        return F.scaled_dot_product_attention(
            q.transpose(0, 1),
            k[start:end].transpose(0, 1),
            v[start:end].transpose(0, 1),
            attn_mask=distance.abs() <= window,
            enable_gqa=True,
        ).transpose(0, 1)

    def _denoise(self, x, pos):
        model = self.model
        positions = pos + self.offsets
        start = (pos - model.config.sliding_window).clamp_min(0)
        cu_k = torch.cat((start, pos + len(positions))).int()
        cos, sin = model.rotary_emb(x, positions[:, None])
        for i, layer in enumerate(model.layers):
            attn = layer.self_attn
            y = layer.input_layernorm(x)
            _write_kv(model, self.cache, i, y, positions, cos, sin)
            q = attn.q_norm(attn.q_proj(y).view(len(x), -1, attn.head_dim))
            out = self._attention(i, ref.rotate(q, cos, sin), cu_k)
            x = x + attn.o_proj(out.flatten(1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return x

    @torch.no_grad()
    def _project(
        self, anchor: torch.Tensor, pos: torch.Tensor, *, greedy: bool = False
    ) -> torch.Tensor:
        """Denoise [anchor, mask, ...] once; only the requested masks need the LM head."""
        x = self._embedding(torch.cat((anchor.reshape(1), self.masks)), self.embed)
        x = self._denoise(x, pos.reshape(1))
        x = self._norm(x[1 : 1 + self.num_drafts])
        if self.vocab is not None:
            return self.vocab(x, greedy=greedy)
        raw = ref.linear(x, self.lm_head)
        return self._argmax(raw) if greedy else raw

    def logits(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return self._project(anchor, pos).float()

    def propose(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return self._project(anchor, pos, greedy=True)

    def sample(
        self, anchor: torch.Tensor, pos: torch.Tensor, sampling: Sampling
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Conditional on the anchor and context the masked rows are independent draws.
        return sample_logits(self.logits(anchor, pos), sampling)


class DFlash(ReferenceDFlash):
    """Denoise all masks in one persistent launch per assistant layer."""

    def _init_layers(self, config, device):
        from . import heads
        from .commit_kv import CommitKV
        from .head_sm100 import VocabHead
        from .layer import Layers
        from .mlp import CommitContext

        tokens = self.num_drafts + 1
        self.layers = Layers(config, self.model.layers, self.cache, config.block_size)
        self.context = CommitContext(self.model.encoder, tokens)
        self.kv = CommitKV(self.model, self.cache, tokens)
        if heads.supported(self.layers.op.fixed_tokens, tokens, self.lm_head):
            self._embedding = heads.embedding
            self._norm = partial(
                heads.rms_norm, eps=config.rms_norm_eps, weight=self.model.norm.weight
            )
            if isinstance(self.lm_head, NVFP4):
                self.vocab = VocabHead(self.lm_head)
            else:
                self._argmax = torch.compile(heads.draft_argmax, fullgraph=True)

    def kernels(self):
        calls = self.layers.kernels() + self.context.kernels() + self.kv.kernels()
        return calls + (self.vocab.kernels() if self.vocab is not None else [])

    def commit(
        self, features: torch.Tensor, positions: torch.Tensor, last: torch.Tensor | None = None
    ) -> None:
        # Prefill chunks have arbitrary lengths. SpecStep always supplies a full block
        # and a device-side accepted index; never read it back to size the launch.
        if last is None:
            return super().commit(features, positions)
        self.kv(self.context(features), positions)

    def _denoise(self, x, pos):
        self.layers(x, pos)
        return x

"""RadixArk's BF16 DFlash-2 assistant for Qwen4: capturable PyTorch, fused on B200-class GPUs.

Each layer attends to the same projected target features (with its own K/V weights)
and a causal prefix of the anchor and seven masks. Only target rows enter the rolling cache.
"""

import json
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from mega_decode.megakernel.dflash import CandidateSelector, DFlashGroupedConv, bf16
from mega_decode.megakernel.paging import kv_pair
from mega_decode.megakernel.sampling import Sampling
from mega_decode.qwen4 import ref

MODEL = "RadixArk/Qwen4-35B-A3B-Dflash2"
REVISION = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
TAPS = (19, 23, 27, 31, 35)
BLOCK = 8
WINDOW = 2048
CAPACITY = WINDOW + 32  # Retain the full window even after speculative overrun.
EPS = 1e-6


def _norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # Unlike the target's RMSNorm, the assistant uses weight, not 1 + weight.
    return F.rms_norm(x.float(), weight.shape, weight.float(), eps=EPS).bfloat16()


def _rotate(
    x: torch.Tensor, norm: torch.Tensor, angles: tuple[torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    heads = x.view(len(x), -1, norm.numel())
    return ref.rope(_norm(heads, norm), *angles).bfloat16()


@dataclass(frozen=True)
class Layer:
    input_norm: torch.Tensor
    post_norm: torch.Tensor
    attention_conv: DFlashGroupedConv
    mlp_conv: DFlashGroupedConv
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    o: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor

    def kv(
        self, x: torch.Tensor, angles: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k = _rotate(F.linear(x, self.k), self.k_norm, angles)
        return k, F.linear(x, self.v).view_as(k)


class ReferenceDFlash:
    """Denoise one block at the unfed anchor, then walk the selector greedily."""

    def __init__(self, weights: ref.Qwen4Weights, num_drafts: int):
        if type(num_drafts) is not int or not 1 <= num_drafts < BLOCK:
            raise ValueError(f"num_drafts must be in 1 .. {BLOCK - 1}")
        checkpoint = ref.checkpoint_dir(MODEL, revision=REVISION)
        config = json.loads((checkpoint / "config.json").read_text())
        draft = config["dflash_config"]
        h, vocab = weights.config.hidden_size, weights.config.vocab_size
        dim, kv_heads = config["head_dim"], config["num_key_value_heads"]
        n, m = config["num_hidden_layers"], config["intermediate_size"]
        if (
            config["architectures"] != ["DFlash2DraftModel"]
            or not config["is_causal"]
            or config["sliding_window"] != WINDOW
            or config["layer_types"] != ["sliding_attention"] * n
            or config["hidden_size"] != h
            or config["vocab_size"] != vocab
            or config["num_attention_heads"] * dim != h
            or dim % 2
            or kv_heads <= 0
            or config["num_attention_heads"] % kv_heads
            or config["rms_norm_eps"] != EPS
            or config["use_gemma_norm"]
            or draft["block_size"] != BLOCK
            or tuple(draft["target_layer_ids"]) != TAPS
            or TAPS[-1] >= weights.config.num_layers - 1
            or not 0 <= draft["mask_token_id"] < vocab
            or draft["conv_kernel_size"] != 2
            or draft["conv_group_size"] <= 0
            or h % draft["conv_group_size"]
        ):
            raise ValueError("incompatible Qwen4 DFlash-2 assistant or target")
        device = weights.embed.device
        state = load_file(checkpoint / "model.safetensors", device=str(device))

        def layer(i: int) -> Layer:
            prefix = f"layers.{i}."

            def weight(name: str, *shape: int) -> torch.Tensor:
                return bf16(state, f"{prefix}{name}.weight", *shape)

            def conv(name: str) -> DFlashGroupedConv:
                return DFlashGroupedConv.from_state_dict(
                    state,
                    prefix + name,
                    hidden_size=h,
                    group_size=draft["conv_group_size"],
                    block_size=BLOCK,
                )

            return Layer(
                input_norm=weight("input_layernorm", h),
                post_norm=weight("post_attention_layernorm", h),
                attention_conv=conv("attention_conv"),
                mlp_conv=conv("mlp_conv"),
                q_norm=weight("self_attn.q_norm", dim),
                k_norm=weight("self_attn.k_norm", dim),
                q=weight("self_attn.q_proj", h, h),
                k=weight("self_attn.k_proj", kv_heads * dim, h),
                v=weight("self_attn.v_proj", kv_heads * dim, h),
                o=weight("self_attn.o_proj", h, h),
                gate=weight("mlp.gate_proj", m, h),
                up=weight("mlp.up_proj", m, h),
                down=weight("mlp.down_proj", h, m),
            )

        self.num_drafts = num_drafts
        self.embed, self.lm_head = weights.embed, weights.lm_head
        self.layers = tuple(layer(i) for i in range(n))
        self.fc = bf16(state, "fc.weight", h, len(TAPS) * h)
        self.hidden_norm = bf16(state, "hidden_norm.weight", h)
        self.norm = bf16(state, "norm.weight", h)
        self.selector = CandidateSelector.from_state_dict(
            state,
            hidden_size=h,
            vocab_size=vocab,
            rank=draft["selector_rank"],
            top_k=draft["selector_top_k"],
        )
        self.k, self.v = kv_pair((n, CAPACITY, kv_heads, dim), device, axis=1)
        self.inv_freq = ref.inverse_frequencies(config["rope_theta"], dim, device)
        self.masks = torch.full((BLOCK - 1,), draft["mask_token_id"], device=device)
        self.offsets = torch.arange(1 - WINDOW, BLOCK, device=device)
        distance = self.offsets[-BLOCK:, None] - self.offsets
        self.causal = (distance >= 0) & (distance < WINDOW)

    def _angles(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        frequencies = positions.float()[:, None, None] * self.inv_freq
        angles = torch.cat((frequencies, frequencies), dim=-1)
        return angles.cos(), angles.sin()

    def session_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k, self.v

    def prefill_commit(self, features: torch.Tensor, positions: torch.Tensor) -> None:
        self.commit(features, positions)

    @torch.no_grad()
    def commit(
        self, features: torch.Tensor, positions: torch.Tensor, last: torch.Tensor | None = None
    ) -> None:
        """Project the tapped attention inputs at consecutive absolute positions.

        Even rejected rows past `last` can be written: proposals read strictly before
        the anchor, and the next verification replaces those rows before they become visible.
        """
        positions = positions[-CAPACITY:].long()
        slots = positions % CAPACITY
        angles = self._angles(positions)
        context = _norm(F.linear(features[-CAPACITY:], self.fc), self.hidden_norm)
        for i, layer in enumerate(self.layers):
            k, v = layer.kv(context, angles)
            self.k[i].index_copy_(0, slots, k)
            self.v[i].index_copy_(0, slots, v)

    @torch.no_grad()
    def denoise(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Return the requested mask rows, normalized for the shared target head."""
        positions = pos.reshape(1) + self.offsets
        angles = self._angles(positions[-BLOCK:])
        visible = self.causal & (positions >= 0)
        slots = positions[:-BLOCK] % CAPACITY
        padding = (positions[:-BLOCK] < 0)[:, None, None]

        def append(cache: torch.Tensor, block: torch.Tensor) -> torch.Tensor:
            # Before position zero the ring might contain NaNs from an earlier session.
            history = cache.index_select(0, slots).masked_fill_(padding, 0)
            return torch.cat((history, block)).transpose(0, 1)

        x = F.embedding(torch.cat((anchor.reshape(1), self.masks)), self.embed)
        for i, layer in enumerate(self.layers):
            y, delta = layer.attention_conv.prepare(_norm(x, layer.input_norm))
            q = _rotate(F.linear(y, layer.q), layer.q_norm, angles)
            k, v = layer.kv(y, angles)
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1),
                append(self.k[i], k),
                append(self.v[i], v),
                attn_mask=visible,
                enable_gqa=True,
            )
            out = F.linear(out.transpose(0, 1).reshape_as(x), layer.o)
            x = x + layer.attention_conv.finish(out, delta)
            y, delta = layer.mlp_conv.prepare(_norm(x, layer.post_norm))
            up = F.silu(F.linear(y, layer.gate)) * F.linear(y, layer.up)
            x = x + layer.mlp_conv.finish(F.linear(up, layer.down), delta)

        return _norm(x[1 : 1 + self.num_drafts], self.norm)

    @torch.no_grad()
    def propose(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        h = self.denoise(anchor, pos)
        return self.selector.propose(h, F.linear(h, self.lm_head), anchor)

    def sample(
        self, anchor: torch.Tensor, pos: torch.Tensor, sampling: Sampling
    ) -> tuple[torch.Tensor, None]:
        """Fixed proposals: the verifier draws from the target, not a draft distribution."""
        return self.propose(anchor, pos), None


class DFlash(ReferenceDFlash):
    """``ReferenceDFlash`` with one launch per proposal's denoiser, verified block's commit and
    selection where ``dflash_kernel.supported`` takes the assistant. The LM head stays a dense
    projection: at BF16 it already runs at memory bandwidth."""

    def __init__(self, weights: ref.Qwen4Weights, num_drafts: int):
        super().__init__(weights, num_drafts)
        self.stack = self.select = None
        if self.k.device.type != "cuda":
            return
        from mega_decode.megakernel import draft_selector, topk
        from mega_decode.qwen4 import dflash_kernel

        if not (
            dflash_kernel.supported(self.layers, self.fc, self.k)
            and topk.supports_dense(len(self.lm_head))
            and self.selector.top_k == topk.TOP_K
            and self.selector.hidden_projection.shape[0] % 16 == 0
        ):
            return
        self.stack = dflash_kernel.Stack(
            self.layers,
            self.fc,
            self.hidden_norm,
            self.norm,
            self.embed,
            self.masks,
            (self.k, self.v),
            self.inv_freq,
            EPS,
        )
        self.layers = self.stack.layers
        self.select = draft_selector.DraftSelector(self.selector)
        self.shortlist = topk.dense_topk
        self.shortlist_kernel = topk.dense_topk_kernel(self.k.device)

    def kernels(self) -> list[tuple]:
        if self.stack is None:
            return []
        selector = self.select.kernels(sampling=False)
        return [*self.stack.kernels(), self.shortlist_kernel, *selector]

    def commit(
        self, features: torch.Tensor, positions: torch.Tensor, last: torch.Tensor | None = None
    ) -> None:
        if self.stack is None or len(positions) > BLOCK:
            return super().commit(features, positions, last)
        self.stack.commit(features, positions)

    def denoise(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        if self.stack is None:
            return super().denoise(anchor, pos)
        return self.stack.denoise(anchor, pos)[: self.num_drafts]

    @torch.no_grad()
    def propose(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        if self.stack is None:
            return super().propose(anchor, pos)
        h = self.denoise(anchor, pos)
        shortlist = self.shortlist(F.linear(h, self.lm_head))
        return self.select.propose(h, shortlist, anchor.reshape(1), trusted=True)

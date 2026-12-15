"""Qwen4 MTP proposals on the same single-token layer launches as the target decoder.

The two halves own their generations (there is no target Embed launch to refresh leases).
Each recursive draft therefore starts a fresh pair of launches even when verification rewinds
its position. Only verified target features can repair the MTP prefix. For a verify block,
``MTPRepair`` refreshes those K/V and QSA rows without running the layer's attention or MoE;
long prompt chunks use the torch oracle.
"""

from collections.abc import Sequence

import torch
import triton
import triton.language as tl

from mega_decode.megakernel.sampling import Sampling, sample_logits
from mega_decode.qwen4 import geometry, mtp
from mega_decode.qwen4.head_kernel import Head
from mega_decode.qwen4.indexed_half import IndexedHalf
from mega_decode.qwen4.mixer_kernel import Mixer
from mega_decode.qwen4.mlp_half import MlpHalf
from mega_decode.qwen4.mtp_repair import MTPRepair


@triton.jit(do_not_specialize=["vocab"])
def _norm_rows(
    Hidden,
    Token,
    Embedding,
    Scale,
    Means,
    Out,
    vocab,
    H: tl.constexpr,
    HC: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    SQUARE: tl.constexpr,
):
    start = tl.program_id(0).to(tl.int64) * BLOCK
    i = start + tl.arange(0, BLOCK)
    embed = start >= HC
    if embed:
        token = tl.load(Token).to(tl.int64)
        x = tl.load(
            Embedding + token * H + (i - HC), (token >= 0) & (token < vocab), float("nan")
        ).to(tl.float32)
    else:
        x = tl.load(Hidden + i).to(tl.float32)
    if SQUARE:
        y = x * x
    else:
        y = x * tl.rsqrt(tl.load(Means + embed.to(tl.int64)) + EPS) * tl.load(Scale + i)
    tl.store(Out + i, y)


class MTPInputs:
    """Fuse one hidden/embedding pair; the output is reused on the next call."""

    def __init__(self, weights: mtp.MTPWeights):
        self.weights = weights
        c = weights.decoder.config
        if weights.pre_fc_norm_hidden.shape != (
            c.hc_size,
        ) or weights.pre_fc_norm_embedding.shape != (c.hidden_size,):
            raise ValueError("MTP input norms must cover the complete hidden and embedding rows")
        self.scale = (
            torch.cat((weights.pre_fc_norm_hidden, weights.pre_fc_norm_embedding)).float().add_(1)
        )
        buf = weights.fc_hidden.new_empty
        self.squares = buf(c.hc_size + c.hidden_size, dtype=torch.float32)
        self.means = buf((2,), dtype=torch.float32)
        self.normed = buf(c.hc_size + c.hidden_size)
        self.streams = buf((c.hc_count, c.hidden_size))
        self.embedding = buf((1, c.hidden_size))

    def __call__(self, hidden: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        w = self.weights
        c = w.decoder.config
        h, hc = c.hidden_size, c.hc_size
        if (
            hidden.numel() != hc
            or token.numel() != 1
            or token.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("MTP input fusion needs one HC row and one integer token ID")
        block = 256  # Both rows consist of whole projection tiles.
        grid = ((h + hc) // block,)
        args = (hidden.contiguous(), token, w.decoder.embed, self.scale, self.means)
        cfg = (w.decoder.embed.shape[0], h, hc, c.rms_eps, block)
        with torch.cuda.device(hidden.device):
            _norm_rows[grid](*args, self.squares, *cfg, True, enable_fp_fusion=False)
            # Keep the two fp32 mean reduction trees of mtp.fuse_inputs. Combining them with
            # an ordinary fused RMSNorm can change the rounded bf16 projection inputs.
            torch.mean(self.squares[:hc], dim=0, keepdim=True, out=self.means[:1])
            torch.mean(self.squares[hc:], dim=0, keepdim=True, out=self.means[1:])
            _norm_rows[grid](*args, self.normed, *cfg, False, enable_fp_fusion=False)
        torch.mm(self.normed[:hc].view(-1, h), w.fc_hidden.T, out=self.streams)
        torch.mm(self.normed[hc:].view(1, h), w.fc_embedding.T, out=self.embedding)
        return self.streams.add_(self.embedding).view(1, hc)


ARGMAX_TILE = 1024


@triton.jit(do_not_specialize=["n"])
def _draft_argmax(Scores, Candidates, TokenIds, Out, n, BLOCK: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    i = block * BLOCK + tl.arange(0, BLOCK)
    active = i < n
    if Candidates is not None:
        i = tl.load(Candidates + i, active, 0)
    x = tl.load(Scores + i, active, -float("inf"))
    nan = active & (x != x)  # noqa: PLR0124 (NaN)
    maximum = tl.max(tl.where(active & ~nan, x, -float("inf")), 0)
    winner = tl.where(tl.max(nan.to(tl.int32), 0) != 0, nan, active & (x == maximum))
    # torch.argmax chooses the first NaN, or the first maximum (including +/-0 and inf).
    best = tl.min(tl.where(winner, i, 0x7FFFFFFFFFFFFFFF), 0)
    if TokenIds is not None:
        best = tl.load(TokenIds + best)
    tl.store(Out + block, best)


def draft_argmax(
    logits: torch.Tensor, ids: torch.Tensor | None, winners: torch.Tensor, out: torch.Tensor
) -> None:
    """Choose one row per tile, then its original token ID. No global counter or clearing."""
    n = logits.numel()
    tiles = winners.numel()
    with torch.cuda.device(logits.device):
        if tiles == 1:
            _draft_argmax[(1,)](logits, None, ids, out, n, ARGMAX_TILE)
        else:
            _draft_argmax[(tiles,)](logits, None, None, winners, n, ARGMAX_TILE)
            _draft_argmax[(1,)](
                logits, winners, ids, out, tiles, max(256, triton.next_power_of_2(tiles))
            )


class MTPMegakernel:
    """Device ``DraftModel``. Calls and uses of their outputs must be ordered on one stream."""

    def __init__(
        self,
        weights: mtp.MTPWeights,
        target_tokens: torch.Tensor,
        num_drafts: int,
        *,
        draft_token_ids: Sequence[int] | None = None,
    ):
        decoder = weights.decoder
        self.context = mtp.MTPDrafter(weights, target_tokens, num_drafts)
        self.num_drafts = self.context.num_drafts
        cache = self.context.cache
        geometry.check_model(decoder, cache)
        self.repair = MTPRepair(self.context)
        self.inputs = MTPInputs(weights)
        config, device = decoder.config, decoder.embed.device
        self.attention = IndexedHalf(config, max_len=cache.max_len, device=device)
        self.mlp = MlpHalf(config, device=device, fp8=decoder.fp8)
        self.mixer = Mixer(config, device=device)
        self.head = Head(config, device=device)
        self.kv = cache.k[0], cache.v[0], cache.index_k[0], cache.index_groups[0]
        self.post_attention = decoder.embed.new_empty(config.hc_size)
        self.hidden = decoder.embed.new_empty((1, config.hc_size))
        self.mixed = decoder.embed.new_empty(config.hidden_size)
        self.token_ids = None
        self.head_weight = decoder.lm_head
        if draft_token_ids is not None:
            mtp.check_draft_token_ids(draft_token_ids, config.vocab_size)
            # Argmax resolves a bf16 logit tie to the smallest original token ID.
            self.token_ids = target_tokens.new_tensor(sorted(draft_token_ids))
            self.head_weight = decoder.lm_head.index_select(0, self.token_ids)
        self.logits = decoder.embed.new_empty(self.head_weight.shape[0], dtype=torch.float32)
        self.winners = target_tokens.new_empty(triton.cdiv(self.logits.numel(), ARGMAX_TILE))
        self.drafts = target_tokens.new_empty(num_drafts)

    def kernels(self) -> list[tuple]:
        return [
            *self.attention.kernels(),
            *self.mlp.kernels(),
            *self.mixer.kernels(inject=False),
            *self.head.kernels(),
        ]

    def commit(
        self, features: torch.Tensor, positions: torch.Tensor, last: torch.Tensor | None = None
    ) -> None:
        """Repair the whole verify block; rejected rows will be overwritten on rewind.
        Use ``context.prefill_commit`` for arbitrary-length prompt chunks."""
        self.repair(features, positions)

    @torch.no_grad()
    def draft_step(
        self, hidden: torch.Tensor, token: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """At **MTP** position ``pos`` (int32), fuse ``hidden`` with its successor's embedding.
        Return logits in ascending draft token ID order and the next MTP residual streams;
        both are overwritten on the next step.
        """
        decoder = self.context.weights.decoder
        layer = decoder.layers[0]
        fused = self.inputs(hidden, token).view(-1)
        self.attention(layer.attn_hc, layer.mixer, *self.kv, fused, pos, self.post_attention)
        self.mlp(layer.mlp_hc, layer.moe, self.post_attention, self.hidden[0])
        self.mixer.pre(decoder.final_mixer, self.hidden[0], self.mixed, None)
        self.head(self.head_weight, self.mixed, self.logits)
        return self.logits, self.hidden

    def _draft_steps(self, anchor: torch.Tensor, pos: torch.Tensor):
        """Fill each yielded token slot before the next step consumes it."""
        positions = pos.reshape(1).int() - 1
        ring = self.context.features
        hidden = ring.index_select(0, positions % ring.shape[0])
        token = anchor.reshape(1)
        for i in range(self.num_drafts):
            logits, hidden = self.draft_step(hidden, token, positions + i)
            token = self.drafts[i : i + 1]
            yield logits, token

    @torch.no_grad()
    def propose(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Greedy drafts after the target anchor. The output is a reusable buffer."""
        for logits, token in self._draft_steps(anchor, pos):
            draft_argmax(logits, self.token_ids, self.winners, token)
        return self.drafts

    @torch.no_grad()
    def sample(
        self, anchor: torch.Tensor, pos: torch.Tensor, sampling: Sampling
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = []
        for logits, token in self._draft_steps(anchor, pos):
            draw, q = sample_logits(logits, sampling)
            rows.append(q)
            draw = draw.reshape(1)
            token.copy_(draw if self.token_ids is None else self.token_ids.index_select(0, draw))
        proposals = torch.stack(rows)
        if self.token_ids is not None:
            # Rejection sampling subtracts q from the full target distribution.
            vocab = self.context.weights.decoder.config.vocab_size
            full = proposals.new_zeros((self.num_drafts, vocab))
            proposals = full.index_copy_(1, self.token_ids, proposals)
        return self.drafts, proposals

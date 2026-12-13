"""Speculative decoding as one CUDA-graph capturable step: draft, verify and accept on the
device (``SpecStep``), over a model's target and drafter (``TargetBlock``, ``DraftModel``).

Torch only; no CuTeDSL. A step at the chat's position ``pos`` (the last fed position; the anchor,
the last committed token, sits at ``pos + 1`` and is not fed yet):

1. the drafter proposes ``k - 1`` drafts after the anchor by argmax or sampling;
2. the target runs the block ``[anchor, d1 .. d(k-1)]`` at ``pos + 1 .. pos + k``
   (``TargetBlock``), giving each row's logits and the drafter's features;
3. accept: ``a`` = the number of consecutive accepted drafts, so the step commits
   ``a + 1`` tokens (the accepted drafts and the target's next token, the bonus and new anchor)
   and feeds ``a + 1`` (the anchor and the accepted drafts); ``pos`` advances by ``a + 1``, and
   the drafter receives the block's features with ``a`` marking the most recent committed row.

Nothing reads a device value on the host, so a CUDA graph can hold any number of steps; the
chat reads each step's count and tokens after a replay (``chat.MultiTokenBackend``). The output
follows the target distribution in the rounding of a ``k``-token forward, whatever the drafts.

Rejected positions need no undo when the target's caches are indexed by position: the next
block rewrites them. A target with state that is not (short-convolution rings, recurrent state)
bounds ``k`` by how far that state can rewind (see ``mega_decode.qwen4.spec``).
``prefill_blocks`` feeds a prompt through the same block step, committing the drafter's context.
"""

from collections.abc import Callable
from typing import Protocol, runtime_checkable

import torch


class DraftModel(Protocol):
    """A drafter on the device (e.g. ``mega_decode.qwen4.mtp_kernel.MTPMegakernel``).

    ``num_drafts``: the drafts ``propose`` returns, ``k - 1`` for blocks of ``k`` tokens.
    ``commit`` stores the target's ``features`` (one row per position, in whatever form the
    drafter reads: Inkling's are bf16 ``(rows, taps, hidden)`` hidden states) of consecutive
    int64 device ``positions``, row ``last`` (a one-element int64 device index; None: the last
    row) the most recent committed position, whose features also feed the next proposal; rows
    past ``last`` belong to rejected positions, which the next ``propose`` rewrites before
    reading. Both ``SpecStep`` and ``prefill_blocks`` always commit a full block, even when
    only a prefix was accepted or the final prompt block was padded.
    ``propose`` returns int64 ``(num_drafts,)`` drafts after the one-element int64 ``anchor`` at
    the one-element device position ``pos``. Neither syncs with the host."""

    num_drafts: int

    def commit(
        self, features: torch.Tensor, positions: torch.Tensor, last: torch.Tensor | None = None
    ) -> None: ...

    def propose(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor: ...


@runtime_checkable
class SamplingDrafter(Protocol):
    def sample(
        self, anchor: torch.Tensor, pos: torch.Tensor, temperature: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample drafts and return them with the fp32 (num_drafts, vocab) conditional
        probabilities used to draw them, each conditioned on the preceding draws."""
        ...


class TargetBlock(Protocol):
    """The target over a block of ``tokens`` consecutive tokens
    (e.g. ``mega_decode.qwen4.block.BlockTarget``): ``block(tokens,
    pos)`` feeds int64 ``(tokens,)`` at ``pos .. pos + tokens - 1`` (``pos`` a one-element
    int64 or int32 device position), writes the caches there, and returns fp32 ``(tokens,
    vocab)`` logits and the drafter's features (``DraftModel.commit``'s; ``SpecStep`` passes
    them on unread), row ``t`` token ``t``'s, causal within the block. No host sync."""

    tokens: int

    def __call__(
        self, tokens: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


def prefill_blocks(
    target: TargetBlock,
    drafter: DraftModel,
    tokens: torch.Tensor,
    start: int,
    *,
    features_only: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Feed int64 ``tokens`` at positions ``start ..`` through ``target`` in blocks of
    ``target.tokens``, committing each block's features to ``drafter``; returns the last
    token's fp32 ``(vocab,)`` logits (a view of the target's buffer). The last block is padded
    with copies of the last token: like a speculative step's rejected rows, the padding's
    positions are written (the caches need ``target.tokens - 1`` positions past the prompt)
    and rewritten by the next block before anything reads them, and its features are committed
    with ``last`` at the last token. Block rows must be causal, so the padding changes no
    earlier row. On all but the last block, ``features_only`` may replace the target call:
    it writes the same caches and returns just the features, without computing logits."""
    k, n = target.tokens, tokens.numel()
    padded = torch.cat([tokens.reshape(-1), tokens.reshape(-1)[-1:].expand(-n % k)])
    # Device positions and row indices built once: no host-to-device copy (a stream sync) per
    # block.
    positions = torch.arange(start, start + padded.numel(), device=tokens.device)
    rows_of = torch.arange(k, device=tokens.device)
    last = padded.numel() - k
    for first in range(0, last, k):
        block = positions[first : first + k]
        ids = padded[first : first + k]
        features = (
            target(ids, block[:1])[1] if features_only is None else features_only(ids, block[:1])
        )
        drafter.commit(features, block)
    block = positions[last:]
    logits, features = target(padded[last:], block[:1])
    rows = n - last
    drafter.commit(features, block, None if rows == k else rows_of[rows - 1 : rows])
    return logits[rows - 1]


def probabilities(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Softmax at positive temperature, including temperatures below the fp32 range."""
    if temperature == 1.0:
        return logits.softmax(-1)
    if temperature < 1e-30:
        # Avoid overflow or a zero divisor before softmax subtracts the maximum.
        logits = logits.double()
        logits = logits - logits.amax(-1, keepdim=True)
        temperature = max(temperature, torch.finfo(torch.float64).tiny)
    return (logits / temperature).softmax(-1).float()


def categorical(weights: torch.Tensor) -> torch.Tensor:
    """Draw from nonnegative, unnormalized weights by an exponential race, without host sync."""
    # CUDA's fp32 exponential floor can make rare tokens impossible to draw.
    noise = torch.empty_like(weights, dtype=torch.float64).exponential_()
    return (weights / noise).argmax(-1)


def rejection_sample(
    drafts: torch.Tensor, q: torch.Tensor, p: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the accepted prefix length and that prefix plus one target draw (fixed capacity).

    q and p are the draft and target probabilities; p has one extra row for the bonus.
    Accepting x with probability min(1, p(x)/q(x)) contributes min(p, q) to the output
    distribution. The first rejection supplies the rest by sampling from (p - q)+.
    """
    index = drafts[:, None]
    proposed = q.gather(1, index)
    target = p[:-1].gather(1, index)
    keep = torch.rand_like(proposed) < target / proposed
    accepted = keep.long().cumprod(0).sum()
    # Select just one vocabulary row on device. If all drafts matched, leave the bonus
    # distribution unchanged rather than subtracting a proposal.
    row = accepted.reshape(1)
    residual = p.index_select(0, row)
    proposal = q.index_select(0, row.clamp_max(drafts.numel() - 1))
    residual.sub_(proposal * (accepted < drafts.numel())).clamp_min_(0)
    next_token = categorical(residual)
    tokens = torch.cat([drafts, next_token]).scatter(0, row, next_token)
    return accepted, tokens


def greedy_prefix(
    drafts: torch.Tensor, verified: torch.Tensor, offsets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the commit count (matching prefix plus one) and per-draft matches.
    ``verified`` includes the bonus prediction; ``offsets`` counts its rows from one."""
    matches = drafts == verified[:-1]
    count = torch.where(matches, verified.shape[0], offsets[:-1]).amin()
    return count, matches


def accept_drafts(logits, drafts, token, pos, out, offsets, *, split: bool):
    """Write the target's greedy tokens and advance by the first mismatch (or the whole block).

    The compiled path reduces a large vocabulary in independent 512-element chunks, then
    picks the first winning chunk. Both reductions keep the first maximum, including NaNs,
    just like ``argmax``. Padding with -inf cannot win over a valid earlier entry.
    """
    if split:
        chunk = 512
        padded = torch.nn.functional.pad(logits, (0, -logits.shape[-1] % chunk), value=-torch.inf)
        scores, lanes = padded.reshape(logits.shape[0], -1, chunk).max(-1)
        tiles = scores.argmax(-1, keepdim=True)
        verified = (lanes.gather(1, tiles) + chunk * tiles).flatten()
    else:
        verified = logits.argmax(-1)
    count, _ = greedy_prefix(drafts, verified, offsets)
    last = count - 1
    out[0].copy_(count)
    out[1:].copy_(verified)
    token.copy_(verified.gather(0, last.reshape(1)))
    pos.add_(count)
    return last


class SpecStep:
    """One speculative step over ``target`` and ``drafter`` (see the module docstring),
    with ``chat.MultiTokenBackend.decode``'s contract: ``step(token, pos, out)`` feeds the
    anchor ``token`` at ``pos + 1``, writes ``[count, committed tokens ...]`` into ``out``
    (``(1 + tokens_per_step,)`` int64; entries past ``count`` are unused),
    the new anchor into ``token`` and advances ``pos`` by ``count``. No host sync.
    ``compile_accept=True`` compiles greedy acceptance with a chunked vocabulary argmax;
    positive temperatures require a sampling drafter and use rejection sampling instead."""

    def __init__(self, target: TargetBlock, drafter: DraftModel, *, compile_accept: bool = False):
        if target.tokens < 2 or drafter.num_drafts != target.tokens - 1:
            raise ValueError(
                f"a block of {target.tokens} tokens needs >= 2 tokens and {target.tokens - 1} "
                f"drafts, got {drafter.num_drafts}"
            )
        self.target, self.drafter = target, drafter
        self.tokens_per_step = target.tokens
        self.offsets = torch.arange(1, target.tokens + 1, device="cuda")
        self.split = compile_accept
        self.accept = (
            torch.compile(accept_drafts, fullgraph=True) if compile_accept else accept_drafts
        )

    def __call__(
        self, token: torch.Tensor, pos: torch.Tensor, out: torch.Tensor, temperature: float = 0.0
    ) -> None:
        positions = pos.reshape(1) + self.offsets
        anchor_pos = positions[:1]
        if temperature > 0:
            if not isinstance(self.drafter, SamplingDrafter):
                raise ValueError("this speculative backend decodes greedily only (temperature 0)")
            drafts, q = self.drafter.sample(token, anchor_pos, temperature)
        else:
            drafts = self.drafter.propose(token, anchor_pos)
        logits, features = self.target(torch.cat([token.reshape(1), drafts]), anchor_pos)
        if temperature > 0:
            p = probabilities(logits, temperature)
            accepted, verified = rejection_sample(drafts, q, p)
            out[0].copy_(accepted + 1)
            out[1:].copy_(verified)
            token.copy_(verified.index_select(0, accepted.reshape(1)))
            pos.add_(accepted + 1)
        else:
            accepted = self.accept(logits, drafts, token, pos, out, self.offsets, split=self.split)
        self.drafter.commit(features, positions, last=accepted)

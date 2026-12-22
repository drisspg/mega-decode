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

``SpecStep`` reads no device value on the host, so a CUDA graph can hold any number of steps; the
chat reads each step's count and tokens after a replay (``chat.MultiTokenBackend``). The output
follows the target distribution in the rounding of a ``k``-token forward, whatever the drafts.

Rejected positions need no undo when the target's caches are indexed by position: the next
block rewrites them. A target with state that is not (short-convolution rings, recurrent state)
bounds ``k`` by how far that state can rewind (see ``mega_decode.qwen4.spec``).
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import torch

from .device import refuse_capture
from .sampling import (
    GREEDY,
    Sampling,
    categorical,
    draw_rows,
    probabilities,
    sampling_region,
    tiled_categorical,
    use_tiles,
)


class DraftModel(Protocol):
    """A drafter on the device (e.g. ``mega_decode.qwen4.mtp_kernel.MTPMegakernel``).

    ``num_drafts``: the drafts ``propose`` returns, ``k - 1`` for blocks of ``k`` tokens.
    ``commit`` stores the target's ``features`` (one row per position, in whatever form the
    drafter reads: Inkling's are bf16 ``(rows, taps, hidden)`` hidden states) of consecutive
    int64 device ``positions``, row ``last`` (a one-element int64 device index; None: the last
    row) the most recent committed position, whose features also feed the next proposal; rows
    past ``last`` belong to rejected positions, which the next ``propose`` rewrites before
    reading. ``SpecStep`` commits a full block even when only a prefix was accepted.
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
        self,
        anchor: torch.Tensor,
        pos: torch.Tensor,
        sampling: Sampling,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Sample drafts and return them with the fp32 (num_drafts, vocab) conditional
        probabilities used to draw them, each conditioned on the preceding draws. None means
        that the drafts are fixed proposals, for the target's own draws to match."""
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


def rejection_sample(
    drafts: torch.Tensor, q: torch.Tensor, p: torch.Tensor, *, tiled: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the accepted prefix length and that prefix plus one target draw (fixed capacity).

    q and p are the draft and target probabilities; p has one extra row for the bonus.
    Accepting x with probability min(1, p(x)/q(x)) contributes min(p, q) to the output
    distribution. The first rejection supplies the rest by sampling from (p - q)+.
    """
    index = drafts.unsqueeze(-1)
    proposed = q.gather(-1, index)
    target = p[..., :-1, :].gather(-1, index)
    keep = torch.rand_like(proposed) < target / proposed
    accepted = keep.squeeze(-1).long().cumprod(-1).sum(-1)
    # Select one vocabulary row per sequence. A fully accepted block draws from
    # the bonus row without subtracting a proposal.
    row = accepted.unsqueeze(-1)
    choice = row.unsqueeze(-1)
    residual = p.gather(-2, choice.expand(*row.shape, p.size(-1)))
    proposal = q.gather(-2, choice.clamp_max(drafts.size(-1) - 1).expand_as(residual))
    residual.sub_(proposal * (row < drafts.size(-1)).unsqueeze(-1)).clamp_min_(0)
    next_token = tiled_categorical(residual) if tiled else categorical(residual)
    tokens = torch.cat([drafts, next_token], -1).scatter(-1, row, next_token)
    return accepted, tokens


def commit_prefix(tokens, last, token, pos, out):
    """Advance each stream by its accepted drafts plus one target token."""
    count = last + 1
    out[..., 0].copy_(count)
    out[..., 1:].copy_(tokens)
    token.copy_(tokens.gather(-1, last.unsqueeze(-1)).reshape_as(token))
    pos.add_(count)


def accept_sampled(logits, drafts, q, token, pos, out, sampling: Sampling):
    p = probabilities(logits, *sampling)
    accepted, tokens = rejection_sample(drafts, q, p, tiled=use_tiles(logits, sampling.top_k))
    commit_prefix(tokens, accepted, token, pos, out)
    return accepted


def accept_drawn(logits, drafts, token, pos, out, sampling: Sampling):
    """Draw every row from the target and commit up to the first draw that differs from its
    draft. For drafts chosen without regard to these draws, each committed token has exactly
    the target's distribution. Fewer drafts match than under ``rejection_sample``, but no
    draft distribution is needed."""
    verified = draw_rows(logits, sampling)
    matches = drafts == verified[..., :-1]
    last = matches.long().cumprod(-1).sum(-1)
    commit_prefix(verified, last, token, pos, out)
    return last


def greedy_prefix(
    drafts: torch.Tensor, verified: torch.Tensor, offsets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the commit count (matching prefix plus one) and per-draft matches.
    ``verified`` includes the bonus prediction; ``offsets`` counts its rows from one."""
    matches = drafts == verified[..., :-1]
    count = torch.where(matches, verified.size(-1), offsets[:-1]).amin(-1)
    return count, matches


@dataclass
class SpecResult:
    """Generated tokens, including a terminal stop if reached. Per untruncated verify step,
    ``accepted`` counts the matching prefix and ``matches`` records all draft/target matches."""

    tokens: list[int]
    accepted: list[int] = field(default_factory=list)
    matches: list[list[bool]] = field(default_factory=list)

    @property
    def tokens_per_step(self) -> float:
        """Mean tokens a verify step commits (accepted drafts plus the bonus token), before
        truncation at a stop token or ``max_new``."""
        return 1 + sum(self.accepted) / max(len(self.accepted), 1)


@torch.no_grad()
def greedy_host_loop(
    logits: torch.Tensor,
    pos: int,
    max_new: int,
    *,
    propose: Callable[[torch.Tensor, int], torch.Tensor],
    verify: Callable[[torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]],
    commit: Callable[[torch.Tensor, torch.Tensor], None],
    stops: Iterable[int] = (),
) -> SpecResult:
    """Greedy oracle from the prefilled prompt's final logits and next position.

    ``propose`` takes a one-element anchor and its host position. ``verify`` returns the
    block's greedy IDs and features, in the same rounding as the step under test. Unlike
    ``SpecStep``, the host commits only the fed prefix, never any rejected rows.
    """
    stops = set(stops)
    anchor = logits.argmax().reshape(1)
    result = SpecResult(tokens=[int(anchor.item())])
    while len(result.tokens) < max_new and result.tokens[-1] not in stops:
        drafts = propose(anchor, pos)
        block = torch.cat([anchor, drafts])
        verified, features = verify(block, pos)
        offsets = torch.arange(1, len(block) + 1, device=block.device)
        count, matches = greedy_prefix(drafts, verified, offsets)
        fed, *tokens = torch.cat([count.reshape(1), verified]).tolist()
        result.matches.append(matches.tolist())
        result.accepted.append(fed - 1)
        commit(features[:fed], torch.arange(pos, pos + fed, device=block.device))
        pos += fed
        anchor = verified[fed - 1 : fed]
        for token in tokens[:fed]:
            result.tokens.append(token)
            if token in stops or len(result.tokens) == max_new:
                break
    return result


def split_argmax(logits: torch.Tensor) -> torch.Tensor:
    """Reduce vocabulary rows in independent chunks, then pick the first winning chunk.

    Both reductions keep the first maximum, including NaNs, just like ``argmax``.
    Padding with -inf cannot win over a valid earlier entry.
    """
    chunk = 512
    padded = torch.nn.functional.pad(logits, (0, -logits.shape[-1] % chunk), value=-torch.inf)
    scores, lanes = padded.unflatten(-1, (-1, chunk)).max(-1)
    tiles = scores.argmax(-1, keepdim=True)
    return (lanes.gather(-1, tiles) + chunk * tiles).squeeze(-1)


def accept_drafts(
    drafts: torch.Tensor,
    token: torch.Tensor,
    pos: torch.Tensor,
    out: torch.Tensor,
    offsets: torch.Tensor,
    *,
    logits: torch.Tensor,
    split: bool = False,
) -> torch.Tensor:
    """Accept the longest prefix matching the target's greedy predictions."""
    verified = split_argmax(logits) if split else logits.argmax(-1)
    count, _ = greedy_prefix(drafts, verified, offsets)
    last = count - 1
    commit_prefix(verified, last, token, pos, out)
    return last


class SpecStep:
    """One speculative step over ``target`` and ``drafter`` (see the module docstring),
    with ``chat.MultiTokenBackend.decode``'s contract: ``step(token, pos, out)`` feeds the
    anchor ``token`` at ``pos + 1``, writes ``[count, committed tokens ...]`` into ``out``
    (``(1 + tokens_per_step,)`` int64; entries past ``count`` are unused),
    the new anchor into ``token`` and advances ``pos`` by ``count``, on ``pos``'s device. No host
    sync. The first step builds the block's position offsets on ``pos``'s device, since
    ``TargetBlock`` names none, and later steps reuse them, so it refuses stream capture there:
    run it eagerly before capturing one, as ``capture_graph``'s warm-up does.
    ``compile_accept=True`` compiles greedy acceptance with a chunked vocabulary argmax.
    Positive temperatures require a sampling drafter, verified by rejection sampling or,
    where it returns no probabilities, by ``accept_drawn``."""

    def __init__(
        self,
        target: TargetBlock,
        drafter: DraftModel,
        *,
        compile_accept: bool = False,
    ):
        if target.tokens < 2 or drafter.num_drafts != target.tokens - 1:
            raise ValueError(
                f"a block of {target.tokens} tokens needs >= 2 tokens and {target.tokens - 1} "
                f"drafts, got {drafter.num_drafts}"
            )
        self.target, self.drafter = target, drafter
        self.tokens_per_step = target.tokens
        self.offsets: torch.Tensor | None = None
        self.split = compile_accept
        self.accept = (
            torch.compile(accept_drafts, fullgraph=True) if compile_accept else accept_drafts
        )

    def __call__(
        self,
        token: torch.Tensor,
        pos: torch.Tensor,
        out: torch.Tensor,
        sampling: Sampling = GREEDY,
    ) -> None:
        if self.offsets is None:
            refuse_capture(pos.device, "Run a speculative step eagerly before graph capture")
            self.offsets = torch.arange(1, self.tokens_per_step + 1, device=pos.device)
        offsets = self.offsets
        positions = pos.reshape(1) + offsets
        anchor_pos = positions[:1]
        if sampling.temperature > 0:
            if not isinstance(self.drafter, SamplingDrafter):
                raise ValueError("this speculative backend decodes greedily only (temperature 0)")
            drafts, q = self.drafter.sample(token, anchor_pos, sampling)
        else:
            drafts, q = self.drafter.propose(token, anchor_pos), None
        ids = torch.cat([token.reshape(1), drafts])
        logits, features = self.target(ids, anchor_pos)
        if q is not None:
            accept = sampling_region(accept_sampled, logits, sampling)
            accepted = accept(logits, drafts, q, token, pos, out, sampling)
        elif sampling.temperature > 0:
            accepted = accept_drawn(logits, drafts, token, pos, out, sampling)
        else:
            accepted = self.accept(
                drafts, token, pos, out, offsets, logits=logits, split=self.split
            )
        self.drafter.commit(features, positions, last=accepted)

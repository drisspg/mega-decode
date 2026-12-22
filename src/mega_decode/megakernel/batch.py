"""Experimental fixed-width decode over independent, address-stable cache slots."""

from abc import ABC, abstractmethod
from collections.abc import Iterator

import torch

from . import spec
from .device import capture_graph
from .sampling import Sampling, sample_logits, sampling_region


class UnsupportedBatch(ValueError):
    """The model or device can run solo, but not with this batch layout."""


class DecodeBatch[Slot](ABC):
    """Capture before prefill. Refill a slot by starting its next prompt at position zero."""

    max_width: int | None = None
    prefill_chunk: int | None = None
    # Can the graph consume the emitted anchor immediately after a solo history transfer?
    # Some drafters need prefill to rebuild state not in session_tensors (Inkling's f_rnn).
    decode_handoff = False

    @classmethod
    def check_width(cls, width: int) -> None:
        if type(width) is not int or width < 1:
            raise ValueError("expected a positive integer")
        if cls.max_width is not None and width > cls.max_width:
            raise ValueError(f"expected at most {cls.max_width} decode slots")

    slots: list[Slot]

    def __init__(
        self, device: torch.device, width: int, max_len: int, wider: "DecodeBatch | None"
    ):
        self.check_width(width)
        self.wider = wider
        if wider is None:
            self.tokens = torch.zeros(width, device=device, dtype=torch.int64)
            self.positions = torch.zeros(width, device=device, dtype=torch.int32)
        else:
            # Every graph in the chain must see the same live anchors and cache rows.
            if width >= len(wider.slots) or max_len != wider.slots[0].max_len:
                raise ValueError("shared slots need a wider batch at the same capacity")
            self.tokens = wider.tokens[:width]
            self.positions = wider.positions[:width]

    def step(self, sampling: Sampling) -> torch.Tensor | None:
        """Update every anchor and position. A verifier also returns its committed prefixes."""
        logits = self.project()
        if sampling.temperature > 0:
            tokens, _ = sample_logits(logits, sampling)
        else:
            tokens = logits.argmax(dim=1)
        self.tokens.copy_(tokens)
        self.positions.add_(1)

    def accept(
        self,
        logits: torch.Tensor,
        proposals: torch.Tensor,
        q: torch.Tensor | None,
        sampling: Sampling,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Commit one prefix per sequence. Return [count, tokens...] and last row indices.

        Logits have shape [slots, steps, vocab], proposals [slots, steps - 1].
        For rejection sampling, q holds the proposal distributions in the target vocabulary.
        """
        width, steps, _ = logits.shape
        out = self.tokens.new_empty(width, steps + 1)
        if q is not None:
            accept = sampling_region(spec.accept_sampled, logits, sampling)
            last = accept(logits, proposals, q, self.tokens, self.positions, out, sampling)
        elif sampling.temperature > 0:
            last = spec.accept_drawn(logits, proposals, self.tokens, self.positions, out, sampling)
        else:
            offsets = torch.arange(1, steps + 1, device=logits.device)
            last = spec.accept_drafts(
                proposals, self.tokens, self.positions, out, offsets, logits=logits
            )
        return out, last

    def capture(self, sampling: Sampling) -> None:
        def step():
            return self.step(sampling)

        self.reserve_steps(2)  # warm-up and capture
        self.graph, self.output = capture_graph(self.tokens.device, step, step)
        self.tokens.zero_()
        self.positions.zero_()

    @abstractmethod
    def session_tensors(self, index: int, length: int) -> Iterator[torch.Tensor]:
        """Prefix views in the solo server's order: target first, then optional draft state."""

    def live_tensors(self, index: int, length: int) -> Iterator[torch.Tensor]:
        """State required to continue without a new prefill."""
        return self.session_tensors(index, length)

    @abstractmethod
    def prefill(self, index: int, ids: list[int], start: int = 0) -> torch.Tensor:
        """Feed the suffix at start and return its final logits. Zero replaces the slot."""

    @abstractmethod
    def project(self) -> torch.Tensor:
        """Consume each slot's token at its own position and return one logits row per slot."""

    def readout(self) -> list[list[int]]:
        """One device readback, returning only the committed tokens in each slot."""
        if self.output is None:
            return self.tokens[:, None].tolist()
        return [row[1 : 1 + row[0]] for row in self.output.tolist()]

    def reserve_steps(self, steps: int) -> None:
        """Reserve launch generations for backends with bounded counters."""

    def advance(self, steps: int = 1) -> None:
        """Update tokens and positions in place. Caller keeps every row in bounds."""
        self.reserve_steps(steps)
        for _ in range(steps):
            self.graph.replay()

"""Experimental fixed-width greedy decode over independent, address-stable cache slots."""

from abc import ABC, abstractmethod
from collections.abc import Callable

import torch

from .device import capture_graph


class DecodeBatch[Slot](ABC):
    """Capture before prefill. Refill a slot by starting its next prompt at position zero."""

    def __init__(self, device: torch.device, width: int, build_slot: Callable[[], Slot]):
        if width not in (2, 4):
            raise ValueError("expected two or four decode slots")
        self.slots = [build_slot() for _ in range(width)]
        self.tokens = torch.zeros(width, device=device, dtype=torch.int64)
        self.positions = torch.zeros(width, device=device, dtype=torch.int32)

    def capture(self) -> None:
        def step():
            self.tokens.copy_(self.project().argmax(dim=1))
            self.positions.add_(1)

        self.reserve_steps(2)  # warm-up and capture
        self.graph, _ = capture_graph(self.tokens.device, step, step)
        self.tokens.zero_()
        self.positions.zero_()

    @abstractmethod
    def project(self) -> torch.Tensor:
        """Consume each slot's token at its own position and return one logits row per slot."""

    def reserve_steps(self, steps: int) -> None:
        """Reserve launch generations for backends with bounded counters."""

    def advance(self, steps: int = 1) -> None:
        """Update tokens and positions in place. Caller keeps every row in bounds."""
        self.reserve_steps(steps)
        for _ in range(steps):
            self.graph.replay()

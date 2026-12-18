"""Experimental fixed-width greedy decode. Only the vocabulary projection is batched.

Capture before prefill. Each row owns a separate virtual range and recurrent state.
To refill a row, start its next prompt at position zero; no other row moves.
"""

import torch
import torch.nn.functional as F

from mega_decode.megakernel.device import capture_graph
from mega_decode.megakernel.paging import paged_kv
from mega_decode.qwen4.ref import Qwen4Cache, Qwen4Weights
from mega_decode.qwen4.runner import Qwen4Megakernel


class DecodeBatch:
    def __init__(self, weights: Qwen4Weights, width: int, max_len: int):
        if width not in (2, 4):
            raise ValueError("expected two or four decode slots")
        device = weights.embed.device
        with paged_kv(device):
            self.slots = [
                Qwen4Megakernel(weights, Qwen4Cache.empty(weights.config, max_len, device=device))
                for _ in range(width)
            ]
        self.tokens = torch.zeros(width, device=device, dtype=torch.int64)
        self.positions = torch.zeros(width, device=device, dtype=torch.int32)

        def step():
            rows = [
                slot.head_input(token, pos)
                for slot, token, pos in zip(
                    self.slots, self.tokens.split(1), self.positions.split(1), strict=True
                )
            ]
            logits = F.linear(torch.stack(rows), weights.lm_head)
            self.tokens.copy_(logits.argmax(dim=1))
            self.positions.add_(1)

        self.reserve_steps(2)  # warm-up and capture
        self.graph, _ = capture_graph(device, step, step)
        self.tokens.zero_()
        self.positions.zero_()

    def reserve_steps(self, steps: int) -> None:
        for slot in self.slots:
            slot.epochs.reserve_steps(steps)

    def advance(self, steps: int = 1) -> None:
        """Consume each row's token and position in place. Caller keeps every row in bounds."""
        self.reserve_steps(steps)
        for _ in range(steps):
            self.graph.replay()

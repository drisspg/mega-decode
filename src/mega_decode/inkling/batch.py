"""Experimental greedy decode with private KV and convolution histories.

Only the final block residual, normalization and LM projection run across slots.
The visits reuse one decoder in stream order, never attending across sequences.
"""

import torch

from mega_decode.inkling.megakernel import InklingDecoder, InklingHeadMegakernel
from mega_decode.inkling.ref import InklingCache, InklingWeights
from mega_decode.megakernel import batch
from mega_decode.megakernel.launch import LaunchEpochs


class DecodeBatch(batch.DecodeBatch[InklingCache]):
    def __init__(self, weights: InklingWeights, width: int, max_len: int):
        config, device = weights.config, weights.embed.device

        def build_slot() -> InklingCache:
            return InklingCache.empty(config, max_len, device=device)

        super().__init__(device, width, build_slot)
        self.decoder = InklingDecoder(weights)
        self.head = InklingHeadMegakernel(weights, tokens=width)
        self.epochs = LaunchEpochs(
            self.decoder.token_runners.visit.launches.values(), width * config.num_visits
        )
        self.capture()

    def reserve_steps(self, steps: int) -> None:
        self.epochs.reserve_steps(steps)

    def project(self) -> torch.Tensor:
        for i, cache in enumerate(self.slots):
            blocks, h = self.decoder.head_inputs(
                self.decoder.token_runners,
                self.tokens[i : i + 1],
                self.positions[i : i + 1],
                cache,
            )
            if i == 0:
                rows = h.new_empty((len(blocks) + 1, len(self.slots), h.numel()))
            torch.cat([*blocks, h], out=rows[:, i])
        *blocks, h = rows.unbind()
        return self.head(blocks, h)

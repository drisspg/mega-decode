"""Experimental Glimmer decode with batched embeddings, norms and vocabulary projection."""

import torch
import torch.nn.functional as F

from mega_decode.glimmer import ref
from mega_decode.glimmer.runner import Target
from mega_decode.megakernel import batch


class DecodeBatch(batch.DecodeBatch[Target]):
    def __init__(self, weights: ref.Weights, width: int, max_len: int):
        device = weights.embed.device
        self.weights = weights

        def build_slot() -> Target:
            return Target(weights, ref.Cache.empty(weights.config, max_len, device=device))

        super().__init__(device, width, build_slot)
        self.capture()

    def project(self) -> torch.Tensor:
        w = self.weights
        x = ref.rms_norm(F.embedding(self.tokens, w.embed), w.config.rms_norm_eps)
        # Each layer stack updates just its own residual row in place.
        positions = self.positions.long().split(1)
        for slot, row, pos in zip(self.slots, x.split(1), positions, strict=True):
            slot.layers(row, pos)
        return ref.logits(w, x)

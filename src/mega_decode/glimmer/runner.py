"""One fixed-width target pass for both single-token decode and DFlash verification.

Linear caches let a rejected suffix be overwritten from the next anchor. The layer workspace is reused on the capture stream.
"""

import torch
import torch.nn.functional as F

from . import ref
from .layer import Layers


class Target:
    capturable = True

    def __init__(
        self, weights: ref.Weights, cache: ref.Cache, tokens: int = 1, taps: tuple[int, ...] = ()
    ):
        self.weights, self.cache = weights, cache
        self.tokens, self.taps = tokens, taps
        self.layers = Layers(weights.config, weights.layers, cache, tokens, taps)

    def kernels(self) -> list[tuple]:
        return self.layers.kernels()

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        logits, _ = self(token, pos)
        return logits[0]

    @torch.no_grad()
    def __call__(self, ids: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.weights
        c = w.config
        x = ref.rms_norm(F.embedding(ids, w.embed), c.rms_norm_eps)
        features = self.layers(x, pos.long())
        return ref.logits(w, x), features

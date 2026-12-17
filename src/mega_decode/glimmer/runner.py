"""One fixed-width target pass for both single-token decode and DFlash verification.

Linear caches let a rejected suffix be overwritten from the next anchor. The layer workspace is reused on the capture stream.
"""

import torch
import torch.nn.functional as F

from . import heads, ref
from .head_sm100 import VocabHead
from .layer import Layers
from .modelopt import NVFP4


class Target:
    capturable = True

    def __init__(
        self, weights: ref.Weights, cache: ref.Cache, tokens: int = 1, taps: tuple[int, ...] = ()
    ):
        self.weights, self.cache = weights, cache
        self.tokens, self.taps = tokens, taps
        self.layers = Layers(weights.config, weights.layers, cache, tokens, taps)
        self.fast_head = heads.supported(
            self.layers.op.fixed_tokens, tokens, weights.lm_head
        ) and bool(weights.config.final_logit_softcapping)
        self.vocab = (
            VocabHead(weights.lm_head, weights.config)
            if self.fast_head and isinstance(weights.lm_head, NVFP4)
            else None
        )

    def kernels(self) -> list[tuple]:
        return self.layers.kernels() + (self.vocab.kernels() if self.vocab is not None else [])

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        logits, _ = self(token, pos)
        return logits[0]

    @torch.no_grad()
    def __call__(
        self, ids: torch.Tensor, pos: torch.Tensor, *, greedy: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert not greedy or self.vocab is not None
        w = self.weights
        eps = w.config.rms_norm_eps
        if self.fast_head:
            embedding, rms_norm, softcap = heads.embedding, heads.rms_norm, heads.softcap
        else:
            embedding, rms_norm, softcap = F.embedding, ref.rms_norm, ref.softcap
        x = rms_norm(embedding(ids, w.embed), eps)
        features = self.layers(x, pos.long())
        x = rms_norm(x, eps, w.norm)
        if greedy:
            return self.vocab(x, greedy=True), features
        raw = self.vocab(x) if self.vocab is not None else ref.linear(x, w.lm_head)
        return softcap(raw, w.config.output_multiplier, w.config.final_logit_softcapping), features

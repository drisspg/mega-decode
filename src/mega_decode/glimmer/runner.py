"""One fixed-width target pass for both single-token decode and DFlash verification.

Linear caches let a rejected suffix be overwritten from the next anchor. The layer workspace is reused on the capture stream.
"""

import torch

from mega_decode.megakernel.sampling import GREEDY, Sampling
from mega_decode.megakernel.spec import SpecStep

from . import heads, modelopt, prefill, ref
from .block import BlockIO
from .dflash import DFlash
from .head_sm100 import GreedyHead, VocabHead
from .layer import Layers
from .modelopt import NVFP4


class Target:
    capturable = True

    def __init__(
        self,
        weights: ref.Weights,
        cache: ref.Cache,
        tokens: int = 1,
        taps: tuple[int, ...] = (),
        *,
        prefill_binding: prefill.Binding | None = None,
    ):
        self.weights, self.cache = weights, cache
        self.prefill_binding = prefill_binding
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

        self.greedy = GreedyHead(weights, self.vocab) if self.fast_head else None
        self.block = (
            BlockIO.bind(weights.embed, weights.norm, weights.config.rms_norm_eps, draft=False)
            if self.fast_head
            else None
        )

    def kernels(self) -> list[tuple]:
        calls = self.layers.kernels()
        for stage in (self.vocab, self.greedy, self.block, self.prefill_binding):
            if stage is not None:
                calls += stage.kernels()
        return calls

    def step(self, token: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        logits, _ = self(token, pos)
        return logits[0]

    @torch.no_grad()
    def hidden(self, ids: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.weights
        eps = w.config.rms_norm_eps
        if self.fast_head:
            embedding, rms_norm = heads.embedding, heads.rms_norm
        else:
            embedding, rms_norm = modelopt.embedding, ref.rms_norm
        x = rms_norm(embedding(ids, w.embed), eps)
        features = self.layers(x, pos.long())
        return rms_norm(x, eps, w.norm), features

    @torch.no_grad()
    def __call__(self, ids: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.weights
        x, features = self.hidden(ids, pos)
        raw = self.vocab(x) if self.vocab is not None else ref.linear(x, w.lm_head)
        softcap = heads.softcap if self.fast_head else ref.softcap
        return softcap(raw, w.config.output_multiplier, w.config.final_logit_softcapping), features


class GlimmerStep(SpecStep):
    """Full-width greedy verification merges the head's keys directly into the chat state."""

    target: Target
    drafter: DFlash

    @torch.no_grad()
    def __call__(
        self,
        token: torch.Tensor,
        pos: torch.Tensor,
        out: torch.Tensor,
        sampling: Sampling = GREEDY,
    ) -> None:
        assert pos.dtype == torch.int32, "GlimmerStep requires an int32 position"
        head = self.target.greedy
        if head is None or sampling.temperature > 0:
            return super().__call__(token, pos, out, sampling)
        block = self.target.block
        if block is not None and self.drafter.block is not None:
            drafts, positions = self.drafter.propose_block(token, pos)
            x = block.embed(token, drafts)
            features = self.target.layers(x, positions[:1])
            x = block.norm(x)
        else:
            positions = pos.reshape(1) + head.offsets
            drafts = self.drafter.propose(token, positions[:1])
            ids = torch.cat([token.reshape(1), drafts])
            x, features = self.target.hidden(ids, positions[:1])
        last = head(x, drafts, token, pos, out)
        self.drafter.commit(features, positions, last=last)

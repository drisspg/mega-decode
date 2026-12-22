"""One fixed-width target pass for both single-token decode and DFlash verification.

Linear caches let a rejected suffix be overwritten from the next anchor. The layer workspace is reused on the capture stream.
"""

import torch

from mega_decode.megakernel.sampling import GREEDY, Sampling, draw_rows
from mega_decode.megakernel.spec import SpecStep

from . import heads, modelopt, prefill, ref
from .block import BlockIO
from .commit_kv import CommitKV
from .dflash import DFlash, DraftHead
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
        tree: bool = False,
    ):
        self.weights, self.cache = weights, cache
        self.prefill_binding = prefill_binding
        self.tokens, self.taps = tokens, taps
        self.layers = Layers(weights.config, weights.layers, cache, tokens, taps, tree=tree)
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
    def hidden(
        self, ids: torch.Tensor, pos: torch.Tensor, *, _paths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.weights
        eps = w.config.rms_norm_eps
        if self.fast_head:
            embedding, rms_norm = heads.embedding, heads.rms_norm
        else:
            embedding, rms_norm = modelopt.embedding, ref.rms_norm
        x = rms_norm(embedding(ids, w.embed), eps)
        features = self.layers(x, pos.long(), _paths=_paths)
        return rms_norm(x, eps, w.norm), features

    @torch.no_grad()
    def __call__(
        self, ids: torch.Tensor, pos: torch.Tensor, *, _paths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Only GlimmerTreeStep supplies _paths, directly from DraftSelector.tree."""
        w = self.weights
        x, features = self.hidden(ids, pos, _paths=_paths)
        raw = self.vocab(x) if self.vocab is not None else ref.linear(x, w.lm_head)
        softcap = heads.softcap if self.fast_head else ref.softcap
        return softcap(raw, w.config.output_multiplier, w.config.final_logit_softcapping), features


class GlimmerStep(SpecStep):
    """Full-width greedy verification merges the head's keys directly into the chat state."""

    target: Target
    drafter: DFlash
    tree: "GlimmerTreeStep | None" = None

    @torch.no_grad()
    def __call__(
        self,
        token: torch.Tensor,
        pos: torch.Tensor,
        out: torch.Tensor,
        sampling: Sampling = GREEDY,
    ) -> None:
        assert pos.dtype == torch.int32, "GlimmerStep requires an int32 position"
        split = self.target.layers.split
        if self.tree is not None and self.tree.select(split):
            return self.tree(token, pos, out, sampling)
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


class GlimmerTreeStep:
    """Solo step sharing a chain's weights and linear caches.

    All 15 masks still denoise together. Only the selector, target attention
    and commit need to understand branches. Like GlimmerStep, reserve a full
    block and feed the previous bonus at pos + 1. Never run both concurrently.
    """

    tokens_per_step = 16

    def __init__(self, target: Target, drafter: DFlash):
        if (
            target.tokens != 16
            or drafter.num_drafts != 15
            or drafter.config.block_size != 16
            or drafter.context is None
            or target.cache.kv_format != "bf16"
        ):
            raise ValueError("Tree verification requires a 16-row DFlash commit and BF16 KV")
        self.drafter = drafter
        self.head = drafter.head or DraftHead(
            drafter.weights.candidate_selector, drafter.lm_head, drafter.vocab, (15,)
        )
        self.target = Target(target.weights, target.cache, 16, drafter.taps, tree=True)
        self.commit = CommitKV(drafter.weights, drafter.cache, 16, target=target.cache)
        self.offsets = torch.arange(1, 17, device=target.weights.embed.device)

    def kernels(self) -> list[tuple]:
        return [
            *self.target.layers.kernels(),
            self.head.selector.tree_kernel(),
            *self.commit.kernels(),
        ]

    def select(self, split: bool) -> bool:
        """Launch the target's split or unsplit stack from now on. False without that stack:
        GB10 splits only a chain's keys."""
        layers = self.target.layers
        if split and not layers.split_ops:
            return False
        layers.split = split
        return True

    @torch.no_grad()
    def __call__(
        self,
        token: torch.Tensor,
        pos: torch.Tensor,
        out: torch.Tensor,
        sampling: Sampling = GREEDY,
    ) -> None:
        positions = pos.reshape(1) + self.offsets
        start = positions[:1]
        h = self.drafter._hidden(token, start)
        drafts, paths = self.head.tree(h, token)
        ids = torch.cat((token.reshape(1), drafts))
        logits, features = self.target(ids, start, _paths=paths)
        # The tree is fixed before these draws, so following one independent target draw
        # per node samples exactly the target's distribution. No draft q is needed.
        if sampling.temperature > 0:
            verified = draw_rows(logits, sampling)
        else:
            verified = logits.argmax(-1)
        # Each feature projection is row-local. Keep physical node order
        # through both matmuls and redirect only the final KV stores.
        state = paths, drafts, verified, token, pos, out
        self.commit(self.drafter.context(features), positions, _tree=state)

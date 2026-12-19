"""Independent Glimmer sequences in one launch per target layer, with DFlash-2 support."""

from collections.abc import Iterator
from functools import partial

import torch

from mega_decode.glimmer import chat, modelopt, ref, serve
from mega_decode.glimmer.commit_kv import CommitKV
from mega_decode.glimmer.dflash import (
    DFlash,
    DraftHead,
    _rms_norm,
    denoise_blocks,
    prefill_context,
)
from mega_decode.glimmer.layer import (
    DraftLayers,
    LayerCapacityError,
    Layers,
    draft_fast_path,
    row_capacity,
)
from mega_decode.glimmer.layer_quant import UnsupportedRecipe
from mega_decode.glimmer.mlp import CommitContext
from mega_decode.megakernel import batch
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.formats import BF16
from mega_decode.megakernel.sampling import GREEDY, Sampling


def check_spec_width(width: int, block_size: int, sms: int) -> None:
    """A speculative batch fits a full block per slot in one target launch
    (``layer.row_capacity``), the widths its context commit is built for, even with a shorter
    verifier. The drafter itself has no such limit: past ``layer.draft_fast_path``'s slots it
    denoises in PyTorch."""
    slots = row_capacity(sms) // block_size
    if width > slots:
        raise LayerCapacityError(f"Glimmer DFlash supports at most {slots} slots on this device")


class DecodeBatch(batch.DecodeBatch[ref.Cache]):
    def __init__(
        self,
        weights: ref.Weights,
        width: int,
        max_len: int,
        *,
        sampling: Sampling = GREEDY,
        draft: DFlash | None = None,
        kv: str = BF16,
    ):
        """``kv`` is the target cache's storage (``ref.Cache.empty``)."""
        config, device = weights.config, weights.embed.device
        if draft is not None:
            try:
                check_spec_width(width, draft.config.block_size, hardware(device).sms)
            except LayerCapacityError as error:
                raise batch.UnsupportedBatch(str(error)) from error
        super().__init__(device, width)
        if weights.layers:
            q = weights.layers[0].q
            if isinstance(q, torch.Tensor) and q.ndim == 4:
                # Packed panels cannot alias the portable kernel's row-major matrices.
                # The packed kernel takes one position and one consecutive KV history.
                raise batch.UnsupportedBatch(
                    "Glimmer batches need row-major weights; use --verify-tokens below 16 "
                    "for BF16 on B200"
                )
        self.weights = weights
        self.prefill_chunk = chat.CHUNK
        steps, self.taps = 1, ()
        if draft is not None:
            steps, self.taps = draft.num_drafts + 1, draft.taps
        cache = ref.Cache.empty(config, max_len, device=device, sequences=width, kv=kv)
        self.slots = [cache.slot(i) for i in range(width)]
        try:
            self.layers = Layers(config, weights.layers, cache, width * steps, self.taps)
        except LayerCapacityError as error:
            if draft is not None:  # DFlash verifies every slot in one launch
                raise batch.UnsupportedBatch(str(error)) from error
            # Keep the original per-slot schedule beyond the projection or int32 KV limit.
            self.layers = None
            self.solo = [Layers(config, weights.layers, slot, 1) for slot in self.slots]
        self.drafter = None if draft is None else BatchDFlash(draft, width, max_len)
        self.capture(sampling)

    def session_tensors(self, index: int, length: int) -> Iterator[torch.Tensor]:
        draft = self.drafter.cache.slot(index) if self.drafter is not None else None
        return serve.session_views(self.slots[index], draft, length)

    def prefill(self, index: int, ids: list[int], start: int = 0) -> torch.Tensor:
        commit = None
        if self.drafter is not None:
            commit = partial(prefill_context, self.drafter.weights, self.drafter.cache.slot(index))
        return chat.prefill(
            self.weights,
            self.slots[index],
            ids,
            start,
            chunk_size=self.prefill_chunk,
            taps=self.taps,
            commit=commit,
        )

    def _target(self, ids: torch.Tensor) -> torch.Tensor:
        w = self.weights
        x = ref.rms_norm(modelopt.embedding(ids, w.embed), w.config.rms_norm_eps)
        if self.layers is not None:
            features = self.layers(x, self.positions)
            if self.drafter is not None:
                self.drafter.commit(features, self.positions)
        else:
            positions = self.positions.long().split(1)
            for layers, row, pos in zip(self.solo, x.split(1), positions, strict=True):
                layers(row, pos)
        return ref.logits(w, x)

    def project(self) -> torch.Tensor:
        if self.drafter is None:
            return self._target(self.tokens)
        logits, _, _ = self._verify(GREEDY)
        return logits[:, 0]

    def _verify(
        self, sampling: Sampling
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        proposals, q = self.drafter.propose(self.tokens, self.positions, sampling)
        ids = torch.cat((self.tokens[:, None], proposals), dim=1)
        logits = self._target(ids.flatten()).view(*ids.shape, -1)
        return logits, proposals, q

    def step(self, sampling: Sampling) -> torch.Tensor | None:
        if self.drafter is None:
            return super().step(sampling)
        logits, proposals, q = self._verify(sampling)
        out, _ = self.accept(logits, proposals, q, sampling)
        return out


class BatchDFlash:
    """Share only the assistant weights and constant inputs, not the solo cache or scratch."""

    def __init__(self, draft: DFlash, width: int, max_len: int):
        self.weights = draft.weights
        self.config = draft.config
        self.embed, self.lm_head = draft.embed, draft.lm_head
        config = self.config
        steps = draft.num_drafts + 1
        if not steps <= max_len <= config.max_position_embeddings:
            raise ValueError(
                f"DFlash requires max_len in {steps} .. {config.max_position_embeddings}"
            )
        device = self.embed.device
        self.offsets = draft.offsets[:steps]
        self.block_offsets = draft.offsets
        self.masks = draft.masks.expand(width, -1)
        capacity = max_len + config.block_size - steps
        self.cache = ref.Cache.empty(config, capacity, device=device, sequences=width)
        self.slot_bases = (torch.arange(width, device=device, dtype=torch.long) * capacity)[
            :, None
        ]
        self.context = self.kv = None
        if draft.kv is not None:
            self.context = CommitContext(self.weights, steps, sequences=width)
            self.kv = CommitKV(self.weights, self.cache, steps)
        self.layers = None
        if draft_fast_path(config, self.cache):
            # Weights the layer kernel cannot bind denoise in PyTorch, as other shapes do.
            try:
                self.layers = DraftLayers(self.weights, self.cache)
            except UnsupportedRecipe:
                pass
        self.head = None
        if draft.head is not None:
            self.head = DraftHead(
                self.weights.candidate_selector, self.lm_head, draft.vocab, (width, steps - 1)
            )

    def _denoise(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if self.layers is not None:
            return self.layers(x, positions)
        return denoise_blocks(
            self.weights, self.cache, x, positions, self.block_offsets, self.slot_bases
        )

    @torch.no_grad()
    def _hidden(self, anchors: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Denoise each slot's [anchor, mask, ...] and normalize its draft rows."""
        # Even a two-token verifier needs the entire bidirectional noise block.
        ids = torch.cat((anchors[:, None], self.masks), dim=1)
        x = self._denoise(modelopt.embedding(ids.flatten(), self.embed), positions)
        masks = x.view(*ids.shape, -1)[:, 1 : len(self.offsets)]
        return _rms_norm(masks, self.weights.norm, self.config.rms_norm_eps)

    @torch.no_grad()
    def propose(
        self, anchors: torch.Tensor, positions: torch.Tensor, sampling: Sampling
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return drafts and, for sampling, ``q``, which the ``DraftHead`` overwrites in the
        next call."""
        hidden = self._hidden(anchors, positions)
        if self.head is None:
            raw = ref.linear(hidden.flatten(0, 1), self.lm_head).view(*hidden.shape[:2], -1)
            if sampling.temperature > 0:
                return self.weights.candidate_selector.sample(hidden, raw, anchors, sampling)
            return self.weights.candidate_selector.propose(hidden, raw, anchors), None
        if sampling.temperature > 0:
            return self.head.sample(hidden, anchors, sampling)
        return self.head.propose(hidden, anchors), None

    def commit(self, features: torch.Tensor, start: torch.Tensor) -> None:
        # Write the whole verifier block before acceptance advances each anchor. The
        # next denoise overwrites rejected rows before its attention reads any of them.
        positions = start[:, None].long() + self.offsets
        if self.kv is None:
            for i, rows in enumerate(features.split(len(self.offsets))):
                prefill_context(self.weights, self.cache.slot(i), rows, positions[i])
            return
        self.kv(self.context(features), positions.flatten())

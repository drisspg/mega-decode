"""Independent Glimmer sequences in one launch per target or DFlash noise layer."""

from collections.abc import Iterator
from functools import partial

import torch
import torch.nn.functional as F

from mega_decode.glimmer import chat, ref, serve
from mega_decode.glimmer.commit_kv import CommitKV
from mega_decode.glimmer.dflash import DFlash, prefill_context
from mega_decode.glimmer.layer import LayerCapacityError, Layers, row_capacity
from mega_decode.glimmer.mlp import CommitContext
from mega_decode.megakernel import batch
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.sampling import GREEDY, Sampling, sample_logits


def check_spec_width(width: int, block_size: int, sms: int) -> None:
    """Denoising always projects a full block, even with a shorter verifier."""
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
    ):
        config, device = weights.config, weights.embed.device
        if draft is not None:
            try:
                check_spec_width(width, draft.model.config.block_size, hardware(device).sms)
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
        self.drafter = None
        steps, self.taps = 1, ()
        if draft is not None:
            self.drafter = BatchDFlash(draft, width, max_len)
            steps, self.taps = len(self.drafter.offsets), draft.taps
        cache = ref.Cache.empty(config, max_len, device=device, sequences=width)
        self.slots = [cache.slot(i) for i in range(width)]
        try:
            self.layers = Layers(config, weights.layers, cache, width * steps, self.taps)
        except LayerCapacityError:
            if draft is not None:
                raise
            # Keep the original per-slot schedule beyond the projection or int32 KV limit.
            self.layers = None
            self.solo = [Layers(config, weights.layers, slot, 1) for slot in self.slots]
        self.capture(sampling)

    def session_tensors(self, index: int, length: int) -> Iterator[torch.Tensor]:
        draft = self.drafter.cache.slot(index) if self.drafter is not None else None
        return serve.session_views(self.slots[index], draft, length)

    def prefill(self, index: int, ids: list[int], start: int = 0) -> torch.Tensor:
        commit = None
        if self.drafter is not None:
            commit = partial(prefill_context, self.drafter.model, self.drafter.cache.slot(index))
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
        x = ref.rms_norm(F.embedding(ids, w.embed), w.config.rms_norm_eps)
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
        self.model = draft.model
        self.embed, self.lm_head = draft.embed, draft.lm_head
        config = self.model.config
        steps = draft.num_drafts + 1
        if not steps <= max_len <= config.max_position_embeddings:
            raise ValueError(
                f"DFlash requires max_len in {steps} .. {config.max_position_embeddings}"
            )
        self.offsets = draft.offsets[:steps]
        self.masks = draft.masks.expand(width, -1)
        capacity = max_len + config.block_size - steps
        self.cache = ref.Cache.empty(config, capacity, device=self.embed.device, sequences=width)
        self.layers = Layers(config, self.model.layers, self.cache, width * config.block_size)
        self.context = CommitContext(self.model.encoder, steps, sequences=width)
        self.kv = CommitKV(self.model, self.cache, steps)

    @torch.no_grad()
    def propose(
        self, anchors: torch.Tensor, positions: torch.Tensor, sampling: Sampling
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Even a two-token verifier needs the entire bidirectional noise block.
        ids = torch.cat((anchors[:, None], self.masks), dim=1)
        x = F.embedding(ids.flatten(), self.embed)
        self.layers(x, positions)
        masks = x.view(*ids.shape, -1)[:, 1 : len(self.offsets)]
        hidden = self.model.norm(masks).flatten(0, 1)
        logits = ref.linear(hidden, self.lm_head).float().view(*masks.shape[:2], -1)
        if sampling.temperature > 0:
            return sample_logits(logits, sampling)
        return logits.argmax(-1), None

    def commit(self, features: torch.Tensor, start: torch.Tensor) -> None:
        # Write the whole verifier block before acceptance advances each anchor. The
        # next denoise overwrites rejected rows before its attention reads any of them.
        positions = start[:, None] + self.offsets
        self.kv(self.context(features), positions.flatten())

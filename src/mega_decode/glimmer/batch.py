"""Independent Glimmer sequences in one launch per target layer, with DFlash-2 support."""

from collections.abc import Iterator

import torch

from mega_decode.glimmer import chat, head_sm100, heads, modelopt, prefill, ref, serve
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
    b200_block,
    draft_fast_path,
    row_capacity,
)
from mega_decode.glimmer.layer_quant import UnsupportedRecipe
from mega_decode.glimmer.mlp import CommitContext
from mega_decode.megakernel import batch
from mega_decode.megakernel.chat import compile_kernels
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.dynamic import mark_append_only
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
    # The transferred K/V is the entire state. Prefilling the anchor alone would round
    # its K/V differently from the block verifier and can change later greedy tokens.
    decode_handoff = True

    def __init__(
        self,
        weights: ref.Weights,
        width: int,
        max_len: int,
        *,
        sampling: Sampling = GREEDY,
        draft: DFlash | None = None,
        kv: str = BF16,
        wider: "DecodeBatch | None" = None,
    ):
        """``kv`` is the target cache's storage (``ref.Cache.empty``)."""
        config, device = weights.config, weights.embed.device
        if draft is not None:
            try:
                check_spec_width(width, draft.config.block_size, hardware(device).sms)
            except LayerCapacityError as error:
                raise batch.UnsupportedBatch(str(error)) from error
        super().__init__(device, width, max_len, wider)
        steps, self.taps = (draft.num_drafts + 1, draft.taps) if draft is not None else (1, ())
        if weights.packed and (
            kv != BF16 or not b200_block(config, steps, device, sequences=width)
        ):
            raise batch.UnsupportedBatch(
                "Packed Glimmer BF16 needs BF16 KV, a draft with 16 verify tokens and 1..4 slots "
                "on B200-class GPUs. NVFP4 KV needs Meta NVFP4 weights. Use --verify-tokens 8 "
                "for the portable row-major kernel."
            )
        self.weights = weights
        if wider is None:
            cache = ref.Cache.empty(config, max_len, device=device, sequences=width, kv=kv)
            mark_append_only(serve.session_views(cache, None, max_len))
        else:
            if (draft is None) != (wider.drafter is None) or kv != wider.cache.kv_format:
                raise ValueError("shared Glimmer slots require the same draft mode and KV format")
            cache = wider.cache.slot(slice(width))
        self.cache = cache
        self.slots = (
            wider.slots[:width] if wider is not None else [cache.slot(i) for i in range(width)]
        )
        try:
            self.layers = Layers(config, weights.layers, cache, width * steps, self.taps)
        except LayerCapacityError as error:
            if draft is not None:  # DFlash verifies every slot in one launch
                raise batch.UnsupportedBatch(str(error)) from error
            # Keep the original per-slot schedule beyond the projection or int32 KV limit.
            self.layers = None
            self.solo = [Layers(config, weights.layers, slot, 1) for slot in self.slots]
        self.drafter = None
        if draft is not None:
            shared = wider.drafter if wider is not None else None
            self.drafter = BatchDFlash(draft, width, max_len, shared)
        if wider is not None:
            self.prefill_binding = wider.prefill_binding
        else:
            self.prefill_binding = prefill.for_serving(
                weights, draft.weights if draft else None, kv=kv
            )
        if self.prefill_binding.weights is not weights or self.prefill_binding.draft is not (
            draft.weights if draft else None
        ):
            raise ValueError("shared Glimmer prefill requires the same target and draft weights")
        # Yield more often on the Spark NVFP4 prefill path without shrinking graph capacity.
        if self.prefill_binding.encoder is not None:
            self.prefill_chunk = 512
        self.vocab = self.greedy = None
        if (
            self.layers is not None
            and isinstance(weights.lm_head, modelopt.NVFP4)
            and config.final_logit_softcapping
            and heads.supported(
                self.layers.op.fixed_tokens, width * steps, weights.lm_head, slots=width
            )
        ):
            self.vocab = head_sm100.VocabHead(weights.lm_head, config, slots=width)
            self.greedy = head_sm100.GreedyHead(weights, self.vocab)
        compile_kernels(self.kernels())
        if wider is not None:
            self.prefill_slots = wider.prefill_slots[:width]
        else:
            self.prefill_slots = [
                self.prefill_binding.capture(
                    slot,
                    self.drafter.cache.slot(i) if self.drafter is not None else None,
                    chunk_size=chat.CHUNK,
                )
                for i, slot in enumerate(self.slots)
            ]
        self.capture(sampling)

    def kernels(self) -> list[tuple]:
        """All target and drafter compilations for this slot count, in either sampling mode."""
        target = self.layers if self.layers is not None else self.solo[0]
        calls = target.kernels()
        for stage in (self.vocab, self.greedy, self.drafter, self.prefill_binding):
            if stage is not None:
                calls.extend(stage.kernels())
        return list(dict.fromkeys(calls))

    def session_tensors(self, index: int, length: int) -> Iterator[torch.Tensor]:
        draft = self.drafter.cache.slot(index) if self.drafter is not None else None
        return serve.session_views(self.slots[index], draft, length)

    def prefill(self, index: int, ids: list[int], start: int = 0) -> torch.Tensor:
        slot = self.prefill_slots[index]
        draft = self.drafter.cache.slot(index) if self.drafter is not None else None
        return slot.prefill(self.slots[index], ids, start, draft_cache=draft)

    def _hidden(self, ids: torch.Tensor) -> torch.Tensor:
        w = self.weights
        rms_norm = heads.rms_norm if self.vocab is not None else ref.rms_norm
        x = rms_norm(modelopt.embedding(ids, w.embed), w.config.rms_norm_eps)
        if self.layers is not None:
            features = self.layers(x, self.positions)
            if self.drafter is not None:
                self.drafter.commit(features, self.positions)
        else:
            positions = self.positions.long().split(1)
            for layers, row, pos in zip(self.solo, x.split(1), positions, strict=True):
                layers(row, pos)
        return rms_norm(x, w.config.rms_norm_eps, w.norm) if self.vocab is not None else x

    def _target(self, ids: torch.Tensor) -> torch.Tensor:
        w = self.weights
        x = self._hidden(ids)
        if self.vocab is None:
            return ref.logits(w, x)
        return heads.softcap(
            self.vocab(x), w.config.output_multiplier, w.config.final_logit_softcapping
        )

    def project(self) -> torch.Tensor:
        if self.drafter is None:
            return self._target(self.tokens)
        logits, _, _ = self._verify(GREEDY)
        return logits[:, 0]

    def _propose(
        self, sampling: Sampling
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        proposals, q = self.drafter.propose(self.tokens, self.positions, sampling)
        ids = torch.cat((self.tokens[:, None], proposals), dim=1)
        return ids, proposals, q

    def _verify(
        self, sampling: Sampling
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        ids, proposals, q = self._propose(sampling)
        logits = self._target(ids.flatten()).view(*ids.shape, -1)
        return logits, proposals, q

    def step(self, sampling: Sampling) -> torch.Tensor | None:
        if self.drafter is None:
            return super().step(sampling)
        if self.greedy is not None and sampling.temperature == 0:
            ids, proposals, _ = self._propose(sampling)
            out = self.tokens.new_empty(len(ids), ids.shape[1] + 1)
            self.greedy(self._hidden(ids.flatten()), proposals, self.tokens, self.positions, out)
            return out
        out, _ = self.accept(*self._verify(sampling), sampling)
        return out


class BatchDFlash:
    """Share only the assistant weights and constant inputs, not the solo cache or scratch."""

    def __init__(
        self, draft: DFlash, width: int, max_len: int, wider: "BatchDFlash | None" = None
    ):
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
        self.cache = (
            ref.Cache.empty(config, capacity, device=device, sequences=width)
            if wider is None
            else wider.cache.slot(slice(width))
        )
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

    def kernels(self) -> list[tuple]:
        calls = []
        for stage in (self.context, self.kv, self.layers, self.head):
            if stage is not None:
                calls.extend(stage.kernels())
        return calls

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

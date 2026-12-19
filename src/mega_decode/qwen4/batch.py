"""One fused block for independent decode rows or two-step verification per slot."""

from collections.abc import Iterator

import torch

from mega_decode.megakernel import batch
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.dynamic import mark_append_only
from mega_decode.megakernel.launch import LaunchEpochs
from mega_decode.megakernel.sampling import GREEDY, Sampling, sample_logits
from mega_decode.qwen4 import mtp, prefill, serve
from mega_decode.qwen4.block import BlockTarget, block_logits
from mega_decode.qwen4.geometry import check_verify_tokens
from mega_decode.qwen4.mtp_kernel import MTPMegakernel
from mega_decode.qwen4.mtp_repair import MTPRepair
from mega_decode.qwen4.ref import Qwen4Cache, Qwen4Weights


class DecodeBatch(batch.DecodeBatch[Qwen4Cache]):
    """MMA reductions can change greedy tokens relative to solo GEMV."""

    check_width = staticmethod(check_verify_tokens)

    def __init__(
        self,
        weights: Qwen4Weights,
        width: int,
        max_len: int,
        *,
        sampling: Sampling = GREEDY,
        draft: MTPMegakernel | None = None,
        wider: "DecodeBatch | None" = None,
    ):
        device = weights.embed.device
        super().__init__(device, width, max_len, wider)
        steps = 2 if draft is not None else 1
        self.prefill_chunk = prefill.SPARK_CHUNK if hardware(device).gb10 else prefill.CHUNK
        if wider is None:
            cache = Qwen4Cache.empty(weights.config, max_len, device=device, sequences=width)
            mark_append_only((cache.k, cache.v))
        else:
            # Validate the original contiguous stack, not an intermediate slice.
            cache = wider.storage
        self.storage = cache
        self.target = BlockTarget(weights, cache, width * steps, sequences=width)
        self.slots = [self.target.cache.slot(i) for i in range(width)]
        self.epochs = LaunchEpochs(
            (), 1, generations=self.target.generations, scratch=self.target.epoch_scratch()
        )
        self.drafter = None
        if draft is not None:
            shared = wider.drafter if wider is not None else None
            self.drafter = BatchMTP(draft, self.target.cache.tokens, shared)
        self.capture(sampling)

    def reserve_steps(self, steps: int) -> None:
        self.epochs.reserve_steps(steps)
        if self.drafter is not None:
            self.drafter.epochs.reserve_steps(steps)

    def prefill_context(self, index: int) -> mtp.MTPDrafter | None:
        return self.drafter.contexts[index] if self.drafter is not None else None

    def session_tensors(self, index: int, length: int) -> Iterator[torch.Tensor]:
        return serve.session_views(self.slots[index], self.prefill_context(index), length)

    def prefill(self, index: int, ids: list[int], start: int = 0) -> torch.Tensor:
        from .chat import Reference

        prompt = Reference(self.target.weights, self.slots[index])
        prompt.prefill_context = self.prefill_context(index)
        return prompt.batched_prefill(ids, start)

    def project(self) -> torch.Tensor:
        logits, self.features = self.target(self.tokens, self.positions)
        return logits

    def step(self, sampling: Sampling) -> torch.Tensor | None:
        if self.drafter is None:
            return super().step(sampling)
        # The first draft consumes the predecessor feature. Idle rows are reset to zero
        # by the scheduler and must never address MTP position -1.
        start = self.positions.clamp_min(1)
        proposals, q = self.drafter.propose(self.tokens, start, sampling)
        ids = torch.cat((self.tokens[:, None], proposals), dim=1)
        logits, self.features = self.target(ids.flatten(), start)
        logits = logits.view(*ids.shape, -1)
        out, _ = self.accept(logits, proposals, q, sampling)
        positions = start[:, None] + self.target.offsets
        for repair, features, pos in zip(
            self.drafter.repairs, self.features.split(self.target.steps), positions, strict=True
        ):
            repair(features, pos)
        return out


class BatchMTP:
    """One draft per sequence. Each verified pair repairs only its own rewindable KV."""

    def __init__(
        self, draft: MTPMegakernel, tokens: torch.Tensor, shared: "BatchMTP | None" = None
    ):
        weights = draft.context.weights
        width, capacity = tokens.shape
        decoder, device = weights.decoder, tokens.device
        self.weights = weights
        if shared is None:
            cache = Qwen4Cache.empty(decoder.config, capacity, sequences=width, device=device)
            self.contexts = [
                mtp.MTPDrafter(weights, tokens[i], 1, cache=cache.slot(i)) for i in range(width)
            ]
            self.repairs = [MTPRepair(ctx) for ctx in self.contexts]
        else:
            # Promotion needs the feature rings as well as the draft KV prefix.
            cache = shared.storage
            self.contexts = shared.contexts[:width]
            self.repairs = shared.repairs[:width]
        self.storage = cache
        self.layer = BlockTarget(decoder, cache, width, sequences=width)
        self.epochs = LaunchEpochs(
            (), 1, generations=self.layer.generations, scratch=self.layer.epoch_scratch()
        )
        self.token_ids, self.head = draft.token_ids, draft.head_weight

    def propose(
        self, anchors: torch.Tensor, start: torch.Tensor, sampling: Sampling
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        pos = start - 1
        features = torch.cat(
            [
                ctx.features.index_select(0, index % ctx.features.size(0))
                for ctx, index in zip(self.contexts, pos.split(1), strict=True)
            ]
        )
        h = mtp.fuse_inputs(self.weights, features, anchors)
        h = self.layer.layers(h, pos, pos)
        logits = block_logits(self.weights.decoder, h, head=self.head)
        q = None
        if sampling.temperature > 0:
            draw, q = sample_logits(logits, sampling)
            if self.token_ids is not None:
                q = q.new_zeros(len(draw), self.weights.decoder.config.vocab_size).index_copy_(
                    1, self.token_ids, q
                )
            q = q[:, None, :]
        else:
            draw = logits.argmax(dim=-1)
        if self.token_ids is not None:
            draw = self.token_ids.index_select(0, draw)
        return draw[:, None], q

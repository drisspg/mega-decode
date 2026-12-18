"""Independent causal blocks sharing each visit's projections and routed expert union.

Each visit covers up to four sequences and eight total rows, subject to grid and shared
memory limits. Otherwise verify one slot at a time in stream order. Target-only fallback
still shares the LM projection. Adjacent DSpark slots share a backbone launch. The
sampled Markov head projects all slots at once, with independent recurrent histories.
"""

import torch

from mega_decode.inkling import dspark, prefill, quant, ref
from mega_decode.inkling.chat import MegakernelSpec
from mega_decode.inkling.draft import DSparkMegakernel, PairedBackbone
from mega_decode.inkling.megakernel import InklingDecoder, InklingHeadMegakernel
from mega_decode.inkling.multi_kernel import UnsupportedMultiVisit
from mega_decode.inkling.ref import InklingCache, InklingWeights
from mega_decode.inkling.spec import DecoderTargetBlock
from mega_decode.megakernel import batch
from mega_decode.megakernel.constants import MMA_N
from mega_decode.megakernel.launch import LaunchEpochs
from mega_decode.megakernel.ring import InsufficientSharedMemory
from mega_decode.megakernel.sampling import GREEDY, Sampling


class DecodeBatch(batch.DecodeBatch[InklingCache]):
    max_width = MMA_N
    prefill_chunk = prefill.CHUNK

    def __init__(
        self,
        weights: InklingWeights,
        width: int,
        max_len: int,
        *,
        sampling: Sampling = GREEDY,
        draft: DSparkMegakernel | None = None,
        prompt: MegakernelSpec | None = None,
        wider: "DecodeBatch | None" = None,
        verify_tokens: int | None = None,
    ):
        config, device = weights.config, weights.embed.device
        super().__init__(device, width)
        self.prompt = prompt
        if wider is None:
            self.cache = InklingCache.empty(config, max_len, device=device, sequences=width)
        else:
            if width > len(wider.slots) or max_len != wider.cache.max_len:
                raise ValueError(
                    "shared Inkling slots must fit the wider cache at the same capacity"
                )
            self.wider = wider
            self.tokens = wider.tokens[:width]
            self.positions = wider.positions[:width]
            # Each visit owns contiguous groups of heads and convolution rows.
            self.cache = InklingCache(
                *(
                    t[:, : width * (t.shape[1] // len(wider.slots))]
                    for t in vars(wider.cache).values()
                )
            )
        self.slots = self.cache.slots()
        self.drafters: list[DSparkMegakernel] = []
        self.pairs: list[PairedBackbone] = []
        steps = 1
        if draft is not None:
            steps = draft.num_drafts + 1 if verify_tokens is None else verify_tokens
            if draft.config.target_visits[-1] != config.num_visits:
                raise ValueError("DSpark's last feature must be the target's final norm")
            capacity = max_len + draft.config.block_size
            # Share KV and the committed Markov context across promotion, never launch
            # scratch or epochs. The two graphs can verify different prefix lengths.
            shared = wider if wider is not None and wider.drafters else None
            for i in range(width // 2):
                if shared is not None and i >= len(shared.pairs):
                    break
                cache = shared.pairs[i].cache if shared is not None else None
                try:
                    pair = PairedBackbone(draft, capacity, steps - 1, cache=cache)
                except InsufficientSharedMemory:
                    break
                self.pairs.append(pair)
                self.drafters.extend(pair.slots)
            for i in range(len(self.drafters), width):
                slot = None
                if shared is not None:
                    slot = shared.drafters[i].cache, torch.empty_like(draft.hidden)
                self.drafters.append(draft.fork(capacity, num_drafts=steps - 1, _slot=slot))
            if shared is not None:
                for i, d in enumerate(self.drafters):
                    d.f_rnn = shared.drafters[i].f_rnn
        elif wider is not None and wider.drafters:
            raise ValueError("a target-only graph cannot promote to live speculative histories")

        def decoder(sequences: int) -> InklingDecoder:
            if draft is None:
                return InklingDecoder(weights, sequences=sequences)
            return InklingDecoder(
                weights, steps, sequences=sequences, feature_visits=draft.config.target_visits[:-1]
            )

        sequences = width if width <= 4 and width * steps <= MMA_N else 1
        try:
            self.decoder = decoder(sequences)
        except (UnsupportedMultiVisit, InsufficientSharedMemory):
            self.decoder = decoder(1)
        runners = self.decoder.token_runners
        self.head = (
            runners.head
            if runners.visit.sequences == width
            else InklingHeadMegakernel(weights, tokens=width)
        )
        launches = list(runners.visit.launches.values())
        if draft is not None:
            launches.extend(self.decoder.block_runners.visit.launches.values())
            for d in self.drafters:
                launches.extend((d.ctx, d.head))
            launches.extend(pair.launch for pair in self.pairs)
            launches.extend(d.backbone for d in self.drafters[2 * len(self.pairs) :])
        self.epochs = LaunchEpochs(launches, width // runners.visit.sequences * config.num_visits)
        self.capture(sampling)

    def reserve_steps(self, steps: int) -> None:
        self.epochs.reserve_steps(steps)

    def import_solo(self, index: int, length: int) -> int:
        """Copy the committed prefix; the caller then prefills the last emitted token.

        The single in-flight solo replay writes at most SYNC_EVERY rows past the
        prefix. InklingChatModel checks that the predecessor convolution rows
        survive that overrun. Refeeding the anchor replaces DSpark's f_rnn.
        """
        if self.prompt is None:
            return 0
        source, slot = self.prompt.cache, self.slots[index]
        slot.k[:, :, :length].copy_(source.k[:, :, :length])
        slot.v[:, :, :length].copy_(source.v[:, :, :length])
        slot.conv_k.copy_(source.conv_k)
        slot.conv_v.copy_(source.conv_v)
        slot.conv_attn.copy_(source.conv_attn)
        slot.conv_mlp.copy_(source.conv_mlp)
        if self.drafters:
            draft = self.drafters[index].cache
            context = self.prompt.drafter.cache
            draft.k[:, :, :length].copy_(context.k[:, :, :length])
            draft.v[:, :, :length].copy_(context.v[:, :, :length])
        return length

    @torch.no_grad()
    def prefill(self, index: int, ids: list[int], start: int = 0) -> torch.Tensor:
        weights, cache = self.decoder.weights, self.slots[index]
        if not ids or start < 0 or start + len(ids) > cache.max_len:
            raise ValueError("expected a nonempty Inkling prompt suffix within the cache")
        draft = self.drafters[index] if self.drafters else None
        if draft is not None:
            self.reserve_steps(len(ids))
        if self.prompt is not None and (
            not self.prompt.parallel_prefill or len(ids) < prefill.MIN_PREFILL
        ):
            # Prefill and decode share one stream. Reuse the already warm solo
            # verifier and its launch epochs, but write only this slot's state.
            target = DecoderTargetBlock(self.prompt.target.decoder, cache)
            if start + len(ids) + (-len(ids) % target.tokens) <= cache.max_len:
                self.prompt.reserve_steps(len(ids))
                return target.prefill(ids, start, draft)
        kernels = quant.QUANTIZED
        if isinstance(weights.layers[0].w13, quant.QuantExperts):
            kernels = prefill.PARALLEL if len(ids) >= prefill.MIN_PREFILL else prefill.ROUTED
        for tokens in self.tokens.new_tensor(ids).split(self.prefill_chunk):
            if draft is not None:
                logits, features = dspark.target_forward(
                    weights, tokens, start, cache, draft.config.target_visits, False, kernels
                )
                draft.commit_rows(features, start)
            else:
                logits = ref.forward_tokens(weights, tokens, start, cache, kernels=kernels)
            start += len(tokens)
        return logits

    def project(self) -> torch.Tensor:
        if self.decoder.token_runners.visit.sequences == len(self.slots):
            return self.decoder(self.tokens, self.positions, self.cache).view(len(self.slots), -1)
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
        return self.head(blocks, h).view(len(self.slots), -1)

    def step(self, sampling: Sampling) -> torch.Tensor | None:
        if not self.drafters:
            return super().step(sampling)
        # Snapshot before accept advances the anchors. DSpark's ABI takes int64 positions.
        starts = self.positions.long()
        for i, pair in enumerate(self.pairs):
            rows = slice(2 * i, 2 * i + 2)
            pair(self.tokens[rows], starts[rows])
        for i in range(2 * len(self.pairs), len(self.drafters)):
            self.drafters[i].block_states(self.tokens[i], starts[i])
        q = None
        if sampling.temperature > 0:
            d = self.drafters[0]
            hidden = torch.stack([slot.hidden[: d.num_drafts] for slot in self.drafters])
            context = torch.stack([slot.f_rnn for slot in self.drafters])
            drafts, conditionals = dspark.markov_proposal(
                d.weights, context, hidden, self.tokens, sampling
            )
            q = torch.stack(conditionals, dim=1)
        else:
            drafts = torch.stack([d.markov(self.tokens[i]) for i, d in enumerate(self.drafters)])
        tokens = torch.cat((self.tokens[:, None], drafts), dim=1)
        logits, features = self._verify(tokens)
        out, last = self.accept(logits, drafts, q, sampling)
        for i, draft in enumerate(self.drafters):
            draft.commit(features[i], starts[i : i + 1], last[i])
        return out

    def _verify(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep both the logits and the DSpark features in (slot, token) order."""
        if self.decoder.block_runners.visit.sequences == len(self.slots):
            logits, features = self.decoder.decode_block(
                tokens, self.positions, self.cache, features=True
            )
            return logits.view(*tokens.shape, -1), features.unflatten(0, tokens.shape)
        # Each call overwrites the decoder's logits and feature buffers.
        for i, cache in enumerate(self.slots):
            scores, taps = self.decoder.decode_block(
                tokens[i], self.positions[i], cache, features=True
            )
            if i == 0:
                logits = scores.new_empty(len(self.slots), *scores.shape)
                features = taps.new_empty(len(self.slots), *taps.shape)
            logits[i].copy_(scores)
            features[i].copy_(taps)
        return logits, features

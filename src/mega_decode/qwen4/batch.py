"""Independent attention histories, shared row-parallel expert and vocabulary projections."""

import torch
import torch.nn.functional as F

from mega_decode.megakernel import batch
from mega_decode.megakernel.launch import LaunchEpochs
from mega_decode.qwen4.ref import Qwen4Cache, Qwen4Weights
from mega_decode.qwen4.runner import Qwen4Megakernel
from mega_decode.qwen4.tma_mlp import BlockMlpHalf


class DecodeBatch(batch.DecodeBatch[Qwen4Megakernel]):
    """The verification MLP supports at most 32 slot/expert pairs per layer.

    Its MMA reductions can change greedy tokens relative to solo GEMV.
    """

    def __init__(self, weights: Qwen4Weights, width: int, max_len: int):
        c, device = weights.config, weights.embed.device
        self.weights = weights

        def build_slot():
            return Qwen4Megakernel(weights, Qwen4Cache.empty(c, max_len, device=device))

        super().__init__(device, width, build_slot)
        self.mlp = BlockMlpHalf(c, width, device=device, fp8=weights.fp8)
        self.epochs = LaunchEpochs((), c.num_layers, scratch=(*self.mlp.scratch, self.mlp.state))
        self.h = weights.embed.new_empty((width, c.hc_size))
        self.other = torch.empty_like(self.h)
        self.capture()

    def reserve_steps(self, steps: int) -> None:
        self.epochs.reserve_steps(steps)
        for slot in self.slots:
            slot.epochs.reserve_steps(steps)

    def project(self) -> torch.Tensor:
        w = self.weights
        h, other = self.h, self.other
        positions = self.positions.split(1)
        for j, slot in enumerate(self.slots):
            slot.embed.step(w.embed, self.tokens[j : j + 1], h[j], slot.cache.tokens, positions[j])
        for i, layer in enumerate(w.layers):
            if layer.ple is not None:
                for j, slot in enumerate(self.slots):
                    slot.ple(
                        layer.ple,
                        h[j],
                        slot.cache.tokens,
                        slot.ple_rings[i],
                        positions[j],
                        other[j],
                    )
                h, other = other, h
            for j, slot in enumerate(self.slots):
                caches = slot.linear[i] if i in slot.linear else slot.indexed[i]
                slot.attention_halves[i](
                    layer.attn_hc, layer.mixer, *caches, h[j], positions[j], other[j]
                )
            # Unlike a speculative block, only the MLP can treat independent slots as adjacent tokens.
            self.mlp(layer.mlp_hc, layer.moe, other, h)
        for j, slot in enumerate(self.slots):
            slot.mixer.pre(w.final_mixer, h[j], slot.mixed, None)
        return F.linear(torch.stack([slot.mixed for slot in self.slots]), w.lm_head)

"""Qwen4 speculative verification over a single sequence, as one block launch per layer half.

The target owns one set of per-kind scratch buffers, shared by that kind's stream-ordered
launches. Only the T input tokens vary, not tensor sizes or schedules. Its outputs are the
block's fp32 logits and the raw four-stream final residual the MTP drafter consumes. The
returned features may alias runner storage: consume them before running another block.
"""

import torch
import torch.nn.functional as F

from mega_decode.qwen4 import geometry, ref, spec
from mega_decode.qwen4.ple_kernel import Ple
from mega_decode.qwen4.tma_gdn import BlockGdnHalf
from mega_decode.qwen4.tma_indexed import BlockIndexedHalf
from mega_decode.qwen4.tma_mlp import BlockMlpHalf


@torch.compile(fullgraph=True)
def stream_squares(streams: torch.Tensor) -> torch.Tensor:
    return streams.float().square()


@torch.compile(fullgraph=True, options={"emulate_precision_casts": True})
def scale_streams(
    streams: torch.Tensor, inverse_rms: torch.Tensor, norm_weight: torch.Tensor
) -> torch.Tensor:
    return (streams.float() * inverse_rms * (1.0 + norm_weight.float())).to(streams.dtype)


def block_logits(weights: ref.Qwen4Weights, h: torch.Tensor) -> torch.Tensor:
    """Collapse each verify row once for the LM head. Keep the eager RMS reduction tree,
    nonlinearities and GEMMs: a changed BF16 rounding can change the committed token."""
    c, hc = weights.config, weights.final_mixer
    streams = h.unflatten(-1, (c.hc_count, c.hidden_size))
    inv = torch.rsqrt(stream_squares(streams).mean(-1, keepdim=True) + c.rms_eps)
    normed = scale_streams(streams, inv, hc.norm.view(c.hc_count, c.hidden_size))
    down = F.silu(F.linear(normed.flatten(-2), hc.down) / c.hc_count)
    gates = torch.sigmoid(F.linear(down, hc.up)).view_as(normed)
    mixed = (gates * normed).mean(-2)
    return F.linear(mixed, weights.lm_head).float()


class BlockTarget:
    """``megakernel.spec.TargetBlock`` for T=2..4. The caller keeps the whole block in bounds."""

    def __init__(self, weights: ref.Qwen4Weights, cache: ref.Qwen4Cache, tokens: int):
        geometry.check_verify_tokens(tokens)
        geometry.check_model(weights, cache)
        c, device = weights.config, weights.embed.device
        spec.check_rewind(c, tokens - 1)
        self.weights, self.cache, self.tokens = weights, cache, tokens
        self.offsets = torch.arange(tokens, device=device, dtype=torch.int32)
        self.other = weights.embed.new_empty((tokens, c.hc_size))
        # Each invocation gets fresh cross-CTA tags even when the caller rewinds positions.
        # The halves of each kind share scratch and must remain stream ordered.
        self.generations = torch.arange(2 * c.num_layers, device=device, dtype=torch.int32)
        self.slots = self.generations.split(1)
        self.mlp = BlockMlpHalf(c, tokens, device=device, leased=True)
        self.linear = (
            BlockGdnHalf(c, tokens, device=device, leased=True) if c.linear_layers else None
        )
        self.indexed = (
            BlockIndexedHalf(c, tokens, max_len=cache.max_len, device=device, leased=True)
            if c.attention_layers
            else None
        )
        self.ple = Ple(c, device=device) if c.ple_layers else None
        self.ple_rings = {layer: cache.ple_conv[i] for i, layer in enumerate(c.ple_layers)}
        self.linear_caches = {
            layer: (cache.conv[i], cache.state[i]) for i, layer in enumerate(c.linear_layers)
        }
        self.indexed_caches = {
            layer: (cache.k[i], cache.v[i], cache.index_k[i], cache.index_groups[i])
            for i, layer in enumerate(c.attention_layers)
        }

    def epoch_scratch(self) -> tuple[torch.Tensor, ...]:
        """Transient half workspaces to clear before reissuing leased generations."""
        buffers = self.mlp.scratch
        if self.linear is not None:
            buffers += self.linear.shell.scratch
        if self.indexed is not None:
            buffers += self.indexed.shell.scratch + self.indexed.workspace.epoch_flags
        return buffers

    def kernels(self) -> list[tuple]:
        stages = (self.linear, self.indexed, self.mlp, self.ple)
        return [call for stage in stages if stage is not None for call in stage.kernels()]

    @torch.no_grad()
    def features_only(self, tokens: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Feed the block into the target cache and return the drafter's residual streams."""
        if tokens.shape != (self.tokens,):
            raise ValueError(f"expected {self.tokens} tokens, got shape {tokens.shape}")
        weights, cache = self.weights, self.cache
        start = pos.reshape(1).int()
        positions = start + self.offsets
        cache.tokens[positions.long()] = tokens
        h = F.embedding(tokens, weights.embed).repeat(1, weights.config.hc_count)
        other = self.other
        self.generations.add_(self.generations.numel())
        for i, layer in enumerate(weights.layers):
            if layer.ple is not None:
                for t in range(self.tokens):
                    self.ple(
                        layer.ple,
                        h[t],
                        cache.tokens,
                        self.ple_rings[i],
                        positions[t : t + 1],
                        other[t],
                    )
                h, other = other, h
            if i in self.linear_caches:
                stage, layer_cache = self.linear, self.linear_caches[i]
            else:
                stage, layer_cache = self.indexed, self.indexed_caches[i]
            stage(
                layer.attn_hc,
                layer.mixer,
                *layer_cache,
                h,
                start,
                other,
                generation_slot=self.slots[2 * i],
            )
            self.mlp(layer.mlp_hc, layer.moe, other, h, generation_slot=self.slots[2 * i + 1])
        return h

    @torch.no_grad()
    def __call__(
        self, tokens: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features_only(tokens, pos)
        return block_logits(self.weights, features), features

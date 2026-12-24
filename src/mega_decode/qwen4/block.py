"""Qwen4 decode and verification, as one block launch per layer half.

The target owns one set of per-kind scratch buffers, shared by that kind's stream-ordered
launches. Only the T input tokens vary, not tensor sizes or schedules. Its outputs are the
block's fp32 logits and either MTP's raw final streams or DFlash2's concatenated HC taps.
Features may alias runner storage: consume them before running another block.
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


def block_logits(
    weights: ref.Qwen4Weights, h: torch.Tensor, *, head: torch.Tensor | None = None
) -> torch.Tensor:
    """Collapse each verify row once for the LM head. Keep the eager RMS reduction tree,
    nonlinearities and GEMMs: a changed BF16 rounding can change the committed token."""
    c, hc = weights.config, weights.final_mixer
    streams = h.unflatten(-1, (c.hc_count, c.hidden_size))
    inv = torch.rsqrt(stream_squares(streams).mean(-1, keepdim=True) + c.rms_eps)
    normed = scale_streams(streams, inv, hc.norm.view(c.hc_count, c.hidden_size))
    down = F.silu(F.linear(normed.flatten(-2), hc.down) / c.hc_count)
    gates = torch.sigmoid(F.linear(down, hc.up)).view_as(normed)
    mixed = (gates * normed).mean(-2)
    return F.linear(mixed, weights.lm_head if head is None else head).float()


class BlockTarget:
    """One MMA tile of rows in sequence-major order. Keep every sequence's block in bounds."""

    def __init__(
        self,
        weights: ref.Qwen4Weights,
        cache: ref.Qwen4Cache,
        tokens: int,
        *,
        sequences: int | None = None,
        taps: tuple[int, ...] = (),
    ):
        capacity = cache.tokens.size(0) if cache.tokens.ndim == 2 else 1
        if sequences is None:
            sequences = capacity
        self.sequences, self.steps = sequences, geometry.block_steps(tokens, sequences)
        geometry.check_model(weights, cache, sequences=capacity)
        if sequences != capacity:
            if not 1 < sequences < capacity:
                raise ValueError("a shared block needs a prefix of at least two cache slots")
            # The full cache is compact. Each layer keeps that property after slicing
            # its leading sequences, even though the complete stack no longer does.
            cache = cache.slot(slice(sequences))
        c, device = weights.config, weights.embed.device
        spec.check_rewind(c, self.steps - 1)
        self.weights, self.cache, self.tokens = weights, cache, tokens
        self.taps = ref.HCTaps(weights, tokens, taps) if taps else None
        self.offsets = torch.arange(self.steps, device=device, dtype=torch.int32)
        self.other = weights.embed.new_empty((tokens, c.hc_size))
        # Each invocation gets fresh cross-CTA tags even when the caller rewinds positions.
        # The halves of each kind share scratch and must remain stream ordered.
        self.generations = torch.arange(2 * c.num_layers, device=device, dtype=torch.int32)
        self.slots = self.generations.split(1)
        fp8 = weights.fp8
        self.mlp = BlockMlpHalf(c, tokens, device=device, leased=True, fp8=fp8)
        self.linear = (
            BlockGdnHalf(c, tokens, device=device, leased=True, sequences=sequences)
            if c.linear_layers
            else None
        )
        self.indexed = (
            BlockIndexedHalf(
                c,
                tokens,
                max_len=cache.max_len,
                device=device,
                leased=True,
                sequences=sequences,
                mrope=cache.mrope,
            )
            if c.attention_layers
            else None
        )
        self.ple = Ple(c, device=device, fp8=fp8) if c.ple_layers else None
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
    def __call__(
        self, tokens: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Feed the verify block, returning target logits and the drafter's features."""
        if tokens.shape != (self.tokens,):
            raise ValueError(f"expected {self.tokens} tokens, got shape {tokens.shape}")
        weights, cache = self.weights, self.cache
        start = pos.reshape(self.sequences).int()
        if self.sequences == 1:
            positions = start + self.offsets
            cache.tokens[positions.long()] = tokens
        else:
            coords = start[:, None] + self.offsets
            cache.tokens.scatter_(1, coords.long(), tokens.view_as(coords))
            positions = coords.flatten()
        h = F.embedding(tokens, weights.embed).repeat(1, weights.config.hc_count)
        h = self.layers(h, start, positions)
        features = h if self.taps is None else self.taps.values
        return block_logits(weights, h), features

    def layers(
        self, h: torch.Tensor, start: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Run the same fused halves on target embeddings or MTP's fused input rows."""
        weights, cache = self.weights, self.cache
        other = self.other
        self.generations.add_(self.generations.numel())
        for i, layer in enumerate(weights.layers):
            if layer.ple is not None:
                for t in range(self.tokens):
                    history, ring = cache.tokens, self.ple_rings[i]
                    if self.sequences > 1:
                        seq = t // self.steps
                        history, ring = history[seq], ring[seq]
                    self.ple(layer.ple, h[t], history, ring, positions[t : t + 1], other[t])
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
            if self.taps is not None:
                # The next half of this kind reuses the same mixer scratch.
                self.taps.save(i, stage.shell.buffers["mixed"])
            self.mlp(layer.mlp_hc, layer.moe, other, h, generation_slot=self.slots[2 * i + 1])
        return h


class DoubleBlock:
    """Verify eight consecutive inputs using the same four-row GDN kernel twice."""

    def __init__(self, block: BlockTarget):
        self.block = block
        self.tokens = 2 * block.tokens
        self.offsets = torch.arange(self.tokens, device=block.offsets.device, dtype=torch.int32)
        spec.check_rewind(block.weights.config, self.tokens - 1)

    def __call__(
        self, tokens: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first, second = tokens.chunk(2)
        logits, taps = self.block(first, pos)
        # The second pass reuses the first pass's tap workspace.
        saved = taps.clone()
        tail, features = self.block(second, pos + self.block.tokens)
        return torch.cat((logits, tail)), torch.cat((saved, features))

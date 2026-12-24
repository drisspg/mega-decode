"""Inkling 2 Mini's targets of the speculative step (``mega_decode.megakernel.spec.SpecStep``):
``TorchTargetBlock`` (the capturable torch step, ``fast.py``'s dataflow over ``k`` tokens) or
``DecoderTargetBlock`` (the multi-token megakernel decoder's block step), with the drafter
``dspark.DSparkDrafter(static=True)`` or the draft launches (``draft.DSparkMegakernel``). The
greedy step matches ``megakernel.spec.greedy_host_loop`` with the same verify forward and
drafter (``dspark.speculative_generate``).

Torch only; no CuTeDSL. Rejected positions need no undo: caches are indexed by position, so the
next block rewrites them, and the target's convolution rings, which keep ``CONV_RING``
positions, still hold the ``kernel - 1`` rows before the next anchor while a block writes at most
``CONV_RING - kernel + 1`` (13) positions (``max_block_tokens``). The chat's over-run past a stop
adds no rewind: a replay feeds at most ``SYNC_EVERY`` positions, rejected rows included.
"""

from collections.abc import Iterable

import torch

from mega_decode.inkling.dspark import DSparkConfig, target_forward
from mega_decode.inkling.fast import FAST
from mega_decode.inkling.ref import (
    CONV_RING,
    InklingCache,
    InklingConfig,
    InklingWeights,
    Kernels,
    prompt_chunks,
)
from mega_decode.megakernel import vision

# The blocks ``megakernel.InklingDecoder`` (``DecoderTargetBlock``) runs; the chat's default (4)
# and 8 are tested against the oracle (tests/test_inkling_megakernel_multi.py).
BLOCK_TOKENS = (2, 4, 8)


def max_block_tokens(config: InklingConfig) -> int:
    """The longest verify block whose rejected positions the convolution rings can rewind: a
    block writes its positions into rings of ``CONV_RING`` rows, and the next block reads the
    ``kernel - 1`` rows before its anchor, which follows the block's first position."""
    return CONV_RING - config.conv_kernel + 1


class TorchTargetBlock:
    """An ``mega_decode.megakernel.spec.TargetBlock`` of ``tokens`` tokens into ``cache``: the
    capturable torch step (``fast.decode_step``'s kernels by default) over a block, logits and
    the inputs of ``visits`` (``dspark.target_forward`` at a device position)."""

    def __init__(
        self,
        weights: InklingWeights,
        cache: InklingCache,
        tokens: int,
        visits: Iterable[int] = DSparkConfig.target_visits,
        kernels: Kernels = FAST,
    ):
        if not 1 <= tokens <= max_block_tokens(weights.config):
            raise ValueError(
                f"blocks of 1 .. {max_block_tokens(weights.config)} tokens fit the convolution "
                f"rings' rewind, got {tokens}"
            )
        self.weights, self.cache, self.tokens = weights, cache, tokens
        self.visits, self.kernels = tuple(visits), kernels

    def __call__(
        self, tokens: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return target_forward(
            self.weights, tokens, pos, self.cache, self.visits, True, self.kernels
        )


class DecoderTargetBlock:
    """``megakernel.InklingDecoder.decode_block`` as a ``TargetBlock`` into ``cache``:
    ``decoder``, built with ``block_tokens``, gives the block's logits and features (its
    ``FEATURE_VISITS`` inputs and final normalized states, ``DSparkConfig.target_visits``).
    Its kernels keep the blocks within ``max_block_tokens`` (their rings must hold a block and
    the convolution history)."""

    def __init__(self, decoder, cache: InklingCache):
        if decoder.block_tokens is None:
            raise ValueError("the decoder was built without block_tokens")
        self.decoder, self.cache, self.tokens = decoder, cache, decoder.block_tokens

    def __call__(
        self, tokens: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.decoder.decode_block(tokens, pos, self.cache, features=True)

    def features(self, tokens: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Write the same caches and return just the drafter features during prefill."""
        return self.decoder.decode_block(tokens, pos, self.cache, project=False)

    def prefill(self, ids: list[int], start: int, drafter=None) -> torch.Tensor:
        """Prefill causal verify blocks and return the last real row's logits.

        Pad the final block as for rejected drafts: decode overwrites the padding before
        use. Only this block needs logits; the earlier blocks just fill the caches.
        """
        k = self.tokens
        padding = -len(ids) % k
        device = self.cache.k.device
        padded = ids + [max(ids[-1], 0)] * padding
        if vision.has_images(ids):
            blocks = prompt_chunks(self.decoder.weights, padded, k)
        else:
            blocks = iter(torch.tensor(padded, device=device).split(k))
        positions = torch.arange(start, start + len(padded), device=device)
        last = len(padded) - k
        for first in range(0, last, k):
            block = positions[first : first + k]
            features = self.features(next(blocks), block[:1])
            if drafter is not None:
                drafter.commit(features, block)
        block = positions[last:]
        logits, features = self(next(blocks), block[:1])
        last_row = k - padding - 1
        if drafter is not None:
            row = torch.arange(last_row, last_row + 1, device=device) if padding else None
            drafter.commit(features, block, last=row)
        return logits[last_row]

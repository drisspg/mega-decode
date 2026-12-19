"""Chunked Glimmer prefill shared by solo chat and individual batch slots.

The target and DFlash context use the same projection kernels. The reference
forwards and decode's fixed-width commits keep their own implementations.
"""

from collections.abc import Callable
from functools import partial

import torch

from . import dflash, ref

KERNELS = ref.Kernels()
Commit = Callable[[torch.Tensor, torch.Tensor], None]


def context(weights: dflash.DFlash2Weights, cache: ref.Cache) -> Commit:
    return partial(dflash.prefill_context, weights, cache, kernels=KERNELS)


@torch.no_grad()
def prompt(
    weights: ref.Weights,
    cache: ref.Cache,
    ids: list[int],
    start: int,
    *,
    chunk_size: int,
    taps: tuple[int, ...],
    commit: Commit | None,
) -> torch.Tensor:
    """Fill one history, committing every tapped row but returning only the final logits."""
    if not ids or start < 0 or start + len(ids) > cache.max_len:
        raise ValueError("expected a nonempty Glimmer prompt suffix within the cache")
    tokens = torch.tensor(ids, device=weights.embed.device, dtype=torch.long)
    for chunk in tokens.split(chunk_size):
        logits, features = ref.forward_tokens(
            weights, cache, chunk, start, taps=taps, last_only=True, kernels=KERNELS
        )
        end = start + len(chunk)
        if commit is not None:
            commit(features, torch.arange(start, end, device=tokens.device))
        start = end
    return logits[0]

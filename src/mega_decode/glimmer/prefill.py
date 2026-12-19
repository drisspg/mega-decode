"""Chunked Glimmer prefill shared by solo chat and individual batch slots.

The target and DFlash context use the same projection kernels. The reference
forwards and decode's fixed-width commits keep their own implementations.
"""

from functools import partial
from typing import Protocol

import torch

from mega_decode.megakernel.device import hardware

from . import chat, dflash, prefill_gemm, ref

KERNELS = ref.Kernels()


class Commit(Protocol):
    def __call__(
        self, features: torch.Tensor, positions: torch.Tensor, /, *, kernels: ref.Kernels
    ) -> None: ...


def bind(
    weights: ref.Weights, draft: dflash.DFlash2Weights | None
) -> prefill_gemm.Projections | None:
    """Choose the projection path once, sharing a workspace across a history's layers."""
    device = weights.embed.device
    if device.type == "cpu" or not hardware(device).tcgen05:
        return None
    fields = ref._projections(weights.config).values()
    matrices = [getattr(layer, field) for layer in weights.layers for field, _, _ in fields]
    if draft is not None:
        matrices.append(draft.fc)
        for layer in draft.layers:
            matrices.extend((layer.k_proj, layer.v_proj))
    supported = [w for w in matrices if prefill_gemm.supports(w, device)]
    if not supported:
        return None
    assert chat.CHUNK <= prefill_gemm.CAPACITY
    return prefill_gemm.Projections(supported, torch.empty(1, dtype=torch.int32, device=device))


def for_chunk(projections: prefill_gemm.Projections | None, rows: int) -> ref.Kernels:
    # Preserve the distinct rounding of NVFP4.linear's small tile for short resumes.
    if projections is None or rows <= 16:
        return KERNELS
    projections.live.fill_(rows)
    return ref.Kernels(linear=projections.linear)


def context(weights: dflash.DFlash2Weights, cache: ref.Cache) -> Commit:
    return partial(dflash.prefill_context, weights, cache)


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
    projections: prefill_gemm.Projections | None = None,
) -> torch.Tensor:
    """Fill one history, committing every tapped row but returning only the final logits."""
    if not ids or start < 0 or start + len(ids) > cache.max_len:
        raise ValueError("expected a nonempty Glimmer prompt suffix within the cache")
    tokens = torch.tensor(ids, device=weights.embed.device, dtype=torch.long)
    for chunk in tokens.split(chunk_size):
        kernels = for_chunk(projections, len(chunk))
        logits, features = ref.forward_tokens(
            weights, cache, chunk, start, taps=taps, last_only=True, kernels=kernels
        )
        end = start + len(chunk)
        if commit is not None:
            commit(features, torch.arange(start, end, device=tokens.device), kernels=kernels)
        start = end
    return logits[0]

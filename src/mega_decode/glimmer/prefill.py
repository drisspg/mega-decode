"""Chunked Glimmer prefill shared by solo chat and individual batch slots.

The target and DFlash context share projection kernels. Only target prefill
binds FA4 attention. Reference forwards and decode keep their own kernels.
"""

import os
from collections.abc import Callable
from dataclasses import replace
from functools import cache, partial
from typing import Protocol

import torch
from attn_gym.warpdrive.cache import get_cache_path

from mega_decode.megakernel.chat import console
from mega_decode.megakernel.device import Hardware, hardware
from mega_decode.megakernel.formats import NVFP4

from . import chat, dflash, prefill_gemm, ref

KERNELS = ref.Kernels()
Varlen = Callable[..., tuple[torch.Tensor, torch.Tensor | None]]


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


@cache
def _load_fa4(gpu: Hardware) -> Varlen | None:
    if not gpu.tcgen05:
        major, minor = gpu.capability
        reason = f"compute capability {major}.{minor}"
    else:
        # FA4 reads these once at import. Keep its binaries next to the decode cache.
        os.environ.setdefault("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "1")
        os.environ.setdefault("FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", str(get_cache_path() / "fa4"))
        try:
            from flash_attn.cute import flash_attn_varlen_func
        except (ImportError, OSError) as error:
            reason = str(error)
        else:
            console.print("[dim]Glimmer prefill attention: FA4[/]")
            return flash_attn_varlen_func
    console.print(
        f"Glimmer prefill attention: PyTorch varlen; FA4 not used: {reason}", markup=False
    )
    return None


def flash_attention(device: torch.device) -> Varlen | None:
    """Select FA4 without replacing PyTorch's process-wide SDPA and flash kernels."""
    return _load_fa4(hardware(device)) if device.type == "cuda" else None


def fa4(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    left: int,
    *,
    varlen: Varlen,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q: int,
) -> torch.Tensor:
    """Lower-right causal GQA over a live prefix of full-capacity K/V."""
    # Keep key tile zero fixed even for sliding layers. Cropping to the window
    # or splitting K changes reduction order when a chunk boundary moves.
    with torch.cuda.device(q.device):
        out, _ = varlen(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_q,
            max_seqlen_k=k.shape[0],
            window_size=(left, 0),
            num_splits=1,
            # One sequence: no scheduler metadata or short-Q specialization.
            disable_scheduler_metadata=True,
        )
    return out


def for_chunk(
    projections: prefill_gemm.Projections | None,
    device: torch.device,
    start: int,
    rows: int,
    chunk_size: int,
) -> ref.Kernels:
    """Bind the same device offsets to every attention layer in this chunk."""
    kernels = KERNELS
    # Preserve the distinct rounding of NVFP4.linear's small tile for short resumes.
    if projections is not None and rows > 16:
        projections.live.fill_(rows)
        kernels = replace(kernels, linear=projections.linear)
    varlen = flash_attention(device)
    if varlen is None:
        return kernels
    cu = torch.arange(2, device=device, dtype=torch.int32)
    attention = partial(
        fa4, varlen=varlen, cu_q=cu * rows, cu_k=cu * (start + rows), max_q=chunk_size
    )
    return replace(kernels, attention=attention)


def prepare_attention(weights: ref.Weights, cache: ref.Cache, chunk_size: int) -> None:
    """Import and compile on the main thread before prefill overlaps decode compilation."""
    device = weights.embed.device
    if flash_attention(device) is None:
        return
    config = weights.config
    # Only row zero must be backed, even on a dynamic pool. Use the real KV
    # capacity and query bound so a warm-up worker only launches cached code.
    fmt, k, v = cache.layer(0)
    if fmt == NVFP4:
        k, v = cache.workspace()
    k[:1].zero_()
    v[:1].zero_()
    q = k.new_zeros((1, config.num_attention_heads, config.head_dim))
    attention = for_chunk(None, device, 0, 1, chunk_size).attention
    assert attention is not None
    for layer_type in set(config.layer_types):
        left = config.sliding_window - 1 if layer_type == "sliding_attention" else -1
        attention(q, k, v, left)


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
        kernels = for_chunk(projections, chunk.device, start, len(chunk), chunk_size)
        logits, features = ref.forward_tokens(
            weights, cache, chunk, start, taps=taps, last_only=True, kernels=kernels
        )
        end = start + len(chunk)
        if commit is not None:
            commit(features, torch.arange(start, end, device=tokens.device), kernels=kernels)
        start = end
    return logits[0]

"""Chunked Glimmer prefill shared by solo chat and individual batch slots.

The target and DFlash context share projection kernels. Only target prefill
binds FA4 attention. Reference forwards and decode keep their own kernels.
"""

import importlib.metadata
import os
from collections.abc import Callable
from dataclasses import replace
from functools import cache, partial
from typing import Protocol

import torch
from attn_gym.warpdrive.cache import get_cache_path

from mega_decode.megakernel.chat import compile_kernels, console
from mega_decode.megakernel.constants import STRICT_CHECKS
from mega_decode.megakernel.device import Hardware, hardware
from mega_decode.megakernel.formats import NVFP4

from . import dflash, modelopt, prefill_gemm, prefill_rows, ref
from .dims import H
from .prefill_config import CAPACITY, WIDE_ROWS
from .prefill_rows import MLP, NQ, D, K, Q

KERNELS = ref.Kernels()
Varlen = Callable[..., tuple[torch.Tensor, ...]]


class Commit(Protocol):
    def __call__(
        self,
        features: torch.Tensor,
        positions: torch.Tensor | ref.Chunk,
        /,
        *,
        kernels: ref.Kernels,
    ) -> None: ...


def supports_rows(config: ref.MuseGlimmerTextConfig, hw: Hardware) -> bool:
    return (
        (hw.tcgen05 or hw.gb10)
        and config.hidden_size == H
        and config.intermediate_size == prefill_rows.MLP
        and config.head_dim == prefill_rows.D
        and config.num_attention_heads == prefill_rows.NQ
        and config.num_key_value_heads == prefill_rows.NKV
    )


def spark_gate_up(x: torch.Tensor, layer: ref.Layer) -> tuple[torch.Tensor, torch.Tensor]:
    gate, up = layer.gate_proj, layer.up_proj
    assert isinstance(gate, modelopt.NVFP4) and isinstance(up, modelopt.NVFP4)
    return gate.linear(x, wide=True), up.linear(x, wide=True)


def spark_swiglu_down(
    rows: prefill_rows.Rows,
    encoder: prefill_gemm.Activations,
    gate: torch.Tensor,
    up: torch.Tensor,
    weight: modelopt.Projection,
) -> torch.Tensor:
    assert isinstance(weight, modelopt.NVFP4) and weight.input_scale is not None
    rows._check(gate, up)
    assert gate.shape == up.shape and gate.ndim == 2 and gate.shape[1] == prefill_rows.MLP
    assert weight.device == gate.device
    out = torch.empty_like(gate)
    prefill_gemm.compile_activations(encoder, rows.arch)(
        (gate, up), weight.input_scale.view(1), rows.meta[1:], out
    )
    return weight.project(out, wide=True)


def _tap(features: torch.Tensor, layers: tuple[int, ...]) -> ref.Tap:
    def save(layer: int, x: torch.Tensor) -> None:
        # A bound residual can be overwritten in place by the next layer.
        for index, tap in enumerate(layers):
            if layer == tap:
                features[:, index].copy_(x)

    return save, lambda x: features


class Binding:
    """One stream's kernels and persistent device lengths shared by every layer."""

    def __init__(
        self,
        device: torch.device,
        matrices: list[modelopt.Projection],
        varlen: Varlen | None,
        inv: torch.Tensor | None = None,
        *,
        encoder: prefill_gemm.Activations | None = None,
    ):
        self.meta, self.cu_q, self.cu_k = torch.zeros((3, 2), dtype=torch.int32, device=device)
        projections = prefill_gemm.Projections(matrices, self.meta[1:]) if matrices else None
        self.projections = projections if projections and projections.args else None
        self.rows = prefill_rows.Rows(self.meta, inv) if inv is not None else None
        # On Spark, preserve the eager reduction tree for short prompt tails.
        self.min_live = 16 if hardware(device).gb10 else 0
        self.encoder = encoder
        self.ops = KERNELS
        self.fixed: ref.Kernels | None = None
        if self.rows is not None:
            self.ops = replace(
                self.ops,
                centered_norm=self.rows.centered_norm,
                post_norm=self.rows.post_norm,
                post_pre=self.rows.post_pre,
                qk=self.rows.qk,
                swiglu=self.rows.swiglu,
                attention_gate=self.rows.attention_gate,
            )
        if self.projections is not None:
            self.ops = replace(
                self.ops, linear=self.projections.linear, gate_up=self.projections.gate_up
            )
        if encoder is not None:
            assert self.rows is not None and self.projections is None
            self.ops = replace(
                self.ops,
                gate_up=spark_gate_up,
                swiglu_down=partial(spark_swiglu_down, self.rows, encoder),
            )
        if varlen is not None:
            attention = partial(fa4, varlen=varlen, cu_q=self.cu_q, cu_k=self.cu_k)
            self.ops = replace(self.ops, attention=attention)

    def bind_outputs(
        self,
        weights: ref.Weights,
        draft: dflash.DFlash2Weights | None,
        roles: list[tuple[str, modelopt.Projection]],
    ) -> None:
        """Assign destinations once, at the lifetimes in ref._forward.

        The residual and normalized input survive a projection. Attention
        and the MLP do not overlap; the assistant starts after both finish.
        """
        p, rows = self.projections, self.rows
        if rows is None or p is None:
            return
        if draft is not None and not draft.layers:
            return
        taps = draft.config.target_layer_ids if draft is not None else ()
        # A reused layer can share destinations, but tying two different
        # roles to one matrix would make the second overwrite the first.
        uses = {}
        for role, weight in roles:
            if weight not in p.args or uses.setdefault(weight, role) != role:
                return
        empty = weights.norm.new_empty
        self.x, self.y, self.proj = (empty(CAPACITY, H) for _ in range(3))
        self.features = empty(CAPACITY, len(taps), H)
        gate, up = (empty(CAPACITY, MLP) for _ in range(2))
        sizes = [CAPACITY * width for width in (Q, K, K, Q, Q, K, Q)]
        tiles = gate.flatten()[: sum(sizes)].split(sizes)
        q, k, v, g, qn, kn, attn = (t.view(CAPACITY, -1) for t in tiles)
        dest = {
            "q": q,
            "k": k,
            "v": v,
            "gate": g,
            "o": self.proj,
            "gate_proj": gate,
            "up_proj": up,
            "down_proj": self.proj,
        }
        if draft is not None:
            width = draft.config.head_dim * draft.config.num_key_value_heads
            dest.update(
                fc=self.proj,
                k_proj=gate.view(-1)[: CAPACITY * width].view(CAPACITY, width),
                v_proj=up.view(-1)[: CAPACITY * width].view(CAPACITY, width),
            )
        buffers = p.buffers({weight: dest[role] for weight, role in uses.items()})
        ops = self.ops
        self.fixed = replace(
            ops,
            linear=partial(ops.linear, buffers=buffers),
            gate_up=partial(ops.gate_up, buffers=buffers),
            centered_norm=partial(ops.centered_norm, out=self.y),
            post_norm=partial(ops.post_norm, out=self.x),
            post_pre=partial(ops.post_pre, outputs=(self.x, self.y)),
            qk=partial(ops.qk, outputs=(qn, kn)),
            swiglu=partial(ops.swiglu, out=up),
            attention_gate=partial(ops.attention_gate, dst=q),
            attention=partial(ops.attention, out=attn.view(CAPACITY, NQ, D)),
            tap=partial(_tap, self.features),
        )

    def kernels(self) -> list[tuple]:
        calls = self.projections.kernels() if self.projections is not None else []
        if self.rows is not None:
            calls.extend(prefill_rows.kernels(self.rows.arch))
            if self.encoder is not None:
                calls.append((prefill_gemm.compile_activations, self.encoder, self.rows.arch))
        return calls

    def prepare(self, weights: ref.Weights, cache: ref.Cache, *, overlap: bool) -> None:
        """Finish compilation and disk loads before a warm-up worker can launch."""
        if overlap:
            calls = self.kernels()
            compile_kernels(calls)
            for fn, *args in calls:
                fn(*args)  # Parallel compilation populates disk, not process memory.
        if self.ops.attention is not None:
            self.begin(0, 1)
            prepare_attention(weights, cache, self.ops.attention)

    def begin(self, start: int, live: int) -> ref.Kernels:
        """Publish [start, live] once. Projections read live, FA4 reads [0, live] and [0, end]."""
        if live < self.min_live:
            return KERNELS
        self.meta.copy_(
            torch.tensor([start, live], dtype=torch.int32, device="cpu", pin_memory=True),
            non_blocking=True,
        )
        if self.ops.attention is not None:
            self.cu_q[1:].copy_(self.meta[1:])
            torch.add(self.meta[:1], self.meta[1:], out=self.cu_k[1:])
        if self.rows is not None:
            self.rows.prepare_angles()
        return self.fixed if self.fixed is not None and live == CAPACITY else self.ops


def warmup_chunks(binding: Binding | None, chunk: int) -> tuple[int, ...]:
    # Spark W4A4: a wide chunk and a short suffix both miss the 17–1023 row MLP tile.
    if binding is not None and binding.encoder is not None and chunk >= WIDE_ROWS:
        return 17, chunk
    return (chunk,)


@cache
def _report_rows(gpu: Hardware, fused: bool) -> None:
    major, minor = gpu.capability
    if fused:
        path = "Warpdrive (16+ rows)" if gpu.gb10 else "Warpdrive"
    elif gpu.tcgen05 or gpu.gb10:
        path = "eager (unsupported target shape)"
    else:
        path = f"eager (compute capability {major}.{minor})"
    console.print(f"[dim]Glimmer prefill rows: {path}[/]")


@cache
def _report_projections(path: str) -> None:
    console.print(f"[dim]Glimmer prefill projections: {path}[/]")


def bind(weights: ref.Weights, draft: dflash.DFlash2Weights | None) -> Binding | None:
    """Choose the target and DFlash context kernels once per prefill stream."""
    device = weights.embed.device
    if device.type not in {"cuda", "meta"} or not weights.layers:
        return None
    hw = hardware(device)
    varlen = flash_attention(device)
    fused = supports_rows(weights.config, hw)
    if device.type == "cuda":
        _report_rows(hw, fused)
    inv = ref.inverse_frequency(weights.config, device) if fused else None
    fields = ref._projections(weights.config).values()
    roles = [(field, getattr(layer, field)) for layer in weights.layers for field, _, _ in fields]
    if draft is not None:
        roles.append(("fc", draft.fc))
        for layer in draft.layers:
            roles.extend((("k_proj", layer.k_proj), ("v_proj", layer.v_proj)))
    matrices = [weight for _, weight in roles]
    if not hw.tcgen05:
        encoder = None
        if (
            fused
            and hw.gb10
            and all(
                isinstance(w, modelopt.NVFP4) and w.input_scale is not None
                for layer in weights.layers
                for w in (layer.gate_proj, layer.up_proj, layer.down_proj)
            )
        ):
            encoder = prefill_gemm.Activations.get_or_build(swiglu=True, **STRICT_CHECKS)
            if device.type == "cuda":
                _report_projections("Spark NVFP4 with Warpdrive SwiGLU quantization")
        elif device.type == "cuda" and any(isinstance(w, modelopt.NVFP4) for w in matrices):
            _report_projections("portable NVFP4 (no tcgen05)")
        return Binding(device, [], varlen, inv, encoder=encoder) if fused else None
    binding = Binding(device, matrices, varlen, inv)
    if varlen is not None:
        binding.bind_outputs(weights, draft, roles)
    if device.type == "cuda":
        bound = binding.projections.args if binding.projections is not None else {}
        paths = sorted({m.op.description for m in bound.values()})
        report = [f"Warpdrive {', '.join(paths)}"] if paths else []
        if count := sum(w not in bound for w in matrices):
            report.append(f"{count} matrices use the reference projection")
        _report_projections("; ".join(report))
    return binding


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
            from flash_attn.cute import interface
        except (ImportError, OSError) as error:
            reason = str(error)
        else:
            # The public varlen interface does not yet expose the output buffer.
            version = importlib.metadata.version("flash-attn-4")
            if version != "4.0.0b44":
                raise RuntimeError(
                    f"Glimmer prefill requires flash-attn-4==4.0.0b44, got {version}"
                )
            console.print("[dim]Glimmer prefill attention: FA4[/]")
            return interface._flash_attn_fwd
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
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Lower-right causal GQA over a live prefix of full-capacity K/V."""
    # Keep key tile zero fixed even for sliding layers. Cropping to the window
    # or splitting K changes reduction order when a chunk boundary moves.
    with torch.cuda.device(q.device):
        result = varlen(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=CAPACITY,
            max_seqlen_k=k.shape[0],
            window_size_left=left,
            window_size_right=0,
            out=out,
            num_splits=1,
            # One sequence: no scheduler metadata or short-Q specialization.
            disable_scheduler_metadata=True,
        )
    if out is not None and result[0].data_ptr() != out.data_ptr():
        raise RuntimeError("FA4 did not use the bound Glimmer attention output")
    return result[0]


def prepare_attention(weights: ref.Weights, cache: ref.Cache, attention: ref.Attention) -> None:
    """Compile on the main thread before prefill overlaps decode compilation."""
    config = weights.config
    # Only row zero must be backed, even on a dynamic pool. Use the real KV
    # capacity and query bound so a warm-up worker only launches cached code.
    fmt, k, v = cache.layer(0)
    if fmt == NVFP4:
        k, v = cache.workspace()
    k[:1].zero_()
    v[:1].zero_()
    q = k.new_zeros((1, config.num_attention_heads, config.head_dim))
    for layer_type in set(config.layer_types):
        left = config.sliding_window - 1 if layer_type == "sliding_attention" else -1
        attention(q, k, v, left)


def context(weights: dflash.DFlash2Weights, cache: ref.Cache) -> Commit:
    return partial(dflash.prefill_context, weights, cache)


def chunk(
    weights: ref.Weights,
    cache: ref.Cache,
    ids: torch.Tensor,
    start: int | ref.Chunk,
    taps: tuple[int, ...],
    commit: Commit | None,
    kernels: ref.Kernels,
) -> torch.Tensor:
    """One target forward and, for speculative decoding, one context commit."""
    logits, features = ref._forward(
        weights, cache, ids, start, None, taps, last_only=True, kernels=kernels
    )
    if commit is not None:
        positions = (
            start
            if isinstance(start, ref.Chunk)
            else torch.arange(start, start + len(ids), device=ids.device)
        )
        commit(features, positions, kernels=kernels)
    return logits[0]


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
    binding: Binding | None = None,
) -> torch.Tensor:
    """Fill one history, committing every tapped row but returning only the final logits."""
    if not ids or start < 0 or start + len(ids) > cache.max_len:
        raise ValueError("expected a nonempty Glimmer prompt suffix within the cache")
    if binding is not None and chunk_size > CAPACITY:
        raise ValueError(f"Glimmer prefill capacity is {CAPACITY} rows")
    tokens = torch.tensor(ids, device=weights.embed.device, dtype=torch.long)
    for part in tokens.split(chunk_size):
        kernels = binding.begin(start, len(part)) if binding is not None else KERNELS
        logits = chunk(weights, cache, part, start, taps, commit, kernels)
        start += len(part)
    return logits

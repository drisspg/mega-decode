"""Chunked Glimmer prefill shared by solo chat and individual batch slots.

The target and DFlash context share projection kernels. Only target prefill
binds FA4 attention. Reference forwards and decode keep their own kernels.
"""

import importlib.metadata
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache, partial
from threading import Lock
from typing import Protocol
from weakref import WeakValueDictionary

import torch
from attn_gym.warpdrive.cache import get_cache_path

from mega_decode.megakernel import device as cuda_device
from mega_decode.megakernel import vision
from mega_decode.megakernel.chat import compile_kernels, console
from mega_decode.megakernel.constants import STRICT_CHECKS
from mega_decode.megakernel.device import Hardware, hardware
from mega_decode.megakernel.dynamic import Reserve, prefill_parts
from mega_decode.megakernel.formats import BF16, NVFP4
from mega_decode.megakernel.kv_cache import NVFP4Planes, planes

from . import (
    dflash,
    modelopt,
    prefill_gemm,
    prefill_kv,
    prefill_projections,
    prefill_rows,
    ref,
    spark_gemm,
)
from .dims import DRAFT_HEADS, MLP, NKV, NQ, D, H, K, Q
from .prefill_config import CAPACITY, WIDE_ROWS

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
        and config.intermediate_size == MLP
        and config.head_dim == D
        and config.num_attention_heads == NQ
        and config.num_key_value_heads == NKV
    )


def spark_attention_input(x: torch.Tensor, weight: modelopt.Projection) -> torch.Tensor:
    # Reuse decoded Q and gate weights across more rows, not the narrow K/V projections.
    if (
        isinstance(weight, modelopt.NVFP4)
        and weight.input_scale is None
        and weight.weight.shape[0] == Q
    ):
        return weight.linear(x, wide=True)
    return ref.linear(x, weight)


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
    assert gate.shape == up.shape and gate.ndim == 2 and gate.shape[1] == MLP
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


def _embed(
    ids: torch.Tensor,
    table: torch.Tensor | modelopt.NVFP4,
    *,
    rows: prefill_rows.Rows,
    op: prefill_rows.Embedding,
    out: torch.Tensor,
) -> torch.Tensor:
    if isinstance(table, modelopt.NVFP4):
        table = table.weight, table.weight_scale.view(torch.uint8), table.weight_scale_2.view(1)
    prefill_rows.compile_rows(op, rows.arch)(rows.meta, table, ids, out)
    return out


def _draft_kv(
    cache: ref.Cache,
    positions: torch.Tensor | ref.Chunk,
    inv: torch.Tensor,
    eps: float,
    *,
    meta: torch.Tensor,
    arch: str,
    angles: prefill_rows.Angles,
) -> ref.DraftAppend:
    # begin() updated this table from the draft frequencies and device positions.
    return partial(prefill_kv.draft_kv, cache, eps=eps, meta=meta, arch=arch, angles=angles)


def _last_logits(weights: ref.Weights, x: torch.Tensor, *, last: torch.Tensor) -> torch.Tensor:
    return ref.logits(weights, x.index_select(0, last))


@cache
def _report(line: str, *, dim: bool = True) -> None:
    console.print(f"[dim]{line}[/]" if dim else line, markup=dim)


@dataclass(frozen=True)
class Route:
    attention: str | None
    rows: str | None
    projections: str | None
    fallback: str | None

    def report(self) -> None:
        if self.attention:
            _report(f"Glimmer prefill attention: {self.attention}", dim=self.attention == "FA4")
        if self.rows:
            _report(f"Glimmer prefill rows: {self.rows}")
        if self.projections:
            _report(f"Glimmer prefill projections: {self.projections}")
        path = f"uncaptured ({self.fallback})" if self.fallback else "captured"
        _report(f"Glimmer prefill: {path}")


class Binding:
    """One stream's kernels and persistent device lengths shared by every layer."""

    def __init__(
        self,
        device: torch.device,
        roles: list[tuple[str, modelopt.Projection]],
        hw: Hardware | None,
        inv: torch.Tensor | None = None,
        *,
        encoder: prefill_gemm.Activations | None = None,
        weights: ref.Weights | None = None,
        draft: dflash.DFlash2Weights | None = None,
        kv: str = BF16,
    ):
        self.weights, self.draft, self.kv = weights, draft, kv
        self.taps = draft.config.target_layer_ids if draft is not None and draft.layers else ()
        self.meta, self.cu_q, self.cu_k = torch.zeros((3, 2), dtype=torch.int32, device=device)
        varlen, attention = _load_fa4(hw) if hw and device.type == "cuda" else (None, None)
        matrices = [weight for _, weight in roles]
        projections = (
            prefill_projections.Projections(
                matrices, self.meta[1:], weights.layers if weights else ()
            )
            if hw and hw.tcgen05 and matrices
            else None
        )
        self.projections = projections if projections is not None and projections.args else None
        self.rows = prefill_rows.Rows(self.meta, inv) if inv is not None else None
        # On Spark, preserve the eager reduction tree for short prompt tails.
        self.min_live = 16 if inv is not None and hw and hw.gb10 else 0
        self.encoder = encoder
        self.spark = None
        if encoder is not None:
            mlp = [
                w
                for layer in weights.layers
                for w in (layer.gate_proj, layer.up_proj, layer.down_proj)
            ]
            if all(prefill_projections.eligible_shape(w, device) for w in mlp):
                scales = prefill_projections._native_scales(mlp)
                if all(w in scales for w in mlp):
                    self.spark = spark_gemm.MLP(self.rows, scales)
        self.submitting = Lock()
        self.embedding: prefill_rows.Embedding | None = None
        self.draft_angles: prefill_rows.Angles | None = None
        self.route = Route(
            attention,
            _row_path(hw, self.rows is not None) if hw else None,
            self._projection_path(hw, matrices) if hw else None,
            self._capture_blocker(roles, varlen, hw),
        )
        self.ops = self._operations(varlen)
        self.bound = self._bound(roles) if self.route.fallback is None else None

    @property
    def capturable(self) -> bool:
        return self.bound is not None

    def _projection_path(self, hw: Hardware, matrices: list[modelopt.Projection]) -> str | None:
        if not hw.tcgen05:
            if self.spark is not None:
                return "Spark NVFP4: Warpdrive encoding + FlexGEMM/QuACK on 128+ rows"
            if self.encoder is not None:
                return "Spark NVFP4 with Warpdrive SwiGLU quantization"
            if any(isinstance(w, modelopt.NVFP4) for w in matrices):
                return "portable NVFP4 (no tcgen05)"
            return None
        p = self.projections
        bound = p.args if p is not None else {}
        paths = sorted({m.op.description for m in bound.values()})
        report = [f"Warpdrive {', '.join(paths)}"] if paths else []
        if p is not None and self.weights is not None:
            layers = len(self.weights.layers)
            report.append(f"attention fan-out {p.fanouts}/{layers} layers")
            report.append(f"paired SwiGLU {p.pairs}/{layers} layers")
        if count := sum(w not in bound for w in matrices):
            report.append(f"{count} matrices use the reference projection")
        return "; ".join(report)

    def _operations(self, varlen: Varlen | None) -> ref.Kernels:
        rows, p, encoder = self.rows, self.projections, self.encoder
        if rows is None and p is None and varlen is None:
            return KERNELS
        projections = p
        if projections is None:
            projections = KERNELS.compose_projections(rows.swiglu) if rows is not None else KERNELS
        attention_inputs = projections.attention_inputs
        if encoder is not None:
            attention_inputs = partial(ref.attention_inputs, linear=spark_attention_input)
            assert rows is not None and p is None
            spark = self.spark

            def mlp(x: torch.Tensor, layer: ref.Layer) -> torch.Tensor:
                if spark is not None and x.shape[0] >= spark_gemm.TILE_ROWS:
                    return spark(x, layer)
                return spark_swiglu_down(rows, encoder, *spark_gate_up(x, layer), layer.down_proj)

        elif p is not None:
            mlp = partial(p.mlp, swiglu=rows.swiglu if rows is not None else ref.swiglu)
        elif self.min_live:
            mlp = partial(ref.mlp, linear=spark_gemm.bf16_linear, swiglu=rows.swiglu)
        else:
            mlp = projections.mlp

        row_ops = rows if rows is not None else KERNELS
        capture = self.route.fallback is None
        return ref.Kernels(
            linear=projections.linear,
            attention_inputs=attention_inputs,
            mlp=mlp,
            attention=partial(fa4, varlen=varlen, cu_q=self.cu_q, cu_k=self.cu_k)
            if varlen is not None
            else None,
            centered_norm=row_ops.centered_norm,
            post_norm=row_ops.post_norm,
            post_pre=row_ops.post_pre,
            qk=row_ops.qk,
            attention_gate=row_ops.attention_gate,
            rms_norm=rows.rms_norm if capture else KERNELS.rms_norm,
            context_norm=rows.context_norm
            if capture and self.draft is not None
            else KERNELS.context_norm,
        )

    def _capture_blocker(
        self,
        roles: list[tuple[str, modelopt.Projection]],
        varlen: Varlen | None,
        hw: Hardware | None,
    ) -> str | None:
        weights, draft = self.weights, self.draft
        p, rows = self.projections, self.rows
        if hw is None or not hw.tcgen05:
            return "device or model does not support capture"
        if varlen is None:
            return "FA4 unavailable"
        if rows is None or weights is None:
            return "unsupported target shape"
        if p is None:
            return "no device-count projections"
        if draft is not None:
            if not draft.layers:
                return "no assistant layers"
            c = draft.config
            shape = c.hidden_size, c.num_key_value_heads, c.head_dim
            if shape != (H, DRAFT_HEADS, D):
                return "unsupported assistant shape"
        table = weights.embed
        if isinstance(table, modelopt.NVFP4):
            if table.weight.data_ptr() % 8 or table.weight.shape[1] != H // 2:
                return "unsupported NVFP4 embedding shape or alignment"
        elif not (
            table.dtype == torch.bfloat16
            and table.is_contiguous()
            and table.shape[1] == H
            and table.data_ptr() % 16 == 0
        ):
            return "unsupported embedding format, shape or alignment"
        storage = table.weight if isinstance(table, modelopt.NVFP4) else table
        if storage.numel() >= 2**31:
            return "embedding exceeds 32-bit indexing"
        head = weights.lm_head
        if isinstance(head, modelopt.NVFP4):
            if head.input_scale is not None:
                return "NVFP4 head with input scale"
        elif not isinstance(head, torch.Tensor) or head.ndim != 2 or head.dtype != torch.bfloat16:
            return "unsupported vocabulary head"
        # A reused layer can share destinations, but tying two different
        # roles to one matrix would make the second overwrite the first.
        uses = {}
        for role, weight in roles:
            if weight not in p.args:
                return f"reference projection for {role}"
            if uses.setdefault(weight, role) != role:
                return f"shared projection with conflicting role {role}"
        return None

    def _bound(self, roles: list[tuple[str, modelopt.Projection]]) -> ref.Kernels:
        """Assign destinations once, at the lifetimes in ref._forward.

        The residual and normalized input survive a projection. Attention
        and the MLP do not overlap; the assistant starts after both finish.
        """
        weights, draft, rows = self.weights, self.draft, self.rows
        self.embedding = prefill_rows.Embedding.get_or_build(
            isinstance(weights.embed, modelopt.NVFP4), **STRICT_CHECKS
        )
        self.ids = self.meta.new_zeros(CAPACITY)
        self.last = self.meta.new_zeros(1)
        self.chunk = ref.Chunk(rows.positions, self.cu_q, self.cu_k, self.cu_k)
        empty = weights.norm.new_empty
        self.x, self.y, self.proj = (empty(CAPACITY, H) for _ in range(3))
        self.features = empty(CAPACITY, len(self.taps), H)
        # The paired drain writes its hidden result to gate. The separate
        # products use both planes, then overwrite up with the same result.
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
            self.draft_angles = prefill_rows.Angles(draft.inv_freq)
            dest.update(
                fc=self.proj,
                k_proj=gate.view(-1)[: CAPACITY * width].view(CAPACITY, width),
                v_proj=up.view(-1)[: CAPACITY * width].view(CAPACITY, width),
            )
        # The capture check rejected conflicting roles, so repeated weights share a destination.
        buffers = self.projections.buffers({weight: dest[role] for role, weight in roles})
        ops = self.ops
        return replace(
            ops,
            embed=partial(_embed, rows=rows, op=self.embedding, out=self.proj),
            rms_norm=partial(ops.rms_norm, out=self.x),
            kv=partial(prefill_kv.kv, meta=self.meta, arch=rows.arch),
            logits=partial(_last_logits, last=self.last),
            linear=partial(ops.linear, buffers=buffers),
            attention_inputs=partial(ops.attention_inputs, buffers=buffers),
            mlp=partial(ops.mlp, swiglu=partial(rows.swiglu, out=up), buffers=buffers),
            centered_norm=partial(ops.centered_norm, out=self.y),
            post_norm=partial(ops.post_norm, out=self.x),
            post_pre=partial(ops.post_pre, outputs=(self.x, self.y)),
            qk=partial(ops.qk, outputs=(qn, kn)),
            attention_gate=partial(ops.attention_gate, dst=q),
            attention=partial(ops.attention, out=attn.view(CAPACITY, NQ, D)),
            tap=partial(_tap, self.features),
            context_norm=partial(ops.context_norm, out=self.y)
            if draft is not None
            else ops.context_norm,
            draft_kv=partial(_draft_kv, meta=self.meta, arch=rows.arch, angles=self.draft_angles)
            if draft is not None
            else ops.draft_kv,
        )

    def kernels(self) -> list[tuple]:
        calls = self.projections.kernels() if self.projections is not None else []
        if self.rows is not None:
            draft = self.draft_angles is not None
            calls.extend(
                prefill_rows.kernels(self.rows.arch, embedding=self.embedding, draft=draft)
            )
            if self.capturable:
                calls.extend(
                    prefill_kv.kernels(self.rows.arch, draft=draft, packed=self.kv == NVFP4)
                )
            if self.encoder is not None:
                calls.append((prefill_gemm.compile_activations, self.encoder, self.rows.arch))
            if self.spark is not None:
                calls.extend(self.spark.kernels())
        return calls

    @torch.no_grad()
    def capture(
        self,
        cache: ref.Cache,
        draft_cache: ref.Cache | None,
        *,
        chunk_size: int = CAPACITY,
        overlap: bool = False,
    ) -> "Slot":
        """Prepare a slot on the loading thread, before a worker can launch it."""
        if self.weights is None:
            raise ValueError("Glimmer prefill capture requires bound weights")
        if not 0 < chunk_size <= CAPACITY:
            raise ValueError(f"Glimmer prefill capacity is {CAPACITY} rows")
        if (self.draft is None) != (draft_cache is None):
            raise ValueError("expected a matching Glimmer draft cache")
        _check_cache(cache, self.weights.config, self.weights.embed.device)
        if draft_cache is not None:
            _check_cache(draft_cache, self.draft.config, self.weights.embed.device)
            if draft_cache.max_len < cache.max_len or draft_cache.kv_format == NVFP4:
                raise ValueError("expected a BF16 draft cache covering the target capacity")
        if overlap:
            calls = self.kernels()
            compile_kernels(calls)
            for fn, *args in calls:
                fn(*args)  # Parallel compilation populates disk, not process memory.
        graph, logits, step = None, None, None
        if self.capturable:
            if cache.kv_format != self.kv:
                raise ValueError(f"expected a {self.kv} Glimmer prefill cache")
            if self.kv == NVFP4:
                cache.workspace()  # One layer's BF16 prefix, reused by every slot.
            self.begin(0, 0)  # No page, including a shared prefix, needs to be writable.
            commit = context(self.draft, draft_cache) if draft_cache is not None else None

            step = partial(chunk, self.weights, cache, self.ids, self.chunk, self.taps, commit)
            graph, logits = cuda_device.capture_graph(
                self.meta.device, partial(step, self.bound), partial(self._record, step)
            )
        elif overlap and self.ops.attention is not None:
            self.begin(0, 1)
            prepare_attention(self.weights, cache, self.ops.attention)
        if self.meta.is_cuda:
            self.route.report()
        return Slot(
            self, cache, draft_cache, chunk_size, graph, logits, step, _storage(cache, draft_cache)
        )

    def _record(self, step: Callable[[ref.Kernels], torch.Tensor]) -> torch.Tensor:
        # The one-row ATen tail, including any cuBLAS workspace, lives in
        # the graph pool. Measure it separately from the bound operations.
        def allocations() -> int:
            return torch.cuda.memory_stats(self.meta.device)["allocation.all.allocated"]

        tail = 0

        def logits(weights: ref.Weights, x: torch.Tensor) -> torch.Tensor:
            nonlocal tail
            before = allocations()
            result = self.bound.logits(weights, x)
            tail = allocations() - before
            return result

        before = allocations()
        result = step(replace(self.bound, logits=logits))
        count = allocations() - before - tail
        expected = len(self.weights.layers)  # One V tensor-map array per FA4 layer.
        if count != expected:
            raise RuntimeError(
                f"Glimmer prefill capture made {count} CUDA allocations outside logits, "
                f"expected {expected}"
            )
        return result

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
        if self.capturable:
            torch.sub(self.meta[1:], 1, out=self.last)
            self.last.clamp_min_(0)  # Priming has no live row; its logits are never read.
            if self.draft_angles is not None:
                self.draft_angles.prepare(self.rows.positions)
        return self.ops


def _check_cache(
    cache: ref.Cache,
    config: ref.MuseGlimmerTextConfig | dflash.DFlash2Config,
    device: torch.device,
) -> None:
    if len(cache.where) != config.num_hidden_layers:
        raise ValueError("wrong number of Glimmer cache layers")
    for group in cache.groups:
        store = group.k
        if isinstance(store, NVFP4Planes):
            plane, head_dim = store.codes, store.head_dim
        else:
            plane, head_dim = store, store.shape[-1]
        if (
            plane.ndim != 4
            or plane.device != device
            or group.rows != cache.max_len
            or plane.shape[2] != config.num_key_value_heads
            or head_dim != config.head_dim
        ):
            raise ValueError("expected a single Glimmer cache slot matching the model")


def _storage(cache: ref.Cache, draft: ref.Cache | None) -> tuple:
    # Page moves change the backing, never the virtual addresses in graph nodes.
    return tuple(
        (t.data_ptr(), t.shape, t.stride(), t.dtype)
        for c in (cache, draft)
        if c is not None
        for group in c.groups
        for t in (*planes(group.k), *planes(group.v))
    )


@dataclass(frozen=True)
class Slot:
    """One immutable cache pair and its graph. Slots serialize on the executor stream."""

    binding: Binding
    cache: ref.Cache
    draft_cache: ref.Cache | None
    chunk_size: int
    graph: torch.cuda.CUDAGraph | None
    logits: torch.Tensor | None
    step: Callable[[ref.Kernels], torch.Tensor] | None  # what the graph recorded
    storage: tuple

    @torch.no_grad()
    def prefill(
        self,
        cache: ref.Cache,
        ids: list[int],
        start: int = 0,
        *,
        draft_cache: ref.Cache | None = None,
        reserve: Reserve | None = None,
    ) -> torch.Tensor:
        """Append or overwrite a nonempty suffix, returning independently owned logits."""
        if cache is not self.cache or self.storage != _storage(cache, draft_cache):
            raise ValueError("stale or foreign Glimmer prefill cache")
        b = self.binding
        if self.graph is None:
            return prompt(
                b.weights,
                self.cache,
                ids,
                start,
                chunk_size=self.chunk_size,
                taps=b.taps,
                commit=context(b.draft, self.draft_cache)
                if self.draft_cache is not None
                else None,
                binding=b if b.ops is not KERNELS else None,
                reserve=reserve,
            )
        _validate(cache, ids, start)
        if not b.submitting.acquire(blocking=False):
            raise RuntimeError("concurrent use of a Glimmer prefill binding")
        try:
            parts = (ids[i : i + self.chunk_size] for i in range(0, len(ids), self.chunk_size))
            for position, part in prefill_parts(parts, start, reserve):
                images = vision.has_images(part)
                tokens = vision.vocabulary_ids(part) if images else part
                host = torch.tensor(tokens, dtype=torch.int32, device="cpu", pin_memory=True)
                b.ids[: len(part)].copy_(host, non_blocking=True)
                b.begin(position, len(part))
                if images:
                    # The recorded kernels, uncaptured: only the input embedding differs.
                    logits = self.step(b.weights.images.bind(part, b.bound))
                else:
                    self.graph.replay()
                    logits = self.logits
            return logits.clone()
        finally:
            b.submitting.release()


def warmup_chunks(binding: Binding, chunk: int) -> tuple[int, ...]:
    # A full chunk misses the small Triton MLP tile on either Spark path.
    threshold = spark_gemm.TILE_ROWS if binding.spark is not None else WIDE_ROWS
    if binding.encoder is not None and chunk >= threshold:
        return 17, chunk
    return (chunk,)


def _row_path(gpu: Hardware, fused: bool) -> str:
    if fused:
        return "Warpdrive (16+ rows)" if gpu.gb10 else "Warpdrive"
    if gpu.tcgen05 or gpu.gb10:
        return "eager (unsupported target shape)"
    major, minor = gpu.capability
    return f"eager (compute capability {major}.{minor})"


def bind(weights: ref.Weights, draft: dflash.DFlash2Weights | None, *, kv: str = BF16) -> Binding:
    """Choose the target and DFlash context kernels once per prefill stream."""
    device = weights.embed.device
    if device.type not in {"cuda", "meta"} or not weights.layers:
        return Binding(device, [], None, weights=weights, draft=draft, kv=kv)
    hw = hardware(device)
    fused = supports_rows(weights.config, hw)
    inv = ref.inverse_frequency(weights.config, device) if fused else None
    fields = ref._projections(weights.config).values()
    roles = [(field, getattr(layer, field)) for layer in weights.layers for field, _, _ in fields]
    if draft is not None:
        roles.append(("fc", draft.fc))
        for layer in draft.layers:
            roles.extend((("k_proj", layer.k_proj), ("v_proj", layer.v_proj)))
    encoder = None
    if (
        not hw.tcgen05
        and fused
        and hw.gb10
        and all(
            isinstance(w, modelopt.NVFP4) and w.input_scale is not None
            for layer in weights.layers
            for w in (layer.gate_proj, layer.up_proj, layer.down_proj)
        )
    ):
        encoder = prefill_gemm.Activations.get_or_build(swiglu=True, **STRICT_CHECKS)
    return Binding(device, roles, hw, inv, encoder=encoder, weights=weights, draft=draft, kv=kv)


_bindings: WeakValueDictionary[tuple[int, int, str, int], Binding] = WeakValueDictionary()


def for_serving(
    weights: ref.Weights, draft: dflash.DFlash2Weights | None, *, kv: str = BF16
) -> Binding:
    """Share scratch only between slots serialized by one executor on one stream.

    The binding owns both weight objects, so their ids cannot be reused while
    the entry is live. The stream orders device work; the submission lock
    rejects interleaved input updates and launches on the host.
    """
    device = weights.embed.device
    key = None
    if device.type == "cuda":
        key = id(weights), id(draft), kv, torch.cuda.current_stream(device).cuda_stream
        if (existing := _bindings.get(key)) is not None:
            return existing
    binding = bind(weights, draft, kv=kv)
    if key is not None and binding.capturable:
        _bindings[key] = binding
    return binding


@cache
def _load_fa4(gpu: Hardware) -> tuple[Varlen | None, str]:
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
            return interface._flash_attn_fwd, "FA4"
    return None, f"PyTorch varlen; FA4 not used: {reason}"


def flash_attention(device: torch.device) -> Varlen | None:
    """Select FA4 without replacing PyTorch's process-wide SDPA and flash kernels."""
    return _load_fa4(hardware(device))[0] if device.type == "cuda" else None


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


def _validate(cache: ref.Cache, ids: list[int], start: int) -> None:
    if not ids or start < 0 or start + len(ids) > cache.max_len:
        raise ValueError("expected a nonempty Glimmer prompt suffix within the cache")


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
    reserve: Reserve | None = None,
) -> torch.Tensor:
    """Uncaptured oracle and fallback for an incomplete device-count binding."""
    _validate(cache, ids, start)
    if binding is not None and chunk_size > CAPACITY:
        raise ValueError(f"Glimmer prefill capacity is {CAPACITY} rows")
    images = vision.has_images(ids)
    vocabulary = vision.vocabulary_ids(ids) if images else ids
    tokens = torch.tensor(vocabulary, device=weights.embed.device, dtype=torch.long)
    for offset, part in prefill_parts(tokens.split(chunk_size), start, reserve):
        kernels = binding.begin(offset, len(part)) if binding is not None else KERNELS
        if images:
            row = offset - start
            kernels = weights.images.bind(ids[row : row + len(part)], kernels)
        logits = chunk(weights, cache, part, offset, taps, commit, kernels)
    return logits

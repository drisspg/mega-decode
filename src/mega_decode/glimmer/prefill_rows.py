"""Glimmer prefill rows: one fixed grid per operation, with [start, live] on CUDA.

The target prefill oracle at M >= 16 defines the reduction tree for *every* row.
No kernel reads or writes a padding row. Single-role CTAs have no channels or
cross-CTA dependencies. The only inter-warp exchange is in Centered below.

Binding supplies capacity-shaped destinations before capture. Compact eager
calls keep the same capacity grid but expose only the input's physical rows.
"""

import math
from types import SimpleNamespace
from typing import Literal

import cutlass
import torch
from attn_gym.warpdrive import Local, NamedBarrier, SmemPlan, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Uint8, cute

from mega_decode.glimmer.dims import H
from mega_decode.glimmer.prefill_config import CAPACITY
from mega_decode.megakernel.act_quant import f32_op
from mega_decode.megakernel.constants import HEAD_DIM, STRICT_CHECKS
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.kv_quant import nvfp4_kv_words16
from mega_decode.megakernel.regmath import load_frag, sigmoid_gate_bf16

NQ, NKV, D = 32, 2, HEAD_DIM
Q, K, MLP = NQ * D, NKV * D, 19968
WARPS = 4
THREADS = WARPS * 32
HEAD_GROUPS = math.ceil((NQ + NKV) / WARPS)


@cute.jit
def _inv_rms(part, width: cutlass.Constexpr, eps):
    total = part[0] + part[1] + part[2] + part[3]
    for j in cutlass.range_constexpr(5):
        total += cute.arch.shuffle_sync_bfly(total, offset=16 >> j)
    return cute.math.rsqrt(f32_op("mul.rn", total, Float32(1 / width)) + eps, fastmath=True)


class Embedding(WarpSpecialized):
    """One CTA per live token. Padding IDs need not be valid vocabulary indices."""

    def __init__(self, quantized: bool):
        self.quantized = quantized
        self.smem_plan = SmemPlan()

    def get_name(self) -> str:
        return "glimmer_prefill_embed_nvfp4" if self.quantized else "glimmer_prefill_embed_bf16"

    @role(warps=range(WARPS))
    @cute.jit
    def compute(self, p, *, me: Local):
        meta, table, ids, out = p.tensors
        row, _, _ = cute.arch.block_idx()
        if row < meta[1]:
            for group in cutlass.range(me.tid, H // 16, THREADS):
                if cutlass.const_expr(self.quantized):
                    codes, scales, scale = table
                    token = ids[row]
                    words = nvfp4_kv_words16(codes[token, None], scales[token, None], group * 16)
                    values = cute.make_rmem_tensor(16, BFloat16)
                    packed = cute.recast_tensor(values, Int32)
                    for i in cutlass.range_constexpr(8):
                        packed[i] = words[i]
                    values.store((values.load().to(Float32) * scale[0]).to(BFloat16))
                else:
                    values = load_frag(table[ids[row], None], group * 16, 16)
                cute.local_tile(out[row, None], (16,), (group,)).store(values.load())

    @cute.kernel
    def kernel(self, args):
        self.begin_roles(layouts={})
        self.run_roles(SimpleNamespace(tensors=args), entry_sync=False)

    @cute.jit
    def __call__(self, meta, table, ids, out, stream: cuda.CUstream):
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((meta, table, ids, out)).launch(
            **self.launch_config(grid=(CAPACITY, 1, 1)), stream=stream
        )


class Centered(WarpSpecialized):
    """One row per CTA. All 128 threads publish one partial then rendezvous.

    The paired form publishes the BF16 residual into separate shared storage;
    the intervening rendezvous also protects reuse of Sums by the second norm.
    All guards around syncs are uniform for the CTA.
    """

    def __init__(self, pair: bool, mode: Literal["centered", "input", "context"] = "centered"):
        self.pair = pair
        self.mode = mode
        self.sync = NamedBarrier(threads=THREADS)
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("Sums", Float32, align=16)
        if pair:
            self.smem_plan.buffer("Residual", BFloat16, align=16)

    def get_name(self) -> str:
        return "glimmer_prefill_row_pair" if self.pair else f"glimmer_prefill_row_{self.mode}"

    @cute.jit
    def scale(self, src, eps, me):
        # ATen Reduce.cuh: 32 lanes x four streams, 52 FP32 additions per stream.
        total = Float32(0)
        for i in cutlass.range_constexpr(H // THREADS):
            v = Float32(src[me.tid + i * THREADS])
            total += f32_op("mul.rn", v, v)
        shared = self.buffer("Sums")
        shared[me.tid] = total
        self.sync.sync()
        part = load_frag(shared, me.lane * 4, 4)
        return _inv_rms(part, H, eps)

    @cute.jit
    def normalize(self, src, w, dst, eps, residual, add, stash, me):
        inv = self.scale(src, eps, me)
        for i in cutlass.range_constexpr((H // 8 + THREADS - 1) // THREADS):
            tile = me.tid + i * THREADS
            if tile < H // 8:
                x = load_frag(src, tile * 8, 8).load().to(Float32)
                if cutlass.const_expr(self.mode == "centered"):
                    weight = load_frag(w, tile * 8, 8).load().to(Float32)
                    y = (x * inv * (1.0 + weight)).to(BFloat16)
                else:
                    y = (x * inv).to(BFloat16)
                    if cutlass.const_expr(self.mode == "context"):
                        # The assistant rounds normalized activations before the weight.
                        y = y * load_frag(w, tile * 8, 8).load()
                if cutlass.const_expr(residual is not None):  # noqa: SIM102 (static ABI guard)
                    if add != 0:
                        y = load_frag(residual, tile * 8, 8).load() + y
                cute.local_tile(dst, (8,), (tile,)).store(y)
                if cutlass.const_expr(stash is not None):
                    cute.local_tile(stash, (8,), (tile,)).store(y)

    @role(warps=range(WARPS))
    @cute.jit
    def compute(self, p, *, me: Local):
        meta, x, w, residual, out, eps, add, second = p.tensors
        row, _, _ = cute.arch.block_idx()
        if row < meta[1]:
            stash = self.buffer("Residual") if cutlass.const_expr(self.pair) else None
            self.normalize(
                x[row, None],
                w,
                out[row, None],
                eps,
                residual[row, None] if cutlass.const_expr(self.mode == "centered") else None,
                add,
                stash,
                me,
            )
            if cutlass.const_expr(self.pair):
                self.sync.sync()
                next_w, next_out, next_eps = second
                self.normalize(stash, next_w, next_out[row, None], next_eps, None, 0, None, me)

    @cute.kernel
    def kernel(self, args):
        layouts = {"Sums": cute.make_layout(THREADS)}
        if cutlass.const_expr(self.pair):
            layouts["Residual"] = cute.make_layout(H)
        self.begin_roles(layouts=layouts)
        self.run_roles(SimpleNamespace(tensors=args), entry_sync=False)

    @cute.jit
    def __call__(
        self, meta, x, w, residual, out, eps: Float32, add: Int32, second, stream: cuda.CUstream
    ):
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((meta, x, w, residual, out, eps, add, second)).launch(
            **self.launch_config(grid=(out.shape[0], 1, 1)), stream=stream
        )


@cute.jit
def normalized_head(vals, eps):
    squares = cute.make_rmem_tensor(4, Float32)
    for j in cutlass.range_constexpr(4):
        a = Float32(vals[j])
        squares[j] = f32_op("mul.rn", a, a)
    inv = _inv_rms(squares, D, eps)
    return (vals.load().to(Float32) * inv).to(BFloat16)


@cute.jit
def rotate_half(norm, cos, sin, lane):
    # Both halves of a rotate-half pair use the same angle.
    c = load_frag(cos, (lane % 16) * 4, 4)
    s = load_frag(sin, (lane % 16) * 4, 4)
    frag = cute.make_rmem_tensor(4, BFloat16)
    frag.store(norm)
    for j in cutlass.range_constexpr(4):
        local = Float32(frag[j])
        other = cute.arch.shuffle_sync_bfly(local, offset=16)
        # Keep both BF16 rounds: vector math can contract into an FMA, and
        # the integer bf16_round shortcut maps some NaNs to signed zero.
        partner = cutlass.select_(lane < 16, -other, other)
        direct = BFloat16(f32_op("mul.rn", local, Float32(c[j])))
        cross = BFloat16(f32_op("mul.rn", partner, Float32(s[j])))
        frag[j] = BFloat16(Float32(direct) + Float32(cross))
    return frag.load()


class QK(WarpSpecialized):
    """One warp per 128-component Q/K head. Four consecutive values per lane."""

    def __init__(self):
        self.smem_plan = SmemPlan()

    def get_name(self) -> str:
        return "glimmer_prefill_row_qk"

    @cute.jit
    def head(self, x, dst, idx, eps, scale, cos, sin, rotate, lane, query: cutlass.Constexpr):
        first = idx * D + lane * 4
        vals = load_frag(x, first, 4)
        norm = normalized_head(vals, eps)
        if cutlass.const_expr(query):
            norm = (norm.to(Float32) * scale).to(BFloat16)
        if rotate != 0:
            norm = rotate_half(norm, cos, sin, lane)
        cute.local_tile(dst, (4,), (first // 4,)).store(norm)

    @role(warps=range(WARPS))
    @cute.jit
    def compute(self, p, *, me: Local):
        meta, q, k, qo, ko, cos, sin, eps, scale, rotate = p.tensors
        block, first, _ = cute.arch.block_idx()
        for row in cutlass.range(first, meta[1], cute.arch.grid_dim()[1], unroll=1):
            head = block * WARPS + me.warp
            if head < NQ:
                self.head(
                    q[row, None],
                    qo[row, None],
                    head,
                    eps,
                    scale,
                    cos[row, None],
                    sin[row, None],
                    rotate,
                    me.lane,
                    True,
                )
            else:
                if head < NQ + NKV:
                    self.head(
                        k[row, None],
                        ko[row, None],
                        head - NQ,
                        eps,
                        scale,
                        cos[row, None],
                        sin[row, None],
                        rotate,
                        me.lane,
                        False,
                    )

    @cute.kernel
    def kernel(self, args):
        self.begin_roles(layouts={})
        self.run_roles(SimpleNamespace(tensors=args), entry_sync=False)

    @cute.jit
    def __call__(
        self,
        meta,
        q,
        k,
        qo,
        ko,
        cos,
        sin,
        eps: Float32,
        scale: Float32,
        rotate: Int32,
        workers: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((meta, q, k, qo, ko, cos, sin, eps, scale, rotate)).launch(
            **self.launch_config(grid=(HEAD_GROUPS, workers, 1)), stream=stream
        )


class Gate(WarpSpecialized):
    """Each CTA walks live rows for one column tile. Round each gate before multiplying."""

    def __init__(self):
        self.smem_plan = SmemPlan()

    def get_name(self) -> str:
        return "glimmer_prefill_row_gate"

    @role(warps=range(WARPS))
    @cute.jit
    def compute(self, p, *, me: Local):
        meta, gate, other, out, silu = p.tensors
        block, first, _ = cute.arch.block_idx()
        tile = block * THREADS + me.tid
        live = cutlass.select_(tile * 8 < out.shape[1], meta[1], Int32(0))
        for row in cutlass.range(first, live, cute.arch.grid_dim()[1], unroll=1):
            g = load_frag(gate[row, None], tile * 8, 8)
            v = load_frag(other[row, None], tile * 8, 8)
            dst = cute.local_tile(out[row, None], (8,), (tile,))
            if silu == 0:
                for i in cutlass.range_constexpr(8):
                    v[i] = sigmoid_gate_bf16(v[i], g[i])
                dst.store(v.load())
            else:
                x = g.load().to(Float32)
                activation = (x / (1.0 + cute.math.exp(-x))).to(BFloat16)
                dst.store(activation * v.load())

    @cute.kernel
    def kernel(self, args):
        self.begin_roles(layouts={})
        self.run_roles(SimpleNamespace(tensors=args), entry_sync=False)

    @cute.jit
    def __call__(self, meta, gate, other, out, silu: Int32, workers: Int32, stream: cuda.CUstream):
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((meta, gate, other, out, silu)).launch(
            **self.launch_config(grid=(cute.ceil_div(out.shape[1], THREADS * 8), workers, 1)),
            stream=stream,
        )


def _bf(width: int | cute.SymInt) -> cute.Tensor:
    return make_fake_compact_tensor(BFloat16, (cute.sym_int(), width))


@jit_cache
def compile_rows(op: Centered | QK | Gate | Embedding, gpu_arch: str):
    """No token count, alignment class or replay state enters the cache key."""
    meta = make_fake_compact_tensor(Int32, (2,), assumed_align=4)
    if isinstance(op, Embedding):
        tensor = make_fake_compact_tensor
        vocab = cute.sym_int()
        if op.quantized:
            table = (
                tensor(Uint8, (vocab, H // 2), assumed_align=8),
                tensor(Uint8, (vocab, H // 16), assumed_align=1),
                tensor(Float32, (1,), assumed_align=4),
            )
        else:
            table = tensor(BFloat16, (vocab, H))
        args = table, tensor(Int32, (CAPACITY,)), tensor(BFloat16, (CAPACITY, H))
    elif isinstance(op, Centered):
        w = None if op.mode == "input" else make_fake_compact_tensor(BFloat16, (H,))
        second = (w, _bf(H), Float32(1)) if op.pair else None
        args = (_bf(H), w, _bf(H), _bf(H), Float32(1), Int32(1), second)
    elif isinstance(op, QK):
        args = (
            _bf(Q),
            _bf(K),
            _bf(Q),
            _bf(K),
            _bf(D // 2),
            _bf(D // 2),
            Float32(1),
            Float32(1),
            Int32(1),
            Int32(1),
        )
    else:
        width = cute.sym_int(divisibility=8)
        args = (_bf(width), _bf(width), _bf(width), Int32(1), Int32(1))
    return compile_tvm_ffi(op, meta, *args, gpu_arch=gpu_arch)


def _ops(checked: bool) -> tuple[Centered, Centered, QK, Gate, Centered, Centered]:
    opts = {**STRICT_CHECKS, "checked": checked}
    return (
        Centered.get_or_build(False, **opts),
        Centered.get_or_build(True, **opts),
        QK.get_or_build(**opts),
        Gate.get_or_build(**opts),
        Centered.get_or_build(False, "input", **opts),
        Centered.get_or_build(False, "context", **opts),
    )


def kernels(arch: str, *, embedding: Embedding | None = None, draft: bool = False) -> list[tuple]:
    *ops, input_norm, context = _ops(checked=False)
    if embedding is not None or draft:
        ops.append(input_norm)
    if draft:
        ops.append(context)
    if embedding is not None:
        ops.append(embedding)
    return [(compile_rows, op, arch) for op in ops]


class Angles:
    """Half a rotate-half table; the two halves use identical frequencies."""

    def __init__(self, inv: torch.Tensor):
        self.inv = inv
        self.phase = inv.new_empty((CAPACITY, D // 2))
        self.cos = self.phase.new_empty(self.phase.shape, dtype=torch.bfloat16)
        self.sin = torch.empty_like(self.cos)

    def prepare(self, positions: torch.Tensor) -> None:
        torch.mul(positions[:, None], self.inv, out=self.phase)
        torch.cos(self.phase, out=self.cos)
        torch.sin(self.phase, out=self.sin)


class Rows:
    """Bind one stream's device [start, live] descriptor and RoPE frequencies.

    The caller guarantees start >= 0 and 0 <= live <= physical rows <=
    CAPACITY. Zero live rows skip all work. A graph keeps every address and shape
    fixed. Eager projections can instead pass compact prefix views: return
    the same number of physical rows as the input.
    """

    def __init__(self, meta: torch.Tensor, inv: torch.Tensor, *, checked: bool = False):
        assert (
            (meta.is_cuda or meta.is_meta)
            and meta.shape == (2,)
            and meta.dtype == torch.int32
            and meta.is_contiguous()
        )
        assert inv.shape == (D // 2,) and inv.dtype == torch.float32 and inv.device == meta.device
        self.meta = meta
        self.device = meta.device
        self.offsets = torch.arange(CAPACITY, dtype=torch.float32, device=self.device)
        self.positions = torch.empty_like(self.offsets)
        self.angles = Angles(inv)
        hw = hardware(self.device)
        self.arch = hw.gpu_arch
        # Bound the cost of checking empty tiles on short replays. On GB300,
        # 16 CTAs/SM saturated QK without the short-row cost of a full grid.
        self.workers = hw.sms * 16
        self.single, self.pair, self.heads, self.gate, self.input, self.context = _ops(checked)

    def prepare_angles(self) -> None:
        """Form the absolute BF16 table once per chunk, from the replay's start."""
        torch.add(self.offsets, self.meta[0], out=self.positions)
        self.angles.prepare(self.positions)

    def _check(self, *tensors: torch.Tensor) -> None:
        for t in tensors:
            assert (
                t.device == self.device
                and t.dtype == torch.bfloat16
                and t.is_contiguous()
                and t.data_ptr() % 16 == 0
            )

    def _output(
        self, x: torch.Tensor, out: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Kernel destination and caller view. Only uncaptured inputs can be compact."""
        if out is None:
            storage = x.new_empty(CAPACITY, x.shape[1])
            return storage, storage.narrow(0, 0, x.shape[0])
        self._check(out)
        if out.shape != x.shape:
            raise ValueError(f"expected a row output matching {tuple(x.shape)}")
        return out, out

    def rms_norm(
        self, x: torch.Tensor, eps: float, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        self._check(x)
        out, result = self._output(x, out)
        compile_rows(self.input, self.arch)(self.meta, x, None, x, out, eps, 0, None)
        return result

    def context_norm(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        self._check(x, weight)
        out, result = self._output(x, out)
        compile_rows(self.context, self.arch)(self.meta, x, weight, x, out, eps, 0, None)
        return result

    def centered_norm(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        self._check(x, weight)
        out, result = self._output(x, out)
        compile_rows(self.single, self.arch)(self.meta, x, weight, x, out, eps, 0, None)
        return result

    def post_norm(
        self,
        residual: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._check(residual, x, weight)
        out, result = self._output(x, out)
        compile_rows(self.single, self.arch)(self.meta, x, weight, residual, out, eps, 1, None)
        return result

    def post_pre(
        self,
        residual: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        next_weight: torch.Tensor,
        next_eps: float,
        *,
        outputs: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return both the tapped residual and its input to the next projection."""
        self._check(residual, x, weight, next_weight)
        out, y = outputs or (None, None)
        (out, post), (y, pre) = self._output(x, out), self._output(x, y)
        compile_rows(self.pair, self.arch)(
            self.meta, x, weight, residual, out, eps, 1, (next_weight, y, next_eps)
        )
        return post, pre

    def qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        eps: float,
        q_scale: float,
        rotate: bool,
        *,
        outputs: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._check(q, k)
        qo, ko = outputs or (None, None)
        (qo, q_result), (ko, k_result) = self._output(q, qo), self._output(k, ko)
        compile_rows(self.heads, self.arch)(
            self.meta,
            q,
            k,
            qo,
            ko,
            self.angles.cos,
            self.angles.sin,
            eps,
            q_scale,
            int(rotate),
            math.ceil(self.workers / HEAD_GROUPS),
        )
        return q_result.view(-1, NQ, D), k_result.view(-1, NKV, D)

    def _gated(
        self, gate: torch.Tensor, other: torch.Tensor, silu: bool, out: torch.Tensor | None
    ) -> torch.Tensor:
        self._check(gate, other)
        assert (
            gate.shape == other.shape and gate.ndim == 2 and gate.shape[1] == (MLP if silu else Q)
        )
        out, result = self._output(gate, out)
        tiles = math.ceil(gate.shape[1] / (THREADS * 8))
        compile_rows(self.gate, self.arch)(
            self.meta, gate, other, out, int(silu), math.ceil(self.workers / tiles)
        )
        return result

    def swiglu(
        self, gate: torch.Tensor, up: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self._gated(gate, up, True, out)

    def attention_gate(
        self, out: torch.Tensor, gate: torch.Tensor, *, dst: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self._gated(gate, out, False, dst)

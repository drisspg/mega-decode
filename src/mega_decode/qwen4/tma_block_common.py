"""Cooperative Qwen4 block half: stream immutable HC and body matrices through one TMA ring.

A work item produces finite tiles of ordinary global memory, followed by a CTA-local join
and a GPU release of its epoch flag. Consumers acquire the producers' flags before a local
barrier. LOW normalizes one stream and publishes its inverse RMS and partial 32-row HC
down tile as tagged words. A MIX job combines four streams for eight features per weight tile.
The body receives all mixed rows in SMEM before its first compute item. All CTAs reside concurrently
and all tables are producer-before-consumer, including between two items of the same CTA.

Warp 8 issues four 4 KiB swizzled TMA boxes per ring stage. Warps 0..7 wait for the stage,
run the shared multi-token MMA in registers, then release it. Compute's strictly local SMEM
is ordered by its named barrier. A half's tables, scratch, flags, and generation belong to
one stream; never overlap launches on the same runner.
"""

from types import SimpleNamespace

import cutlass
import torch
from attn_gym.warpdrive import (
    Consumer,
    Local,
    NamedBarrier,
    Producer,
    Ring,
    SmemPlan,
    StageView,
    StaticPersistent,
    Tma,
    Warps,
    WarpSpecialized,
    WorkCursor,
    WorkStream,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from mega_decode.megakernel import launch
from mega_decode.megakernel.constants import (
    BACKOFF_NS,
    BOX,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    DBUF_FLOATS,
    MMA_N,
    RED_VALUES,
    ROWS,
    STAGE_BYTES,
    TILE_K,
    X_PAD,
)
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.multi_gemv import finish, gemv_bf16
from mega_decode.megakernel.regmath import (
    bf16_round,
    cta_sum,
    load_tile,
    red_layout,
    store_vec,
)
from mega_decode.megakernel.ring import (
    box_layout,
    load_boxes,
    ring_stages,
    swizzled_atom,
    tma_partition,
)
from mega_decode.megakernel.table import InstructionTable
from mega_decode.megakernel.tagged import advance_epoch, fetch, publish
from mega_decode.qwen4 import common, geometry
from mega_decode.qwen4.hc import STREAMS, down_activation, gate, inject_residual, inject_scale

NOP, LOW, MIX, SCALE = range(4)
MIX_TILES = 2


def block_stages(device: torch.device, fixed: int) -> int:
    """Keep the eight-stage ring when it fits alongside the half's local storage."""
    fixed += 4 * (DBUF_FLOATS + COMPUTE_WARPS * RED_VALUES)
    return min(8, ring_stages(fixed, None, smem_bytes=hardware(device).smem_bytes))


def input_bytes(tokens: int, hidden: int, aux_width: int) -> int:
    return 2 * tokens * (hidden + aux_width + 2 * X_PAD)


def mixer_bytes(tokens: int, hidden: int, width: int) -> int:
    if tokens <= geometry.MAX_VERIFY_TOKENS:
        return input_bytes(tokens, hidden, width)
    return 2 * tokens * (max(hidden, width // 2) + X_PAD)


@dsl_user_op
def acquire_payload(*, loc=None, ip=None):
    """Pair the successful relaxed poll with the producer's release before reading its payload."""
    llvm.fence(llvm.AtomicOrdering.acquire, syncscope="device", loc=loc, ip=ip)


class TmaBlockKernel(WarpSpecialized):
    def __init__(
        self, tokens, hidden, rank, eps, stages=8, aux_width=512, sequences=1, panelled=False
    ):
        self.sequences, self.steps = sequences, geometry.block_steps(tokens, sequences)
        self.cache_prefix = () if sequences == 1 else (sequences,)
        self.sequence_key = "" if sequences == 1 else f"_b{sequences}"
        if not 0 < rank <= hidden or hidden % TILE_K or rank % TILE_K:
            raise ValueError("TMA HC needs aligned hidden/rank rows, 0 < rank <= hidden")
        self.tokens, self.hidden, self.rank, self.eps = tokens, hidden, rank, eps
        self.aux_width = aux_width // 2 if panelled else aux_width
        self.mix_jobs = hidden // (MIX_TILES * ROWS // STREAMS)
        self.fscale = self.mix_jobs
        self.fbody = self.fscale + STREAMS
        self.smem_plan = SmemPlan()
        self.w = Ring(
            stages,
            Tma(STAGE_BYTES),
            Warps,
            buffer={"WS": self.smem_plan.buffer("WS", BFloat16, align=1024)},
        )
        # Warpdrive sizes overlapping storage from the first view.
        root, other = ("A", "X") if panelled and self.aux_width > hidden else ("X", "A")
        storage = self.smem_plan.buffer(root, BFloat16, align=16)
        self.smem_plan.buffer(other, BFloat16, align=16, overlaps=storage if panelled else None)
        self.smem_plan.buffer("DB", Float32, align=16)
        self.smem_plan.buffer("RED", Float32, align=16)
        self.sync = NamedBarrier(threads=COMPUTE_THREADS)
        self.work = WorkStream(mapping=InstructionTable(4), schedule=StaticPersistent())

    def hc_rows(self):
        return (
            [[LOW, row, s] for row in range(self.rank // ROWS) for s in range(STREAMS)]
            + [[SCALE, s, 0] for s in range(STREAMS)]
            + [[MIX, tile, 0] for tile in range(self.mix_jobs)]
        )

    def body_layouts(self):
        return {}

    @property
    def body_workspace(self):
        return {}

    @cute.jit
    def inject(self, p, token, col, y):
        for s in cutlass.range_constexpr(STREAMS):
            j = s * self.hidden + col
            p.out[token, j] = inject_residual(
                Float32(p.h[token, j]), y, Float32(p.scales[token, s])
            )

    @cute.jit
    def signal(self, p, i, me):
        common.signal_flag(self.sync, p.flags, i, p.epoch, me)

    @cute.jit
    def wait(self, p, start, count: cutlass.Constexpr, me):
        if cutlass.const_expr(count >= 32):
            # One warp polls a late producer before all eight hit the flag array.
            if me.warp == 0:
                common.poll_flags(p.flags, start + count - 1, p.epoch, "relaxed")
            self.sync.sync()
        for j in cutlass.range_constexpr(cute.ceil_div(count, COMPUTE_THREADS)):
            i = j * COMPUTE_THREADS + me.tid
            if me.warp * 32 + j * COMPUTE_THREADS < count:
                flag = start + cutlass.min(i, count - 1)
                common.poll_flags(p.flags, flag, p.epoch, "relaxed")
                acquire_payload()
        self.sync.sync()

    @cute.jit
    def multiply(self, p, w, x, tiles: cutlass.Constexpr, me):
        rows = [min(t, self.tokens - 1) for t in range(MMA_N)]
        acc, w = gemv_bf16(w, x, rows, 0, tiles, me.warp, me.lane)
        return finish(acc, p.db, self.sync, me.warp, me.lane, me.tid), w

    @cute.jit
    def project_panels(self, p, w, src, me):
        """After the last input projection, reuse X for two consecutive O panels.

        Eight full gated rows alone leave less than two TMA stages on GB10. Keep
        the four FP32 partials live across panels, in the original K order.
        """
        rows = [min(t, self.tokens - 1) for t in range(MMA_N)]
        n = self.aux_width
        acc = [Float32(0)] * 4
        for panel in cutlass.range_constexpr(2):
            self.sync.sync()
            for j in cutlass.range_constexpr(self.tokens * n // (8 * COMPUTE_THREADS)):
                i = me.tid + j * COMPUTE_THREADS
                t, col = i // (n // 8), i % (n // 8)
                if cutlass.const_expr(src.element_type == Int64):
                    offset = (t * 2 + panel) * n + col * 8
                    vals = cute.make_rmem_tensor(8, Float32)
                    fetch([(src, offset, 8)], vals, p.epoch, uniform=True, backoff=BACKOFF_NS)
                    store_vec(p.a[t, None], col * 8, vals, 8)
                else:
                    frag = load_tile(src[t, None], panel * (n // 8) + col, 8)
                    cute.autovec_copy(frag, cute.local_tile(p.a[t, None], (8,), (col,)))
            self.sync.sync()
            acc, w = gemv_bf16(w, p.a, rows, 0, n // TILE_K, me.warp, me.lane, acc)
        return finish(acc, p.db, self.sync, me.warp, me.lane, me.tid), w

    @cute.jit
    def copy_x(self, x, src, me):
        n = src.shape[1]
        self.sync.sync()
        for j in cutlass.range_constexpr(cute.ceil_div(self.tokens * (n // 8), COMPUTE_THREADS)):
            idx = me.tid + j * COMPUTE_THREADS
            if idx < self.tokens * (n // 8):
                t, col = idx // (n // 8), idx % (n // 8)
                frag = load_tile(src[t, None], col, 8)
                cute.autovec_copy(frag, cute.local_tile(x[t, None], (8,), (col,)))
        self.sync.sync()

    @cute.jit
    def normalize_low_input(self, p, tile, stream, me):
        """All LOW tiles normalize locally. One tile publishes its stream's scalar inverses,
        so SCALE and MIX can reconstruct just the normalized features they consume.
        """
        n = self.hidden // COMPUTE_THREADS
        values = cute.make_rmem_tensor((n, self.tokens), Float32)
        weights = cute.make_rmem_tensor(n, Float32)
        squares = cute.make_rmem_tensor(self.tokens, Float32)
        squares.fill(0)
        for j in cutlass.range_constexpr(n):
            col = stream * self.hidden + j * COMPUTE_THREADS + me.tid
            weights[j] = 1 + Float32(p.norm[col])
            for t in cutlass.range_constexpr(self.tokens):
                x = Float32(p.h[t, col])
                values[j, t] = x
                squares[t] += x * x
        totals = cta_sum(
            p.red, self.sync, [squares[t] for t in range(self.tokens)], 0, me.warp, me.lane
        )
        for t in cutlass.range_constexpr(self.tokens):
            inv = cute.math.rsqrt(totals[t] / self.hidden + self.eps)
            if (tile == 0) & (me.tid == 0):
                publish(p.inverse, t * STREAMS + stream, inv, p.epoch)
            for j in cutlass.range_constexpr(n):
                col = j * COMPUTE_THREADS + me.tid
                p.x[t, col] = BFloat16(values[j, t] * inv * weights[j])
        self.sync.sync()

    @cute.jit
    def norm_value(self, p, t, col, inv):
        return Float32(BFloat16(Float32(p.h[t, col]) * inv * (1 + Float32(p.norm[col]))))

    @cute.jit
    def scale(self, p, s, me):
        inverses = cute.make_rmem_tensor(self.tokens * STREAMS, Float32)
        fetch(
            [(p.inverse, 0, self.tokens * STREAMS)],
            inverses,
            p.epoch,
            uniform=True,
            backoff=BACKOFF_NS,
        )
        vals = cute.make_rmem_tensor((self.tokens,), Float32)
        vals.fill(0)
        for j in cutlass.range_constexpr(self.hidden * STREAMS // COMPUTE_THREADS):
            col = j * COMPUTE_THREADS + me.tid
            wi = Float32(p.inject[s, col])
            for t in cutlass.range_constexpr(self.tokens):
                x = self.norm_value(
                    p, t, col, inverses[t * STREAMS + j // (self.hidden // COMPUTE_THREADS)]
                )
                vals[t] += wi * x
        sums = cta_sum(
            p.red, self.sync, [vals[t] for t in range(self.tokens)], 0, me.warp, me.lane
        )
        if me.tid == 0:
            for t in cutlass.range_constexpr(self.tokens):
                p.scales[t, s] = BFloat16(inject_scale(sums[t]))
        self.signal(p, self.fscale + s, me)

    @cute.jit
    def collect_low(self, p, me):
        steps = self.tokens * self.rank // COMPUTE_THREADS
        vals = cute.make_rmem_tensor(steps * STREAMS, Float32)
        segments = [
            (p.parts, (j * COMPUTE_THREADS + me.tid) * STREAMS, STREAMS) for j in range(steps)
        ]
        fetch(segments, vals, p.epoch, uniform=True, backoff=BACKOFF_NS)
        for j in cutlass.range_constexpr(steps):
            idx = j * COMPUTE_THREADS + me.tid
            t, r = idx // self.rank, idx % self.rank
            z = Float32(0)
            for s in cutlass.range_constexpr(STREAMS):
                z += vals[j * STREAMS + s]
            p.x[t, r] = BFloat16(down_activation(z))
        self.sync.sync()

    @role(warps=COMPUTE_WARPS)
    @cute.jit
    def load(self, p, *, w: Producer, work: WorkCursor, me: Local):
        w = w.views(WS=p.dest)
        count = Int32(-1)
        while work.valid:
            op, tile, u, _ = work.item
            if op == LOW:
                w = load_boxes(
                    w,
                    p.atoms[0],
                    p.tiles[0],
                    tile,
                    u * (self.hidden // TILE_K),
                    self.hidden // TILE_K,
                    "WS",
                )
            elif op == MIX:
                for i in cutlass.range_constexpr(MIX_TILES):
                    w = load_boxes(
                        w,
                        p.atoms[1],
                        p.tiles[1],
                        tile * MIX_TILES + i,
                        0,
                        self.rank // TILE_K,
                        "WS",
                    )
            elif op >= 4:
                w, count = self.load_body(p, w, op, tile, u, count, me)
            work.advance()
        return w, work

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p, *, w: Consumer, work: WorkCursor, me: Local):
        count, mixed, ranked = Int32(-1), Int32(0), Int32(0)
        t = me.tid % MMA_N
        row = me.tid // MMA_N
        while work.valid:
            op, tile, u, _ = work.item
            if op == NOP:
                pass  # Preserve opcode zero as a no-op in caller-supplied work tables.
            elif op == LOW:
                self.normalize_low_input(p, tile, u, me)
                v, w = self.multiply(p, w, p.x, self.hidden // TILE_K, me)
                if t < self.tokens:
                    publish(p.parts, (t * self.rank + tile * ROWS + row) * STREAMS + u, v, p.epoch)
            elif op == SCALE:
                self.scale(p, tile, me)
            elif op == MIX:
                normed_values = cute.make_rmem_tensor(MIX_TILES, Float32)
                token = cutlass.min(t, self.tokens - 1)
                stream = row % STREAMS
                inv = common.tagged_value(p.inverse, token * STREAMS + stream, p.epoch)
                for i in cutlass.range_constexpr(MIX_TILES):
                    feature = (tile * MIX_TILES + i) * (ROWS // STREAMS) + row // STREAMS
                    normed_values[i] = self.norm_value(
                        p, token, stream * self.hidden + feature, inv
                    )
                if ranked == 0:
                    self.collect_low(p, me)
                    ranked = 1
                for i in cutlass.range_constexpr(MIX_TILES):
                    v, w = self.multiply(p, w, p.x, self.rank // TILE_K, me)
                    j = (tile * MIX_TILES + i) * (ROWS // STREAMS) + row // STREAMS
                    v = bf16_round(gate(bf16_round(v)) * normed_values[i])
                    v += cute.arch.shuffle_sync_bfly(v, offset=8)
                    v += cute.arch.shuffle_sync_bfly(v, offset=16)
                    if (row % STREAMS == 0) & (t < self.tokens):
                        p.mixed[t, j] = BFloat16(v / STREAMS)
                self.signal(p, tile, me)
            else:
                if mixed == 0:
                    self.wait(p, 0, self.mix_jobs, me)
                    self.copy_x(p.x, p.mixed, me)
                    mixed = 1
                w, count = self.compute_body(p, w, op, tile, u, count, me)
            work.advance()
        if cutlass.const_expr(p.state.shape[0] == 2):
            advance_epoch(p.state, p.epoch, me.tid)
        return w, work

    @property
    def workspace_specs(self):
        t, h, r = self.tokens, self.hidden, self.rank
        return self.body_workspace | {
            "inverse": (Int64, (t * STREAMS,)),
            "parts": (Int64, (t * r * STREAMS,)),
            "mixed": (BFloat16, (t, h)),
            "scales": (BFloat16, (t, STREAMS)),
            "flags": (Int32, (self.fbody + self.nbody_flags,)),
        }

    @cute.kernel
    def kernel(self, atoms, gtensors, misc, body, workbufs, state, bound):
        self.begin_roles(
            work=bound,
            layouts={
                "WS": box_layout(self.w.n),
                "X": cute.make_layout((self.tokens, self.hidden), stride=(self.hidden + X_PAD, 1)),
                "A": cute.make_layout(
                    (self.tokens, self.aux_width), stride=(self.aux_width + X_PAD, 1)
                ),
                "DB": cute.make_layout((DBUF_FLOATS,)),
                "RED": red_layout(1),
            }
            | self.body_layouts(),
        )
        parts = [
            tma_partition(atom, self.buffer("WS"), gt, (ROWS, BOX))
            for atom, gt in zip(atoms, gtensors)
        ]
        names = tuple(self.workspace_specs)
        p = SimpleNamespace(
            atoms=atoms,
            tiles=tuple(pair[1] for pair in parts),
            dest=StageView(parts[0][0], axis=cute.rank(parts[0][0]) - 1),
            x=self.buffer("X"),
            a=self.buffer("A"),
            red=self.buffer("RED"),
            db=self.buffer("DB"),
            epoch=state[0] + 1,
            state=state,
            **{name: cute.make_tensor(t.iterator, t.layout) for name, t in zip(names, workbufs)},
            **{
                name: cute.make_tensor(t.iterator, t.layout)
                for name, t in zip(("norm", "inject", "h", "out"), misc)
            },
        )
        for key, value in zip(self.body_names, body):
            setattr(p, key, cute.make_tensor(value.iterator, value.layout))
        self.run_roles(p)

    @cute.jit
    def __call__(
        self,
        hc: tuple,
        body: tuple,
        h: cute.Tensor,
        out: cute.Tensor,
        scratch: tuple,
        state: cute.Tensor,
        table: cute.Tensor,
        workspace: cute.Tensor,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        norm, low, up, inject = hc
        up = cute.make_tensor(
            up.iterator,
            cute.make_layout(
                ((STREAMS, self.hidden), self.rank),
                stride=((self.hidden * self.rank, self.rank), 1),
            ),
        )
        matrices = (low, up, *self.body_matrices(body))
        parts = [swizzled_atom(m) for m in matrices]
        bound = self.work.bind(table, workspace, ctas)
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            tuple(p[0] for p in parts),
            tuple(p[1] for p in parts),
            (norm, inject, h, out),
            body,
            scratch,
            state,
            bound,
        ).launch(**self.launch_config(bound), cooperative=True, stream=stream)


@jit_cache
def compile_tma_block(op: TmaBlockKernel, gpu_arch: str, leased: bool):
    f = make_fake_compact_tensor
    h, r, t = op.hidden, op.rank, op.tokens
    return compile_tvm_ffi(
        op,
        (
            f(BFloat16, (STREAMS * h,)),
            f(BFloat16, (r, STREAMS * h)),
            f(BFloat16, (STREAMS * h, r)),
            f(BFloat16, (STREAMS, STREAMS * h)),
        ),
        op.fake_body(),
        f(BFloat16, (t, STREAMS * h)),
        f(BFloat16, (t, STREAMS * h)),
        tuple(f(dt, sh) for dt, sh in op.workspace_specs.values()),
        f(Int32, (1 if leased else 2,), assumed_align=4),
        f(Int32, (cute.sym_int(), 4)),
        f(Int32, (cute.sym_int(),)),
        Int32(1),
        gpu_arch=gpu_arch,
    )


class TmaBlockHalf:
    def __init__(self, op, *, device: torch.device, rows=None, leased=False):
        self.op = op
        self.gpu_arch = hardware(device).gpu_arch
        self.workspace, self.ctas = op.work.launch_args(torch.device(device))
        rows = op.hc_rows() + (op.body_rows() if rows is None else rows)
        self.table = launch.table_of(launch.deal(rows, self.ctas), 4).to(device)
        self.state = None if leased else torch.zeros(2, device=device, dtype=torch.int32)
        types = {
            BFloat16: torch.bfloat16,
            Float32: torch.float32,
            Int32: torch.int32,
            Int64: torch.int64,
        }
        self.buffers = {
            name: torch.zeros(sh, device=device, dtype=types[dt])
            for name, (dt, sh) in op.workspace_specs.items()
        }
        self.scratch = tuple(self.buffers.values())

    @property
    def compile_args(self):
        return self.op, self.gpu_arch, self.state is None

    def kernels(self):
        return [(compile_tma_block, *self.compile_args)]

    def run(self, hc, body, h, hout, *, generation_slot=None):
        if self.state is None:
            if (
                generation_slot is None
                or generation_slot.shape != (1,)
                or generation_slot.dtype != torch.int32
                or generation_slot.device != h.device
            ):
                raise ValueError("a leased half requires one device int32 generation word")
            state = generation_slot
        else:
            if generation_slot is not None:
                raise ValueError("a standalone half owns its generation")
            state = self.state
        compile_tma_block(*self.compile_args)(
            (hc.norm, hc.down, hc.up, hc.inject),
            body,
            h,
            hout,
            self.scratch,
            state,
            self.table,
            self.workspace,
            self.ctas,
        )

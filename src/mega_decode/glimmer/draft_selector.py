"""Cooperative DFlash-2 selection without vocabulary logits.

First merge disjoint top-16 strips and project hidden rows to BF16. After a
join, score all 16 x 16 transitions per row. Each half-warp also decides its
predecessor's winning successor, using the same noise for every possible
predecessor. After the second join the serial dependency is just E shared
memory lookups. Scatter only the chosen distributions, into q cleared by
this launch.
"""

from dataclasses import dataclass

import cutlass
import torch
from attn_gym.warpdrive import Local, NamedBarrier, SmemPlan, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Float64, Int32, Int64, cute
from cutlass._mlir.dialects import llvm

from mega_decode.glimmer.dflash import CandidateSelector
from mega_decode.glimmer.head_sm100 import MAX_LISTS, TOP_K, T, draft_key, warp_top16
from mega_decode.glimmer.layer_sync import grid_sync
from mega_decode.megakernel.constants import STRICT_CHECKS
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.multi_gemv import mma_unit
from mega_decode.megakernel.regmath import as_bits, group_reduce, load_vec, load_words16
from mega_decode.megakernel.sampling import Sampling

WARPS = 8
THREADS = WARPS * 32


@dataclass(frozen=True)
class Params:
    h: cute.Tensor
    partials: tuple
    anchors: cute.Tensor
    weights: tuple
    scratch: tuple
    drafts: cute.Tensor
    sampling: tuple | None


@cute.jit
def _sample(value, inv_temp, noise):
    # Half-warps own independent distributions. Use shuffles, not an FP32
    # redux (unsupported on GB10). Give all mass to tied non-finite maxima.
    scaled = value * inv_temp
    nan = (as_bits(scaled) & 0x7FFFFFFF) > 0x7F800000
    scaled = cutlass.select_(nan, Float32(float("inf")), scaled)
    peak = group_reduce(cutlass.max, scaled, TOP_K)
    delta = cutlass.select_(scaled == peak, Float32(0), scaled - peak)
    ex = cute.math.exp2(delta * Float32(1.4426950408889634))
    total = ex
    for i in cutlass.range_constexpr(4):
        total += cute.arch.shuffle_sync_bfly(total, offset=8 >> i)
    prob = cute.math.div(ex, total, full=True)
    denom = cutlass.max(noise, Float64(1e-300))
    race = cutlass.select_(prob > 0, Float64(prob) / denom, Float64(-1))
    return prob, race


class SelectorKernel(WarpSpecialized):
    """Eight warps per CTA: one merge or a 16-rank by 8-slot projection tile."""

    def __init__(self, sampling: bool):
        self.sampling = sampling
        self.smem_plan = SmemPlan()
        self.smem_plan.buffer("Keys", Int32, align=16)
        self.smem_plan.buffer("Dot", Float32, align=16)
        self.smem_plan.buffer("Next", Int32, align=16)
        self.sync = NamedBarrier(threads=THREADS)

    def get_name(self) -> str:
        return "glimmer_draft_selector_" + ("sample" if self.sampling else "greedy")

    @cute.jit
    def merge(self, partials, ids, unary, row, vocab, me):
        words, scores = partials
        # In strip order, list position breaks score ties in vocabulary order.
        keys = cute.make_rmem_tensor(MAX_LISTS * TOP_K // THREADS, Int32)
        for i in cutlass.range_constexpr(cute.size(keys)):
            pos = me.tid + i * THREADS
            key = Int32(-2147483648)
            if pos < scores.shape[1]:
                key = draft_key(scores[row, pos], pos)
            keys[i] = key
        best = warp_top16(keys, me.lane)
        shared = self.buffer("Keys")
        warp = me.warp
        if me.lane < TOP_K:
            shared[warp * TOP_K + me.lane] = best
        self.sync.sync()
        if warp == 0:
            finalists = cute.make_rmem_tensor(WARPS * TOP_K // 32, Int32)
            for i in cutlass.range_constexpr(cute.size(finalists)):
                finalists[i] = shared[i * 32 + me.lane]
            pos = ~warp_top16(finalists, me.lane) & 0xFFFF
            if me.lane < TOP_K:
                word = words[row, pos]
                if (word < 0) | (word >= vocab):
                    llvm.intr_trap()
                ids[row, me.lane] = word
                unary[row, me.lane] = Float32(scores[row, pos])

    @cute.jit
    def project(self, h, weight, u, tile, me):
        # Eight contiguous K splits rounded up to 32 columns. In each 32,
        # mma_unit consumes the first four of each lane's eight BF16s, then
        # the last four. Fold FP32 partials in warp order, round once to BF16.
        # Neither grid size nor the other rows affect a dot product's tree.
        rows, rank = u.shape
        r0 = tile % (rank // 16) * 16
        t0 = tile // (rank // 16) * 8
        g, c = me.lane // 4, me.lane % 4
        t = cutlass.min(t0 + g, rows - 1)
        acc = [Float32(0)] * 4
        width = cute.ceil_div(h.shape[1], WARPS * 32)
        start = me.warp * width
        end = cutlass.min(start + width, h.shape[1] // 32)
        for k in cutlass.range(start, end, unroll=4):
            col = k * 32 + c * 8
            a = load_words16(weight[r0 + g, None], col)
            b = load_words16(weight[r0 + g + 8, None], col)
            x = load_words16(h[t, None], col)
            acc = mma_unit(acc, a, b, x)
        dot = self.buffer("Dot")
        for i in cutlass.range_constexpr(4):
            dot[g + 8 * (i // 2), c * 2 + i % 2, me.warp] = acc[i]
        self.sync.sync()
        r, slot = me.tid % 16, me.tid // 16
        if (slot < 8) & (t0 + slot < rows):
            total = dot[r, slot, 0]
            for i in cutlass.range_constexpr(1, WARPS):
                total += dot[r, slot, i]
            u[t0 + slot, r0 + r] = BFloat16(total)

    @cute.jit
    def transition(self, p, job, lane):
        _, a, b = p.weights
        _, u, ids, unary, winners = p.scratch
        steps = p.drafts.shape[1]
        row = job // (TOP_K // 2)
        predecessor = job % (TOP_K // 2) * 2 + lane // TOP_K
        col = lane % TOP_K
        prev = Int32(0)
        if row % steps == 0:
            anchor = p.anchors[row // steps]
            if (anchor < 0) | (anchor >= a.shape[0]):
                llvm.intr_trap()
            prev = Int32(anchor)
        else:
            prev = ids[row - 1, predecessor]
        nxt = ids[row, col]
        # Eight independent FP32 streams (rank mod 8), folded in lane order.
        parts = [Float32(0)] * 8
        for k in cutlass.range(0, u.shape[1], 8, unroll=4):
            left = load_vec(a[prev, None], k, 8)
            middle = load_vec(u[row, None], k, 8)
            right = load_vec(b[nxt, None], k, 8)
            for i in cutlass.range_constexpr(8):
                parts[i] += left[i] * middle[i] * right[i]
        total = parts[0]
        for i in cutlass.range_constexpr(1, 8):
            total += parts[i]
        value = unary[row, col] + total
        if cutlass.const_expr(self.sampling):
            noise, _, inv_temp, probs = p.sampling
            prob, race = _sample(value, inv_temp, noise[row, col])
            probs[row, predecessor, col] = prob
        else:
            bits = as_bits(value)
            mag = bits & 0x7FFFFFFF
            race = cutlass.select_(bits < 0, -mag, mag)
            race = cutlass.select_(mag > 0x7F800000, Int32(0x7FFFFFFF), race)
        winner = col
        for i in cutlass.range_constexpr(4):
            other = cute.arch.shuffle_sync_bfly(race, offset=8 >> i)
            index = cute.arch.shuffle_sync_bfly(winner, offset=8 >> i)
            take = (other > race) | ((other == race) & (index < winner))
            race = cutlass.select_(take, other, race)
            winner = cutlass.select_(take, index, winner)
        if col == 0:
            winners[row, predecessor] = winner

    @cute.jit
    def walk(self, p, batch, tid):
        _, _, ids, _, winners = p.scratch
        steps = p.drafts.shape[1]
        e, col = tid // TOP_K, tid % TOP_K
        row = batch * steps + e
        table = self.buffer("Next")
        if e < steps:
            table[col, e] = winners[row, col]
        self.sync.sync()
        # Each half-warp retains its row's incoming and outgoing edges. The
        # only dependent reads are from the staged table, not global memory.
        prev, incoming, chosen = Int32(0), Int32(0), Int32(0)
        for i in cutlass.range(steps, unroll=1):
            incoming = cutlass.select_(i == e, prev, incoming)
            prev = table[prev, i]
            chosen = cutlass.select_(i == e, prev, chosen)
        if e < steps:
            word = ids[row, col]
            if col == chosen:
                p.drafts[batch, e] = Int64(word)
            if cutlass.const_expr(self.sampling):
                _, q, _, probs = p.sampling
                q[row, word] = probs[row, incoming, col]
        self.sync.sync()

    @role(warps=range(WARPS))
    @cute.jit
    def compute(self, p: Params, *, me: Local):
        weight, a, _ = p.weights
        state, u, ids, unary, _ = p.scratch
        rows, rank = u.shape
        cta, grid = cute.arch.block_idx()[0], cute.arch.grid_dim()[0]
        jobs = rows + cute.ceil_div(rows, 8) * (rank // 16)
        for job in cutlass.range(cta, jobs, grid, unroll=1):
            if job < rows:
                self.merge(p.partials, ids, unary, job, a.shape[0], me)
            else:
                self.project(p.h, weight, u, job - rows, me)
            self.sync.sync()  # Protect scratch from the next job.
        grid_sync(state, self.sync, me.tid)
        warp, stride = cta * WARPS + me.warp, grid * WARPS
        for job in cutlass.range(warp, rows * (TOP_K // 2), stride, unroll=1):
            self.transition(p, job, me.lane)
        if cutlass.const_expr(self.sampling):
            _, q, _, _ = p.sampling
            flat = cute.make_tensor(q.iterator, cute.make_layout(cute.size(q)))
            # A row occupies exactly one CTA. Overlap clearing with scoring
            # when there are at least as many idle CTAs as active ones.
            first = cutlass.select_(rows * 2 <= grid, rows, Int32(0))
            if cta >= first:
                begin = (cta - first) * THREADS + me.tid
                for i in cutlass.range(begin, cute.size(q), (grid - first) * THREADS, unroll=8):
                    flat[i] = Float32(0)
        grid_sync(state, self.sync, me.tid)
        for batch in cutlass.range(cta, p.drafts.shape[0], grid, unroll=1):
            self.walk(p, batch, me.tid)

    @cute.kernel
    def kernel(self, args):
        self.begin_roles(
            layouts={
                "Keys": cute.make_layout(WARPS * TOP_K),
                "Dot": cute.make_layout((16, 8, WARPS)),
                "Next": cute.make_layout((TOP_K, T)),
            }
        )
        self.run_roles(Params(*args))

    @cute.jit
    def __call__(
        self,
        h,
        partials,
        anchors,
        weights,
        scratch,
        drafts,
        sampling,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel.set_name_prefix(self.get_name())
        self.kernel((h, partials, anchors, weights, scratch, drafts, sampling)).launch(
            **self.launch_config(grid=(ctas, 1, 1)), cooperative=True, stream=stream
        )


@jit_cache
def compile_selector(op: SelectorKernel, gpu_arch: str):
    rows, batch, steps, vocab, entries = (cute.sym_int() for _ in range(5))
    h, rank = cute.sym_int(divisibility=64), cute.sym_int(divisibility=16)
    tensor = make_fake_compact_tensor
    return compile_tvm_ffi(
        op,
        tensor(BFloat16, (rows, h)),
        (
            tensor(Int32, (rows, entries), assumed_align=4),
            tensor(BFloat16, (rows, entries), assumed_align=2),
        ),
        tensor(Int64, (batch,), assumed_align=8),
        (
            tensor(BFloat16, (rank, h)),
            tensor(BFloat16, (vocab, rank)),
            tensor(BFloat16, (vocab, rank)),
        ),
        (
            tensor(Int32, (1,)),
            tensor(BFloat16, (rows, rank)),
            tensor(Int32, (rows, TOP_K)),
            tensor(Float32, (rows, TOP_K)),
            tensor(Int32, (rows, TOP_K)),
        ),
        tensor(Int64, (batch, steps)),
        (
            tensor(Float64, (rows, TOP_K), assumed_align=8),
            tensor(Float32, (rows, vocab), assumed_align=4),
            Float32(1),
            tensor(Float32, (rows, TOP_K, TOP_K)),
        )
        if op.sampling
        else None,
        Int32(1),
        gpu_arch=gpu_arch,
    )


class DraftSelector:
    """Stream-ordered DFlash selector for one or more independent draft blocks.

    Partials are (int32 IDs, BF16 scores) of shape [..., E, lists, 16]. Each
    list covers a disjoint vocabulary strip in increasing strip order. Within
    a list, equal scores must occur in increasing ID order. All IDs and anchors
    must index both codebooks, including inputs changed between graph replays.
    """

    def __init__(self, selector: CandidateSelector):
        self.weights = (
            selector.hidden_projection,
            selector.predecessor_codebook,
            selector.successor_codebook,
        )
        w, a, b = self.weights
        self.rank, self.hidden = w.shape
        self.vocab = len(a)
        self.device = w.device
        if self.vocab < TOP_K or a.shape != b.shape or a.shape != (self.vocab, self.rank):
            raise ValueError("selector needs matching [vocab, rank] codebooks with vocab >= 16")
        if selector.top_k != TOP_K or self.hidden % 64 or self.rank % 16:
            raise ValueError("selector requires top_k=16, hidden divisible by 64 and rank by 16")
        assert all(
            t.dtype == torch.bfloat16
            and t.device == self.device
            and t.is_contiguous()
            and t.data_ptr() % 16 == 0
            and 0 < t.numel() < 2**31
            for t in self.weights
        )
        hw = hardware(self.device)
        self.arch, self.ctas = hw.gpu_arch, hw.sms
        self.state = torch.zeros(1, device=self.device, dtype=torch.int32)
        self.workspaces: dict[int, tuple[torch.Tensor, ...]] = {}
        self.ops = tuple(
            SelectorKernel.get_or_build(sampling, **STRICT_CHECKS) for sampling in (False, True)
        )

    def kernels(self) -> list[tuple]:
        return [(compile_selector, op, self.arch) for op in self.ops]

    def _workspace(self, rows: int) -> tuple[torch.Tensor, ...]:
        # Keep captured addresses alive even after a larger batch arrives.
        capacity = 1 << (rows - 1).bit_length()
        if capacity not in self.workspaces:
            self.workspaces[capacity] = (
                self.state.new_empty((capacity, self.rank), dtype=torch.bfloat16),
                self.state.new_empty((capacity, TOP_K)),
                self.state.new_empty((capacity, TOP_K), dtype=torch.float32),
                self.state.new_empty((capacity, TOP_K)),
                self.state.new_empty((capacity, TOP_K, TOP_K), dtype=torch.float32),
            )
        return tuple(t[:rows] for t in self.workspaces[capacity])

    def _run(
        self,
        h: torch.Tensor,
        partials: tuple[torch.Tensor, torch.Tensor],
        anchor: torch.Tensor,
        sampling: tuple[torch.Tensor, torch.Tensor, float] | None,
    ) -> torch.Tensor:
        ids, scores = partials
        assert h.ndim in (2, 3) and h.shape[-1] == self.hidden and 1 <= h.shape[-2] < T
        assert h.dtype == torch.bfloat16 and h.data_ptr() % 16 == 0
        shape = h.shape[:-1]
        batch = len(h) if h.ndim == 3 else 1
        rows = batch * shape[-1]
        assert (
            rows > 0 and rows * max(self.vocab, self.hidden, self.rank, MAX_LISTS * TOP_K) < 2**31
        )
        assert ids.shape == scores.shape == (*shape, ids.shape[-2], TOP_K)
        assert 1 <= ids.shape[-2] <= MAX_LISTS
        assert ids.dtype == torch.int32 and scores.dtype == torch.bfloat16
        assert anchor.dtype == torch.int64 and anchor.numel() == batch
        assert all(t.device == self.device and t.is_contiguous() for t in (ids, scores, anchor, h))
        with torch.cuda.device(self.device):
            if not torch.cuda.is_current_stream_capturing():
                if not all(0 <= word < self.vocab for word in anchor.view(-1).tolist()):
                    raise ValueError("anchor outside selector vocabulary")
                lo, hi = torch.aminmax(ids)
                if lo < 0 or hi >= self.vocab:
                    raise ValueError("candidate outside selector vocabulary")
        drafts = h.new_empty((batch, shape[-1]), dtype=torch.int64)
        u, words, unary, winners, probs = self._workspace(rows)
        scratch = self.state, u, words, unary, winners
        args = (*sampling, probs) if sampling is not None else None
        compile_selector(self.ops[sampling is not None], self.arch)(
            h.view(rows, self.hidden),
            (ids.view(rows, -1), scores.view(rows, -1)),
            anchor.view(batch),
            self.weights,
            scratch,
            drafts,
            args,
            self.ctas,
        )
        return drafts.view(shape)

    def propose(
        self, h: torch.Tensor, partials: tuple[torch.Tensor, torch.Tensor], anchor: torch.Tensor
    ) -> torch.Tensor:
        return self._run(h, partials, anchor, None)

    def sample(
        self,
        h: torch.Tensor,
        partials: tuple[torch.Tensor, torch.Tensor],
        anchor: torch.Tensor,
        sampling: Sampling,
        *,
        noise: torch.Tensor,
        q: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Race external FP64 exponentials and overwrite all of non-aliasing FP32 q."""
        assert noise.shape == (*h.shape[:-1], TOP_K) and noise.dtype == torch.float64
        assert q.shape == (*h.shape[:-1], self.vocab) and q.dtype == torch.float32
        assert all(t.device == self.device and t.is_contiguous() for t in (noise, q))
        args = (
            noise.view(-1, TOP_K),
            q.view(-1, self.vocab),
            1.0 / max(sampling.temperature, 1e-5),
        )
        return self._run(h, partials, anchor, args), q

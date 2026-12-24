"""Causal indexed attention for independent histories on the batched TMA hyper-connection shell.

TMA accesses immutable projection weights only. A warp appends one head for one token,
except that one warp per sequence owns its raw-to-pooled transitions. QSA, QK and PV jobs use a
separate selected list, causal length, probabilities and release/acquire epoch for each row.
QK/PV read only selected, live KV rows, by generic vector loads after cache publication.
Unlike a resident split cohort, no job waits for a job later in the work table.
"""

from dataclasses import dataclass

import cutlass
import torch
from attn_gym.warpdrive.cache import make_fake_compact_tensor
from cutlass import BFloat16, Float32, Int32, Int64, cute

from mega_decode.megakernel.constants import MMA_N, ROWS, STRICT_CHECKS, TILE_K
from mega_decode.megakernel.ring import load_boxes
from mega_decode.qwen4 import common, geometry
from mega_decode.qwen4 import indexed_half as ix
from mega_decode.qwen4 import tma_block_common as bc
from mega_decode.qwen4.indexed_attn_kernel import (
    BUDGET,
    DIM,
    GROUP,
    HEADS,
    KV_HEADS,
    SLOTS,
    SPLIT,
    SPLITS,
    selected_rows,
)
from mega_decode.qwen4.indexer_kernel import (
    INDEX_DIM,
    INDEX_HEADS,
    PROJ_WIDTHS,
    AppendHeads,
    AppendParams,
)


@dataclass(frozen=True)
class Position:
    ipos: cute.Tensor
    iq: cute.Tensor
    igate: cute.Tensor
    iiq: cute.Tensor
    ikcache: cute.Tensor
    ivcache: cute.Tensor
    ipool: cute.Tensor
    iflags: cute.Tensor
    istripes: cute.Tensor
    iscores: cute.Tensor
    itree: cute.Tensor
    inodes: cute.Tensor
    igroups: cute.Tensor
    iprob: cute.Tensor
    ipartial: cute.Tensor
    igated: cute.Tensor
    hc_red: cute.Tensor
    xs: cute.Tensor


def body_rows(length, tokens):
    # Encode the position in independent jobs only. Projection and append tiles are shared
    # by the block; output tiles reuse the complete O matrix across all positions.
    rows = []
    for op, a, b in ix.indexed_rows(length):
        if op == ix.OPROJ:
            if b == 0:
                rows.append([op, a, 0])
        elif op in (ix.PROJ, ix.APPEND):
            rows.append([op, a, b])
        elif op != ix.QSA or length // GROUP > BUDGET:
            for t in range(tokens):
                rows.append([op, a, b * tokens + t])
    return rows


class TmaIndexedKernel(bc.TmaBlockKernel, ix.IndexedRows):
    body_names = ix.IndexedRows.body_names
    nbody_flags = ix.F_APPEND + ix.APPEND_HEADS

    def __init__(self, tokens, hidden, rank, eps, stages, sequences=1):
        super().__init__(
            tokens,
            hidden,
            rank,
            eps,
            stages,
            aux_width=HEADS * DIM,
            sequences=sequences,
            panelled=tokens > geometry.MAX_VERIFY_TOKENS,
        )
        self.init_indexed()
        # All QK/PV jobs precede OPROJ. copy_x joins all compute warps before
        # overwriting the 32-row KV tile with the (at least two) gated rows.
        self.smem_plan.buffer(
            "itile",
            BFloat16,
            overlaps=self.smem_plan["X" if tokens > geometry.MAX_VERIFY_TOKENS else "A"],
        )

    def get_name(self):
        return f"qwen4_tma_indexed_t{self.tokens}{self.sequence_key}_h{self.hidden}_r{self.rank}_s{self.w.n}{self.trace_key()}"

    @property
    def csync(self):
        return self.sync

    def body_layouts(self):
        return ix.IndexedRows.body_layouts(self) | {"itile": cute.make_layout((SPLIT * DIM,))}

    def fake_body(self):
        f = make_fake_compact_tensor
        t = self.tokens
        capacity, nodes, stripes = cute.sym_int(), cute.sym_int(), cute.sym_int()
        args = self.fake_body_args(self.sequences)[:16]  # weights, cache, position, RoPE

        def buf(dtype, *shape):
            return f(dtype, (t, *shape), assumed_align=dtype.width // 8)

        def bf(*shape):
            return f(BFloat16, (t, *shape))

        return args + (
            bf(sum(PROJ_WIDTHS)), bf(HEADS, DIM), bf(HEADS * DIM), bf(INDEX_HEADS, INDEX_DIM),
            buf(Float32, capacity), buf(Int32, BUDGET), buf(Int64, nodes, BUDGET),
            buf(Int32, nodes), buf(Int32, stripes), buf(Int32, ix.N_FLAGS), bf(HEADS, SLOTS),
            buf(Float32, HEADS, SPLITS, DIM), bf(HEADS * DIM),
        )  # fmt: skip

    @cute.jit
    def load_body(self, p, w, op, a, b, count, me):
        if op == ix.PROJ:
            for m in cutlass.range_constexpr(4):
                first = ix.PROJ_OFFSETS[m] // ROWS
                if (a >= first) & (a < first + PROJ_WIDTHS[m] // ROWS):
                    w = load_boxes(
                        w,
                        p.atoms[2 + m],
                        p.tiles[2 + m],
                        a - first,
                        0,
                        self.hidden // TILE_K,
                        "WS",
                    )
        elif op == ix.OPROJ:
            w = load_boxes(w, p.atoms[6], p.tiles[6], a, 0, HEADS * DIM // TILE_K, "WS")
        return w, count

    @cute.jit
    def append(self, p, head, me):
        if head < HEADS:
            self.wait(p, self.fbody + head * 2 * DIM // ROWS, 2 * DIM // ROWS, me)
        elif head < HEADS + KV_HEADS:
            for m in cutlass.range_constexpr(1, 3):
                first = (ix.PROJ_OFFSETS[m] + (head - HEADS) * DIM) // ROWS
                self.wait(p, self.fbody + first, DIM // ROWS, me)
        else:
            first = (ix.PROJ_OFFSETS[3] + (head - HEADS - KV_HEADS) * INDEX_DIM) // ROWS
            self.wait(p, self.fbody + first, INDEX_DIM // ROWS, me)
        if head == ix.APPEND_HEADS - 1:
            # Pooling a completed group reads earlier tokens' raw keys.
            if me.warp < self.sequences:
                for step in cutlass.range(self.steps, unroll=1):
                    t = step
                    if cutlass.const_expr(self.sequences > 1):
                        t = me.warp * self.steps + step
                    self.append_token(p, head, t, me)
        elif me.warp < self.tokens:
            self.append_token(p, head, me.warp, me)
        # Any one row's KV flag must publish *all* of the head's appended keys.
        self.sync.sync()
        if me.tid < self.tokens:
            flags = p.iflags[me.tid, None]
            cute.arch.store(
                flags.iterator + ix.F_APPEND + head, p.epoch, sem="release", scope="gpu"
            )

    @cute.jit
    def sequence(self, p, t):
        """The append and every consumer must select the same cache and absolute position."""
        pos = cute.make_rmem_tensor(1, Int32)
        if cutlass.const_expr(self.sequences == 1):
            pos[0] = p.ipos[0] + t
            cache = (p.ikcache, p.ivcache, p.iraw, p.ipool)
        else:
            seq = t // self.steps
            pos[0] = p.ipos[seq] + t % self.steps
            cache = (
                p.ikcache[seq, None, None, None],
                p.ivcache[seq, None, None, None],
                p.iraw[seq, None, None],
                p.ipool[seq, None, None],
            )
        return pos, cache

    @cute.jit
    def append_token(self, p, head, t, me):
        pos, cache = self.sequence(p, t)
        rows = tuple(
            cute.make_tensor(p.irows[t, None].iterator + off, cute.make_layout(width))
            for off, width in zip(ix.PROJ_OFFSETS, PROJ_WIDTHS)
        )
        if cutlass.const_expr(self.sequences == 1):
            mrope = p.imrope
        else:
            mrope = p.imrope[t // self.steps, None]
        args = AppendParams(
            rows,
            (p.iqnorm, p.iknorm, p.iiqnorm, p.iiknorm),
            cache,
            (p.iq[t, None, None], p.igate[t, None], p.iiq[t, None, None]),
            p.ifreq,
            pos,
            mrope,
        )
        AppendHeads.append_head(self, args, head, me.lane)

    @cute.jit
    def position_job(self, p, op, a, b, t, me):
        pos, (k, v_cache, _, pool) = self.sequence(p, t)
        v = Position(
            ipos=pos,
            iq=p.iq[t, None, None],
            igate=p.igate[t, None],
            iiq=p.iiq[t, None, None],
            ikcache=k,
            ivcache=v_cache,
            ipool=pool,
            iflags=p.iflags[t, None],
            istripes=p.istripes[t, None],
            iscores=p.iscores[t, None],
            itree=p.itree[t, None, None],
            inodes=p.inodes[t, None],
            igroups=p.igroups[t, None],
            iprob=p.iprob[t, None, None],
            ipartial=p.ipartial[t, None, None, None],
            igated=p.igated[t, None],
            hc_red=p.red,
            xs=self.buffer("itile"),
        )
        count = (pos[0] + 1) // GROUP
        n = selected_rows(pos[0] + 1)
        if op == ix.QSA:
            self.score_stripe(v, a, count, p.epoch, me)
        elif op == ix.SELECT:
            self.select_node(v, a, b, count, p.epoch, me)
        elif op == ix.QK:
            if a * SPLIT < n:
                # A sequence's new keys span at most two splits; score_tile waits for the last.
                step = t
                if cutlass.const_expr(self.sequences > 1):
                    step = t % self.steps
                if (a == (n - 1 - step) // SPLIT) & (a != (n - 1) // SPLIT):
                    self.wait_for(v.iflags, ix.F_APPEND + HEADS + b, 1, p.epoch, me)
                self.score_tile(v, a, b, n, count, p.epoch, me, False)
        elif op == ix.SOFTMAX:
            self.normalize_scores(v, a, n, p.epoch, me)
        elif op == ix.PV:
            self.value_tile(v, a, b, n, count, p.epoch, me)
        elif op == ix.GATE:
            self.gate_stripe(v, a, b, n, p.epoch, me)

    @cute.jit
    def compute_body(self, p, w, op, a, b, count, me):
        t, col = me.tid % MMA_N, a * ROWS + me.tid // MMA_N
        if op == ix.PROJ:
            y, w = self.multiply(p, w, p.x, self.hidden // TILE_K, me)
            if t < self.tokens:
                p.irows[t, col] = BFloat16(y)
            self.signal(p, self.fbody + a, me)
        elif op == ix.APPEND:
            self.append(p, a, me)
        elif op == ix.OPROJ:
            # One warp acquires the 32 gate stripes of its token.
            assert HEADS * DIM // ix.GATE_COLS == 32
            if me.warp < self.tokens:
                common.poll_flags(p.iflags[me.warp, None], ix.F_GATE + me.lane, p.epoch, "acquire")
            self.sync.sync()
            if cutlass.const_expr(self.aux_width < HEADS * DIM):
                y, w = self.project_panels(p, w, p.igated, me)
            else:
                self.copy_x(p.a, p.igated, me)
                y, w = self.multiply(p, w, p.a, HEADS * DIM // TILE_K, me)
            self.wait(p, self.fscale, bc.STREAMS, me)
            if t < self.tokens:
                self.inject(p, t, col, Float32(BFloat16(y)))
        else:
            self.position_job(p, op, a, b // self.tokens, b % self.tokens, me)
        return w, count


class BlockIndexedHalf:
    def __init__(
        self,
        config,
        tokens,
        *,
        max_len,
        device: torch.device,
        checked=False,
        leased=False,
        sequences=1,
        mrope: torch.Tensor | None = None,
    ):
        geometry.check_config(config)
        geometry.check_capacity(max_len, GROUP)
        fixed = 8 * ix.SELECT_WORDS + bc.mixer_bytes(tokens, config.hidden_size, HEADS * DIM)
        op = TmaIndexedKernel.get_or_build(
            tokens,
            config.hidden_size,
            config.hc_lowrank,
            config.rms_eps,
            bc.block_stages(device, fixed),
            sequences=sequences,
            checked=checked,
            **STRICT_CHECKS,
        )
        self.shell = bc.TmaBlockHalf(
            op, device=device, rows=body_rows(max_len, tokens), leased=leased
        )
        self.workspace = ix.IndexedWorkspace(
            config, max_len=max_len, device=device, tokens=tokens, sequences=sequences, mrope=mrope
        )
        self.q, self.gate, self.iq, self.groups = (
            self.workspace.buffers[k] for k in ("iq", "igate", "iiq", "igroups")
        )

    def kernels(self):
        return self.shell.kernels()

    def __call__(self, hc, w, k, v, raw, pooled, h, pos, h_out, *, generation_slot=None):
        self.shell.run(
            hc,
            self.workspace.args(w, k, v, raw, pooled, pos),
            h,
            h_out,
            generation_slot=generation_slot,
        )

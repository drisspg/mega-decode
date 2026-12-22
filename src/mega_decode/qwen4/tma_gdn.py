"""One Gated DeltaNet half over equal-length sequences on the batched TMA/HC shell.

Each projection tile streams one 32×K weight tile against all rows. A row is (sequence,
step) in sequence-major order. Convolution taps come from that sequence's ring or earlier
steps of the same sequence. One CTA owns each (sequence, value head), walks its recurrence
in order (checkpointing every row for rejection), and normalizes its BF16 readouts. Output
tiles project the gated heads and inject the original streams.

Projections and gated readouts cross CTAs as (value, epoch) words. No CTA reads another's
ordinary conv or state stores in this launch; the next launch sees them by stream order.
TMA reads only immutable weights.
"""

import cutlass
import torch
from attn_gym.warpdrive.cache import make_fake_compact_tensor
from cutlass import BFloat16, Float32, Int32, Int64, cute

from mega_decode.megakernel.constants import (
    BACKOFF_NS,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    MMA_N,
    ROWS,
    STRICT_CHECKS,
    TILE_K,
)
from mega_decode.megakernel.regmath import (
    fp32_reciprocal,
    load_tile,
    store_vec,
    warp_inv_rms_from_squares,
)
from mega_decode.megakernel.ring import load_boxes
from mega_decode.megakernel.tagged import fetch, publish
from mega_decode.qwen4 import geometry, ref
from mega_decode.qwen4 import tma_block_common as bc
from mega_decode.qwen4.gdn_half import (
    CHANNELS,
    GROUPS,
    PROJ_ROWS,
    QKV,
    STATE_COLS,
    VALUES,
    VEC,
    A,
    B,
    GdnRows,
    Z,
    body_args,
    column_sums,
    conv_taps,
    rounded_madd,
)
from mega_decode.qwen4.gdn_kernel import conv_finish
from mega_decode.qwen4.gdn_state_kernel import (
    DIM,
    K_HEADS,
    V_HEADS,
    qk_inv_norms,
    softplus,
)

PROJ, STATE, OUT = range(4, 7)
KEY = K_HEADS * DIM
PER_LANE = DIM // 32
# One token's FP32 view of A during a STATE row. Pad the scalars to keep V loads aligned.
Q, K, V, Z_GATE, WEIGHT, RAW = (i * DIM for i in range(6))
DECAY, BETA = 6 * DIM, 6 * DIM + 1
PREP_WIDTH = 6 * DIM + 8


@cute.jit
def block_conv(ring, prev, weight, start, col, t, lane, dot, tokens: cutlass.Constexpr):
    """An eight-lane group combines pre-block history and its own new projection samples."""
    current = Float32(BFloat16(dot))
    acc = Float32(0)
    owner = lane // MMA_N * MMA_N
    for tap in cutlass.range_constexpr(3):
        lag = 3 - tap
        new = cute.arch.shuffle_sync(current, owner + (t - lag) % MMA_N)
        old = cute.arch.shuffle_sync(prev, owner + (t + tap) % MMA_N)
        coef = cute.arch.shuffle_sync(weight, owner + tap)
        acc += cutlass.select_(t < lag, old, new) * coef
    if t < tokens:
        ring[(start + t) % ring.shape[0], col] = BFloat16(current)
    return conv_finish(acc, current, cute.arch.shuffle_sync(weight, owner + 3))


@cute.jit
def gated_value(value, inv_rms, weight, gate):
    """The gated head rounds at each of normalization, weighting and gating."""
    normalized = BFloat16(value * inv_rms)
    weighted = BFloat16(weight * Float32(normalized))
    return BFloat16(Float32(weighted) * gate)


class TmaGdnKernel(bc.TmaBlockKernel):
    body_names = GdnRows.body_names

    def __init__(self, tokens: int, hidden: int, rank: int, eps: float, stages: int, sequences=1):
        super().__init__(
            tokens,
            hidden,
            rank,
            eps,
            stages,
            aux_width=VALUES,
            sequences=sequences,
            panelled=tokens > geometry.MAX_VERIFY_TOKENS,
        )
        self.nbody_flags = 0

    def get_name(self):
        return f"qwen4_tma_gdn_t{self.tokens}{self.sequence_key}_h{self.hidden}_r{self.rank}_s{self.w.n}{self.trace_key()}"

    def body_matrices(self, body):
        return body[:5]

    @property
    def body_workspace(self):
        return {
            name: (Int64, (self.tokens * n,))
            for name, n in zip(("qkv", "z", "aa", "bb", "gated"), (*PROJ_ROWS, VALUES))
        }

    def fake_body(self):
        f = make_fake_compact_tensor
        return (
            *(f(BFloat16, (n, self.hidden)) for n in PROJ_ROWS),
            f(BFloat16, (self.hidden, VALUES)),
            f(BFloat16, (CHANNELS, 4)),
            f(BFloat16, (V_HEADS,)),
            f(BFloat16, (V_HEADS,)),
            f(BFloat16, (DIM,)),
            f(BFloat16, (*self.cache_prefix, ref.CONV_RING, CHANNELS)),
            f(Float32, (*self.cache_prefix, ref.STATE_RING, V_HEADS, DIM, DIM)),
            f(Int32, (self.sequences,), assumed_align=4),
        )

    def body_rows(self):
        return (
            [[PROJ, tile, m] for m in (A, B, QKV, Z) for tile in range(PROJ_ROWS[m] // ROWS)]
            + [[STATE, head, seq] for seq in range(self.sequences) for head in range(V_HEADS)]
            + [[OUT, tile, 0] for tile in range(self.hidden // ROWS)]
        )

    @cute.jit
    def load_body(self, p, w, op, tile, b, count, me):
        if op == PROJ:
            for m in cutlass.range_constexpr(4):
                if b == m:
                    w = load_boxes(
                        w, p.atoms[2 + m], p.tiles[2 + m], tile, 0, self.hidden // TILE_K, "WS"
                    )
        elif op == OUT:
            w = load_boxes(w, p.atoms[6], p.tiles[6], tile, 0, VALUES // TILE_K, "WS")
        return w, count

    @cute.jit
    def prepare_head(self, p, a, head, first, offset: cutlass.Constexpr, me):
        """Two warps per token: one normalizes Q/K, the other prepares V and the gates."""
        step = offset + me.warp // 2
        if step < self.steps:
            t = first + step
            if me.warp % 2 == 0:
                qbase = t * CHANNELS + head // (V_HEADS // K_HEADS) * DIM
                inputs = cute.make_rmem_tensor(2 * PER_LANE, Float32)
                segments = [
                    (p.qkv, qbase + off + r * 32 + me.lane, 1)
                    for off in (0, KEY)
                    for r in range(PER_LANE)
                ]
                fetch(segments, inputs, p.epoch, uniform=True, backoff=BACKOFF_NS)
                q = cute.local_tile(inputs, (PER_LANE,), (0,))
                k = cute.local_tile(inputs, (PER_LANE,), (1,))
                qnorm, knorm = qk_inv_norms(q, k)
                for r in cutlass.range_constexpr(PER_LANE):
                    i = r * 32 + me.lane
                    a[t, Q + i] = (q[r] * qnorm) * fp32_reciprocal(DIM**0.5)
                    a[t, K + i] = k[r] * knorm
            else:
                vbase = t * CHANNELS + 2 * KEY + head * DIM
                zbase = t * VALUES + head * DIM
                scalar = t * V_HEADS + head
                inputs = cute.make_rmem_tensor(2 * PER_LANE + 2, Float32)
                segments = [
                    (buf, base + r * 32 + me.lane, 1)
                    for buf, base in ((p.qkv, vbase), (p.z, zbase))
                    for r in range(PER_LANE)
                ] + [(p.aa, scalar, 1), (p.bb, scalar, 1)]
                fetch(segments, inputs, p.epoch, uniform=True, backoff=BACKOFF_NS)
                for r in cutlass.range_constexpr(PER_LANE):
                    i = r * 32 + me.lane
                    a[t, V + i] = inputs[r]
                    a[t, Z_GATE + i] = 1.0 / (1.0 + cute.math.exp(-inputs[PER_LANE + r]))
                    a[t, WEIGHT + i] = Float32(p.norm_weight[i])
                if me.lane == 0:
                    gate = inputs[2 * PER_LANE] + Float32(p.dt_bias[head])
                    a[t, DECAY] = cute.math.exp(
                        -cute.math.exp(Float32(p.a_log[head])) * softplus(gate)
                    )
                    a[t, BETA] = Float32(
                        BFloat16(1.0 / (1.0 + cute.math.exp(-inputs[2 * PER_LANE + 1])))
                    )

    @cute.jit
    def normalize_head(self, p, a, head, first, me):
        if me.warp < self.steps:
            t = first + me.warp
            vals = cute.make_rmem_tensor(PER_LANE, Float32)
            squares = Float32(0)
            for r in cutlass.range_constexpr(PER_LANE):
                vals[r] = a[t, RAW + r * 32 + me.lane]
                squares += vals[r] * vals[r]
            inv_rms = warp_inv_rms_from_squares(squares, DIM, self.eps)
            for r in cutlass.range_constexpr(PER_LANE):
                i = r * 32 + me.lane
                value = gated_value(vals[r], inv_rms, a[t, WEIGHT + i], a[t, Z_GATE + i])
                publish(p.gated, t * VALUES + head * DIM + i, value, p.epoch)
        # All normalization warps must finish reading A before the next STATE or OUT row.
        self.sync.sync()

    @cute.jit
    def head(self, p, head, seq, me):
        k_lanes = 32 // GROUPS
        klane = me.lane // GROUPS
        col = me.warp * STATE_COLS + me.lane % GROUPS * VEC
        if cutlass.const_expr(self.sequences == 1):
            ring, start, first = p.state_ring, p.pos[0], 0
        else:
            ring = p.state_ring[seq, None, None, None, None]
            start, first = p.pos[seq], seq * self.steps
        slots = ring.shape[0]
        # Each lane carries VEC adjacent V columns over its K rows for the entire block.
        state = cute.make_rmem_tensor((VEC, PER_LANE, GROUPS), Float32)
        state.fill(0.0)
        if start > 0:
            for g in cutlass.range_constexpr(GROUPS):
                for r in cutlass.range_constexpr(PER_LANE):
                    ki = r * 32 + g * k_lanes + klane
                    row = ring[(start - 1) % slots, head, ki, None]
                    state[None, r, g].store(load_tile(row, col // VEC, VEC).load())
        # The gated projection panel has room for PREP_WIDTH floats per row.
        a = cute.make_tensor(
            cute.recast_ptr(p.a.iterator, dtype=Float32),
            cute.make_layout((self.tokens, PREP_WIDTH), stride=(PREP_WIDTH, 1)),
        )
        # Warp pairs prepare disjoint rows. Only the recurrence needs all rows ready.
        for offset in cutlass.range_constexpr(0, self.steps, COMPUTE_WARPS // 2):
            self.prepare_head(p, a, head, first, offset, me)
        self.sync.sync()
        for step in cutlass.range(self.steps, unroll=1):
            t = first + step
            q = cute.make_rmem_tensor((PER_LANE, GROUPS), Float32)
            k = cute.make_rmem_tensor_like(q)
            for g in cutlass.range_constexpr(GROUPS):
                for r in cutlass.range_constexpr(PER_LANE):
                    ki = r * 32 + g * k_lanes + klane
                    q[r, g], k[r, g] = a[t, Q + ki], a[t, K + ki]
            decay, beta = a[t, DECAY], a[t, BETA]
            v = load_tile(a[t, None], (V + col) // VEC, VEC)
            dot = cute.make_rmem_tensor((VEC, GROUPS), Float32)
            dot.fill(0.0)
            for g in cutlass.range_constexpr(GROUPS):
                for r in cutlass.range_constexpr(PER_LANE):
                    state[None, r, g].store(state[None, r, g].load() * decay)
                    dot[None, g].store(
                        rounded_madd(dot[None, g], state[None, r, g], k[r, g]).load()
                    )
            mem = column_sums(dot)
            delta = cute.make_rmem_tensor((VEC,), Float32)
            delta.store((v.load() - mem.load()) * beta)
            dot.fill(0.0)
            for g in cutlass.range_constexpr(GROUPS):
                for r in cutlass.range_constexpr(PER_LANE):
                    ki = r * 32 + g * k_lanes + klane
                    row = ring[(start + step) % slots, head, ki, None]
                    new = rounded_madd(state[None, r, g], delta, k[r, g])
                    store_vec(row, col, new, VEC)
                    state[None, r, g].store(new.load())
                    dot[None, g].store(rounded_madd(dot[None, g], new, q[r, g]).load())
            out = column_sums(dot)
            if klane == 0:
                for j in cutlass.range_constexpr(VEC):
                    a[t, RAW + col + j] = Float32(BFloat16(out[j]))
        self.sync.sync()
        self.normalize_head(p, a, head, first, me)

    @cute.jit
    def sequence_conv(self, p, t, col, dot, lane):
        """Only a preceding step in the same sequence can supply an in-block tap."""
        current = BFloat16(dot)
        previous = Float32(0)
        if cutlass.const_expr(self.steps == 2):
            # The two steps of each sequence occupy neighboring MMA columns.
            previous = cute.arch.shuffle_sync(Float32(current), lane ^ 1)
        y = BFloat16(0)
        if t < self.tokens:
            seq, step = t // self.steps, t % self.steps
            now = p.pos[seq] + step
            ring = p.conv_ring[seq, None, None]
            acc = Float32(0)
            for tap in cutlass.range_constexpr(3):
                lag = 3 - tap
                if step >= lag:
                    acc += previous * Float32(p.conv_weights[col, tap])
                elif now >= lag:
                    acc += Float32(ring[(now - lag) % ref.CONV_RING, col]) * Float32(
                        p.conv_weights[col, tap]
                    )
            ring[now % ref.CONV_RING, col] = current
            y = conv_finish(acc, Float32(current), Float32(p.conv_weights[col, 3]))
        return y

    @cute.jit
    def compute_body(self, p, w, op, tile, b, count, me):
        col = tile * ROWS + me.tid // MMA_N
        t = me.tid % MMA_N
        if op == PROJ:
            start, prev, weight = Int32(0), Float32(0), Float32(0)
            if cutlass.const_expr(self.sequences == 1):
                start = p.pos[0]
                if b == QKV:
                    prev, weight = conv_taps(p, start, col, me.lane)
            v, w = self.multiply(p, w, p.x, self.hidden // TILE_K, me)
            if b == QKV:
                if cutlass.const_expr(self.sequences == 1):
                    y = block_conv(
                        p.conv_ring, prev, weight, start, col, t, me.lane, v, self.tokens
                    )
                else:
                    y = self.sequence_conv(p, t, col, v, me.lane)
                if t < self.tokens:
                    publish(p.qkv, t * CHANNELS + col, y, p.epoch)
            elif t < self.tokens:
                if b == Z:
                    publish(p.z, t * VALUES + col, BFloat16(v), p.epoch)
                elif b == A:
                    publish(p.aa, t * V_HEADS + col, BFloat16(v), p.epoch)
                else:
                    publish(p.bb, t * V_HEADS + col, BFloat16(v), p.epoch)
        elif op == STATE:
            self.head(p, tile, b, me)
        elif op == OUT:
            if cutlass.const_expr(self.aux_width < VALUES):
                v, w = self.project_panels(p, w, p.gated, me)
            else:
                for j in cutlass.range_constexpr(self.tokens * VALUES // (8 * COMPUTE_THREADS)):
                    idx = me.tid + j * COMPUTE_THREADS
                    vals = cute.make_rmem_tensor((8,), Float32)
                    fetch([(p.gated, idx * 8, 8)], vals, p.epoch, uniform=True, backoff=BACKOFF_NS)
                    token, group = idx // (VALUES // 8), idx % (VALUES // 8)
                    store_vec(p.a[token, None], group * 8, vals, 8)
                self.sync.sync()
                v, w = self.multiply(p, w, p.a, VALUES // TILE_K, me)
            self.wait(p, self.fscale, bc.STREAMS, me)
            if t < self.tokens:
                self.inject(p, t, col, Float32(BFloat16(v)))
        return w, count


class BlockGdnHalf:
    """One stream's TMA GDN block half. Keeps every intermediate conv and recurrent row."""

    def __init__(
        self,
        config,
        tokens: int,
        *,
        device: torch.device,
        checked=False,
        leased=False,
        sequences=1,
    ):
        if (
            config.linear_k_heads,
            config.linear_v_heads,
            config.linear_k_dim,
            config.linear_v_dim,
            config.linear_conv,
            config.hc_count,
            config.output_gate,
        ) != (
            K_HEADS,
            V_HEADS,
            DIM,
            DIM,
            4,
            4,
            "sigmoid",
        ):
            raise ValueError(
                "TMA GDN requires four streams, 16:32 heads of dim 128 and sigmoid conv4"
            )
        op = TmaGdnKernel.get_or_build(
            tokens,
            config.hidden_size,
            config.hc_lowrank,
            config.rms_eps,
            bc.block_stages(device, bc.mixer_bytes(tokens, config.hidden_size, VALUES)),
            sequences=sequences,
            checked=checked,
            **STRICT_CHECKS,
        )
        self.shell = bc.TmaBlockHalf(op, device=device, leased=leased)

    def kernels(self) -> list[tuple]:
        return self.shell.kernels()

    def __call__(self, attn_hc, w, conv_ring, state_ring, h, pos, h_out, *, generation_slot=None):
        self.shell.run(
            attn_hc,
            body_args(w, conv_ring, state_ring, pos),
            h,
            h_out,
            generation_slot=generation_slot,
        )

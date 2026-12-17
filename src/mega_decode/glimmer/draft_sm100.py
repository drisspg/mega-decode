"""Glimmer DFlash on B200: one cooperative launch per noise layer or context projection.

The 48-row tile fits all 130 Q/K/V tiles and all 139 output or down tiles in
one wave each on a B200's 148 SMs. Warp 12 streams the original BF16 weights.
In the draft, warp 13 separately streams the activations after the compute
warps publish each phase. The context projection has a single input. Compute
warps 0..11 form three groups of four: each group projects 16 channels against
both 8-token halves, with the same four FP32 K chains as multi_gemv.dense_tile.
The first eight warps retain the usual RMSNorm reduction order.

For draft attention one CTA owns four query heads of one token. All 12 warps
score disjoint 16-key blocks (Q Kᵀ, reducing 128) into the projection scratch.
Warps 0..3 each compute a 32-channel stripe of Vᵀ Pᵀ, reducing 16 keys at a
time in the generic kernel's online softmax order. No partial outputs to merge.
"""

from dataclasses import dataclass

import cutlass
from attn_gym.warpdrive import (
    Consumer,
    Local,
    NamedBarrier,
    Producer,
    Ring,
    SmemPlan,
    StageView,
    Tma,
    Warps,
    WarpSpecialized,
    role,
)
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, cute
from cutlass.cute.nvgpu import cpasync

from mega_decode.glimmer import layer_attention, layer_norm
from mega_decode.glimmer.layer_params import LayerParams, ProjectionParams
from mega_decode.glimmer.layer_sync import COHORT_SIZE, COUNTER_STRIDE, grid_sync, join_groups
from mega_decode.megakernel.attention import EMPTY_MAX, symmetric_window, window_before
from mega_decode.megakernel.constants import (
    BOX,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    HEAD_DIM,
    LOG2E,
    MMA_N,
    TILE_K,
)
from mega_decode.megakernel.multi_gemv import lane_units, mma_bf16, mma_unit
from mega_decode.megakernel.regmath import group_sum, load_frag, load_words16, swiglu
from mega_decode.megakernel.ring import box_layout, load_tiles, tma_partition

TOKENS, H, M, NQ, NKV = 16, 6656, 19968, 32, 8
GROUP, STRIPE = NQ // NKV, HEAD_DIM // 4
assert GROUP == 4 and STRIPE == 32
ROWS, WARPS = 48, 12
QUARTERS = TILE_K // BOX
TILE = (ROWS, BOX, QUARTERS)
B_TILE = (TOKENS, BOX, QUARTERS)
# Matrix indices after the three Q/K/V projections in the layer ABI.
OUTPUT, GATE, UP, DOWN = range(3, 7)
NEXT_HINTS = 8


def _stage_layout(tile, stages: int | None = None):
    shape = tile if stages is None else (*tile, stages)
    physical = cute.make_ordered_layout(shape, order=(1, 0, 2, 3)[: len(shape)])
    return cute.make_composed_layout(box_layout().inner, 0, physical)


def _tile_atom(src: cute.Tensor, tile) -> tuple:
    # Split K into 64 contiguous columns and a box index. One TMA loads all four
    # quarters and zero-fills partial rows without crossing a matrix boundary.
    view = cute.flatten(cute.logical_divide(src, (None, BOX)))
    return cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), view, _stage_layout(tile), tile
    )


@cute.jit
def _partition(atoms, sources, smem, tile: cutlass.Constexpr):
    parts = [tma_partition(a, smem, src, tile) for a, src in zip(atoms, sources)]
    return tuple(src[None, None, 0, None] for _, src in parts), StageView(parts[0][0], axis=1)


@cute.jit
def _global_activation(x, rows, unit, k):
    # The first unit is even: each lane loads 16 aligned BF16s per token.
    start = k * TILE_K + unit * 8
    frags = [cute.recast_tensor(load_frag(x[row, None], start, 16), Int32) for row in rows]
    return [[frag[i] for i in range(8)] for frag in frags]


@cute.jit
def _shared_activation(boxes, rows, quarter, units):
    # Two contiguous BF16x8 units per row within this warp's 64-column quarter.
    frags = [[load_words16(boxes[r, None, quarter], u % 8 * 8) for u in units] for r in rows]
    return [[frag[i] for frag in pair for i in range(4)] for pair in frags]


@cute.jit
def _consume_k(w, acc, xs, r0, quarter, units):
    for i in cutlass.range_constexpr(len(acc)):
        with w.consume() as stage:
            boxes = stage.view("WS")
            for j in cutlass.range_constexpr(len(units)):
                col = units[j] % 8 * 8
                a = load_words16(boxes[r0, None, quarter], col)
                b = load_words16(boxes[r0 + 8, None, quarter], col)
                for part in cutlass.range_constexpr(2):
                    r = 2 * part
                    weights = (a[r], b[r], a[r + 1], b[r + 1])
                    # Interleave the two token groups without changing either K chain.
                    word = 4 * j + r
                    for g in cutlass.range_constexpr(len(xs)):
                        pair = (xs[g][word], xs[g][word + 1])
                        acc[i][g] = mma_bf16(acc[i][g], weights, pair)
    return w, acc


@cute.jit
def _finish(acc, db, sync, me, tile, out, add: cutlass.Constexpr):
    """Publish both token groups and, for SwiGLU, both operands in one barrier pair."""
    quarter, slab = me.warp % QUARTERS, me.warp // QUARTERS
    c = me.lane % 4
    sync.sync()  # The previous tile's readers must finish before DB is reused.
    for i in cutlass.range_constexpr(len(acc)):
        for j in cutlass.range_constexpr(4):
            # Each lane stores a pair of floats. XOR separates the four token
            # pairs across 16 bank pairs while keeping row reads contiguous.
            row = slab * 16 + ((me.lane // 4 + (j // 2) * 8) ^ (4 * c))
            token = 2 * c + j % 2
            for g in cutlass.range_constexpr(2):
                db[g, row, token, quarter, i] = acc[i][g][j]
    sync.sync()
    token = quarter * 2 + me.lane // 16
    row = slab * 16 + me.lane % 16
    read_row = row ^ (4 * (token // 2))
    col = tile * ROWS + row
    values = []
    for i in cutlass.range_constexpr(len(acc)):
        total = db[None, read_row, token, 0, i].load()
        for q in cutlass.range_constexpr(1, QUARTERS):
            total = total + db[None, read_row, token, q, i].load()
        values.append(total)
    if col < out.shape[1]:
        for g in cutlass.range_constexpr(2):
            t = token + g * MMA_N
            if cutlass.const_expr(len(acc) == 2):
                result = swiglu(values[0][g], values[1][g])
            else:
                result = BFloat16(values[0][g])
            if cutlass.const_expr(add):
                # A single CTA owns this channel. Round the projection before adding it.
                result = BFloat16(Float32(out[t, col]) + Float32(result))
            out[t, col] = result


@cute.jit
def _coordinates(me: Local):
    quarter = me.warp % QUARTERS
    r0 = me.warp // QUARTERS * 16 + me.lane // 4
    units = lane_units(quarter, me.lane)
    rows = [g * MMA_N + me.lane // 4 for g in range(2)]
    return quarter, r0, units, rows


class _Tiles48(WarpSpecialized):
    """Both DFlash kernels stream the same 24 KiB TMA tiles into the paired MMA loop."""

    fixed_tokens = TOKENS
    scratch_align = 32
    weight_stages = 6

    def __init__(self, eps: float):
        self.norm_eps = eps
        self.counts = tuple((n + ROWS - 1) // ROWS for n, _ in self.shapes)
        self.smem_plan = SmemPlan()
        weights = self.smem_plan.buffer("WS", BFloat16, align=1024)
        self.w = Ring(self.weight_stages, Tma(ROWS * TILE_K * 2), Warps, buffer={"WS": weights})
        self.smem_plan.buffer("DB", Float32, align=16)
        self.sync = NamedBarrier(threads=WARPS * 32)
        self.norm_sync = NamedBarrier(threads=COMPUTE_THREADS)

    @cute.jit
    def first_tile(self, i: cutlass.Constexpr):
        # Q, K, V share a wave, in disjoint ranges of CTA indices.
        tile = cute.arch.block_idx()[0]
        if cutlass.const_expr(i < len(self.outputs)):
            tile = tile - sum(self.counts[:i])
        return tile

    @role(warps=WARPS, regs=40)
    @cute.jit
    def load(self, p, *, w: Producer):
        w = w.views(WS=p.dest)
        for i in cutlass.range_constexpr(len(self.shapes)):
            if cutlass.const_expr(i != UP):
                first = self.first_tile(i)
                owners = self.counts[DOWN] if i == GATE else self.counts[i]
                if (first >= 0) & (first < owners):
                    for k in cutlass.range(self.shapes[i][1] // TILE_K, unroll=1):
                        if cutlass.const_expr(i == GATE):
                            for j in cutlass.range_constexpr(3):
                                tile = first + j * owners
                                if tile < self.counts[GATE]:
                                    for index in (GATE, UP):
                                        w = load_tiles(
                                            w, p.atoms[index], p.tiles[index], tile, k, 1, "WS"
                                        )
                        else:
                            w = load_tiles(w, p.atoms[i], p.tiles[i], first, k, 1, "WS")
        return w


@cute.jit
def _score(query, keys, kvh, base, end, scores, i, g, c):
    # Same K permutation and MMA sequence as layer_attention._probabilities.
    for b in cutlass.range_constexpr(2):
        key = keys[cutlass.min(base + 8 * b + g, end - 1), None]
        acc = [Float32(0)] * 4
        for j in cutlass.range_constexpr(4):
            k = load_words16(key, kvh * HEAD_DIM + 32 * j + 8 * c)
            acc = mma_unit(acc, query[j], [Int32(0)] * 4, k)
        if g < GROUP:
            for e in cutlass.range_constexpr(2):
                x = acc[e] * (LOG2E * HEAD_DIM**-0.5)
                scores[e, b, c, g, i] = x if base + 8 * b + 2 * c + e < end else -Float32.inf


@cute.jit
def _pv(scores, i, values, col, base, end, g, c, maximum, denom, acc):
    # Clamp masked rows: multiplying a rejected NaN by zero would still poison PV.
    v = [
        load_frag(values[cutlass.min(base + 8 * b + 2 * c + e, end - 1), None], col, 4)
        for b in range(2)
        for e in range(2)
    ]
    s = scores[None, None, c, g % GROUP, i].load()
    high = maximum
    for j in cutlass.range_constexpr(4):
        high = cute.arch.fmax(high, s[j])
    probs, high, denom, scale = layer_attention.online_softmax(s, high, maximum, denom)
    # Lane (g, c) now owns heads 2c and 2c+1. The two MMAs interleave four
    # adjacent channels: row g holds channels 0,1 and row g+8 holds 2,3.
    scales = [cute.arch.shuffle_sync(scale, offset=4 * (2 * c + e)) for e in range(2)]
    for j in cutlass.range_constexpr(2):
        words = []
        for b in cutlass.range_constexpr(2):
            for m in cutlass.range_constexpr(2):
                pair = cute.make_rmem_tensor((2,), BFloat16)
                for e in cutlass.range_constexpr(2):
                    pair[e] = v[2 * b + e][2 * m + j]
                words.append(cute.recast_tensor(pair, Int32)[0])
        partial = [acc[j][x] * scales[x % 2] for x in range(4)]
        acc[j] = mma_bf16(partial, words, probs)
    return high, denom, acc


@dataclass(frozen=True)
class DraftParams(LayerParams):
    b_atoms: tuple
    b_tiles: tuple
    b_dest: StageView
    has_next: Int32


# One counter per edge per cohort, incremented by all eight CTAs even if
# they have no output. Only readers wait, and only for the writer cohorts.
INPUT, PROJECTED, PREPARED, ATTENDED, RESIDUAL, FFN, ACTIVATED = range(7)
CTAS = 144  # 18 complete cohorts, enough for all output tiles in one wave.
QKV_CTAS = sum((n * HEAD_DIM + ROWS - 1) // ROWS for n in (NQ, NKV, NKV))
MLP_CTAS = (H + ROWS - 1) // ROWS
EDGES = (
    (TOKENS, QKV_CTAS),
    (QKV_CTAS, CTAS),
    (CTAS, TOKENS * NKV),
    (TOKENS * NKV, MLP_CTAS),
    (MLP_CTAS, TOKENS),
    (TOKENS, MLP_CTAS),
    (MLP_CTAS, MLP_CTAS),
)
assert len(EDGES) <= COUNTER_STRIDE and CTAS % COHORT_SIZE == 0


class DraftKernel(_Tiles48):
    """Full-block assistant denoise without target taps, using the layer.compile_layer ABI."""

    h, m, nq, nkv = H, M, NQ, NKV
    draft, split_kv = True, False
    lookahead = 3  # Q, K and V from the next noise layer.
    # Give the one-pass weights a seventh stage. The 16-row activations
    # are shared by all CTAs and need only four stages to keep up.
    weight_stages = 7
    ctas = CTAS
    state_words = ctas // COHORT_SIZE * COUNTER_STRIDE
    outputs = (NQ * HEAD_DIM, NKV * HEAD_DIM, NKV * HEAD_DIM)
    widths = (H, *outputs, NQ * HEAD_DIM, M)
    shapes = tuple((n, H) for n in outputs) + ((H, NQ * HEAD_DIM), (M, H), (M, H), (H, M))

    def __init__(self, eps: float):
        super().__init__(eps)
        assert self.counts[GATE] == 3 * MLP_CTAS - 1
        assert self.counts[DOWN] == MLP_CTAS and sum(self.counts[:3]) == QKV_CTAS
        activations = self.smem_plan.buffer("B", BFloat16, align=1024)
        self.b = Ring(4, Tma(TOKENS * TILE_K * 2), Warps, buffer={"B": activations})
        self.ready = NamedBarrier(threads=(WARPS + 1) * 32)

    def get_name(self) -> str:
        return f"glimmer_layer_draft_m{ROWS}_w{self.w.n}_b{self.b.n}"

    @cute.jit
    def publish(self):
        # Make the compute stores visible to warp 13's next TMA loads.
        cute.arch.fence_proxy("async.global")
        self.ready.sync()

    @cute.jit
    def exchange(self, p, me, edge: cutlass.Constexpr):
        # For generic readers warp 0 acquires the writes on behalf of the CTA.
        self.sync.sync()
        if me.warp == 0:
            writers, readers = EDGES[edge]
            join_groups(p.state.iterator + edge, me.lane, writers, readers)
        self.sync.sync()

    @role(warps=WARPS + 1, regs=40)
    @cute.jit
    def load_activations(self, p: DraftParams, *, b: Producer, me: Local):
        b = b.views(B=p.b_dest)
        # Warp 13 waits for each phase on behalf of the 12 consumers. Q/K/V
        # partition one wave of CTAs. The MLP reuses B across three gate/up pairs.
        for edge, operand, width in (
            (INPUT, 0, H),
            (ATTENDED, 1, NQ * HEAD_DIM),
            (FFN, 0, H),
            (ACTIVATED, 2, M),
        ):
            self.ready.sync()
            writers, readers = EDGES[edge]
            join_groups(p.state.iterator + edge, me.lane, writers, readers)
            if cute.arch.block_idx()[0] < readers:
                for k in cutlass.range(width // TILE_K, unroll=1):
                    with b.produce() as s:
                        cute.copy(
                            p.b_atoms[operand],
                            p.b_tiles[operand][None, 0, k],
                            s.view("B"),
                            tma_bar_ptr=s.barrier,
                        )
        return b

    @cute.jit
    def attend(self, p: LayerParams, me: Local, q, out):
        task = cute.arch.block_idx()[0]
        db = self.buffer("DB")
        # Reuse the 24 KiB projection buffer for 96 blocks. The two fastest
        # modes put each lane's four scores in softmax order for one vector load.
        chunk = cute.size(db) // (GROUP * 16)
        scores = cute.make_tensor(db.iterator, cute.make_layout((2, 2, 4, GROUP, chunk)))
        if task < TOKENS * NKV:
            t, kvh = task // NKV, task % NKV
            g, c = me.lane // 4, me.lane % 4
            start = Int32(p.pos[0])
            first, end = symmetric_window(start, t, TOKENS, p.window)
            h = kvh * GROUP + g % GROUP
            query = [load_words16(q[t, None], h * HEAD_DIM + 32 * j + 8 * c) for j in range(4)]
            col = me.warp * STRIPE + 4 * g
            maximum, denom = Float32(EMPTY_MAX), Float32(0)
            acc = [[Float32(0)] * 4 for _ in range(2)]
            for origin in cutlass.range(first, end, 16 * chunk, unroll=1):
                count = cutlass.min(Int32(chunk), (end - origin + 15) // 16)
                self.sync.sync()  # Previous chunk's readers are done with the score buffer.
                for i in cutlass.range(me.warp, count, WARPS, unroll=1):
                    _score(query, p.keys, kvh, origin + 16 * i, end, scores, i, g, c)
                self.sync.sync()
                if me.warp < HEAD_DIM // STRIPE:
                    for i in cutlass.range(count, unroll=4):
                        maximum, denom, acc = _pv(
                            scores, i, p.values, kvh * HEAD_DIM + col, origin + 16 * i, end,
                            g, c, maximum, denom, acc,
                        )  # fmt: skip
            if me.warp < HEAD_DIM // STRIPE:
                recip = 1.0 / group_sum(denom, 4)
                for e in cutlass.range_constexpr(2):
                    inv = cute.arch.shuffle_sync(recip, offset=4 * (2 * c + e))
                    if c < GROUP // 2:
                        head = kvh * GROUP + 2 * c + e
                        frag = cute.make_rmem_tensor((4,), Float32)
                        for j in cutlass.range_constexpr(4):
                            frag[j] = acc[j % 2][2 * (j // 2) + e]
                        dst = cute.local_tile(out[t, None], (4,), ((head * HEAD_DIM + col) // 4,))
                        dst.store((frag.load() * inv).to(BFloat16))

    @cute.jit
    def prefetch_kv(self, p: LayerParams, me: Local):
        # Use the warps left over by prepare_block to warm the committed
        # window. Each half-warp hints one 1024-channel row in 128-byte lines.
        tasks = TOKENS * (NQ + NKV)
        stride = 2 * (WARPS * CTAS - tasks)
        stripe = me.warp * CTAS + cute.arch.block_idx()[0] - tasks
        if stripe >= 0:
            end = Int32(p.pos[0])
            first = window_before(end, p.window)
            for row in cutlass.range(first + 2 * stripe, end, stride, unroll=1):
                r = cutlass.min(end - 1, row + me.lane // 16)
                col = me.lane % 16 * BOX
                for cache in (p.keys, p.values):
                    cute.arch.prefetch((cache[r, None].iterator + col).llvm_ptr, cache_level="L2")

    @cute.jit
    def prefetch_next(self, p, me):
        # Stagger eight hints across K while Down finishes its epilogue.
        for i in cutlass.range_constexpr(3):
            tile = self.first_tile(i)
            if (p.has_next != 0) & (me.warp < NEXT_HINTS) & (tile >= 0) & (tile < self.counts[i]):
                count = H // TILE_K
                k = (me.warp * count + (tile * 11) % count) // NEXT_HINTS
                idx = len(self.shapes) + i
                with cute.arch.elect_one():
                    cute.prefetch(p.atoms[idx], p.tiles[idx][None, tile, k])

    @cute.jit
    def project(self, p, w, b, me, out, i: cutlass.Constexpr):
        tile = self.first_tile(i)
        if (tile >= 0) & (tile < self.counts[i]):
            quarter, r0, units, rows = _coordinates(me)
            acc = [[[Float32(0)] * 4 for _ in rows]]
            for _ in cutlass.range(self.shapes[i][1] // TILE_K, unroll=2):
                with b.consume() as x:
                    xs = _shared_activation(x.view("B"), rows, quarter, units)
                w, acc = _consume_k(w, acc, xs, r0, quarter, units)
            if cutlass.const_expr(i == DOWN):
                self.prefetch_next(p, me)
            _finish(acc, self.buffer("DB"), self.sync, me, tile, out, i in (OUTPUT, DOWN))
        return w, b

    @cute.jit
    def gate_up(self, w, b, me, act):
        t = cute.arch.block_idx()[0]
        quarter, r0, units, rows = _coordinates(me)
        # Reuse each activation tile across three gate/up pairs. The last
        # owner has only two pairs (138 * 3 + 2 = 416 tiles).
        pairs = [[[Float32(0)] * 4 for _ in rows] for _ in range(4)]
        tail = [[[Float32(0)] * 4 for _ in rows] for _ in range(2)]
        db = self.buffer("DB")
        if t < MLP_CTAS:
            for _ in cutlass.range(H // TILE_K, unroll=1):
                with b.consume() as x:
                    xs = _shared_activation(x.view("B"), rows, quarter, units)
                w, pairs = _consume_k(w, pairs, xs, r0, quarter, units)
                if t < MLP_CTAS - 1:
                    w, tail = _consume_k(w, tail, xs, r0, quarter, units)
            _finish(pairs[:2], db, self.sync, me, t, act, False)
            _finish(pairs[2:], db, self.sync, me, t + MLP_CTAS, act, False)
            if t < MLP_CTAS - 1:
                _finish(tail, db, self.sync, me, t + 2 * MLP_CTAS, act, False)
        return w, b

    @role(warps=range(WARPS), regs=152)
    @cute.jit
    def compute(self, p: DraftParams, *, w: Consumer, b: Consumer, me: Local):
        norm, q, k, v, attn, act = p.scratch
        before, ffn, q_norm, k_norm = p.norms
        db = self.buffer("DB")
        t = cute.arch.block_idx()[0]
        if t < TOKENS and me.warp < COMPUTE_WARPS:
            layer_norm.normalize(
                p.x, norm, before, self.norm_eps, False, t, db, self.norm_sync, me
            )
        self.publish()
        for i in cutlass.range_constexpr(3):
            w, b = self.project(p, w, b, me, p.scratch[1 + i], i)
        self.exchange(p, me, PROJECTED)
        layer_attention.prepare_block(
            me, q, k, v, p.keys, p.values, p.pos, p.freq, q_norm, k_norm,
            NQ, NKV, TOKENS, self.norm_eps, 1.0, p.rope,
        )  # fmt: skip
        self.prefetch_kv(p, me)
        self.exchange(p, me, PREPARED)
        tile = t - TOKENS * NKV + me.warp * (CTAS - TOKENS * NKV)
        if (t >= TOKENS * NKV) & (tile < MLP_CTAS):
            remaining = NQ * HEAD_DIM // TILE_K - self.w.n
            for j in cutlass.range(remaining // 2, unroll=1):
                pos = self.w.n + j * 2 + tile % 2
                with cute.arch.elect_one():
                    cute.prefetch(p.atoms[OUTPUT], p.tiles[OUTPUT][None, tile, pos])
        self.attend(p, me, q, attn)
        self.publish()
        w, b = self.project(p, w, b, me, p.x, OUTPUT)
        self.exchange(p, me, RESIDUAL)
        # Stagger one gate/up hint pair per tile alongside FFN normalization.
        wave = me.warp - COMPUTE_WARPS
        tile = t + wave * CTAS
        if (wave >= 0) & (tile < self.counts[GATE]):
            hint = self.w.n // 2 + (t + wave) % 4
            with cute.arch.elect_one():
                cute.prefetch(p.atoms[GATE], p.tiles[GATE][None, tile, hint])
                cute.prefetch(p.atoms[UP], p.tiles[UP][None, tile, hint + 1])
        if t < TOKENS and me.warp < COMPUTE_WARPS:
            layer_norm.normalize(p.x, norm, ffn, self.norm_eps, False, t, db, self.norm_sync, me)
        self.publish()
        w, b = self.gate_up(w, b, me, act)
        self.publish()
        pos = self.w.n + me.warp * 8 + t % 8
        if (t < MLP_CTAS) & (pos < M // TILE_K):
            with cute.arch.elect_one():
                cute.prefetch(p.atoms[DOWN], p.tiles[DOWN][None, t, pos])
        w, b = self.project(p, w, b, me, p.x, DOWN)
        return w, b

    @cute.kernel
    def kernel(self, atoms, sources, b_atoms, b_sources, args, has_next):
        self.begin_roles(
            layouts={
                "WS": _stage_layout(TILE, self.w.n),
                "DB": cute.make_layout((2, ROWS, MMA_N, QUARTERS, 2)),
                "B": _stage_layout(B_TILE, self.b.n),
            }
        )
        tiles, dest = _partition(atoms, sources, self.buffer("WS"), TILE)
        b_tiles, b_dest = _partition(b_atoms, b_sources, self.buffer("B"), B_TILE)
        self.run_roles(DraftParams(atoms, tiles, dest, *args, b_atoms, b_tiles, b_dest, has_next))

    @cute.jit
    def __call__(
        self,
        weights: tuple,
        norms: tuple,
        x: cute.Tensor,
        scratch: tuple,
        keys: cute.Tensor,
        values: cute.Tensor,
        pos: cute.Tensor,
        freq: cute.Tensor,
        state: cute.Tensor,
        window: Int32,
        rope: Int32,
        taps: cute.Tensor,
        tap: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        matrices, future, has_next = weights
        parts = [_tile_atom(w, TILE) for w in matrices + future]
        b_parts = [_tile_atom(x, B_TILE) for x in (scratch[0], scratch[-2], scratch[-1])]
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            tuple(a for a, _ in parts),
            tuple(src for _, src in parts),
            tuple(a for a, _ in b_parts),
            tuple(src for _, src in b_parts),
            (norms, x, scratch, keys, values, pos, freq, state, window, rope, taps, tap),
            has_next,
        ).launch(**self.launch_config(grid=(self.ctas, 1, 1)), cooperative=True, stream=stream)


class ContextKernel(_Tiles48):
    """Project five residual taps, then normalize all rows in the same kernel."""

    outputs = ()
    rows, cols = H, 5 * H
    shapes = ((rows, cols),)
    gate_up = False

    def get_name(self) -> str:
        return f"glimmer_commit_context_m48_s{self.w.n}"

    @cute.jit
    def project(self, w, me, x, out):
        tile = cute.arch.block_idx()[0]
        if tile < self.counts[0]:
            quarter, r0, units, rows = _coordinates(me)
            tiles = x.shape[1] // TILE_K
            acc = [[[Float32(0)] * 4 for _ in rows]]
            # Fetch two activation tiles ahead of the weight ring consumer.
            pending = [_global_activation(x, rows, units[0], k) for k in range(2)]
            for k in cutlass.range(tiles - 2, unroll=4):
                upcoming = _global_activation(x, rows, units[0], k + 2)
                w, acc = _consume_k(w, acc, pending[0], r0, quarter, units)
                pending = [pending[1], upcoming]
            for k in cutlass.range_constexpr(2):
                w, acc = _consume_k(w, acc, pending[k], r0, quarter, units)
            _finish(acc, self.buffer("DB"), self.sync, me, tile, out, False)
        return w

    @cute.kernel
    def kernel(self, atoms, sources, args):
        self.begin_roles(
            layouts={
                "WS": _stage_layout(TILE, self.w.n),
                "DB": cute.make_layout((2, ROWS, MMA_N, QUARTERS, 1)),
            }
        )
        tiles, dest = _partition(atoms, sources, self.buffer("WS"), TILE)
        self.run_roles(ProjectionParams(atoms, tiles, dest, *args))

    @role(warps=range(WARPS), regs=152)
    @cute.jit
    def compute(self, p: ProjectionParams, *, w: Consumer, me: Local):
        w = self.project(w, me, p.x, p.out)
        norm, state = p.norm
        grid_sync(state, self.sync, me.tid)
        t = cute.arch.block_idx()[0]
        if t < TOKENS and me.warp < COMPUTE_WARPS:
            layer_norm.normalize(
                p.out, p.out, norm, self.norm_eps, False, t, self.buffer("DB"), self.norm_sync, me
            )
        return w

    @cute.jit
    def __call__(
        self, weights: tuple, x: cute.Tensor, outputs: tuple, ctas: Int32, stream: cuda.CUstream
    ):
        parts = [_tile_atom(w, TILE) for w in weights]
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            tuple(a for a, _ in parts),
            tuple(src for _, src in parts),
            (x, outputs[0], outputs[1:]),
        ).launch(**self.launch_config(grid=(ctas, 1, 1)), cooperative=True, stream=stream)

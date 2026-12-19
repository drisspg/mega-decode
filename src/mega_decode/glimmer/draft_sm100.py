"""Glimmer DFlash on B200: one cooperative launch per noise layer or context projection.

The 48-row tile fits all 130 Q/K/V tiles and all 139 output or down tiles in
one wave each on a B200's 148 SMs. Warp 12 streams the original BF16 weights.
In the draft, warp 13 separately streams the activations after the compute
warps publish each phase. The context projection has a single input. Compute
warps 0..11 form three groups of four: each group projects 16 channels against
both 8-token halves, with the same four FP32 K chains as multi_gemv.dense_tile.
The first eight warps retain the usual RMSNorm reduction order.

For draft attention over fewer than SPLIT_MIN_KEYS keys, one CTA owns four query
heads of one token. All 12 warps score disjoint 16-key blocks (Q Kᵀ, reducing 128)
into the projection scratch. Warps 0..3 each compute a 32-channel stripe of Vᵀ Pᵀ,
reducing 16 keys at a time in the generic kernel's online softmax order. Longer
blocks split each KV head's keys across 18 CTAs (``attend_split``), then merge each
(token, head) row's split states in one warp (``merge_split``).
"""

import math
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

from mega_decode.glimmer import draft_conv, layer_attention, layer_norm
from mega_decode.glimmer.dims import H
from mega_decode.glimmer.layer_params import LayerParams, ProjectionParams
from mega_decode.glimmer.layer_sync import COHORT_SIZE, COUNTER_STRIDE, grid_sync, join_groups
from mega_decode.megakernel.attention import (
    EMPTY_MAX,
    lane_scales,
    symmetric_window,
    window_before,
)
from mega_decode.megakernel.constants import (
    BOX,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    HEAD_DIM,
    LOG2E,
    MMA_N,
    TILE_K,
)
from mega_decode.megakernel.flash_tile import (
    fetch_rows,
    query_words,
    ring_tiles,
    softmax_row,
    store_rows,
    tile_accumulate,
    tile_layout,
    tile_scores,
)
from mega_decode.megakernel.multi_gemv import lane_units, mma_bf16, mma_unit
from mega_decode.megakernel.regmath import group_sum, load_frag, load_words16, swiglu
from mega_decode.megakernel.ring import box_layout, load_tiles, tma_partition

TOKENS, M, NQ, NKV = 16, 19968, 32, 8
GROUP, STRIPE = NQ // NKV, HEAD_DIM // 4
assert GROUP == 4 and STRIPE == 32
ROWS, WARPS = 48, 12
QUARTERS = TILE_K // BOX
TILE = (ROWS, BOX, QUARTERS)
B_TILE = (TOKENS, BOX, QUARTERS)
DB_SHAPE = (2, ROWS, MMA_N, QUARTERS, 2)  # FP32 projection exchange, reused by attention.
# Matrix indices after the three Q/K/V projections in the layer ABI.
OUTPUT, GATE, UP, DOWN = range(3, 7)
CONV_ROWS = draft_conv.width(H)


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
def _finish(acc, db, sync, me, tile, out):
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
        self.counts = tuple((n + ROWS - 1) // ROWS for n, _ in self.projections)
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
        for i in self.order:
            first = self.first_tile(i)
            owners = self.counts[DOWN] if i == GATE else self.counts[i]
            if (first >= 0) & (first < owners):
                for k in cutlass.range(self.projections[i][1] // TILE_K, unroll=1):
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
    # Interleave four adjacent channels: MMA row g holds 0,1 and row g+8 holds 2,3.
    halves = [[cute.local_tile(row, (2,), (m,)) for m in range(2)] for row in v]
    acc = layer_attention.accumulate_pv(acc, halves, probs, scale, c)
    return high, denom, acc


@dataclass(frozen=True)
class DraftParams(LayerParams):
    b_atoms: tuple
    b_tiles: tuple
    b_dest: StageView


# One counter per edge per cohort, incremented by all eight CTAs even if
# they have no output. Only readers wait, and only for the writer cohorts.
# Every CTA may read prepared K/V; SPLIT advances only in blocks that split keys.
(
    INPUT, ATTENTION_DELTA, QKV_INPUT, PROJECTED, PREPARED, SPLIT, ATTENDED, RESIDUAL,
    FFN, MLP_DELTA, GATE_INPUT, ACTIVATED, OUTPUT_READY,
) = range(13)  # fmt: skip
CTAS = 144  # 18 complete cohorts, enough for all output tiles in one wave.
QKV_CTAS = sum((n * HEAD_DIM + ROWS - 1) // ROWS for n in (NQ, NKV, NKV))
MLP_CTAS = (H + ROWS - 1) // ROWS
CONV_CTAS = (CONV_ROWS + ROWS - 1) // ROWS


def edges(conv_ctas: int, qkv_ctas: int, out_ctas: int, gate_ctas: int, batch: int = 0) -> tuple:
    """Leading writer and reader CTAs per edge of the BF16 or W4A16 draft schedule."""
    rows = TOKENS * max(1, batch)
    attention = CTAS if batch else TOKENS * NKV
    schedule = (
        (rows, conv_ctas),
        (conv_ctas, rows),
        (rows, qkv_ctas),
        (qkv_ctas, CTAS),
        (CTAS, CTAS),
        (CTAS, attention),
        (attention, out_ctas),
        (out_ctas, rows),
        (rows, conv_ctas),
        (conv_ctas, rows),
        (rows, gate_ctas),
        (gate_ctas, out_ctas),
        (out_ctas, rows),
    )
    assert len(schedule) <= COUNTER_STRIDE and CTAS % COHORT_SIZE == 0
    return schedule


# Split-KV attention. CTA b scores split b // NKV of KV head b % NKV for all 16 tokens,
# streaming K/V through a ring of KV_STAGES SPLIT_TILE-key tiles in the DB buffer:
#
#   warp w:  tokens 4 * (w % 4) .. +3  x  the KV head's GROUP query heads  = 16 MMA rows
#            head dims SPLIT_DIMS * (w // 4) .. +SPLIT_DIMS
#
# One MMA's rows belong to four tokens, so each row is masked by its own token's window.
# The FP32 partials (PARTIAL_ROW, GROUP, TOKENS, SPLITS, NKV) are a trailing scratch.
#
# Follow-up: split_keys, attend_split and merge_split repeat layer_attention's split_keys,
# attend_split and merge_splits but for where each row's key range comes from. Once the
# target's tcgen05 split loop (TCSPLIT) lands, one loop taking per-row (lo, hi), the ring
# depth and the tile size should serve both kernels.
SPLITS = CTAS // NKV
# Below this many block keys, one CTA per token and KV head finishes sooner: a synthetic
# GB200 layer measured 155.2/156.8 us (window/split) at 512 keys, 161.7/157.8 at 1024.
SPLIT_MIN_KEYS = 512
SPLIT_TILE, KV_STAGES = 16, 2
STAGED = SPLIT_TILE * HEAD_DIM // 8 // COMPUTE_THREADS  # 16-byte chunks per thread and tile.
assert STAGED * COMPUTE_THREADS == SPLIT_TILE * HEAD_DIM // 8, "every tile row must be staged"
ROW_TOKENS = 16 // GROUP  # Tokens per warp: 16 MMA rows of GROUP heads each.
SPLIT_DIMS = HEAD_DIM // 2
PARTIAL_ROW = layer_attention.PARTIAL_ROW
PARTIAL_WIDTH = PARTIAL_ROW * NQ * SPLITS * 2  # BF16 columns of TOKENS scratch rows.
assert COMPUTE_WARPS == TOKENS // ROW_TOKENS * (HEAD_DIM // SPLIT_DIMS)
assert KV_STAGES * 2 * SPLIT_TILE * HEAD_DIM * 2 <= 4 * math.prod(DB_SHAPE)


@cute.jit
def split_count(start, window):
    """Splits of a KV head's keys: one per key tile visible to the block, at most SPLITS."""
    lo, hi = _block_keys(start, window)
    return cutlass.min(Int32(SPLITS), (hi - lo + SPLIT_TILE - 1) // SPLIT_TILE)


@cute.jit
def split_keys(start, window, split, splits):
    """Whole tiles of the block's keys for ``split``; trailing splits may be empty."""
    lo, hi = _block_keys(start, window)
    per = ((hi - lo + SPLIT_TILE - 1) // SPLIT_TILE + splits - 1) // splits * SPLIT_TILE
    first = cutlass.min(lo + split * per, hi)
    return first, cutlass.min(first + per, hi)


@cute.jit
def _block_keys(start, window):
    # Both window ends grow with the token: the union runs from token 0's to the last's.
    lo, _ = symmetric_window(start, 0, TOKENS, window)
    _, hi = symmetric_window(start, TOKENS - 1, TOKENS, window)
    return lo, hi


@cute.jit
def attend_split(me: Local, q, keys, values, start, window, kv, first, end, smem, partial,
                 sync: cutlass.Constexpr):  # fmt: skip
    """Publish the partial states of KV head ``kv``'s keys ``[first, end)`` into ``partial``.

    ``partial`` is (PARTIAL_ROW, GROUP, TOKENS) FP32; ``smem`` holds the K/V ring. All
    COMPUTE_WARPS warps enter; an empty range publishes empty states. Unlike the target's,
    it ends without a barrier after its last ring reads: the caller's ``exchange(SPLIT)``
    syncs before DB is reused.
    """
    g, c = me.lane // 4, me.lane % 4
    blocks = TOKENS // ROW_TOKENS
    dims = me.warp // blocks * SPLIT_DIMS
    head = kv * GROUP + g % GROUP
    # Row g + 8h is query head g % GROUP of token ROW_TOKENS * block + g // GROUP + 2h.
    tokens = [ROW_TOKENS * (me.warp % blocks) + g // GROUP + 2 * h for h in range(2)]
    windows = [symmetric_window(start, t, TOKENS, window) for t in tokens]
    qa = query_words(
        cute.local_tile(q[tokens[0], None], (HEAD_DIM,), (head,)),
        cute.local_tile(q[tokens[1], None], (HEAD_DIM,), (head,)),
        me.lane,
    )
    layout = tile_layout(SPLIT_TILE)
    ring = cute.recast_ptr(smem.iterator, dtype=BFloat16)
    rows = cute.make_layout((keys.shape[0], HEAD_DIM), stride=(keys.layout.stride[0], 1))
    kc = cute.make_tensor(keys.iterator + kv * HEAD_DIM, rows)
    vc = cute.make_tensor(values.iterator + kv * HEAD_DIM, rows)

    maximum = cute.make_rmem_tensor((2,), Float32)
    total = cute.make_rmem_tensor((2,), Float32)
    out = cute.make_rmem_tensor((SPLIT_DIMS // 8, 4), Float32)
    maximum.fill(EMPTY_MAX)
    total.fill(0.0)
    out.fill(0.0)
    tiles = (end - first + SPLIT_TILE - 1) // SPLIT_TILE
    # Iteration i stores tile i + 1 from registers, loads tile i + 3 into them and scores
    # tile i: K/V registers by tile parity, so each load has two tiles' scoring to land.
    staged = [[cute.make_rmem_tensor((STAGED, 8), BFloat16) for _ in range(2)] for _ in range(2)]
    for t in cutlass.range_constexpr(2):
        if t < tiles:
            for src, frag in zip((kc, vc), staged[t]):
                fetch_rows(src, first + t * SPLIT_TILE, end, frag, me.tid, COMPUTE_THREADS)
    for i in cutlass.range(-1, tiles, unroll=1):
        if i >= 0:
            # Publishes tile i and retires every reader of tile i - 1's slot.
            sync()
        for parity in cutlass.range_constexpr(2):
            if (i + 1 < tiles) & ((i + 1) % 2 == parity):
                for frag, dst in zip(staged[parity], ring_tiles(ring, layout, i + 1, KV_STAGES)):
                    store_rows(frag, dst, me.tid, COMPUTE_THREADS)
                if i + 3 < tiles:
                    kb = first + (i + 3) * SPLIT_TILE
                    for src, frag in zip((kc, vc), staged[parity]):
                        fetch_rows(src, kb, end, frag, me.tid, COMPUTE_THREADS)
        if i >= 0:
            keys_tile, values_tile = ring_tiles(ring, layout, i, KV_STAGES)
            kb = first + i * SPLIT_TILE
            scores = tile_scores(qa, keys_tile, me.lane)
            probs = cute.make_rmem_tensor((SPLIT_TILE // 16, 4), Int32)
            for h in cutlass.range_constexpr(2):
                lo, hi = windows[h]
                logits = cute.make_rmem_tensor((2, SPLIT_TILE // 8), Float32)
                for n in cutlass.range_constexpr(SPLIT_TILE // 8):
                    for j in cutlass.range_constexpr(2):
                        key = kb + 8 * n + 2 * c + j
                        x = scores[n][2 * h + j] * (LOG2E * HEAD_DIM**-0.5)
                        logits[j, n] = x if (key >= lo) & (key < hi) else -Float32.inf
                softmax_row(logits, h, maximum, total, out, probs)
            tile_accumulate(probs, values_tile, out, me.lane, dims)
    for h in cutlass.range_constexpr(2):
        dst = partial[None, g % GROUP, tokens[h]]
        for n in cutlass.range_constexpr(SPLIT_DIMS // 8):
            pair = cute.make_rmem_tensor((2,), Float32)
            pair[0], pair[1] = out[n, 2 * h], out[n, 2 * h + 1]
            cute.autovec_copy(pair, cute.local_tile(dst, (2,), ((dims + 8 * n) // 2 + c,)))
        if (c == 0) & (dims == 0):
            dst[HEAD_DIM], dst[HEAD_DIM + 1] = maximum[h], total[h]


@cute.jit
def merge_split(lane, rows, splits, out, limit: cutlass.Constexpr = SPLITS):
    """Merge one (token, head) row's split states in a warp and store it in BF16.

    ``rows`` is (PARTIAL_ROW, limit) FP32 and ``out`` the head's HEAD_DIM outputs.
    """
    # Issue every split's loads, clamped to the last split, before the first shuffle.
    vecs = [load_frag(rows[None, cutlass.min(Int32(s), splits - 1)], 4 * lane, 4)
            for s in range(limit)]  # fmt: skip
    mine = rows[None, cutlass.min(lane, splits - 1)]
    m = cutlass.select_(lane < splits, mine[HEAD_DIM], Float32(EMPTY_MAX))
    den = cutlass.select_(lane < splits, mine[HEAD_DIM + 1], Float32(0))
    scale, den = lane_scales(m, den)
    merged = cute.make_rmem_tensor((4,), Float32)
    merged.fill(0.0)
    for s in cutlass.range_constexpr(limit):
        weight = cutlass.select_(s < splits, cute.arch.shuffle_sync(scale, offset=s), Float32(0))
        for e in cutlass.range_constexpr(4):
            merged[e] = merged[e] + vecs[s][e] * weight
    dst = cute.local_tile(out, (4,), (lane,))
    dst.store((merged.load() * (1.0 / den)).to(BFloat16))


class DraftAttention:
    """Shared DFlash-2 block geometry, exchange protocol and bidirectional attention.

    The caller supplies ``edges``, a compute barrier ``sync``, an eight-warp
    ``norm_sync`` and the shared projection exchange buffer ``DB``.
    """

    h, m, nq, nkv = H, M, NQ, NKV
    draft, split_kv = True, False
    lookahead = 0
    ctas = CTAS
    state_words = ctas // COHORT_SIZE * COUNTER_STRIDE
    outputs = (NQ * HEAD_DIM, NKV * HEAD_DIM, NKV * HEAD_DIM)
    widths = (H, H, *outputs, NQ * HEAD_DIM, M, CONV_ROWS, PARTIAL_WIDTH)
    shapes = tuple((n, H) for n in outputs) + ((H, NQ * HEAD_DIM), (M, H), (M, H), (H, M))

    batch = 0
    independent = False

    def configure_batch(self, batch: int):
        """Partition the fixed grid's split slots across independent noise blocks."""
        assert 0 <= batch <= 4
        self.batch, self.independent = batch, bool(batch)
        self.fixed_tokens = TOKENS * max(1, batch)
        self.splits = SPLITS // max(1, batch)
        self.widths = self.widths[:-1] + (PARTIAL_ROW * NQ * self.splits * 2,)

    @cute.jit
    def prepare_attention(self, p, me, q, k, v, q_norm, k_norm):
        if cutlass.const_expr(self.independent):
            layer_attention.prepare(
                me, q, k, v, p.keys, p.values, p.pos, p.freq, q_norm, k_norm,
                NQ, NKV, self.fixed_tokens, self.norm_eps, 1.0, p.rope,
            )  # fmt: skip
        else:
            layer_attention.prepare_block(
                me, q, k, v, p.keys, p.values, p.pos, p.freq, q_norm, k_norm,
                NQ, NKV, TOKENS, self.norm_eps, 1.0, p.rope,
            )  # fmt: skip
            self.prefetch_kv(p, me)

    @cute.jit
    def exchange(self, p, me, edge: cutlass.Constexpr):
        # For generic readers warp 0 acquires the writes on behalf of the CTA.
        self.sync.sync()
        if me.warp == 0:
            writers, readers = self.edges[edge]
            join_groups(p.state.iterator + edge, me.lane, writers, readers)
        self.sync.sync()

    @cute.jit
    def attend(self, p: LayerParams, me: Local, q, out, partial):
        # One decision for the whole launch: every CTA takes the same SPLIT edge, including
        # CTAs of a shorter slot than the one that selected the split. The untaken split code
        # costs under 0.1 us per layer at short prefixes, since its staging avoids cp.async,
        # and host dispatch, with the target's 4096-key long_prefix, would lose the split's
        # win from SPLIT_MIN_KEYS.
        start = Int32(p.pos[0])
        if cutlass.const_expr(self.independent):
            for slot in cutlass.range_constexpr(1, self.batch):
                start = cutlass.max(start, p.pos[slot])
        lo, hi = _block_keys(start, p.window)
        if hi - lo >= SPLIT_MIN_KEYS:
            if cutlass.const_expr(self.independent):
                self.attend_batch_splits(p, me, q, out, partial)
            else:
                self.attend_splits(p, me, q, out, partial, start)
        else:
            with self.trace_region("attention.window"):
                if cutlass.const_expr(self.independent):
                    layer_attention.attend(
                        me, q, p.keys, p.values, p.pos, None, out, NQ, NKV, self.fixed_tokens,
                        p.window, True, None, None,
                    )  # fmt: skip
                else:
                    self.attend_window(p, me, q, out)

    @cute.jit
    def attend_batch_splits(self, p, me: Local, q, out, partial):
        """Distribute equal numbers of split CTAs, but only read each slot's own keys."""
        t = cute.arch.block_idx()[0]
        partials = cute.make_tensor(
            cute.recast_ptr(partial.iterator, dtype=Float32),
            cute.make_layout((PARTIAL_ROW, GROUP, TOKENS, self.splits, NKV, self.batch)),
        )
        kv, slot = t % NKV, (t // NKV) % self.batch
        split = t // (NKV * self.batch)
        start = p.pos[slot]
        splits = cutlass.min(Int32(self.splits), split_count(start, p.window))
        with self.trace_region("attention.split"):
            if split < splits:
                first, end = split_keys(start, p.window, split, splits)
                attend_split(
                    me, cute.local_tile(q, (TOKENS, NQ * HEAD_DIM), (slot, 0)),
                    p.keys[slot, None, None], p.values[slot, None, None], start, p.window,
                    kv, first, end, self.buffer("DB"),
                    partials[None, None, None, split, kv, slot], self.norm_sync.sync,
                )  # fmt: skip
        self.exchange(p, me, SPLIT)
        with self.trace_region("attention.merge"):
            for task in cutlass.range(
                t * me.warps + me.warp, self.fixed_tokens * NQ, CTAS * me.warps, unroll=1
            ):
                token, head = task // NQ, task % NQ
                b = token // TOKENS
                count = cutlass.min(Int32(self.splits), split_count(p.pos[b], p.window))
                merge_split(
                    me.lane, partials[None, head % GROUP, token % TOKENS, None, head // GROUP, b],
                    count, cute.local_tile(out[token, None], (HEAD_DIM,), (head,)), self.splits,
                )  # fmt: skip

    @cute.jit
    def attend_window(self, p: LayerParams, me: Local, q, out):
        """Attend from one CTA per token and KV head, for blocks with few keys."""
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
                for i in cutlass.range(me.warp, count, me.warps, unroll=1):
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
    def attend_splits(self, p: LayerParams, me: Local, q, out, partial, start):
        """Split each KV head's keys over SPLITS CTAs, then merge them on the token CTAs."""
        t = cute.arch.block_idx()[0]
        splits = split_count(start, p.window)
        partials = cute.make_tensor(
            cute.recast_ptr(partial.iterator, dtype=Float32),
            cute.make_layout((PARTIAL_ROW, GROUP, TOKENS, SPLITS, NKV)),
        )
        kv, split = t % NKV, t // NKV
        with self.trace_region("attention.split"):
            if (split < splits) & (me.warp < COMPUTE_WARPS):
                first, end = split_keys(start, p.window, split, splits)
                attend_split(
                    me, q, p.keys, p.values, start, p.window, kv, first, end,
                    self.buffer("DB"), partials[None, None, None, split, kv], self.norm_sync.sync,
                )  # fmt: skip
        with self.trace_region("attention.join"):
            self.exchange(p, me, SPLIT)
        # CTA (token, kv) merges and stores the KV head's GROUP query heads, one per warp.
        with self.trace_region("attention.merge"):
            if (t < TOKENS * NKV) & (me.warp < GROUP):
                token, kv = t // NKV, t % NKV
                merge_split(
                    me.lane, partials[None, me.warp, token, None, kv], splits,
                    cute.local_tile(out[token, None], (HEAD_DIM,), (kv * GROUP + me.warp,)),
                )  # fmt: skip

    @cute.jit
    def prefetch_kv(self, p: LayerParams, me: Local):
        # Use the warps left over by prepare_block to warm the committed
        # window. Each half-warp hints one 1024-channel row in 128-byte lines.
        tasks = TOKENS * (NQ + NKV)
        stride = 2 * (me.warps * CTAS - tasks)
        stripe = me.warp * CTAS + cute.arch.block_idx()[0] - tasks
        if stripe >= 0:
            end = Int32(p.pos[0])
            first = window_before(end, p.window)
            for row in cutlass.range(first + 2 * stripe, end, stride, unroll=1):
                r = cutlass.min(end - 1, row + me.lane // 16)
                col = me.lane % 16 * BOX
                for cache in (p.keys, p.values):
                    cute.arch.prefetch((cache[r, None].iterator + col).llvm_ptr, cache_level="L2")


class DraftKernel(DraftAttention, _Tiles48):
    """Full-block BF16 denoise without target taps, using the layer.compile_layer ABI."""

    # Give the one-pass weights a seventh stage. The 16-row activations
    # are shared by all CTAs and need only four stages to keep up.
    weight_stages = 7
    mixed = False
    projections = DraftAttention.shapes + ((CONV_ROWS, H),) * 2
    order = draft_conv.ORDER
    edges = edges(CONV_CTAS, QKV_CTAS, MLP_CTAS, MLP_CTAS)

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

    @role(warps=WARPS + 1, regs=40)
    @cute.jit
    def load_activations(self, p: DraftParams, *, b: Producer, me: Local):
        b = b.views(B=p.b_dest)
        # Warp 13 waits for each phase on behalf of the 12 consumers. Q/K/V
        # partition one wave of CTAs. The MLP reuses B across three gate/up pairs.
        for edge, operand, width in (
            (INPUT, 0, H),
            (QKV_INPUT, 1, H),
            (ATTENDED, 2, NQ * HEAD_DIM),
            (FFN, 0, H),
            (GATE_INPUT, 1, H),
            (ACTIVATED, 3, M),
        ):
            self.ready.sync()
            writers, readers = self.edges[edge]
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
    def project(self, w, b, me, out, i: cutlass.Constexpr):
        tile = self.first_tile(i)
        if (tile >= 0) & (tile < self.counts[i]):
            quarter, r0, units, rows = _coordinates(me)
            acc = [[[Float32(0)] * 4 for _ in rows]]
            for _ in cutlass.range(self.projections[i][1] // TILE_K, unroll=2):
                with b.consume() as x:
                    xs = _shared_activation(x.view("B"), rows, quarter, units)
                w, acc = _consume_k(w, acc, xs, r0, quarter, units)
            _finish(acc, self.buffer("DB"), self.sync, me, tile, out)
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
            _finish(pairs[:2], db, self.sync, me, t, act)
            _finish(pairs[2:], db, self.sync, me, t + MLP_CTAS, act)
            if t < MLP_CTAS - 1:
                _finish(tail, db, self.sync, me, t + 2 * MLP_CTAS, act)
        return w, b

    @role(warps=range(WARPS), regs=152)
    @cute.jit
    def compute(self, p: DraftParams, *, w: Consumer, b: Consumer, me: Local):
        norm, proj, q, k, v, attn, act, delta, partial = p.scratch
        before, ffn, q_norm, k_norm, attention_base, mlp_base = p.norms
        db = self.buffer("DB")
        t = cute.arch.block_idx()[0]
        if t < TOKENS and me.warp < COMPUTE_WARPS:
            layer_norm.normalize(
                p.x, norm, before, self.norm_eps, False, t, db, self.norm_sync, me
            )
        self.publish()
        w, b = self.project(w, b, me, delta, draft_conv.ATTENTION)
        self.exchange(p, me, ATTENTION_DELTA)
        if t < TOKENS and me.warp < COMPUTE_WARPS:
            draft_conv.apply(norm, proj, attention_base, delta, t, me, False)
        self.publish()
        for i in cutlass.range_constexpr(3):
            w, b = self.project(w, b, me, p.scratch[2 + i], i)
        self.exchange(p, me, PROJECTED)
        self.prepare_attention(p, me, q, k, v, q_norm, k_norm)
        self.exchange(p, me, PREPARED)
        tile = t - TOKENS * NKV + me.warp * (CTAS - TOKENS * NKV)
        if (t >= TOKENS * NKV) & (tile < MLP_CTAS):
            remaining = NQ * HEAD_DIM // TILE_K - self.w.n
            for j in cutlass.range(remaining // 2, unroll=1):
                pos = self.w.n + j * 2 + tile % 2
                with cute.arch.elect_one():
                    cute.prefetch(p.atoms[OUTPUT], p.tiles[OUTPUT][None, tile, pos])
        self.attend(p, me, q, attn, partial)
        self.publish()
        w, b = self.project(w, b, me, proj, OUTPUT)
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
            draft_conv.apply(proj, p.x, attention_base, delta, t, me, True)
            layer_norm.normalize(p.x, norm, ffn, self.norm_eps, False, t, db, self.norm_sync, me)
        self.publish()
        w, b = self.project(w, b, me, delta, draft_conv.MLP)
        self.exchange(p, me, MLP_DELTA)
        if t < TOKENS and me.warp < COMPUTE_WARPS:
            draft_conv.apply(norm, proj, mlp_base, delta, t, me, False)
        self.publish()
        w, b = self.gate_up(w, b, me, act)
        self.publish()
        pos = self.w.n + me.warp * 8 + t % 8
        if (t < MLP_CTAS) & (pos < M // TILE_K):
            with cute.arch.elect_one():
                cute.prefetch(p.atoms[DOWN], p.tiles[DOWN][None, t, pos])
        w, b = self.project(w, b, me, proj, DOWN)
        self.exchange(p, me, OUTPUT_READY)
        if t < TOKENS and me.warp < COMPUTE_WARPS:
            draft_conv.apply(proj, p.x, mlp_base, delta, t, me, True)
        return w, b

    @cute.kernel
    def kernel(self, atoms, sources, b_atoms, b_sources, args):
        self.begin_roles(
            layouts={
                "WS": _stage_layout(TILE, self.w.n),
                "DB": cute.make_layout(DB_SHAPE),
                "B": _stage_layout(B_TILE, self.b.n),
            }
        )
        tiles, dest = _partition(atoms, sources, self.buffer("WS"), TILE)
        b_tiles, b_dest = _partition(b_atoms, b_sources, self.buffer("B"), B_TILE)
        self.run_roles(DraftParams(atoms, tiles, dest, *args, b_atoms, b_tiles, b_dest))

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
        matrices, convs = weights
        parts = [_tile_atom(w, TILE) for w in matrices + convs]
        # Normalized and convolved inputs, attention output and SwiGLU activations.
        b_parts = [_tile_atom(scratch[i], B_TILE) for i in (0, 1, 5, 6)]
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            tuple(a for a, _ in parts),
            tuple(src for _, src in parts),
            tuple(a for a, _ in b_parts),
            tuple(src for _, src in b_parts),
            (norms, x, scratch, keys, values, pos, freq, state, window, rope, taps, tap),
        ).launch(**self.launch_config(grid=(self.ctas, 1, 1)), cooperative=True, stream=stream)


class ContextKernel(_Tiles48):
    """Project five residual taps, then normalize all rows in the same kernel."""

    outputs = ()
    rows, cols = H, 5 * H
    shapes = projections = ((rows, cols),)
    order = (0,)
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
            _finish(acc, self.buffer("DB"), self.sync, me, tile, out)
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

"""Qwen4's DFlash-2 assistant on B200-class GPUs: one cooperative launch each to denoise a
block and to commit verified target features.

Every projection is a set of units: 16 output rows of a BF16 matrix against the block's
eight tokens. Warp 8 streams a CTA's units in schedule order through one TMA ring, ahead of
and across the phases and layers. Warps 0..7 each take 64 of a stage's 512 columns.

Row-local work (RMSNorm, the grouped convolutions, the residual) is cheap at this size, so
every CTA repeats it on its own copy of the block in shared memory instead of joining
the grid to read another's. A layer joins the grid only where a projection or attention output
crosses CTAs (``edges``). Attention splits each KV head's window over up to SPLITS CTAs; the
noise block's own K/V never enter the ring of committed rows.

RMSNorm and RoPE round once to BF16, as ``dflash.ReferenceDFlash`` does: its proposals
are the reference.
"""

from dataclasses import dataclass, replace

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
    Tma,
    Warps,
    WarpSpecialized,
    role,
)
from attn_gym.warpdrive.cache import compile_tvm_ffi, jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, cute

from mega_decode.megakernel.act_quant import f32_op
from mega_decode.megakernel.attention import EMPTY_MAX, window_before
from mega_decode.megakernel.constants import (
    BOX,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    HEAD_DIM,
    MMA_N,
    STAGE_BYTES,
    STRICT_CHECKS,
    X_PAD,
)
from mega_decode.megakernel.device import available_hardware, hardware
from mega_decode.megakernel.flash_tile import (
    CHUNKS,
    PARTIAL_ROW,
    fold_tile,
    merge_split,
    query_words,
    ring_tiles,
    store_partial,
    tile_chunk,
    tile_layout,
)
from mega_decode.megakernel.grid_sync import COHORT_SIZE, COUNTER_STRIDE, join_groups
from mega_decode.megakernel.multi_gemv import mma_unit
from mega_decode.megakernel.regmath import (
    bf16_round,
    load_frag,
    load_words16,
    swiglu,
    warp_inv_rms_from_squares,
)
from mega_decode.megakernel.ring import load_tiles, panel_atom, panel_layout, partition_panels
from mega_decode.megakernel.rope import fp32_rotate

H, M, NQ, NKV, TAPS = 2048, 6144, 16, 2, 5
TOKENS, CONV_GROUP = 8, 16
WINDOW, CAPACITY = 2048, 2048 + 32
assert MMA_N == TOKENS == COMPUTE_WARPS and H == NQ * HEAD_DIM

# A unit's stage: 16 rows by one 64-column box per compute warp, 16 KiB.
ROWS, BOXES = 16, COMPUTE_WARPS
TILE, STEP = (ROWS, BOX, BOXES), BOX * BOXES
assert ROWS * STEP * 2 == STAGE_BYTES
STEPS = H // STEP
CTAS = 144  # 18 whole cohorts: one wave of every phase but Q/K/V's last units and gate/up.
KV = NKV * HEAD_DIM
CONV_ROWS = 4 * (H // CONV_GROUP)  # Per token: (input/output, current/previous, group).

# The matrices over H columns, stacked by rows into one bank per layer; down is M wide.
BANK = {
    "q": H,
    "k": KV,
    "v": KV,
    "o": H,
    "attention_conv": CONV_ROWS,
    "mlp_conv": CONV_ROWS,
    "gate": M,
    "up": M,
}
BANK_ROWS = sum(BANK.values())
UNIT = {name: sum(list(BANK.values())[:i]) // ROWS for i, name in enumerate(BANK)}
QKV_WIDTH = H + 2 * KV
QKV_UNITS, H_UNITS, CONV_UNITS, M_UNITS = (n // ROWS for n in (QKV_WIDTH, H, CONV_ROWS, M))
KV_UNITS = 2 * KV // ROWS

# One split takes up to HISTORY tiles of keys, all staged at once.
SPLITS, KEYS, GROUP = 32, 16, NQ // NKV
HISTORY = -(-(WINDOW - 1) // (SPLITS * KEYS))
SPLIT_CTAS, SPLIT_DIMS = SPLITS * NKV, HEAD_DIM // 2
TILE_ELEMS = HEAD_DIM * KEYS
assert GROUP * TOKENS == ROWS * COMPUTE_WARPS // 2 and KEYS * CHUNKS == COMPUTE_THREADS
QUERY_STRIDE = HEAD_DIM + X_PAD
QUERY_ELEMS = QUERY_STRIDE * GROUP * TOKENS
assert QUERY_ELEMS + 2 * TILE_ELEMS <= TOKENS * (H + X_PAD)

# Both deltas, Q/K/V, attention, the H-wide projections and the SwiGLU activations.
DENOISE_WIDTHS = (CONV_ROWS, CONV_ROWS, QKV_WIDTH, H, H, M)
PARTIAL_FLOATS = PARTIAL_ROW * GROUP * TOKENS * SPLITS * NKV

# Leading writer and reader CTAs of each join. A layer has its own counters: a CTA that
# reads nothing can run ahead, but not past the joins that all CTAs write.
(DELTA_A, PROJECTED, SPLIT, ATTENDED, OUTPUT, DELTA_M, ACTIVATED, DOWN) = range(8)
EDGES = (
    (CONV_UNITS, CTAS),
    (CTAS, SPLIT_CTAS),
    (SPLIT_CTAS, TOKENS * NQ),
    (TOKENS * NQ, H_UNITS),
    (H_UNITS, CTAS),
    (CONV_UNITS, CTAS),
    (CTAS, H_UNITS),
    (H_UNITS, CTAS),
)
CONTEXT_EDGES = ((H_UNITS, CTAS), (CTAS, CTAS))
LAYER_STATE = CTAS // COHORT_SIZE * COUNTER_STRIDE
assert CTAS % COHORT_SIZE == 0 and len(EDGES) <= COUNTER_STRIDE


@dataclass(frozen=True)
class Weights:
    atoms: tuple
    tiles: tuple
    dest: StageView


@dataclass(frozen=True)
class DenoiseParams(Weights):
    embed: cute.Tensor
    ids: tuple
    pos: cute.Tensor
    freq: cute.Tensor
    norms: tuple
    bases: tuple
    cache: tuple
    scratch: tuple
    state: cute.Tensor
    out: cute.Tensor


@dataclass(frozen=True)
class CommitParams(Weights):
    features: cute.Tensor
    positions: cute.Tensor
    freq: cute.Tensor
    norms: tuple
    cache: tuple
    scratch: tuple
    state: cute.Tensor


def _fetch(row, lane) -> list:
    """A warp's H-wide row: lane l owns columns 8 (l + 32 i). Issue all loads before a use."""
    return [load_frag(row, 8 * (lane + 32 * i), 8) for i in range(H // 256)]


@cute.jit
def _store(dst, frags, lane):
    for i in cutlass.range_constexpr(len(frags)):
        cute.autovec_copy(frags[i], cute.local_tile(dst, (8,), (lane + 32 * i,)))


@cute.jit
def _norm(frags, weights, eps: cutlass.Constexpr):
    """RMSNorm of a warp's row, rounded once to BF16."""
    squares = Float32(0)
    for frag in frags:
        x = frag.load().to(Float32)
        squares = (x * x).reduce(cute.ReductionOp.ADD, squares, 1)
    inv = warp_inv_rms_from_squares(squares, H, eps)
    out = []
    for frag, weight in zip(frags, weights):
        y = cute.make_rmem_tensor((8,), BFloat16)
        y.store((frag.load().to(Float32) * inv * weight.load().to(Float32)).to(BFloat16))
        out.append(y)
    return out


def _fetch_conv(src, base, delta, token, lane) -> tuple:
    """The operands of row ``token``'s grouped convolution: this row's, then its predecessor's."""
    previous = cutlass.max(token - 1, Int32(0))
    groups = H // CONV_GROUP
    taps = [
        [Float32(delta[tap * groups + (lane + 32 * i) // (CONV_GROUP // 8)])
         for i in range(H // 256)]
        for tap in range(2)
    ]  # fmt: skip
    rows = _fetch(src[token, None], lane), _fetch(src[previous, None], lane)
    return rows, (_fetch(base[0, None], lane), _fetch(base[1, None], lane)), taps


@cute.jit
def _conv(operands, token):
    """Round each product of the two taps separately; the first token has no predecessor."""
    rows, bases, deltas = operands
    out = []
    for i in cutlass.range_constexpr(H // 256):
        value = cute.make_rmem_tensor((8,), Float32)
        value.fill(0.0)
        for tap in cutlass.range_constexpr(2):
            a = bases[tap][i].load().to(Float32) + deltas[tap][i]
            x = rows[tap][i].load().to(Float32)
            for e in cutlass.range_constexpr(8):
                product = f32_op("mul.rn", a[e], x[e])
                if cutlass.const_expr(tap == 0):
                    value[e] = product
                else:
                    value[e] += cutlass.select_(token > 0, product, Float32(0))
        rounded = cute.make_rmem_tensor((8,), BFloat16)
        rounded.store(value.load().to(BFloat16))
        out.append(rounded)
    return out


@cute.jit
def _angles(pos, freq, lane):
    angles = [Float32(pos) * freq[lane + 32 * i] for i in range(2)]
    return [(cute.math.cos(a), cute.math.sin(a)) for a in angles]


@cute.jit
def _norm_rope(x, weight, angles, eps: cutlass.Constexpr):
    """RMSNorm and RoPE of one head in place: lane l holds channels l + 32 i of all operands."""
    squares = Float32(0)
    for i in cutlass.range_constexpr(4):
        squares += x[i] * x[i]
    inv = warp_inv_rms_from_squares(squares, HEAD_DIM, eps)
    for i in cutlass.range_constexpr(4):
        x[i] = bf16_round(x[i] * inv * weight[i])
    for i in cutlass.range_constexpr(2):
        cos, sin = angles[i]
        a, b = x[i], x[i + 2]
        x[i] = fp32_rotate(a, b, cos, sin, upper=False)
        x[i + 2] = fp32_rotate(b, a, cos, sin, upper=True)


class PanelKernel(WarpSpecialized):
    """The weight ring, the unit projection and the grid joins that both launches share."""

    ctas = CTAS

    def __init__(self, stages: int, db_floats: int):
        self.db_floats = db_floats
        self.smem_plan = SmemPlan()
        weights = self.smem_plan.buffer("WS", BFloat16, align=1024)
        self.w = Ring(stages, Tma(STAGE_BYTES), Warps, buffer={"WS": weights})
        self.smem_plan.buffer("DB", Float32, align=16)
        self.smem_plan.buffer("Y", BFloat16, align=16)
        self.sync = NamedBarrier(threads=COMPUTE_THREADS)

    def layouts(self) -> dict:
        return {
            "WS": panel_layout(TILE, self.w.n),
            "DB": cute.make_layout(self.db_floats),
            "Y": self.block_layout(),
        }

    def block_layout(self) -> cute.Layout:
        # Padded so two tokens' columns in one load phase use disjoint banks.
        return cute.make_layout((TOKENS, H), stride=(H + X_PAD, 1))

    @cute.jit
    def stream(self, w, p, operand: cutlass.Constexpr, first, count, steps: cutlass.Constexpr,
               pair: cutlass.Constexpr = 0):  # fmt: skip
        """Produce this CTA's units of ``count``, or alternate each with the one ``pair`` later."""
        for unit in cutlass.range(cute.arch.block_idx()[0], count, CTAS, unroll=1):
            for k in cutlass.range(steps, unroll=1):
                w = load_tiles(w, p.atoms[operand], p.tiles[operand], first + unit, k, 1, "WS")
                if cutlass.const_expr(pair):
                    row = first + pair + unit
                    w = load_tiles(w, p.atoms[operand], p.tiles[operand], row, k, 1, "WS")
        return w

    @cute.jit
    def gemv(self, w, me: Local, src, steps: cutlass.Constexpr, ahead: cutlass.Constexpr = 1,
             matrices: cutlass.Constexpr = 1):  # fmt: skip
        """FP32 dot products of the next unit(s) in the ring with the rows of ``src``.

        Thread t < 128 gets row t // 8 against token t % 8. Loads of ``src`` run at least
        ``ahead`` stages before their use: 1 suits shared memory.
        """
        g, c = me.lane // 4, me.lane % 4
        token = cutlass.min(g, src.shape[0] - 1)
        cols = [c * 16 + 8 * j for j in range(2)]
        acc = [[Float32(0)] * 4 for _ in range(matrices)]
        ready = [
            [load_words16(src[token, None], k * STEP + me.warp * BOX + col) for col in cols]
            for k in range(ahead)
        ]
        for block in cutlass.range_constexpr(steps // ahead):
            xs = ready
            if cutlass.const_expr((block + 1) * ahead < steps):
                ready = [
                    [
                        load_words16(src[token, None], k * STEP + me.warp * BOX + col)
                        for col in cols
                    ]
                    for k in range((block + 1) * ahead, (block + 2) * ahead)
                ]
            for k in cutlass.range_constexpr(ahead):
                for i in cutlass.range_constexpr(matrices):
                    with w.consume() as stage:
                        box = stage.view("WS")[None, None, me.warp]
                        for j in cutlass.range_constexpr(2):
                            a = load_words16(box[g, None], cols[j])
                            b = load_words16(box[g + 8, None], cols[j])
                            acc[i] = mma_unit(acc[i], a, b, xs[k][j])
        db = cute.make_tensor(
            self.buffer("DB").iterator, cute.make_layout((TOKENS, ROWS, COMPUTE_WARPS, matrices))
        )
        self.sync.sync()  # The previous unit's readers are done.
        for i in cutlass.range_constexpr(matrices):
            for half in cutlass.range_constexpr(2):
                for e in cutlass.range_constexpr(2):
                    db[2 * c + e, g + 8 * half, me.warp, i] = acc[i][2 * half + e]
        self.sync.sync()
        token, row = me.tid % TOKENS, me.tid // TOKENS % ROWS
        values = []
        for i in cutlass.range_constexpr(matrices):
            total = db[token, row, 0, i]
            for warp in cutlass.range_constexpr(1, COMPUTE_WARPS):
                total = total + db[token, row, warp, i]
            values.append(total)
        return w, values

    @cute.jit
    def project(self, w, me: Local, src, out, count: cutlass.Constexpr, steps: cutlass.Constexpr,
                ahead: cutlass.Constexpr = 1, matrices: cutlass.Constexpr = 1):  # fmt: skip
        """Store this CTA's units of ``count`` in BF16; two matrices are a SwiGLU's gate and up."""
        for unit in cutlass.range(cute.arch.block_idx()[0], count, CTAS, unroll=1):
            w, values = self.gemv(w, me, src, steps, ahead, matrices)
            token, col = me.tid % TOKENS, unit * ROWS + me.tid // TOKENS
            if (me.tid < TOKENS * ROWS) & (token < out.shape[0]):
                if cutlass.const_expr(matrices == 2):
                    out[token, col] = swiglu(values[0], values[1])
                else:
                    out[token, col] = BFloat16(values[0])
        return w

    @cute.jit
    def exchange(self, state, me: Local, edge: cutlass.Constexpr):
        # Generic stores and loads on both sides: warp 0 publishes and acquires for its CTA.
        self.sync.sync()
        if me.warp == 0:
            join_groups(state + edge, me.lane, *self.edges[edge])
        self.sync.sync()


class DenoiseKernel(PanelKernel):
    """[anchor, masks] to the normalized mask rows, through every assistant layer."""

    edges = EDGES

    def __init__(self, layers: int, eps: float):
        super().__init__(7, HISTORY * 2 * TILE_ELEMS // 2)
        self.layers, self.eps = layers, eps
        self.smem_plan.buffer("X", BFloat16, align=16)
        self.smem_plan.buffer("Angles", Float32, align=16)

    def get_name(self) -> str:
        return f"qwen4_dflash_denoise_l{self.layers}_s{self.w.n}"

    @role(warps=COMPUTE_WARPS)
    @cute.jit
    def load(self, p: DenoiseParams, *, w: Producer):
        w = w.views(WS=p.dest)
        for layer in cutlass.range(self.layers, unroll=1):
            bank = layer * (BANK_ROWS // ROWS)
            w = self.stream(w, p, 0, bank + UNIT["attention_conv"], CONV_UNITS, STEPS)
            w = self.stream(w, p, 0, bank + UNIT["q"], QKV_UNITS, STEPS)
            w = self.stream(w, p, 0, bank + UNIT["o"], H_UNITS, STEPS)
            w = self.stream(w, p, 0, bank + UNIT["mlp_conv"], CONV_UNITS, STEPS)
            w = self.stream(
                w, p, 0, bank + UNIT["gate"], M_UNITS, STEPS, UNIT["up"] - UNIT["gate"]
            )
            w = self.stream(w, p, 1, layer * H_UNITS, H_UNITS, M // STEP)
        return w

    @cute.jit
    def convolve(self, y, base, delta, me: Local):
        """The input convolution, in place: every warp reads its predecessor's old row."""
        out = _conv(_fetch_conv(y, base[0, None, None], delta[me.warp, None], me.warp, me.lane),
                    me.warp)  # fmt: skip
        self.sync.sync()
        _store(y[me.warp, None], out, me.lane)
        self.sync.sync()

    @cute.jit
    def residual(self, x, projection, base, delta, me: Local, weight=None):
        """Add the output convolution to the block; with the next ``weight``, also return its norm."""
        half = cute.make_tensor(delta[me.warp, None].iterator + CONV_ROWS // 2,
                                cute.make_layout(CONV_ROWS // 2))  # fmt: skip
        operands = _fetch_conv(projection, base[1, None, None], half, me.warp, me.lane)
        if cutlass.const_expr(weight is not None):
            weights = _fetch(weight, me.lane)
        row = _fetch(x[me.warp, None], me.lane)
        out = _conv(operands, me.warp)
        for i in cutlass.range_constexpr(len(out)):
            row[i].store((row[i].load().to(Float32) + out[i].load().to(Float32)).to(BFloat16))
        _store(x[me.warp, None], row, me.lane)
        if cutlass.const_expr(weight is not None):
            row = _norm(row, weights, self.eps)
        return row

    @cute.jit
    def split_range(self, pos, split):
        """Whole tiles of the committed window for ``split``, and the number of splits."""
        lo = window_before(pos, WINDOW - 1)
        tiles = (pos - lo + KEYS - 1) // KEYS
        splits = cutlass.max(cutlass.min(tiles, Int32(SPLITS)), Int32(1))
        per = (tiles + splits - 1) // splits * KEYS
        first = cutlass.min(lo + split * per, pos)
        return first, cutlass.min(first + per, pos), splits

    @cute.jit
    def stage_history(self, cache, layer, kv, first, end, me: Local):
        """Copy the split's committed keys through registers into DB, before Q is ready."""
        ring = cute.recast_ptr(self.buffer("DB").iterator, dtype=BFloat16)
        layout = tile_layout(KEYS)
        row, chunk = tile_chunk(0, me.tid, COMPUTE_THREADS)
        frags = [[cute.make_rmem_tensor((8,), BFloat16) for _ in cache] for _ in range(HISTORY)]
        for i in cutlass.range_constexpr(HISTORY):
            if first + i * KEYS < end:
                # Past the last committed key repeat it: a zero probability keeps a NaN in V.
                slot = cutlass.min(first + i * KEYS + row, end - 1) % CAPACITY
                for plane, frag in zip(cache, frags[i]):
                    src = load_frag(plane[layer, slot, None], kv * HEAD_DIM + 8 * chunk, 8)
                    frag.store(src.load())
        self.sync.sync()  # The projection's readers of DB are done.
        for i in cutlass.range_constexpr(HISTORY):
            if first + i * KEYS < end:
                for frag, tile in zip(frags[i], ring_tiles(ring, layout, Int32(i), HISTORY)):
                    cute.autovec_copy(frag, tile[None, chunk ^ (row & 7), row])

    @cute.jit
    def attend(self, p: DenoiseParams, me: Local, layer, kv, split, first, end, splits, partials):
        q_norm, k_norm = p.norms[2], p.norms[3]
        qkv = p.scratch[2]
        table = self.buffer("Angles")
        base = self.buffer("Y").iterator
        queries = cute.make_tensor(
            base,
            cute.make_layout(
                (HEAD_DIM, GROUP, TOKENS), stride=(1, QUERY_STRIDE, GROUP * QUERY_STRIDE)
            ),
        )
        # A warp normalizes one query head of every token.
        col = (kv * GROUP + me.warp) * HEAD_DIM + me.lane
        heads = [[Float32(qkv[t, col + 32 * i]) for i in range(4)] for t in range(TOKENS)]
        q_weight = [Float32(q_norm[layer, me.lane + 32 * i]) for i in range(4)]
        for t in cutlass.range_constexpr(TOKENS):
            angles = [(table[me.lane + 32 * i, t, 0], table[me.lane + 32 * i, t, 1])
                      for i in range(2)]  # fmt: skip
            _norm_rope(heads[t], q_weight, angles, self.eps)
            for i in cutlass.range_constexpr(4):
                queries[me.lane + 32 * i, me.warp, t] = BFloat16(heads[t][i])
        # The last split also scores the block's own keys, twice over to fill a tile.
        block = split == splits - 1
        keys, values = ring_tiles(base + QUERY_ELEMS, tile_layout(KEYS), Int32(0), 1)
        if block:
            t = me.warp
            col = H + kv * HEAD_DIM
            x = [Float32(qkv[t, col + me.lane + 32 * i]) for i in range(4)]
            v = load_frag(qkv[t, None], col + KV + 4 * me.lane, 4)
            angles = [(table[me.lane + 32 * i, t, 0], table[me.lane + 32 * i, t, 1])
                      for i in range(2)]  # fmt: skip
            weight = [Float32(k_norm[layer, me.lane + 32 * i]) for i in range(4)]
            _norm_rope(x, weight, angles, self.eps)
            for half in cutlass.range_constexpr(2):
                row = t + 8 * half
                for i in cutlass.range_constexpr(4):
                    channel = me.lane + 32 * i
                    keys[channel % 8, (channel // 8) ^ t, row] = BFloat16(x[i])
                dst = values[None, (me.lane // 2) ^ t, row]
                cute.autovec_copy(v, cute.local_tile(dst, (4,), (me.lane % 2,)))
        self.sync.sync()
        # Warp w: tokens 2 (w % 4) + h, all GROUP heads, output dims SPLIT_DIMS * (w // 4) on.
        g, c = me.lane // 4, me.lane % 4
        tokens = [2 * (me.warp % 4) + h for h in range(2)]
        dims = me.warp // 4 * SPLIT_DIMS
        qa = query_words(queries[None, g, tokens[0]], queries[None, g, tokens[1]], me.lane)
        maximum = cute.make_rmem_tensor((2,), Float32)
        total = cute.make_rmem_tensor((2,), Float32)
        out = cute.make_rmem_tensor((SPLIT_DIMS // 8, 4), Float32)
        maximum.fill(EMPTY_MAX)
        total.fill(0.0)
        out.fill(0.0)
        ring = cute.recast_ptr(self.buffer("DB").iterator, dtype=BFloat16)
        pos = Int32(p.pos[0])
        seen = [(window_before(pos + t, WINDOW - 1), end) for t in tokens]
        for i in cutlass.range((end - first + KEYS - 1) // KEYS, unroll=1):
            kt, vt = ring_tiles(ring, tile_layout(KEYS), i, HISTORY)
            fold_tile(qa, kt, vt, first + i * KEYS, seen, maximum, total, out, me.lane, c, dims)
        if block:
            causal = [(Int32(0), t + 1) for t in tokens]
            fold_tile(qa, keys, values, Int32(0), causal, maximum, total, out, me.lane, c, dims)
        for h in cutlass.range_constexpr(2):
            dst = partials[None, g, tokens[h], split, kv]
            store_partial(dst, h, maximum, total, out, c, dims)

    @cute.jit
    def attention(self, p: DenoiseParams, me: Local, state, layer):
        cta = cute.arch.block_idx()[0]
        attn, partial = p.scratch[3], p.scratch[6]
        partials = cute.make_tensor(
            partial.iterator, cute.make_layout((PARTIAL_ROW, GROUP, TOKENS, SPLITS, NKV))
        )
        kv, split = cta % NKV, cta // NKV
        first, end, splits = self.split_range(Int32(p.pos[0]), split)
        mine = split < splits
        if mine:
            with self.trace_region("history"):
                self.stage_history(p.cache, layer, kv, first, end, me)
        with self.trace_region("join.qkv"):
            self.exchange(state, me, PROJECTED)
        if mine:
            with self.trace_region("attend"):
                self.attend(p, me, layer, kv, split, first, end, splits, partials)
        with self.trace_region("join.split"):
            self.exchange(state, me, SPLIT)
        if (cta < TOKENS * NQ) & (me.warp == 0):
            with self.trace_region("merge"):
                token, head = cta // NQ, cta % NQ
                merge_split(me.lane, partials[None, head % GROUP, token, None, head // GROUP],
                            splits, cute.local_tile(attn[token, None], (HEAD_DIM,), (head,)),
                            SPLITS)  # fmt: skip

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p: DenoiseParams, *, w: Consumer, me: Local):
        delta_a, delta_m, qkv, attn, proj, act, _ = p.scratch
        before, ffn, _, _, final = p.norms
        attention_base, mlp_base = p.bases
        x, y, table = self.buffer("X"), self.buffer("Y"), self.buffer("Angles")
        anchor, masks = p.ids
        t = me.warp
        word = Int32(anchor[0])
        if t > 0:
            word = Int32(masks[t - 1])
        _store(x[t, None], _fetch(p.embed[word, None], me.lane), me.lane)
        angles = _angles(Int32(p.pos[0]) + t, p.freq, me.lane)
        for i in cutlass.range_constexpr(2):
            for j in cutlass.range_constexpr(2):
                table[me.lane + 32 * i, t, j] = angles[i][j]
        for layer in cutlass.range(self.layers, unroll=1):
            state = p.state.iterator + layer * LAYER_STATE
            with self.trace_region("norm.attention"):
                row = _fetch(before[layer, None], me.lane)
                _store(y[t, None], _norm(_fetch(x[t, None], me.lane), row, self.eps), me.lane)
                self.sync.sync()
            with self.trace_region("delta.attention"):
                w = self.project(w, me, y, delta_a, CONV_UNITS, STEPS)
            with self.trace_region("join.delta"):
                self.exchange(state, me, DELTA_A)
            with self.trace_region("conv.attention"):
                self.convolve(y, attention_base[layer, None, None, None], delta_a, me)
            with self.trace_region("qkv"):
                w = self.project(w, me, y, qkv, QKV_UNITS, STEPS)
            self.attention(p, me, state, layer)
            with self.trace_region("join.attended"):
                self.exchange(state, me, ATTENDED)
            with self.trace_region("out"):
                w = self.project(w, me, attn, proj, H_UNITS, STEPS, STEPS)
            with self.trace_region("join.out"):
                self.exchange(state, me, OUTPUT)
            with self.trace_region("residual.norm"):
                row = self.residual(
                    x, proj, attention_base[layer, None, None, None], delta_a, me, ffn[layer, None]
                )
                _store(y[t, None], row, me.lane)
                self.sync.sync()
            with self.trace_region("delta.mlp"):
                w = self.project(w, me, y, delta_m, CONV_UNITS, STEPS)
            with self.trace_region("join.delta"):
                self.exchange(state, me, DELTA_M)
            with self.trace_region("conv.mlp"):
                self.convolve(y, mlp_base[layer, None, None, None], delta_m, me)
            with self.trace_region("gate_up"):
                w = self.project(w, me, y, act, M_UNITS, STEPS, 1, 2)
            with self.trace_region("join.act"):
                self.exchange(state, me, ACTIVATED)
            with self.trace_region("down"):
                w = self.project(w, me, act, proj, H_UNITS, M // STEP, M // STEP)
            with self.trace_region("join.down"):
                self.exchange(state, me, DOWN)
            with self.trace_region("residual"):
                self.residual(x, proj, mlp_base[layer, None, None, None], delta_m, me)
        if (cute.arch.block_idx()[0] == 0) & (t > 0):
            row = _norm(_fetch(x[t, None], me.lane), _fetch(final, me.lane), self.eps)
            _store(p.out[t - 1, None], row, me.lane)
        return w

    @cute.kernel
    def kernel(self, atoms, sources, args):
        layouts = self.layouts()
        layouts["X"] = self.block_layout()
        layouts["Angles"] = cute.make_layout((HEAD_DIM // 2, TOKENS, 2))
        self.begin_roles(layouts=layouts)
        tiles, dest = partition_panels(atoms, sources, self.buffer("WS"), TILE)
        self.run_roles(DenoiseParams(atoms, tiles, dest, *args))

    @cute.jit
    def __call__(self, weights, embed, ids, pos, freq, norms, bases, cache, scratch, state, out,
                 stream: cuda.CUstream):  # fmt: skip
        parts = [panel_atom(w, TILE) for w in weights]
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            tuple(a for a, _ in parts),
            tuple(src for _, src in parts),
            (embed, ids, pos, freq, norms, bases, cache, scratch, state, out),
        ).launch(**self.launch_config(grid=(CTAS, 1, 1)), cooperative=True, stream=stream)


class CommitKernel(PanelKernel):
    """Target taps of up to TOKENS rows to every layer's K/V in the committed ring."""

    edges = CONTEXT_EDGES

    def __init__(self, layers: int, eps: float):
        super().__init__(10, TOKENS * ROWS * COMPUTE_WARPS)
        self.layers, self.eps = layers, eps

    def get_name(self) -> str:
        return f"qwen4_dflash_commit_l{self.layers}_s{self.w.n}"

    @role(warps=COMPUTE_WARPS)
    @cute.jit
    def load(self, p: CommitParams, *, w: Producer):
        w = w.views(WS=p.dest)
        w = self.stream(w, p, 1, 0, H_UNITS, TAPS * STEPS)
        for unit in cutlass.range(
            cute.arch.block_idx()[0], self.layers * KV_UNITS, CTAS, unroll=1
        ):
            layer = unit // KV_UNITS
            tile = layer * (BANK_ROWS // ROWS) + UNIT["k"] + unit % KV_UNITS
            for k in cutlass.range(STEPS, unroll=1):
                w = load_tiles(w, p.atoms[0], p.tiles[0], tile, k, 1, "WS")
        return w

    @role(warps=range(COMPUTE_WARPS))
    @cute.jit
    def compute(self, p: CommitParams, *, w: Consumer, me: Local):
        hidden_norm, k_norm = p.norms
        context, raw = p.scratch
        keys, values = p.cache
        cta, tokens = cute.arch.block_idx()[0], p.features.shape[0]
        y = self.buffer("Y")
        state = p.state.iterator
        w = self.project(w, me, p.features, context, H_UNITS, TAPS * STEPS, STEPS)
        self.exchange(state, me, 0)
        # Short blocks repeat their last row; only real rows are stored below.
        row = cutlass.min(me.warp, tokens - 1)
        weights = _fetch(hidden_norm, me.lane)
        context_row = _norm(_fetch(context[row, None], me.lane), weights, self.eps)
        _store(y[me.warp, None], context_row, me.lane)
        self.sync.sync()
        for unit in cutlass.range(cta, self.layers * KV_UNITS, CTAS, unroll=1):
            w, total = self.gemv(w, me, y, STEPS)
            layer, part = unit // KV_UNITS, unit % KV_UNITS
            token, col = me.tid % TOKENS, part * ROWS + me.tid // TOKENS
            if (me.tid < TOKENS * ROWS) & (token < tokens):
                value = BFloat16(total[0])
                if part < KV_UNITS // 2:
                    raw[token, layer, col] = value
                else:
                    slot = Int32(p.positions[token] % CAPACITY)
                    values[layer, slot, col - KV] = value
        self.exchange(state, me, 1)
        # One head of one row per CTA first, then the CTAs' other warps.
        task = cta + me.warp * CTAS
        if task < tokens * self.layers * NKV:
            token, head = task // (self.layers * NKV), task % (self.layers * NKV)
            layer, col = head // NKV, head % NKV * HEAD_DIM + me.lane
            x = [Float32(raw[token, layer, col + 32 * i]) for i in range(4)]
            pos = p.positions[token]
            angles = _angles(Int32(pos), p.freq, me.lane)
            weight = [Float32(k_norm[layer, me.lane + 32 * i]) for i in range(4)]
            _norm_rope(x, weight, angles, self.eps)
            slot = Int32(pos % CAPACITY)
            for i in cutlass.range_constexpr(4):
                keys[layer, slot, col + 32 * i] = BFloat16(x[i])
        return w

    @cute.kernel
    def kernel(self, atoms, sources, args):
        self.begin_roles(layouts=self.layouts())
        tiles, dest = partition_panels(atoms, sources, self.buffer("WS"), TILE)
        self.run_roles(CommitParams(atoms, tiles, dest, *args))

    @cute.jit
    def __call__(self, weights, features, positions, freq, norms, cache, scratch, state,
                 stream: cuda.CUstream):  # fmt: skip
        parts = [panel_atom(w, TILE) for w in weights]
        self.kernel.set_name_prefix(self.get_name())
        self.kernel(
            tuple(a for a, _ in parts),
            tuple(src for _, src in parts),
            (features, positions, freq, norms, cache, scratch, state),
        ).launch(**self.launch_config(grid=(CTAS, 1, 1)), cooperative=True, stream=stream)


def _bf16(*shape):
    return make_fake_compact_tensor(BFloat16, shape)


@jit_cache
def compile_denoise(op: DenoiseKernel, gpu_arch: str):
    n, tensor = op.layers, make_fake_compact_tensor
    return compile_tvm_ffi(
        op,
        (_bf16(n * BANK_ROWS, H), _bf16(n * H, M)),
        _bf16(cute.sym_int(), H),
        (tensor(Int64, (1,), assumed_align=8), tensor(Int64, (TOKENS - 1,), assumed_align=8)),
        tensor(Int64, (1,), assumed_align=8),
        tensor(Float32, (HEAD_DIM // 2,)),
        (_bf16(n, H), _bf16(n, H), _bf16(n, HEAD_DIM), _bf16(n, HEAD_DIM), _bf16(H)),
        (_bf16(n, 2, 2, H),) * 2,
        (_bf16(n, CAPACITY, KV),) * 2,
        (
            *(_bf16(TOKENS, width) for width in DENOISE_WIDTHS),
            tensor(Float32, (PARTIAL_FLOATS,)),
        ),
        tensor(Int32, (n * LAYER_STATE,)),
        _bf16(TOKENS - 1, H),
        gpu_arch=gpu_arch,
    )


@jit_cache
def compile_commit(op: CommitKernel, gpu_arch: str):
    n, tensor, rows = op.layers, make_fake_compact_tensor, cute.sym_int()
    return compile_tvm_ffi(
        op,
        (_bf16(n * BANK_ROWS, H), _bf16(H, TAPS * H)),
        _bf16(rows, TAPS * H),
        tensor(Int64, (rows,), assumed_align=8),
        tensor(Float32, (HEAD_DIM // 2,)),
        (_bf16(H), _bf16(n, HEAD_DIM)),
        (_bf16(n, CAPACITY, KV),) * 2,
        (_bf16(rows, H), _bf16(rows, n, KV)),
        tensor(Int32, (LAYER_STATE,)),
        gpu_arch=gpu_arch,
    )


def supported(layers: tuple, fc: torch.Tensor, cache: torch.Tensor) -> bool:
    """Whether ``Stack`` takes this assistant (``dflash.Layer``s) on its GPU."""
    hw = available_hardware(fc.device)
    if hw is None or not hw.b200_class:
        return False
    return (
        fc.shape == (H, TAPS * H)
        and cache.shape == (len(layers), CAPACITY, NKV, HEAD_DIM)
        and all(
            {name: len(matrix) for name, matrix in _matrices(layer).items()} == BANK
            and all(matrix.shape[1] == H for matrix in _matrices(layer).values())
            and layer.down.shape == (H, M)
            and layer.attention_conv.group_size == CONV_GROUP
            and layer.attention_conv.block_size == TOKENS
            for layer in layers
        )
    )


def _matrices(layer) -> dict[str, torch.Tensor]:
    convs = {f"{kind}_conv": getattr(layer, f"{kind}_conv") for kind in ("attention", "mlp")}
    return {
        name: convs[name].kernel_projection if name in convs else getattr(layer, name)
        for name in BANK
    }


class Stack:
    """The assistant's weights in the kernels' layout, bound to its committed K/V ring.

    ``layers`` are the caller's with every matrix a view of that layout. Launches share
    scratch and join counters: keep them on one stream.
    """

    def __init__(self, layers: tuple, fc, hidden_norm, norm, embed, masks, cache, inv_freq, eps):
        n = len(layers)
        self.bank = torch.cat([m for layer in layers for m in _matrices(layer).values()])
        self.down = torch.cat([layer.down for layer in layers])
        self.layers = tuple(
            self._view(layer, bank, down)
            for layer, bank, down in zip(
                layers, self.bank.split(BANK_ROWS), self.down.split(H), strict=True
            )
        )
        self.fc, self.embed, self.masks, self.freq = fc, embed, masks, inv_freq
        self.cache = tuple(plane.flatten(2) for plane in cache)

        def stack(name: str) -> torch.Tensor:
            return torch.stack([getattr(layer, name) for layer in layers])

        k_norm = stack("k_norm")
        self.norms = stack("input_norm"), stack("post_norm"), stack("q_norm"), k_norm, norm
        self.context_norms = hidden_norm, k_norm
        self.bases = tuple(
            torch.stack([getattr(layer, name).base_kernel for layer in layers])
            for name in ("attention_conv", "mlp_conv")
        )
        self.scratch = (
            *(fc.new_empty((TOKENS, width)) for width in DENOISE_WIDTHS),
            fc.new_empty(PARTIAL_FLOATS, dtype=torch.float32),
        )
        self.context = fc.new_empty((TOKENS, H)), fc.new_empty((TOKENS, n, KV))
        self.state = masks.new_zeros(n * LAYER_STATE, dtype=torch.int32)
        self.context_state = masks.new_zeros(LAYER_STATE, dtype=torch.int32)
        self.hidden = fc.new_empty((TOKENS - 1, H))
        self.arch = hardware(fc.device).gpu_arch
        self.denoiser = DenoiseKernel.get_or_build(n, eps, **STRICT_CHECKS)
        self.committer = CommitKernel.get_or_build(n, eps, **STRICT_CHECKS)
        operands = (self.bank, self.down, fc, embed, *self.cache, *self.norms, *self.bases)
        if any(t.data_ptr() % 16 or not t.is_contiguous() for t in operands):
            raise ValueError("DFlash-2 kernels need compact 16-byte aligned operands")

    @staticmethod
    def _view(layer, bank: torch.Tensor, down: torch.Tensor):
        parts = dict(zip(BANK, bank.split(list(BANK.values())), strict=True))
        for name in ("attention_conv", "mlp_conv"):
            parts[name] = replace(getattr(layer, name), kernel_projection=parts[name])
        return replace(layer, down=down, **parts)

    def kernels(self) -> list[tuple]:
        return [
            (compile_denoise, self.denoiser, self.arch),
            (compile_commit, self.committer, self.arch),
        ]

    def denoise(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """Every mask row, normalized for the LM head, in a buffer the next call overwrites."""
        compile_denoise(self.denoiser, self.arch)(
            (self.bank, self.down),
            self.embed,
            (anchor.reshape(1), self.masks),
            pos.reshape(1).long(),
            self.freq,
            self.norms,
            self.bases,
            self.cache,
            self.scratch,
            self.state,
            self.hidden,
        )
        return self.hidden

    def commit(self, features: torch.Tensor, positions: torch.Tensor) -> None:
        """Store up to TOKENS consecutive rows' K/V at their ring slots."""
        rows = len(features)
        compile_commit(self.committer, self.arch)(
            (self.bank, self.fc),
            features,
            positions,
            self.freq,
            self.context_norms,
            self.cache,
            tuple(t[:rows] for t in self.context),
            self.context_state,
        )

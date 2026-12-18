"""The DSpark drafter's backbone over a block as one persistent warpdrive launch
(``DraftBackboneKernel``) and its compile function; ``draft`` holds the host side.

Implements ``dspark.DSparkDrafter.block_states``: the block ``[embed_norm(embed(anchor)),
mask_embed x 7]`` at positions ``pos .. pos + 7`` (anchor and position read on the device)
through the dense layers, then the final norm of the mask rows. Per layer ``L``::

    every CTA   before its first QKV row: X = the layer input, RMSNorm(input_norm) of the
                residual stream (layer 0: computed from the embedding row and mask_embed; later
                layers: polled from the previous layer's DOWN reducers)
    QKV         32 rows of [wq; wk; wv] x a share of hidden -> fp32 partials (tagged)
                (split-K ``qkv_splits``: Inkling 2 Mini's 3)
    ATTN        kv head x KV split: the projections (the     -> unnormalized O, (m, l) per
                partials' bf16 sum), q_norm + RoPE of its      (head, token) row (tagged)
                q heads (24 rows: heads x tokens), k_norm
                + RoPE and v of the block's 8 keys; flash
                partial over the split's 64-key context
                blocks (the window's or every cached key);
                the last split adds the block's own keys
    PREFETCH    (idle load warps, after their QKV rows)      -> L2
                a share of the layer's gate/up rows and the
                next layer's q/k/v rows
    MERGE       q head: merge the splits                     -> bf16 attention output (tagged)
    OPROJ       32 rows of wo x the attention output,        -> fp32 residual stream (tagged)
                + the residual (fused add-RMSNorm's sum)
    GATEUP      16 gate + 16 up rows x RMSNorm(post_norm)    -> bf16 act (tagged)
                of the stream; act = SiLU(gate) * up
    DOWN        32 rows of w_down x a quarter of act;        -> fp32 partials; the residual
                the last quarter's items reduce + residual     stream (tagged)
    FINAL       final norm of the mask rows                 -> bf16 (TOKENS, hidden)

With two independent blocks the same QKV, OPROJ, GATEUP and DOWN items project both sets
of eight rows: a warp loads a weight fragment once for two MMA N8 accumulators. ATTN, MERGE
and FINAL keep one block per item. Cache heads are slot-major; in the tagged scratch, each
layer has one instance per slot, at ``layer * blocks + slot``.

Every query of the block sits at its last position (vLLM's DRAFT attention): each attends to
the whole block and to the context, all of it (full layers) or the ``window`` positions before
the block (local layers). The block's own K/V are taken from the projections; they are not
written to the draft cache: positions at or after ``pos`` are rewritten by the next commit or
block before any read (``dspark``'s ``test_rejected_block_rows_do_not_leak``).

Attention runs on ``mma.sync`` (``DraftBackboneKernel.attend``): per 64-key block warp w
scores 8 keys for all 32 (head, token) rows, the CTA shares row maxima and the bf16
probabilities (rounded as the oracle's) through SMEM, and warp w accumulates 16 dims of the
value sum.

While other CTAs work on attention, load warps with neither ATTN nor OPROJ items can stage
future weight tiles in L2. They wait for one tagged output of the last-dealt QKV item, so that
they issue their prefetches near the start of the attention chain rather than with the QKV
stream. These hints take no ring slots; later TMA loads do not wait for them to complete.

Consumers poll the epoch on the words they actually use. In particular, an ATTN item can
start as soon as its own KV head's Q/K/V tiles arrive, without waiting for the rest of QKV.

Roles as ``visit_kernel``; the launch is cooperative and the host deals every CTA's rows in
dependency order (``lists``): the reducers of a split-K phase on CTAs that run no other split.
"""

from dataclasses import dataclass

import cutlass
from attn_gym.warpdrive import Consumer, Local, Producer, StageView, WorkCursor, role
from attn_gym.warpdrive.cache import jit_cache, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, Float32, Int32, Int64, cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from mega_decode.inkling.draft_common import (
    TOKENS,
    DraftKernel,
    check_draft_sizes,
    compile_draft,
)
from mega_decode.inkling.registers import COMPUTE_REGS, LOAD_REGS
from mega_decode.megakernel.attention import EMPTY_MAX, split_scales, window_before
from mega_decode.megakernel.constants import (
    BACKOFF_NS,
    BLOCK,
    BOX,
    COMPUTE_THREADS,
    COMPUTE_WARPS,
    HEAD_DIM,
    LOG2E,
    ROWS,
    TILE_K,
)
from mega_decode.megakernel.multi_gemv import (
    lane_units,
    mma_bf16,
    mma_unit,
    store_partials,
    tile_rows,
)
from mega_decode.megakernel.regmath import (
    bf16_round,
    cta_sum,
    fp32,
    fp32_reciprocal,
    group_sum,
    load_frag,
    load_words16,
    rcp_approx,
    warp_inv_rms,
)
from mega_decode.megakernel.ring import (
    kv_stages,
    load_boxes,
    load_tiles,
    swizzled_atom,
    tma_atom,
)
from mega_decode.megakernel.rope import fp32_rotate
from mega_decode.megakernel.tagged import advance_epoch, fetch, publish

QKV, ATTN, MERGE, OPROJ, GATEUP, DOWN, FINAL, PREFETCH = range(8)
UNIT_BITS = 15  # a PREFETCH row's b: first tile << UNIT_BITS | end tile
# The most one bulk prefetch covers. PTX's size operand is .u32, but ptxas (CUDA 13, sm_100a)
# encodes UBLKPF's size in 16-byte units in 16 bits and truncates a register size to them
# (USHF.R 4, PRMT 0x5410): a larger prefetch silently covers only its size mod 1 MiB.
BULK_PREFETCH_BYTES = 0xFFFF * 16
ATTN_ROWS = 32  # an ATTN item's (head, token) rows: two m16 tiles
# Default split-K of the q/k/v projections: Inkling 2 Mini's 160 9-stage row tiles leave 8 of
# 152 CTAs a second one; 480 3-stage items balance.
QKV_SPLITS = 3
QPAD = 8  # bf16 columns padding Q and P rows (conflict-free fragment loads)
TENSOR_ARGS = (
    "trace_buffer", "embed", "embed_norm", "mask_embed", "input_norm", "post_norm", "q_norm", "k_norm",
    "final_norm", "rope", "token", "pos", "hidden", "state", "wqkv", "wgu",
)  # fmt: skip
# X keys: the input the X rows hold (``DraftBackboneKernel.xkey``).
X_PRE, X_ATT, X_POST, X_ACT = 1, 2, 3, 4


@dataclass(frozen=True)
class BackboneParams:
    tma: tuple  # TMA atoms: wqkv, wo, wgu, w_down, k cache, v cache
    gmem: tuple
    sWS: StageView  # the weight ring's swizzled-box view
    sKV: StageView
    xs: cute.Tensor  # (blocks * TOKENS, x_width) bf16 GEMV inputs
    red: cute.Tensor  # ``red_layout(2)`` fp32: the prologue's sums
    gred: cute.Tensor
    qs: cute.Tensor  # (ATTN_ROWS, HEAD_DIM) bf16 an ATTN item's roped q rows (head-major;
    # rows past attn_rows stay zero)
    kb: cute.Tensor  # (2 * TOKENS, HEAD_DIM) bf16 the block's roped keys (rows 8.. zero)
    vb: cute.Tensor  # (2 * TOKENS, HEAD_DIM) bf16 the block's values (rows 8.. zero)
    probs: cute.Tensor  # (ATTN_ROWS, BLOCK) bf16 a block's probabilities
    rmax: cute.Tensor  # (ATTN_ROWS, COMPUTE_WARPS) fp32 per-warp row maxima, then sums
    # Tagged int64 intermediates (``scratch_shapes``).
    qkv: cute.Tensor
    attn_o: cute.Tensor
    attn_ml: cute.Tensor
    attn_out: cute.Tensor
    h_mid: cute.Tensor
    act: cute.Tensor
    d_part: cute.Tensor
    h_pre: cute.Tensor
    embed: cute.Tensor  # (padded vocab, hidden) bf16
    embed_norm: cute.Tensor  # (hidden,) bf16
    mask_embed: cute.Tensor  # (hidden,) bf16
    input_norm: cute.Tensor  # (layers, hidden) bf16
    post_norm: cute.Tensor  # (layers, hidden) bf16
    q_norm: cute.Tensor  # (layers, HEAD_DIM) bf16
    k_norm: cute.Tensor
    final_norm: cute.Tensor  # (hidden,) bf16
    rope: cute.Tensor  # (max_len, HEAD_DIM) fp32 [cos | sin]
    token: cute.Tensor  # int64 (blocks,) the anchors
    pos: cute.Tensor  # int64 (blocks,) their positions
    hidden: cute.Tensor  # (blocks * TOKENS, hidden) bf16: mask n at row slot * TOKENS + n - 1
    state: cute.Tensor  # int32 (2,) launch epoch, finished CTAs
    wqkv: cute.Tensor  # the q/k/v and gate/up weights' addresses, for the L2 prefetch
    wgu: cute.Tensor


@dsl_user_op
def prefetch_l2(ptr, nbytes, *, loc=None, ip=None):
    """Prefetch ``nbytes`` (an ``Int32`` multiple of 16, at most ``BULK_PREFETCH_BYTES``) from
    global ``ptr`` (16-byte aligned) into L2: one bulk prefetch (PTX
    ``cp.async.bulk.prefetch.L2``), nothing to wait on."""
    llvm.inline_asm(
        None,
        [
            ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            Int32(nbytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class DraftBackboneKernel(DraftKernel):
    """The block's dense layers (see the module docstring). Constructor arguments are the
    drafter's sizes and constants; ``local`` is the layers with a ``window``; ``splits``: KV
    splits per kv head; ``down_splits`` and ``qkv_splits``: split-K of the down and q/k/v
    projections; ``stages``: weight ring depth in 16 KB stages."""

    def __init__(
        self,
        hidden: int,
        layers: int,
        q_heads: int,
        kv_heads: int,
        intermediate: int,
        rms_eps: float,
        local: tuple[int, ...],
        window: int,
        splits: int = 8,
        down_splits: int = 4,
        qkv_splits: int = QKV_SPLITS,
        stages: int | None = None,
        *,
        smem_bytes: int,
        blocks: int = 1,
    ):
        check_draft_sizes(hidden)
        if blocks not in (1, 2):
            raise ValueError("the draft backbone takes one or two blocks")
        self.blocks = blocks
        if down_splits < 1 or qkv_splits < 1:
            raise ValueError(
                f"need positive down_splits and qkv_splits, got {down_splits}, {qkv_splits}"
            )
        group = q_heads // kv_heads
        if q_heads % kv_heads or group * TOKENS > ATTN_ROWS:
            raise ValueError(
                f"need q heads a multiple of kv heads, at most {ATTN_ROWS // TOKENS} per kv"
            )
        if hidden % (qkv_splits * TILE_K):
            raise ValueError(f"hidden size must be a multiple of {qkv_splits * TILE_K}")
        if (q_heads * HEAD_DIM) % TILE_K or intermediate % (down_splits * TILE_K):
            raise ValueError("q dim and intermediate / down_splits must be multiples of 256")
        if not 1 <= splits <= 32 or window % BLOCK:
            raise ValueError(f"need 1 to 32 KV splits and a window multiple of {BLOCK}")
        if 2 * ROWS * hidden > BULK_PREFETCH_BYTES:
            raise ValueError("a 32-row weight tile must fit one bulk prefetch")
        self.hidden, self.layers, self.q_heads, self.kv_heads = hidden, layers, q_heads, kv_heads
        self.intermediate, self.rms_eps = intermediate, rms_eps
        self.local, self.window = tuple(local), window
        self.splits, self.down_splits, self.qkv_splits = splits, down_splits, qkv_splits
        self.group = group
        self.q_dim = q_heads * HEAD_DIM
        self.qkv_rows = (q_heads + 2 * kv_heads) * HEAD_DIM
        self.down_width = intermediate // down_splits
        self.attn_rows = group * TOKENS  # (head, token) rows per kv head
        attention_bytes = (
            2 * ATTN_ROWS * (HEAD_DIM + QPAD + BLOCK + QPAD)  # Q, P
            + 2 * 4 * TOKENS * HEAD_DIM  # KB, VB
            + 4 * ATTN_ROWS * COMPUTE_WARPS  # RMAX
        )
        x_width = max(hidden, self.q_dim, self.down_width)
        if blocks == 2:
            # Two 2304-wide inputs just fit beside one ring stage on GB10. ATTN
            # borrows X between QKV and OPROJ; a wider OPROJ refills X in chunks.
            per_tile = 2 * blocks * TOKENS * TILE_K
            x_width = max(hidden, self.down_width, -(-attention_bytes // per_tile) * TILE_K)
        # GEMV consumes one weight at a time; attention releases K before consuming V.
        self.declare_engine(
            x_width,
            attention_bytes if blocks == 1 else 0,
            stages,
            reductions=2,
            ring_views=("KV",),
            smem_bytes=smem_bytes,
            min_stages=1,
            x_rows=blocks * TOKENS,
        )
        if blocks == 1:
            for name in ("Q", "KB", "VB", "P"):
                self.smem_plan.buffer(name, BFloat16, align=16)
            self.smem_plan.buffer("RMAX", Float32, align=16)

    @property
    def scratch_shapes(self) -> dict[str, int]:
        layers, h = self.layers * self.blocks, self.hidden
        partials = layers * self.kv_heads * self.splits * self.attn_rows
        return {
            "qkv": layers * self.qkv_splits * TOKENS * self.qkv_rows,
            "attn_o": partials * HEAD_DIM,
            "attn_ml": partials * 2,
            "attn_out": layers * TOKENS * self.q_dim,
            "h_mid": layers * TOKENS * h,
            "act": layers * TOKENS * self.intermediate,
            "d_part": layers * self.down_splits * TOKENS * h,
            "h_pre": (layers + self.blocks) * TOKENS * h,
        }

    def get_name(self) -> str:
        return (
            f"warpdrive_inkling_draft_backbone_h{self.hidden}_l{self.layers}"
            f"_q{self.q_heads}kv{self.kv_heads}_i{self.intermediate}_w{self.window}"
            f"_{''.join(map(str, self.local))}_kv{self.splits}_d{self.down_splits}q{self.qkv_splits}"
            f"_s{self.stages}{'_pair' if self.blocks == 2 else ''}{self.trace_key()}"
        )

    def lists(self, ctas: int) -> list[list[list[int]]]:
        """Each CTA's rows in dependency order (module docstring), every phase dealt
        round-robin from where the previous one stopped. DOWN deals split s's row tiles to
        group s of the CTAs, so a CTA fills its act input once and the last split's reducers
        run on CTAs with no other split's rows."""
        h_tiles = self.hidden // ROWS
        lists = [[] for _ in range(ctas)]
        cursor = 0

        def deal(rows):
            nonlocal cursor
            for row in rows:
                lists[cursor % ctas].append(row)
                cursor += 1

        groups = [range(s * ctas // self.down_splits, (s + 1) * ctas // self.down_splits)
                  for s in range(self.down_splits)]  # fmt: skip
        if min(len(g) for g in groups) == 0:
            raise ValueError(f"{ctas} CTAs cannot hold {self.down_splits} DOWN groups")
        gu_tiles, qkv_tiles = self.intermediate // 16, self.qkv_rows // ROWS
        for layer in range(self.layers):
            # Item b: row tile b // qkv_splits, K split b % qkv_splits.
            deal([[QKV, layer, b] for b in range(qkv_tiles * self.qkv_splits)])
            attn = self.blocks * self.kv_heads * self.splits
            # Prefetch tiles (gate/up, then the next layer's q/k/v) in contiguous shares to the
            # CTAs that get no ATTN item now nor an OPROJ item after the q heads' MERGE items,
            # but a GATEUP item: a load warp reads the epoch in its PREFETCH row, so its compute
            # warps must consume a later stage of it before they count the CTA finished.
            oproj = cursor + attn + self.blocks * self.q_heads
            busy = {(cursor + i) % ctas for i in range(attn)}
            busy |= {(oproj + t) % ctas for t in range(h_tiles)}
            gateup = {(oproj + h_tiles + t) % ctas for t in range(gu_tiles)}
            idle = [cta for cta in range(ctas) if cta in gateup and cta not in busy]
            tiles = gu_tiles + (qkv_tiles if layer + 1 < self.layers else 0)
            for i, cta in enumerate(idle):
                lo, hi = i * tiles // len(idle), (i + 1) * tiles // len(idle)
                # A prefetch is optional: skip ranges that don't fit the packed work item.
                if lo < hi < 1 << UNIT_BITS:
                    lists[cta].append([PREFETCH, layer, lo << UNIT_BITS | hi])
            deal([[ATTN, layer, b] for b in range(attn)])
            deal([[MERGE, layer, hq] for hq in range(self.blocks * self.q_heads)])
            deal([[OPROJ, layer, t] for t in range(h_tiles)])
            deal([[GATEUP, layer, t] for t in range(gu_tiles)])
            for s, group in enumerate(groups):
                for t in range(h_tiles):
                    lists[group[t % len(group)]].append([DOWN, layer, t * self.down_splits + s])
        deal([[FINAL, 0, slot] for slot in range(self.blocks)])
        return lists

    # ------------------------------------------------------------------ roles

    @role(warps=COMPUTE_WARPS, regs=LOAD_REGS)
    @cute.jit
    def load(self, p: BackboneParams, *, w: Producer, work: WorkCursor):
        w = w.views(WS=p.sWS, KV=p.sKV)
        pos = Int32(p.pos[0])
        # KV blocks per (slot, layer, kv head).
        head_blocks = cute.size(p.gmem[4], mode=[1]) // (self.blocks * self.layers * self.kv_heads)
        h_k = self.hidden // TILE_K
        h_tiles = self.hidden // ROWS
        while work.valid:
            op, a, b, _row = work.item
            if op == QKV:
                part = h_k // self.qkv_splits
                tile = a * (self.qkv_rows // ROWS) + b // self.qkv_splits
                w = load_boxes(w, p.tma[0], p.gmem[0], tile, b % self.qkv_splits * part, part,
                               "WS")  # fmt: skip
            elif op == ATTN:
                slot, kvh = self.block_head(b // self.splits, self.kv_heads)
                if cutlass.const_expr(self.blocks == 2):
                    pos = Int32(p.pos[slot])
                blk0, blk1 = self.split_blocks(a, pos, b % self.splits)
                row0 = ((slot * self.layers + a) * self.kv_heads + kvh) * head_blocks
                for blk in cutlass.range(blk0, blk1, unroll=1):
                    w = load_tiles(w, p.tma[4], p.gmem[4], row0 + blk, 0, 1, "KV")
                    w = load_tiles(w, p.tma[5], p.gmem[5], row0 + blk, 0, 1, "KV")
            elif op == OPROJ:
                w = load_boxes(w, p.tma[1], p.gmem[1], a * h_tiles + b, 0,
                               self.q_dim // TILE_K, "WS")  # fmt: skip
            elif op == GATEUP:
                w = load_boxes(w, p.tma[2], p.gmem[2], a * (self.intermediate // 16) + b, 0,
                               h_k, "WS")  # fmt: skip
            elif op == DOWN:
                t = b // self.down_splits
                s = b % self.down_splits
                k_tiles = self.down_width // TILE_K
                w = load_boxes(w, p.tma[3], p.gmem[3], a * h_tiles + t, s * k_tiles, k_tiles,
                               "WS")  # fmt: skip
            elif op == PREFETCH:
                self.prefetch(p, a, b >> UNIT_BITS, b & ((1 << UNIT_BITS) - 1))
            work.advance()
        return w, work

    @cute.jit
    def prefetch(self, p: BackboneParams, layer, lo, hi):
        """A PREFETCH row: once the layer's last dealt QKV item has published (row 0, token 0 of
        the last row tile's last K split), tiles ``[lo, hi)`` of the layer's gate/up tiles
        followed by the next layer's q/k/v tiles into L2, from one lane."""
        with self.trace_region("l2.gate"):
            tiles = self.qkv_rows // ROWS
            index = ((layer * self.blocks * self.qkv_splits + self.qkv_splits - 1) * TOKENS * self.qkv_rows
                     + (tiles - 1) * ROWS)  # fmt: skip
            word = cute.make_rmem_tensor((1,), Float32)
            fetch([(p.qkv, index, 1)], word, p.state[0] + 1, uniform=True, backoff=BACKOFF_NS)
        gu_tiles = self.intermediate // 16
        mid = cutlass.min(hi, gu_tiles)
        top = cutlass.max(lo, gu_tiles)
        with self.trace_region("l2.prefetch"), cute.arch.elect_one():
            self.prefetch_tiles(p.wgu, layer * gu_tiles + lo, mid - lo)
            self.prefetch_tiles(p.wqkv, (layer + 1) * tiles + top - gu_tiles, hi - top)

    @cute.jit
    def prefetch_tiles(self, weight, first, count):
        """32-row tiles ``[first, first + count)`` of ``weight`` (row-major, ``hidden`` columns:
        contiguous) into L2 in pieces of whole tiles up to ``BULK_PREFETCH_BYTES``; none when
        ``count <= 0``."""
        tile = ROWS * self.hidden
        piece = BULK_PREFETCH_BYTES // (2 * tile)
        for k in cutlass.range(0, count, piece, unroll=1):
            n = cutlass.min(piece, count - k)
            prefetch_l2(weight.iterator + Int64(first + k) * tile, n * 2 * tile)

    @role(warps=range(COMPUTE_WARPS), regs=COMPUTE_REGS)
    @cute.jit
    def compute(self, p: BackboneParams, *, w: Consumer, work: WorkCursor, me: Local):
        tid, warp, lane = me.tid, me.warp, me.lane
        epoch = p.state[0] + 1
        pos = Int32(p.pos[0])
        h = self.hidden
        rinv_e = [self.prologue(p, slot, tid, warp, lane) for slot in range(self.blocks)]
        xkey = Int32(self.xkey(X_PRE, 0))
        gbuf = Int32(0)
        row = tid // TOKENS
        n = tid % TOKENS
        while work.valid:
            op, a, b, _row = work.item
            if op == QKV:
                if xkey != self.xkey(X_PRE, a):
                    self.fill_norm(p, p.h_pre, a, p.input_norm[a, None], epoch, warp, lane)
                    xkey = self.xkey(X_PRE, a)
                ks = b % self.qkv_splits
                width = h // self.qkv_splits
                w = self.project(p, w, width, gbuf, warp, lane, ks * width)
                values, gbuf = self.finish(p, gbuf, row, n)
                for slot in cutlass.range_constexpr(self.blocks):
                    layer = a * self.blocks + slot
                    index = ((layer * self.qkv_splits + ks) * TOKENS + n) * self.qkv_rows
                    publish(p.qkv, index + b // self.qkv_splits * ROWS + row, values[slot], epoch)
            elif op == ATTN:
                slot, kvh = self.block_head(b // self.splits, self.kv_heads)
                if cutlass.const_expr(self.blocks == 2):
                    pos = Int32(p.pos[slot])
                w = self.attention(p, w, a, slot, kvh, b % self.splits, pos, epoch, tid,
                                   warp, lane)  # fmt: skip
            elif op == MERGE:
                slot, hq = self.block_head(b, self.q_heads)
                self.merge(p, a * self.blocks + slot, hq, epoch, warp, lane)
            elif op == OPROJ:
                if cutlass.const_expr(self.q_dim > self.x_width):
                    w = self.chunked_oproj(p, w, a, epoch, warp, lane)
                else:
                    if xkey != self.xkey(X_ATT, a):
                        self.fill_raw(p, p.attn_out, a * self.x_rows * self.q_dim, self.q_dim,
                                      self.q_dim, epoch, warp, lane)  # fmt: skip
                        xkey = self.xkey(X_ATT, a)
                    w = self.project(p, w, self.q_dim, gbuf, warp, lane)
                values, gbuf = self.finish(p, gbuf, row, n)
                col = b * ROWS + row
                for slot in cutlass.range_constexpr(self.blocks):
                    residual = Float32(0.0)
                    if a == 0:
                        residual = self.residual0(p, slot, n, col, rinv_e[slot])
                    else:
                        word = cute.make_rmem_tensor((1,), Float32)
                        index = (a * self.x_rows + slot * TOKENS + n) * h + col
                        fetch([(p.h_pre, index, 1)], word, epoch, uniform=True)
                        residual = bf16_round(word[0])
                    index = (a * self.x_rows + slot * TOKENS + n) * h + col
                    publish(p.h_mid, index, bf16_round(values[slot]) + residual, epoch)
            elif op == GATEUP:
                if xkey != self.xkey(X_POST, a):
                    self.fill_norm(p, p.h_mid, a, p.post_norm[a, None], epoch, warp, lane)
                    xkey = self.xkey(X_POST, a)
                w = self.project(p, w, h, gbuf, warp, lane)
                if tid < 16 * TOKENS:
                    for slot in cutlass.range_constexpr(self.blocks):
                        gate = bf16_round(self.partial(p, gbuf + slot, row, n))
                        up = bf16_round(self.partial(p, gbuf + slot, row + 16, n))
                        sig = Float32(1.0) / (Float32(1.0) + cute.math.exp(-gate))
                        token = a * self.x_rows + slot * TOKENS + n
                        index = token * self.intermediate + b * 16 + row
                        publish(p.act, index, bf16_round(gate * sig * up), epoch)
                gbuf = self.next_buffer(gbuf)
            elif op == DOWN:
                t = b // self.down_splits
                s = b % self.down_splits
                if xkey != self.xkey(X_ACT, a, s):
                    base = a * self.x_rows * self.intermediate + s * self.down_width
                    self.fill_raw(p, p.act, base, self.intermediate, self.down_width, epoch,
                                  warp, lane)  # fmt: skip
                    xkey = self.xkey(X_ACT, a, s)
                w = self.project(p, w, self.down_width, gbuf, warp, lane)
                values, gbuf = self.finish(p, gbuf, row, n)
                col = t * ROWS + row
                for slot in cutlass.range_constexpr(self.blocks):
                    layer = a * self.blocks + slot
                    if s < self.down_splits - 1:
                        index = ((layer * self.down_splits + s) * TOKENS + n) * h + col
                        publish(p.d_part, index, values[slot], epoch)
                    else:
                        self.reduce_down(p, layer, n, col, values[slot], epoch)
            elif op == FINAL:
                self.final(p, epoch, b, warp, lane)
            work.advance()
        advance_epoch(p.state, epoch, tid)
        return w, work

    # ------------------------------------------------------------ helpers

    def block_head(self, head, count):
        return (head // count, head % count) if self.blocks == 2 else (0, head)

    def next_buffer(self, gbuf):
        # Solo alternates GRED buffers; a pair writes both and barriers before reuse.
        return 1 - gbuf if self.blocks == 1 else gbuf

    @cute.jit
    def finish(self, p, gbuf, row, n):
        values = [self.partial(p, gbuf + slot, row, n) for slot in range(self.blocks)]
        return values, self.next_buffer(gbuf)

    @cute.jit
    def project(self, p, w, width: cutlass.Constexpr, gbuf, warp, lane, col0=0):
        if cutlass.const_expr(self.blocks == 1):
            w = self.gemv_partials(p, w, p.xs, width // TILE_K, gbuf, warp, lane, col0)
        else:
            acc = [[Float32(0.0)] * 4 for _ in range(2)]
            acc, w = self.paired_mma(p, w, acc, width, col0, warp, lane)
            self.store_pair(p, acc, warp, lane)
        return w

    @cute.jit
    def paired_mma(self, p, w, acc, width: cutlass.Constexpr, col0, warp, lane):
        """The K order of ``gemv_bf16``, reusing both weight fragments across N8 tiles."""
        quarter = warp // 2
        r0, r1 = tile_rows(warp, lane)
        for k in cutlass.range(width // TILE_K, unroll_full=True):
            with w.consume() as stage:
                boxes = stage.view("WS")
                for unit in lane_units(quarter, lane):
                    a0 = load_words16(boxes[r0, None, quarter], unit % 8 * 8)
                    a1 = load_words16(boxes[r1, None, quarter], unit % 8 * 8)
                    for slot in cutlass.range_constexpr(2):
                        xrow = slot * TOKENS + lane // 4
                        x = load_words16(p.xs[xrow, None], col0 + k * TILE_K + unit * 8)
                        acc[slot] = mma_unit(acc[slot], a0, a1, x)
        return acc, w

    @cute.jit
    def store_pair(self, p, acc, warp, lane):
        self.csync.sync()  # both buffers can still have readers from the previous tile
        for slot in cutlass.range_constexpr(2):
            store_partials(acc[slot], p.gred[None, slot], warp, lane)
        self.csync.sync()

    @cute.jit
    def chunked_oproj(self, p, w, layer, epoch, warp, lane):
        """Carry both accumulators across X refills without a new reduction boundary."""
        acc = [[Float32(0.0)] * 4 for _ in range(2)]
        for k0 in cutlass.range_constexpr(0, self.q_dim, self.x_width):
            if cutlass.const_expr(k0 > 0):
                self.csync.sync()  # all reads of the preceding X chunk are done
            width = min(self.x_width, self.q_dim - k0)
            base = layer * self.x_rows * self.q_dim + k0
            self.fill_raw(p, p.attn_out, base, self.q_dim, width, epoch, warp, lane)
            acc, w = self.paired_mma(p, w, acc, width, 0, warp, lane)
        self.store_pair(p, acc, warp, lane)
        return w

    def xkey(self, kind, layer, split=0):
        """The key of X holding input ``kind`` (``X_PRE`` ..) of ``layer`` (DOWN: of act
        share ``split``), distinct for every kind, layer and split."""
        return (kind * self.down_splits + split) * self.layers + layer

    # ------------------------------------------------------------- X fills

    @cute.jit
    def prologue(self, p: BackboneParams, slot: cutlass.Constexpr, tid, warp, lane):
        """Layer 0's input in X: RMSNorm(input_norm[0]) of ``[embed_norm(embed(anchor)),
        mask_embed x 7]``. Returns the embedding row's RMS reciprocal (OPROJ recomputes the
        residual from it)."""
        h = self.hidden
        per = h // COMPUTE_THREADS
        inv_h = fp32_reciprocal(h)
        anchor = Int32(p.token[slot])
        e = cute.make_rmem_tensor((per,), Float32)
        m = cute.make_rmem_tensor((per,), Float32)
        ss = Float32(0.0)
        ssm = Float32(0.0)
        for r in cutlass.range_constexpr(per):
            k = r * COMPUTE_THREADS + tid
            e[r] = Float32(p.embed[anchor, k])
            m[r] = Float32(p.mask_embed[k])
            ss = ss + e[r] * e[r]
            ssm = ssm + m[r] * m[r]
        sums = cta_sum(p.red, self.csync, [ss, ssm], 0, warp, lane)
        rinv_e = cute.math.rsqrt(sums[0] * inv_h + Float32(self.rms_eps))
        ss0 = Float32(0.0)
        for r in cutlass.range_constexpr(per):
            k = r * COMPUTE_THREADS + tid
            e[r] = bf16_round(Float32(p.embed_norm[k]) * (e[r] * rinv_e))
            ss0 = ss0 + e[r] * e[r]
        ss0 = cta_sum(p.red, self.csync, [ss0], 1, warp, lane)[0]
        rinv0 = cute.math.rsqrt(ss0 * inv_h + Float32(self.rms_eps))
        rinvm = cute.math.rsqrt(sums[1] * inv_h + Float32(self.rms_eps))
        for r in cutlass.range_constexpr(per):
            k = r * COMPUTE_THREADS + tid
            weight = Float32(p.input_norm[0, k])
            p.xs[slot * TOKENS, k] = BFloat16(weight * (e[r] * rinv0))
            xm = BFloat16(weight * (m[r] * rinvm))
            for t in cutlass.range_constexpr(1, TOKENS):
                p.xs[slot * TOKENS + t, k] = xm
        if cutlass.const_expr(self.blocks == 1):
            self.clear_attention(p, tid)
        self.csync.sync()
        return rinv_e

    @cute.jit
    def clear_attention(self, p, tid):
        # Rows no ATTN item writes stay zero: Q's past the item's rows, KB/VB's past the block.
        for i in cutlass.range_constexpr(ATTN_ROWS * HEAD_DIM // COMPUTE_THREADS):
            e = i * COMPUTE_THREADS + tid
            p.qs[e // HEAD_DIM, e % HEAD_DIM] = BFloat16(0.0)
        for i in cutlass.range_constexpr(TOKENS * HEAD_DIM // COMPUTE_THREADS):
            e = i * COMPUTE_THREADS + tid
            p.kb[TOKENS + e // HEAD_DIM, e % HEAD_DIM] = BFloat16(0.0)
            p.vb[TOKENS + e // HEAD_DIM, e % HEAD_DIM] = BFloat16(0.0)

    @cute.jit
    def residual0(self, p: BackboneParams, slot: cutlass.Constexpr, n, col, rinv_e):
        """Layer 0's residual (the block's embedding rows) at token ``n``, column ``col``."""
        anchor = Int32(p.token[slot])
        e = bf16_round(Float32(p.embed_norm[col]) * (Float32(p.embed[anchor, col]) * rinv_e))
        return cutlass.select_(n == 0, e, Float32(p.mask_embed[col]))

    @cute.jit
    def norm_row(self, buf, base, weights, out, n, epoch, lane):
        """``out[n]`` = bf16(weights * RMSNorm(the fp32 stream row at ``buf[base ..]``)), the
        warp polling the row (``fetch_rows``' layout)."""
        h = self.hidden
        vals = cute.make_rmem_tensor((h // 32,), Float32)
        self.fetch_rows(buf, base, h, vals, epoch, lane)
        self.store_row(out, n, h, vals, warp_inv_rms(vals, self.rms_eps), weights, lane)

    @cute.jit
    def fill_norm(self, p: BackboneParams, buf, layer, weights, epoch, warp, lane):
        """Warp n normalizes row n of each block."""
        for slot in cutlass.range_constexpr(self.blocks):
            row = slot * TOKENS + warp
            base = layer * self.x_rows * self.hidden + row * self.hidden
            self.norm_row(buf, base, weights, p.xs, row, epoch, lane)
        self.csync.sync()

    @cute.jit
    def fill_raw(self, p: BackboneParams, buf, base, stride, width: cutlass.Constexpr, epoch,
                 warp, lane):  # fmt: skip
        """X row n = the ``width`` bf16 values at ``buf[base + n * stride ..]``, in chunks of
        12 vectors per lane (bounds registers)."""
        for slot in cutlass.range_constexpr(self.blocks):
            row = slot * TOKENS + warp
            self.fill_row(p, buf, base + row * stride, width, epoch, row, lane)
        self.csync.sync()

    @cute.jit
    def fill_row(self, p, buf, base, width: cutlass.Constexpr, epoch, row, lane):
        chunks = width // 128
        for j0 in cutlass.range_constexpr(0, chunks, 12):
            count = min(12, chunks - j0)
            vals = cute.make_rmem_tensor((4 * count,), Float32)
            segments = [(buf, base + 128 * (j0 + j) + 4 * lane, 4)
                        for j in range(count)]  # fmt: skip
            fetch(segments, vals, epoch, uniform=True)
            for j in cutlass.range_constexpr(count):
                for e in cutlass.range_constexpr(4):
                    p.xs[row, 128 * (j0 + j) + 4 * lane + e] = BFloat16(vals[4 * j + e])

    # ------------------------------------------------------------- attention

    @cute.jit
    def context_start(self, layer, pos):
        """The first context position ``layer``'s queries see: 0, or the ``window``
        positions before ``pos`` in a local layer."""
        lo = Int32(0)
        for li in self.local:
            if layer == li:
                lo = window_before(pos, self.window)
        return lo

    @cute.jit
    def split_blocks(self, layer, pos, split):
        """``[blk0, blk1)``: the 64-key context blocks of KV split ``split``, an even share of
        the blocks holding the cached positions before ``pos`` (local layers: the last
        ``window`` of them)."""
        first = self.context_start(layer, pos) // BLOCK
        count = (pos + BLOCK - 1) // BLOCK - first
        blk0 = first + split * count // self.splits
        blk1 = first + (split + 1) * count // self.splits
        return blk0, blk1

    @cute.jit
    def rope_of(self, p: BackboneParams, position, lane):
        """``norm_rope4``'s cos and sin for lane l at ``position``: ``rope[2, 4]``."""
        rope = cute.make_rmem_tensor((2, 4), Float32)
        for e in cutlass.range_constexpr(4):
            i = 4 * (lane % 16) + e
            rope[0, e] = p.rope[position, i]
            rope[1, e] = p.rope[position, HEAD_DIM // 2 + i]
        return rope

    @cute.jit
    def norm_rope4(self, src, i, weights, rope, lane):
        """Lane l's dims 4 (l % 16) + e of the head (first half for l < 16, second for l >= 16,
        partners 16 lanes apart), ``src[4 i + e]``: per-head RMSNorm rounded to bf16, then RoPE
        (``rope_of``) rounded to bf16 (``dspark.head_norm_rope``); returns 4 fp32."""
        x = cute.make_rmem_tensor((4,), Float32)
        for e in cutlass.range_constexpr(4):
            x[e] = src[4 * i + e]
        rinv = warp_inv_rms(x, self.rms_eps)
        first = lane < 16
        for e in cutlass.range_constexpr(4):
            x[e] = bf16_round(Float32(weights[4 * lane + e]) * (x[e] * rinv))
        for e in cutlass.range_constexpr(4):
            other = cute.arch.shuffle_sync_bfly(x[e], offset=16)
            c, s = rope[0, e], rope[1, e]
            lo = fp32_rotate(x[e], other, c, s, upper=False)
            hi = fp32_rotate(x[e], other, c, s, upper=True)
            x[e] = bf16_round(cutlass.select_(first, lo, hi))
        return x

    @cute.jit
    def attention(
        self, p: BackboneParams, w, layer, slot, kvh, split, pos, epoch, tid, warp, lane
    ):
        """Flash partial of kv head ``kvh``'s q heads (rows ``head * TOKENS + token``) over KV
        split ``split`` on tensor cores; a split with no blocks (not the last) publishes an
        empty partial at once. See ``attention_setup``, ``score_block``, ``value_block``."""
        blk0, blk1 = self.split_blocks(layer, pos, split)
        last = split == self.splits - 1
        rows = self.attn_rows
        instance = layer * self.blocks + slot
        item = (instance * self.kv_heads + kvh) * self.splits + split
        if (blk0 == blk1) & (not last):
            if tid < rows * 2:  # interleaved maximum and denominator for row tid // 2
                ml = cutlass.select_(tid % 2 == 0, Float32(EMPTY_MAX), Float32(0.0))
                publish(p.attn_ml, item * rows * 2 + tid, ml, epoch)
            for i in cutlass.range_constexpr(rows * HEAD_DIM // COMPUTE_THREADS):
                publish(p.attn_o, item * rows * HEAD_DIM + i * COMPUTE_THREADS + tid,
                        Float32(0.0), epoch)  # fmt: skip
        else:
            if cutlass.const_expr(self.blocks == 2):
                # X just held the QKV input. Initialize the overlapping padding
                # before attention_setup fills the real rows from other threads.
                self.clear_attention(p, tid)
                self.csync.sync()
            w = self.attend(p, w, layer, instance, kvh, blk0, blk1, last, item, pos, epoch,
                            warp, lane)  # fmt: skip
        return w

    @cute.jit
    def attend(self, p: BackboneParams, w, layer, instance, kvh, blk0, blk1, last, item, pos, epoch, warp,
               lane):  # fmt: skip
        """The flash partial over context blocks ``[blk0, blk1)`` (and the block's own keys
        when ``last``), published. Rows: 2 m16 tiles (rows past ``attn_rows`` are zero q).
        Per 64-key block warp w scores keys ``8w ..`` (``score_block``), the CTA shares the
        rows' block max through RMAX and the bf16 probabilities through P, and warp w
        accumulates dims ``16w ..`` (``value_block``). Thread (g, t) keeps rows g, g + 8 of
        each m16 tile: their running max (all threads agree), its partial sums, and its O."""
        g = lane // 4
        t = lane % 4
        with self.trace_region("attn.setup"):
            qa = self.attention_setup(p, layer, instance, kvh, pos, epoch, warp, lane)
        lo = self.context_start(layer, pos)
        m = cute.make_rmem_tensor((4,), Float32)  # rows 8 i + g: g, g + 8 of each m16 tile
        lsum = cute.make_rmem_tensor((4,), Float32)
        o = cute.make_rmem_tensor((2, 2, 4), Float32)  # m16 tile, n8 tile, fragment
        m.fill(EMPTY_MAX)
        lsum.fill(0.0)
        o.fill(0.0)
        for blk in cutlass.range(blk0, blk1, unroll=1):
            with w.consume() as hk, self.trace_region("attn.qk"):
                sc = self.score_block(hk.view("KV"), qa, warp, lane)
            for j in cutlass.range_constexpr(2):
                kp = blk * BLOCK + 8 * warp + 2 * t + j
                valid = (kp >= lo) & (kp < pos)
                for i in cutlass.range_constexpr(4):
                    sc[i, j] = cutlass.select_(valid, sc[i, j], -Float32.inf)
            with self.trace_region("attn.softmax"):
                self.block_softmax(p, sc, m, lsum, o, warp, lane)
            with w.consume() as hv, self.trace_region("attn.pv"):
                base = blk * BLOCK
                o = self.value_block(p, hv.view("KV"), 4, o, warp, lane, (lo - base, pos - base))
        if last:  # the block's own keys: KB/VB rows 0 .. 7 for warp 0's n8 tile
            sc = self.score_block(p.kb, qa, Int32(0), lane)
            for i in cutlass.range_constexpr(4):
                for j in cutlass.range_constexpr(2):
                    sc[i, j] = cutlass.select_(warp == 0, sc[i, j], -Float32.inf)
            self.block_softmax(p, sc, m, lsum, o, warp, lane)
            o = self.value_block(p, p.vb, 1, o, warp, lane)
        # Row sums: over the 4 lanes of a row, then over the warps through RMAX.
        for i in cutlass.range_constexpr(4):
            lsum[i] = group_sum(lsum[i], 4)
            if t == 0:
                p.rmax[8 * i + g, warp] = lsum[i]
        self.csync.sync()
        rows = self.attn_rows
        for i in cutlass.range_constexpr(4):
            r = 8 * i + g
            peers = cute.make_rmem_tensor((COMPUTE_WARPS,), Float32)
            cute.autovec_copy(p.rmax[r, None], peers)
            total = Float32(0.0)
            for ww in cutlass.range_constexpr(COMPUTE_WARPS):
                total = total + peers[ww]
            if r < rows:
                for nt in cutlass.range_constexpr(2):
                    d = 16 * warp + 8 * nt + 2 * t
                    for j in cutlass.range_constexpr(2):
                        index = (item * rows + r) * HEAD_DIM + d + j
                        publish(p.attn_o, index, o[i // 2, nt, 2 * (i % 2) + j], epoch)
                if (warp == 0) & (t == 0):
                    publish(p.attn_ml, (item * rows + r) * 2, m[i], epoch)
                    publish(p.attn_ml, (item * rows + r) * 2 + 1, total, epoch)
        # The next ATTN item rewrites Q, KB, VB, P and RMAX.
        self.csync.sync()
        return w

    @cute.jit
    def attention_setup(self, p: BackboneParams, layer, instance, kvh, pos, epoch, warp, lane):
        """Q rows (q_norm, RoPE) and the block's keys (k_norm, RoPE) and values in SMEM, warp
        n on token n; then this thread's q fragments (``score_block``'s A operand) of both m16
        tiles and the 4 32-dim chunks: ``qa[tile, chunk, word]`` (words 0-3: row g, 4-7: row
        g + 8)."""
        g_n = self.group
        n = warp
        position = pos + n
        rope = self.rope_of(p, position, lane)
        # The projections: the sum of the split-K partials, rounded to bf16 (F.linear's).
        per = 4 * g_n + 8  # words per split: the q heads', then k's and v's
        bases = [((instance * self.qkv_splits + k) * TOKENS + n) * self.qkv_rows
                 for k in range(self.qkv_splits)]  # fmt: skip
        k_col = self.q_dim + kvh * HEAD_DIM + 4 * lane
        segments = [
            (p.qkv, base + offset, 4)
            for base in bases
            for offset in [(kvh * g_n + hl) * HEAD_DIM + 4 * lane for hl in range(g_n)]
            + [k_col, k_col + self.kv_heads * HEAD_DIM]
        ]
        parts = cute.make_rmem_tensor((self.qkv_splits * per,), Float32)
        fetch(segments, parts, epoch, uniform=True)
        proj = cute.make_rmem_tensor((per,), Float32)  # 4 words per q head, then k's and v's
        for e in cutlass.range_constexpr(per):
            proj[e] = parts[e]
            for k in cutlass.range_constexpr(1, self.qkv_splits):
                proj[e] = proj[e] + parts[k * per + e]
            proj[e] = bf16_round(proj[e])
        for hl in cutlass.range_constexpr(g_n):
            x = self.norm_rope4(proj, hl, p.q_norm[layer, None], rope, lane)
            for e in cutlass.range_constexpr(4):
                p.qs[hl * TOKENS + n, 4 * lane + e] = BFloat16(x[e])
        x = self.norm_rope4(proj, g_n, p.k_norm[layer, None], rope, lane)
        for e in cutlass.range_constexpr(4):
            p.kb[n, 4 * lane + e] = BFloat16(x[e])
            p.vb[n, 4 * lane + e] = BFloat16(proj[4 * g_n + 4 + e])
        self.csync.sync()
        g = lane // 4
        t = lane % 4
        qa = cute.make_rmem_tensor((2, 4, 8), Int32)
        for mt in cutlass.range_constexpr(2):
            for c in cutlass.range_constexpr(HEAD_DIM // 32):
                lo_words = load_words16(p.qs[16 * mt + g, None], 32 * c + 8 * t)
                hi_words = load_words16(p.qs[16 * mt + g + 8, None], 32 * c + 8 * t)
                for e in cutlass.range_constexpr(4):
                    qa[mt, c, e] = lo_words[e]
                    qa[mt, c, 4 + e] = hi_words[e]
        return qa

    @cute.jit
    def score_block(self, keys, qa, warp, lane):
        """Log2-domain scores of keys ``8 warp + 2t, + 1`` (rows of ``keys``) for this thread's
        4 rows: ``sc[row, key]``. q and k load as 16-byte vectors of the same 8 dims, so the
        mma's k order is a permutation of the dims, the same for both operands."""
        g = lane // 4
        t = lane % 4
        acc = cute.make_rmem_tensor((2, 4), Float32)
        acc.fill(0.0)
        for c in cutlass.range_constexpr(HEAD_DIM // 32):
            kw = load_words16(keys[8 * warp + g, None], 32 * c + 8 * t)
            for mt in cutlass.range_constexpr(2):
                a = [acc[mt, e] for e in range(4)]
                lo = [qa[mt, c, e] for e in range(4)]
                hi = [qa[mt, c, 4 + e] for e in range(4)]
                a = mma_unit(a, lo, hi, kw)
                for e in cutlass.range_constexpr(4):
                    acc[mt, e] = a[e]
        scale = fp32(HEAD_DIM**-0.5 * LOG2E)
        sc = cute.make_rmem_tensor((4, 2), Float32)
        for i in cutlass.range_constexpr(4):
            for j in cutlass.range_constexpr(2):
                sc[i, j] = acc[i // 2, 2 * (i % 2) + j] * scale
        return sc

    @cute.jit
    def block_softmax(self, p: BackboneParams, sc, m, lsum, o, warp, lane):
        """The CTA's online-softmax step for a block's scores ``sc`` (this thread's 4 rows x
        keys ``8 warp + 2t, + 1``): block max through RMAX, rescale ``lsum`` and ``o``, then
        the bf16 probabilities to P. Ends with the barrier after which P is complete."""
        g = lane // 4
        t = lane % 4
        for i in cutlass.range_constexpr(4):
            bm = cutlass.max(sc[i, 0], sc[i, 1])
            bm = cutlass.max(bm, cute.arch.shuffle_sync_bfly(bm, offset=1))
            bm = cutlass.max(bm, cute.arch.shuffle_sync_bfly(bm, offset=2))
            if t == 0:
                p.rmax[8 * i + g, warp] = bm
        self.csync.sync()
        for i in cutlass.range_constexpr(4):
            r = 8 * i + g
            peers = cute.make_rmem_tensor((COMPUTE_WARPS,), Float32)
            cute.autovec_copy(p.rmax[r, None], peers)
            bm = peers[0]
            for ww in cutlass.range_constexpr(1, COMPUTE_WARPS):
                bm = cutlass.max(bm, peers[ww])
            m_new = cutlass.max(m[i], bm)
            alpha = cute.math.exp2(m[i] - m_new)
            m[i] = m_new
            p0 = cute.math.exp2(sc[i, 0] - m_new)
            p1 = cute.math.exp2(sc[i, 1] - m_new)
            lsum[i] = lsum[i] * alpha + p0 + p1
            for nt in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(2):
                    o[i // 2, nt, 2 * (i % 2) + j] = o[i // 2, nt, 2 * (i % 2) + j] * alpha
            pair = cute.make_rmem_tensor((2,), BFloat16)
            pair[0] = BFloat16(p0)
            pair[1] = BFloat16(p1)
            cute.autovec_copy(pair, cute.local_tile(p.probs[r, None], (2,), (4 * warp + t,)))
        self.csync.sync()

    @cute.jit
    def value_block(self, p: BackboneParams, values, ksteps: cutlass.Constexpr, o, warp, lane,
                    valid=None):  # fmt: skip
        """``o += P @ V`` over the first ``16 ksteps`` keys of ``values`` (rows: keys) for dims
        ``16 warp ..`` (two n8 tiles); P as the A operand (32-bit loads), V's key pairs packed
        from 16-bit loads. ``valid``: None (every row) or the rows ``[lo, hi)`` the scores
        kept; the others' probabilities are zero, but a stale cache row may hold NaN or inf
        and 0 * NaN is NaN, so they enter the product as zeros."""
        g = lane // 4
        t = lane % 4
        for ks in cutlass.range_constexpr(ksteps):
            k0 = 16 * ks + 2 * t
            keys = (k0, k0 + 1, k0 + 8, k0 + 9)
            a = cute.make_rmem_tensor((2, 4), Int32)
            for mt in cutlass.range_constexpr(2):
                for half in cutlass.range_constexpr(2):
                    for kk in cutlass.range_constexpr(2):
                        pair = load_frag(p.probs[16 * mt + 8 * half + g, None], k0 + 8 * kk, 2)
                        a[mt, 2 * kk + half] = cute.recast_tensor(pair, Int32)[0]
            for nt in cutlass.range_constexpr(2):
                d = 16 * warp + 8 * nt + g
                vals = cute.make_rmem_tensor((4,), BFloat16)
                for i in cutlass.range_constexpr(4):
                    vals[i] = values[keys[i], d]
                    if cutlass.const_expr(valid is not None):
                        kept = (keys[i] >= valid[0]) & (keys[i] < valid[1])
                        vals[i] = BFloat16(cutlass.select_(kept, Float32(vals[i]), Float32(0.0)))
                bw = cute.recast_tensor(vals, Int32)
                for mt in cutlass.range_constexpr(2):
                    acc = [o[mt, nt, e] for e in range(4)]
                    acc = mma_bf16(acc, (a[mt, 0], a[mt, 1], a[mt, 2], a[mt, 3]), (bw[0], bw[1]))
                    for e in cutlass.range_constexpr(4):
                        o[mt, nt, e] = acc[e]
        return o

    @cute.jit
    def merge(self, p: BackboneParams, layer, hq, epoch, warp, lane):
        """q head ``hq``'s attention output: warp n merges token n's split partials (lane l
        dims 4l .. 4l + 3; lane l fetches split l % splits' (m, l), shared by shuffles, then
        the partial O in groups of 8 splits) -> bf16(sum o_s 2^(m_s - m) / sum l_s 2^(m_s -
        m)), published."""
        splits = self.splits
        kvh = hq // self.group
        r = (hq % self.group) * TOKENS + warp
        rows = self.attn_rows
        item0 = (layer * self.kv_heads + kvh) * splits
        ml = cute.make_rmem_tensor((2,), Float32)
        fetch([(p.attn_ml, ((item0 + lane % splits) * rows + r) * 2, 2)], ml, epoch, uniform=True)
        ms, den = split_scales(ml, splits)
        num = cute.make_rmem_tensor((4,), Float32)
        num.fill(0.0)
        group = 8
        for s0 in cutlass.range_constexpr(0, splits, group):
            count = min(group, splits - s0)
            vals = cute.make_rmem_tensor((4 * count,), Float32)
            segments = [(p.attn_o, ((item0 + s0 + s) * rows + r) * HEAD_DIM + 4 * lane, 4)
                        for s in range(count)]  # fmt: skip
            fetch(segments, vals, epoch, uniform=True)
            for s in cutlass.range_constexpr(count):
                for e in cutlass.range_constexpr(4):
                    num[e] = num[e] + vals[4 * s + e] * ms[s0 + s]
        out = (layer * TOKENS + warp) * self.q_dim + hq * HEAD_DIM + 4 * lane
        inv_den = rcp_approx(den)
        for e in cutlass.range_constexpr(4):
            publish(p.attn_out, out + e, bf16_round(num[e] * inv_den), epoch)

    # ------------------------------------------------------------- residuals

    @cute.jit
    def reduce_down(self, p: BackboneParams, layer, n, col, own, epoch):
        """The down projection at token ``n``, column ``col``: the splits' partials in order
        (this item's last), bf16, plus the residual bf16(h_mid) -> the next layer's stream."""
        h = self.hidden
        ds = self.down_splits
        vals = cute.make_rmem_tensor((ds,), Float32)
        segments = [
            (p.d_part, ((layer * ds + s) * TOKENS + n) * h + col, 1) for s in range(ds - 1)
        ] + [(p.h_mid, (layer * TOKENS + n) * h + col, 1)]
        fetch(segments, vals, epoch, uniform=True)
        acc = own
        if cutlass.const_expr(ds > 1):  # vals[0] is the residual when the item is the only split
            acc = vals[0]
            for s in cutlass.range_constexpr(1, ds - 1):
                acc = acc + vals[s]
            acc = acc + own
        total = bf16_round(acc) + bf16_round(vals[ds - 1])
        publish(p.h_pre, ((layer + self.blocks) * TOKENS + n) * h + col, total, epoch)

    @cute.jit
    def final(self, p: BackboneParams, epoch, slot, warp, lane):
        """Warp n (n >= 1) writes mask n to the slot's row n - 1."""
        h = self.hidden
        if warp > 0:
            row = slot * TOKENS + warp if cutlass.const_expr(self.blocks == 2) else warp
            base = (self.layers * self.x_rows + row) * h
            vals = cute.make_rmem_tensor((h // 32,), Float32)
            self.fetch_rows(p.h_pre, base, h, vals, epoch, lane)
            scale = warp_inv_rms(vals, self.rms_eps)
            # Load the weights before writing hidden: the compiler cannot prove that these
            # global arguments are disjoint, so interleaving loads and stores serializes them.
            weights = cute.make_rmem_tensor((4, h // 128), BFloat16)
            for j in cutlass.range_constexpr(h // 128):
                tile = cute.local_tile(p.final_norm, (4,), (32 * j + lane,))
                cute.autovec_copy(tile, weights[None, j])
            for j in cutlass.range_constexpr(h // 128):
                out = cute.make_rmem_tensor((4,), BFloat16)
                for e in cutlass.range_constexpr(4):
                    out[e] = BFloat16(Float32(weights[e, j]) * (vals[4 * j + e] * scale))
                tile = cute.local_tile(p.hidden[row - 1, None], (4,), (32 * j + lane,))
                cute.autovec_copy(out, tile)

    # ----------------------------------------------------------------- kernel

    def attention_buffers(self, layouts):
        """Pack the paired kernel's attention temporaries into X's disjoint lifetime."""
        if self.blocks == 1:
            return {name: self.buffer(name) for name in layouts}
        ptr = self.buffer("X").iterator
        buffers = {}
        for name, layout in layouts.items():
            if name == "RMAX":
                ptr = cute.recast_ptr(ptr, dtype=Float32)
            buffers[name] = cute.make_tensor(ptr, layout)
            ptr += cute.cosize(layout)
        return buffers

    @cute.kernel
    def kernel(self, tma, gtensors, scratch, tensors, bound):
        layouts = {
            "Q": cute.make_layout((ATTN_ROWS, HEAD_DIM), stride=(HEAD_DIM + QPAD, 1)),
            "KB": cute.make_layout((2 * TOKENS, HEAD_DIM), stride=(HEAD_DIM, 1)),
            "VB": cute.make_layout((2 * TOKENS, HEAD_DIM), stride=(HEAD_DIM, 1)),
            "P": cute.make_layout((ATTN_ROWS, BLOCK), stride=(BLOCK + QPAD, 1)),
            "RMAX": cute.make_layout((ATTN_ROWS, COMPUTE_WARPS), stride=(COMPUTE_WARPS, 1)),
        }
        boxes = [("WS", (ROWS, BOX))] * 4 + [("KV", (BLOCK, HEAD_DIM))] * 2
        storage = {"KV": kv_stages(self.stages)}
        if cutlass.const_expr(self.blocks == 1):
            storage.update(layouts)
        trace_buffer, fields, smem = self.begin_draft(
            bound, storage, TENSOR_ARGS, tensors, scratch, tma, gtensors, boxes
        )
        attn = self.attention_buffers(layouts)
        params = BackboneParams(
            sKV=StageView(smem[4], axis=1),
            qs=attn["Q"],
            kb=attn["KB"],
            vb=attn["VB"],
            probs=attn["P"],
            rmax=attn["RMAX"],
            **fields,
        )
        self.run_roles(params, trace_buffer=trace_buffer)

    @cute.jit
    def __call__(
        self,
        wqkv: cute.Tensor,
        wo: cute.Tensor,
        wgu: cute.Tensor,
        wd: cute.Tensor,
        k_cache: cute.Tensor,
        v_cache: cute.Tensor,
        embed: cute.Tensor,
        embed_norm: cute.Tensor,
        mask_embed: cute.Tensor,
        input_norm: cute.Tensor,
        post_norm: cute.Tensor,
        q_norm: cute.Tensor,
        k_norm: cute.Tensor,
        final_norm: cute.Tensor,
        rope: cute.Tensor,
        token: cute.Tensor,
        pos: cute.Tensor,
        hidden: cute.Tensor,
        trace_buffer: cute.Tensor,
        scratch: cute.Tensor,
        state: cute.Tensor,
        table: cute.Tensor,
        workspace: cute.Tensor,
        max_ctas: Int32,
        stream: cuda.CUstream,
    ):
        pairs = [swizzled_atom(src, BFloat16) for src in (wqkv, wo, wgu, wd)]
        pairs += [tma_atom(src, (BLOCK, HEAD_DIM)) for src in (k_cache, v_cache)]
        tensors = (trace_buffer, embed, embed_norm, mask_embed, input_norm, post_norm, q_norm, k_norm,
                   final_norm, rope, token, pos, hidden, state, wqkv, wgu)  # fmt: skip
        self.launch(pairs, tensors, scratch, table, workspace, max_ctas, stream)


@jit_cache
def compile_draft_backbone_kernel(op: DraftBackboneKernel, gpu_arch: str):
    """One compile serves every position and cache capacity (a multiple of ``BLOCK``): they
    are read at run time."""
    bf16, f32 = BFloat16, Float32
    h, layers = op.hidden, op.layers
    cache_rows = cute.sym_int(divisibility=BLOCK)
    return compile_draft(
        op,
        gpu_arch,
        make_fake_compact_tensor(bf16, (layers * op.qkv_rows, h)),  # wqkv
        make_fake_compact_tensor(bf16, (layers * h, op.q_dim)),  # wo
        make_fake_compact_tensor(bf16, (layers * 2 * op.intermediate, h)),  # wgu, interleaved
        make_fake_compact_tensor(bf16, (layers * h, op.intermediate)),  # w_down
        make_fake_compact_tensor(bf16, (cache_rows, HEAD_DIM)),  # k cache
        make_fake_compact_tensor(bf16, (cache_rows, HEAD_DIM)),  # v cache
        make_fake_compact_tensor(bf16, (cute.sym_int(), h)),  # embedding table
        make_fake_compact_tensor(bf16, (h,)),  # embed norm
        make_fake_compact_tensor(bf16, (h,)),  # mask embed
        make_fake_compact_tensor(bf16, (layers, h)),  # input norms
        make_fake_compact_tensor(bf16, (layers, h)),  # post norms
        make_fake_compact_tensor(bf16, (layers, HEAD_DIM)),  # q norms
        make_fake_compact_tensor(bf16, (layers, HEAD_DIM)),  # k norms
        make_fake_compact_tensor(bf16, (h,)),  # final norm
        make_fake_compact_tensor(f32, (cute.sym_int(divisibility=BLOCK), HEAD_DIM)),  # rope
        make_fake_compact_tensor(Int64, (op.blocks,), assumed_align=8),  # anchors
        make_fake_compact_tensor(Int64, (op.blocks,), assumed_align=8),  # positions
        make_fake_compact_tensor(bf16, (op.blocks * TOKENS, h)),  # hidden out
    )

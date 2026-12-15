"""Dependency spec of the Inkling one-token (T=1) visit launch for ``schedule_liveness``.

``visit_programs`` restates what each row of ``megakernel.build_visit_table`` waits for and
publishes in the load warp and in the compute warps of ``InklingVisitKernel``. Each function
names the kernel methods to compare (see ``schedule_liveness``'s assumptions). Indices come
from the kernel's formulas, ported to integer math, never from the table's layout.

A word key is ``(buffer, word // UNIT[buffer])``: the words one row always publishes together (a
32-row tile, a head's partial, ...). ``published`` rejects a publish that is not whole units; a
consumer of any word of a unit needs the unit. The MLP's output columns are untagged; the row
that writes a tile's columns is the one that publishes the last slot's ``down`` tile, so the
``down`` words account for them. Role-local slots: the rows of the GEMV input ``X`` (``p.xs``),
the ``MIX`` weights, QKVS (``qkvs``: raw and prepared), ATT (``att``: the warps' rows and the
new token's), RED (``red``) and the two activation maxima (``amax``). Shared cells:
``("kv block", kv head, block)``, a cache block the attention splits read through TMA and the
visit's new row is stored into.

Run-time values. Only the position changes a wait: ``pos`` picks each split's KV blocks
(``megakernel.attention.split_blocks``), so which ATTN rows wait for projections and stream
blocks, and which item of a kv head publishes ``kv_new``; ``positions`` lists one position per
distinct pattern. Block count, query count, block boundary, layer-0 embedding and the token
change only CTA-local loads and reductions; a kernel with messages runs with its run-time
``queries`` flag nonzero (block residuals, not the layer-0 input), so its attention prologue
writes ``MIX``. The experts' format changes only the ring traffic; the activation format
decides the barriers of ``gateup_row`` and ``down_row``.

Not modeled: ``ROUTE``, which the load warp writes before the stage that releases its readers
(``MlpHalf.store_routing``), and ``SCALES``, which the compute warps fill once at the launch's
start, ahead of barriers every reader follows (``MlpHalf.stage_scales``).
"""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from mega_decode.inkling.attn_half import (
    ATTN,
    GATE,
    KDYN,
    O_SPLITS,
    OPROJ,
    QKV,
    REL,
    SINK,
    VDYN,
    K,
    Q,
    V,
)
from mega_decode.inkling.common import (
    GATE_RANK,
    GATE_SPLITS,
    GATE_TILES,
    GATEMIX,
    GATES,
    MIX_STAGES,
    MLP_GATE,
    MSGDOWN,
)
from mega_decode.inkling.mlp_half import ACT_AMAX, AMAX_RED, DOWN, GATEUP, ROUTER, X_AMAX
from mega_decode.inkling.visit_kernel import InklingVisitKernel
from mega_decode.megakernel.constants import BLOCK, COMPUTE_THREADS, HEAD_DIM, ROWS
from mega_decode.megakernel.formats import NVFP4

from .schedule_liveness import (
    BARRIER,
    NO_WORDS,
    Phase,
    Program,
    check_operands,
    cta_programs,
    published_span,
    tile_ranges,
    word_span,
)

# Words of each tagged buffer that one row publishes together (the module docstring's unit).
UNIT = {
    "proj": ROWS,
    "attn_o": HEAD_DIM,
    "attn_ml": 2,
    "kv_new": HEAD_DIM,
    "o_part": ROWS,
    "resid": ROWS,
    "logits": ROWS,
    "act": ROWS // 2,
    "down": ROWS,
    "h_part": ROWS,
    "gated": MIX_STAGES * ROWS,
}
OPS = {
    QKV: "QKV",
    ATTN: "ATTN",
    OPROJ: "OPROJ",
    ROUTER: "ROUTER",
    GATEUP: "GATEUP",
    DOWN: "DOWN",
    MSGDOWN: "MSGDOWN",
    GATEMIX: "GATEMIX",
}
MIX = "MIX"


def row_label(ops: dict[int, str], row: tuple[int, ...]) -> str:
    """``QKV(3, 0)`` for a table row of the visit kernels."""
    return f"{ops.get(row[0], row[0])}({row[1]}, {row[2]})"


def attention_ranges(
    op: InklingVisitKernel, heads: int, o_splits: int, msg_splits: int
) -> dict[tuple[int, int], range]:
    """Logical operands of attention and message rows, before indexing a head, matrix or gate."""
    ranges = tile_ranges({ATTN: (heads, op.splits), OPROJ: (op.row_tiles, o_splits)})
    ranges.update({(QKV, m): range(tiles) for m, tiles in op.proj_tiles.items()})
    if op.messages:
        ranges |= tile_ranges(
            {
                MSGDOWN: (GATES * GATE_TILES, msg_splits),
                GATEMIX: (op.hidden // (ROWS * MIX_STAGES), GATES),
            }
        )
    return ranges


@dataclass
class Cta:
    """The kernel's per-CTA locals that pick a row's work (``InklingVisitKernel.compute_rows``,
    ``load_rows``)."""

    obuf: int  # the X row of the last o_proj input
    held: int = -1  # the slot whose activations X[abuf] holds
    abuf: int = 1
    quantized: bool = False  # the MLP input is quantized
    mlp: bool = False  # the MLP prologue ran
    gathered: int = 0  # messages: 1 after the attention gather, 2 after the MLP's
    routed: bool = False  # the load warp routed


def span(buffer: str, start: int, count: int = 1) -> frozenset:
    """The units holding words ``[start, start + count)`` of ``buffer``."""
    return word_span(buffer, start, count, UNIT[buffer])


def published(buffer: str, start: int, count: int) -> frozenset:
    """``span`` of a publish, which must cover whole units."""
    return published_span(buffer, start, count, UNIT[buffer], spec=__file__)


# ------------------------------------------------------------------ attention


def split_span(op: InklingVisitKernel, pos: int) -> tuple[int, int, int]:
    """``(first, blocks, per)`` of ``megakernel.attention.split_blocks``: the first KV block of
    the cached keys a layer reads at ``pos``, their block count and the blocks per split."""
    first = (0 if op.full else max(pos - (op.window - 1), 0)) // BLOCK
    blocks = (pos + BLOCK - 1) // BLOCK - first
    return first, blocks, max((blocks + op.splits - 1) // op.splits, 1)


def split_blocks(op: InklingVisitKernel, pos: int, split: int) -> tuple[int, int, int]:
    """``(blk0, blk1, newest)`` of ``AttentionHalf.split_blocks``."""
    first, blocks, per = split_span(op, pos)
    blk0 = first + split * per
    blk1 = max(min(blk0 + per, first + blocks), blk0)
    return blk0, blk1, max(blocks - 1, 0) // per


def positions(op: InklingVisitKernel, context: int) -> list[int]:
    """The first position below ``context`` of each distinct pattern of the splits' KV blocks
    (which split is the newest, which splits read blocks): the positions worth checking."""
    first = {}
    for pos in range(context):
        blocks = [split_blocks(op, pos, split) for split in range(op.splits)]
        pattern = (blocks[0][2], tuple(blk0 < blk1 for blk0, blk1, _ in blocks))
        first.setdefault(pattern, pos)
    return sorted(first.values())


def stream_of(op: InklingVisitKernel, matrix: int) -> int:
    """``AttentionHalf.stream_of``: the X row a projection reads."""
    if op.streams != 3:
        return 0
    return 1 if matrix in (K, KDYN) else 2 if matrix in (V, VDYN) else 0


def qkvs_column(op: InklingVisitKernel, hq: int, kvh: int, word: int) -> int:
    """``AttentionHalf.qkvs_column``."""
    d, r, c, off = HEAD_DIM, op.d_rel, op.conv_kernel, op.proj_offsets
    if word < d:
        return off[Q] + hq * d + word
    if word < 2 * d:
        return off[K] + kvh * d + word - d
    if word < 3 * d:
        return off[V] + kvh * d + word - 2 * d
    base = 3 * d + r
    if not op.full or word < base:
        return off[REL] + hq * r + word - 3 * d
    if word < base + c:
        return off[KDYN] + kvh * c + word - base
    return off[VDYN] + kvh * c + word - base - c


@cache
def proj_tile(op: InklingVisitKernel, tile: int, matrix: int) -> frozenset:
    return published("proj", op.proj_offsets[matrix] + tile * ROWS, ROWS)


@cache
def head_inputs(op: InklingVisitKernel, hq: int) -> frozenset:
    """``AttentionHalf.prepare_heads``' poll: thread t fetches QKVS words 2t, 2t + 1."""
    words = set()
    for tid in range(COMPUTE_THREADS):
        word = min(2 * tid, op.qkvs_words - 2)
        words |= span("proj", qkvs_column(op, hq, hq // op.group, word), 2)
    return frozenset(words)


@cache
def partial(op: InklingVisitKernel, hq: int, split: int) -> frozenset:
    """An ATTN item's partial (``AttentionHalf.merge_partials``, ``publish_empty_partial``)."""
    item = hq * op.splits + split
    return published("attn_o", item * HEAD_DIM, HEAD_DIM) | published("attn_ml", 2 * item, 2)


@cache
def new_kv(op: InklingVisitKernel, kvh: int) -> frozenset:
    """The new K and V rows of kv head ``kvh``, which its writer item publishes
    (``AttentionHalf.attention``)."""
    k, v = (published("kv_new", start + kvh * HEAD_DIM, HEAD_DIM) for start in (0, op.kv_dim))
    return k | v


@cache
def merge_inputs(op: InklingVisitKernel, o_split: int) -> frozenset:
    """``AttentionHalf.merge_head``'s poll in the warps that merge."""
    words = set()
    for warp in range(op.heads_per_split):
        hq = o_split * op.heads_per_split + warp
        words |= span("proj", op.proj_offsets[SINK] + hq)
        for lane in range(32):
            d = 4 * lane
            words |= span("attn_ml", 2 * (hq * op.splits + lane % op.splits), 2)
            for split in range(op.splits):
                words |= span("attn_o", (hq * op.splits + split) * HEAD_DIM + d, 4)
            words |= span("proj", op.proj_offsets[GATE] + hq * HEAD_DIM + d, 4)
    return frozenset(words)


@cache
def stored_kv(op: InklingVisitKernel, o_split: int) -> frozenset:
    """``AttentionHalf.store_kv_rows``' poll."""
    heads = op.heads_per_split // op.group
    words = set()
    for index in range(heads * HEAD_DIM):
        column = (o_split * heads + index // HEAD_DIM) * HEAD_DIM + index % HEAD_DIM
        words |= span("kv_new", column) | span("kv_new", op.kv_dim + column)
    return frozenset(words)


@cache
def o_tile(op: InklingVisitKernel, tile: int, o_split: int) -> frozenset:
    return published("o_part", o_split * op.hidden + tile * ROWS, ROWS)


@cache
def o_columns(op: InklingVisitKernel, tile: int) -> frozenset:
    """``AttentionHalf.reduce_attention``'s poll over warp 0's columns."""
    words = set()
    for col in range(tile * ROWS, (tile + 1) * ROWS):
        for o_split in range(O_SPLITS):
            words |= span("o_part", o_split * op.hidden + col)
    return frozenset(words)


@cache
def resid_tile(tile: int) -> frozenset:
    return published("resid", tile * ROWS, ROWS)


def qkv_row(op: InklingVisitKernel, pos: int, tile: int, matrix: int, cta: Cta) -> list[Phase]:
    """QKV (``AttentionHalf.attention_row``): X[stream] -> the tile's ``proj`` words. The load
    warp streams the tile without waiting (``AttentionHalf.load_attention``)."""
    loads = {("X", stream_of(op, matrix)): "attention input"}
    return [Phase(gives=proj_tile(op, tile, matrix), loads=loads)]


def attn_row(op: InklingVisitKernel, pos: int, hq: int, split: int, cta: Cta) -> list[Phase]:
    """ATTN (``AttentionHalf.attention_row``). A split without cached blocks that is not the
    newest publishes an empty partial at once. Otherwise ``AttentionHalf.attention``, a barrier
    between each step: ``prepare_heads`` polls the head's projections into QKVS, prepares the
    heads there in place (each warp its own words, so QKVS is two slots, raw and prepared), and
    stores the relative bias in X[streams]. Then the scores read the heads and the bias; the
    writer of the kv head publishes ``kv_new`` from the prepared heads; the warps store their
    states in ATT's rows, and in the newest split warp 0 reads the new K, V and bias and stores
    the new token's state in ATT's extra row (a slot of its own). Their merge reads both and
    publishes the partial, whose m and l thread 0 publishes after a fence: a release of the
    split's KV block reads, which the merge's join published. The release phase stands for both
    publications, ``attn_o`` and ``attn_ml``: which of them carries the fence is assumed
    (``schedule_liveness``), not checked. The row ends at a barrier. The load warp streams the
    split's KV blocks, whose TMA reads end before the compute warps consume them."""
    blk0, blk1, newest = split_blocks(op, pos, split)
    if blk0 == blk1 and split != newest:
        return [Phase(gives=partial(op, hq, split))]
    kvh = hq // op.group
    writes_kv = new_kv(op, kvh) if split == newest and hq % op.group == 0 else NO_WORDS
    raw, heads = {("qkvs", "raw"): ("projections", hq)}, {("qkvs", "prepared"): ("heads", hq)}
    bias = {("X", op.streams): ("relative bias", hq, split)}
    states = {("att", "warps"): ("warp states", hq, split)}
    newest_state = {("att", "new token"): ("new token state", hq)} if split == newest else {}
    blocks = frozenset(("kv block", kvh, block) for block in range(blk0, blk1))
    return [
        Phase(head_inputs(op, hq), stores=raw),
        Phase(loads=raw, stores=heads, joins=True),
        Phase(loads=heads, stores=bias, joins=True),
        Phase(
            gives=writes_kv,
            loads=heads | bias,
            stores=states | newest_state,
            joins=True,
            reads=blocks,
        ),
        Phase(
            gives=partial(op, hq, split), loads=states | newest_state, joins=True, releases=True
        ),
        BARRIER,
    ]


def oproj_row(op: InklingVisitKernel, pos: int, tile: int, o_split: int, cta: Cta) -> list[Phase]:
    """OPROJ (``AttentionHalf.attention_row``): the merge polls every partial of the o split's
    heads, their GATE rows and SINK (``merge_head``) and stores X[obuf] with no barrier before
    it. Behind a barrier, tile 0 polls ``kv_new`` of the o split's kv heads and stores the cache
    rows of ``pos`` (``store_kv_rows``; skipped at ``pos >= max_len``, required here), then the
    GEMV reads X[obuf] -> the ``o_part`` tile. The last o split's rows poll the tile's columns
    of every o split (``reduce_attention``) -> the ``resid`` tile."""
    cta.obuf = 2 * op.streams + 1 - cta.obuf
    slot = {("X", cta.obuf): ("o_proj input", tile, o_split)}
    heads = op.heads_per_split // op.group
    stores_kv = tile == 0
    compute = [
        Phase(needs=merge_inputs(op, o_split), stores=slot),
        Phase(
            needs=stored_kv(op, o_split) if stores_kv else NO_WORDS,
            gives=o_tile(op, tile, o_split),
            loads=slot,
            joins=True,
            writes=frozenset(
                ("kv block", kvh, pos // BLOCK)
                for kvh in range(o_split * heads, (o_split + 1) * heads if stores_kv else 0)
            ),
        ),
    ]
    if o_split == O_SPLITS - 1:
        compute.append(Phase(needs=o_columns(op, tile), gives=resid_tile(tile)))
    return compute


# ------------------------------------------------------------------------ MLP


@cache
def residual(op: InklingVisitKernel) -> frozenset:
    """``InklingVisitKernel.mlp_prologue``'s polls: warp 0's sentinels, then every thread's
    columns."""
    last = (op.row_tiles - 1) * ROWS
    words = set()
    for i in range((op.row_tiles + 31) // 32):
        for lane in range(32):
            words |= span("resid", min((lane + 32 * i) * ROWS, last))
    for r in range(op.hidden // COMPUTE_THREADS):
        for tid in range(COMPUTE_THREADS):
            words |= span("resid", r * COMPUTE_THREADS + tid)
    return frozenset(words)


@cache
def logit_tile(tile: int) -> frozenset:
    return published("logits", tile * ROWS, ROWS)


@cache
def logits(op: InklingVisitKernel) -> frozenset:
    """``MlpHalf.route``'s poll."""
    n = op.experts // 32
    words = set()
    for lane in range(32):
        words |= span("logits", n * lane, n)
    return frozenset(words)


@cache
def act_tile(op: InklingVisitKernel, tile: int, slot: int) -> frozenset:
    return published("act", slot * op.width + tile * (ROWS // 2), ROWS // 2)


@cache
def slot_acts(op: InklingVisitKernel, slot: int) -> frozenset:
    """``MlpHalf.fetch_act``'s poll."""
    words = set()
    for tid in range(min(op.width // 8, COMPUTE_THREADS)):
        words |= span("act", slot * op.width + tid * 8, 8)
    return frozenset(words)


@cache
def down_tile(op: InklingVisitKernel, tile: int, slot: int) -> frozenset:
    return published("down", slot * op.hidden + tile * ROWS, ROWS)


@cache
def down_columns(op: InklingVisitKernel, tile: int) -> frozenset:
    """``MlpHalf.reduce_experts``' poll over warp 0's columns."""
    words = set()
    for col in range(tile * ROWS, (tile + 1) * ROWS):
        words |= span("resid", col)
        for slot in range(op.top_k):
            words |= span("down", slot * op.hidden + col)
    return frozenset(words)


def router_row(op: InklingVisitKernel, pos: int, tile: int, b: int, cta: Cta) -> list[Phase]:
    """ROUTER (``MlpHalf.mlp_row``): X[0] -> the ``logits`` tile; the load warp streams the tile
    without waiting (``MlpHalf.load_mlp``)."""
    return [Phase(gives=logit_tile(tile), loads={("X", 0): "MLP input"})]


def expert_load(op: InklingVisitKernel, cta: Cta) -> list[Phase]:
    """``MlpHalf.load_mlp``: the load warp polls every logit and routes before the CTA's first
    expert row, and streams the expert rows without waiting."""
    routed, cta.routed = cta.routed, True
    return [] if routed else [Phase(needs=logits(op))]


def gateup_row(op: InklingVisitKernel, pos: int, tile: int, slot: int, cta: Cta) -> list[Phase]:
    """GATEUP (``MlpHalf.mlp_row``): the CTA's first GATEUP row quantizes X[0] into X[xq_row]
    (``quantize_input``, ``megakernel.act_quant.quantize_rows``): it reads X[0]; if NVFP4 it
    stores the warps' maxima in RED and reads them behind a barrier (``cta_max``); it writes
    X[xq_row] (and if NVFP4 the input's AMAX word) and joins the warps after it. Every GATEUP
    row reads X[xq_row] (and AMAX) -> the ``act`` tile (``MlpHalf.epilogue``)."""
    nvfp4 = op.activation_format == NVFP4
    xq = {("X", op.xq_row): "quantized MLP input"}
    if nvfp4:
        xq["amax", X_AMAX] = "MLP input amax"
    compute = []
    quantizes = not cta.quantized
    if quantizes:
        cta.quantized = True
        maxima = {("red", AMAX_RED): "MLP input maxima"} if nvfp4 else {}
        compute += [
            Phase(loads={("X", 0): "MLP input"}, stores=maxima),
            Phase(loads=maxima, stores=xq, joins=nvfp4),
        ]
    compute.append(Phase(gives=act_tile(op, tile, slot), loads=xq, joins=quantizes))
    return compute


def down_row(op: InklingVisitKernel, pos: int, tile: int, slot: int, cta: Cta) -> list[Phase]:
    """DOWN (``MlpHalf.mlp_row``): a row of another slot than the CTA's last polls the slot's
    ``act`` into X[abuf] (``fetch_act``); if NVFP4 it first stores the warps' maxima in RED and
    reads them behind a barrier (``cta_max``), and writes the slot's AMAX word with X[abuf]. It
    joins the warps after it; every DOWN row reads X[abuf] (and AMAX) -> the ``down`` tile
    (``MlpHalf.epilogue``). A row of the last slot then polls the tile's columns of every slot
    and their ``resid`` (``reduce_experts``) and writes the untagged output."""
    nvfp4 = op.activation_format == NVFP4
    compute = []
    fetches = slot != cta.held
    if fetches:
        cta.abuf, cta.held = 3 - cta.abuf, slot
    acts = {("X", cta.abuf): ("activations", slot)}
    if nvfp4:
        acts["amax", ACT_AMAX] = ("activation amax", slot)
    if fetches:
        maxima = {("red", AMAX_RED): ("activation maxima", slot)} if nvfp4 else {}
        compute += [
            Phase(needs=slot_acts(op, slot), stores=maxima),
            Phase(loads=maxima, stores=acts, joins=nvfp4),
        ]
    compute.append(Phase(gives=down_tile(op, tile, slot), loads=acts, joins=fetches))
    if slot == op.top_k - 1:
        compute.append(Phase(needs=down_columns(op, tile)))
    return compute


# -------------------------------------------------------------- message gates


@cache
def h_tile(tile: int, split: int) -> frozenset:
    return published("h_part", (split * GATES * GATE_TILES + tile) * ROWS, ROWS)


@cache
def mix_inputs(tile: int, gate: int) -> frozenset:
    """``InklingKernel.gatemix``'s poll; the MLP gate's ``InklingVisitKernel.stream_value`` also
    reads the residual of the tile's elements without polling it, required here."""
    stride = GATES * GATE_RANK
    words = set()
    for split in range(GATE_SPLITS):
        for j in range(8):
            words |= span("h_part", split * stride + gate * GATE_RANK + 8 * j, 8)
    if gate == MLP_GATE:
        elements = MIX_STAGES * ROWS
        words |= span("resid", tile * elements, elements)
    return frozenset(words)


@cache
def gated_tile(op: InklingVisitKernel, tile: int, gate: int) -> frozenset:
    elements = MIX_STAGES * ROWS
    return published("gated", gate * op.hidden + tile * elements, elements)


@cache
def gated_streams(op: InklingVisitKernel, first: int, count: int) -> frozenset:
    """``InklingKernel.gather``'s poll."""
    words = set()
    for s in range(count):
        for r in range(op.hidden // COMPUTE_THREADS):
            for tid in range(COMPUTE_THREADS):
                words |= span("gated", (first + s) * op.hidden + r * COMPUTE_THREADS + tid)
    return frozenset(words)


def msgdown_row(op: InklingVisitKernel, pos: int, tile: int, split: int, cta: Cta) -> list[Phase]:
    """MSGDOWN (``InklingKernel.msgdown``): the gate's x row of X -> the ``h_part`` tile; the load
    warp streams it without waiting (``InklingKernel.load_gate_item``)."""
    gate = tile // GATE_TILES
    x = "MLP x" if gate == MLP_GATE else "attention x"
    loads = {("X", op.gate_query[gate]): x}
    return [Phase(gives=h_tile(tile, split), loads=loads)]


def gatemix_row(op: InklingVisitKernel, pos: int, tile: int, gate: int, cta: Cta) -> list[Phase]:
    """GATEMIX (``InklingKernel.gatemix``): ``h_part`` of the gate in every split, with the MIX
    weights -> the ``gated`` tile."""
    loads = {MIX: "MLP" if gate == MLP_GATE else "attention"}
    return [Phase(needs=mix_inputs(tile, gate), gives=gated_tile(op, tile, gate), loads=loads)]


# ---------------------------------------------------------------------- visit

# Each row's compute phases; ``expert_load`` adds the only load phase that waits.
ROW_PHASES: dict[int, Callable[[InklingVisitKernel, int, int, int, Cta], list[Phase]]] = {
    QKV: qkv_row,
    ATTN: attn_row,
    OPROJ: oproj_row,
    ROUTER: router_row,
    GATEUP: gateup_row,
    DOWN: down_row,
    MSGDOWN: msgdown_row,
    GATEMIX: gatemix_row,
}


def is_mlp_row(op: InklingVisitKernel, kind: int, a: int, b: int) -> bool:
    """Whether row ``(kind, a, b)`` runs in the MLP half: the kernel's own ``is_mlp_row``
    (one-token or block), whose DSL body is integer logic that runs on the host."""
    return op.is_mlp_row.__wrapped__(op, kind, a, b)


def prologue_stores(op: InklingVisitKernel, half: str, rows: int) -> dict:
    """``InklingKernel.normalize_states``' stores: the half's inputs, or with message gates
    their x halves and the MIX weights."""
    if not op.messages:
        return {("X", q): f"{half} input" for q in range(rows)}
    return {("X", q): f"{half} x" for q in range(rows)} | {MIX: half}


def visit_ranges(op: InklingVisitKernel) -> dict[tuple[int, int], range]:
    """The operands of each row of a one-token visit, before indexing a head, matrix or slot."""
    return attention_ranges(op, op.q_heads, O_SPLITS, GATE_SPLITS) | tile_ranges(
        {
            ROUTER: (op.experts // ROWS, 1),
            GATEUP: (op.gate_tiles, op.top_k),
            DOWN: (op.row_tiles, op.top_k),
        }
    )


def visit_programs(
    op: InklingVisitKernel, lists: list[list[list[int]]], *, pos: int
) -> list[Program]:
    """Both roles of every CTA of a one-token visit of ``op`` at position ``pos`` (the caller's
    ``0 <= pos < max_len``) running the rows ``lists`` (``dealt``). Besides its rows
    (``ROW_PHASES``), a CTA's compute role runs, as ``InklingVisitKernel.compute_rows``:

    - at launch start, ``AttentionHalf.attention_prologue``: no wait, stores the attention inputs;
    - before its first MLP row, ``mlp_prologue``: polls all of ``resid``, then behind a barrier
      stores the MLP input;
    - with messages (``message_row``), ``InklingKernel.gather`` before its first attention row
      (``gated`` of gates 0-2) and before its first ROUTER, GATEUP or DOWN row (``gated`` of the
      MLP gate), each storing its inputs behind a barrier.

    Each ends at a barrier after its stores (``InklingKernel.normalize_states``, ``gather``)."""
    if op.tokens != 1:
        raise ValueError(f"{__file__}: expected a one-token visit, got a {op.tokens}-token kernel")
    if pos < 0:
        raise ValueError(f"{__file__}: the position must not be negative, got {pos}")
    ranges = visit_ranges(op)
    ctas = defaultdict(lambda: Cta(obuf=op.streams))
    mlp_prologue = Phase(needs=residual(op), stores=prologue_stores(op, "MLP", 1), joins=True)
    attention_gather = Phase(
        needs=gated_streams(op, 0, op.streams),
        stores={("X", s): "attention input" for s in range(op.streams)},
        joins=True,
    )
    mlp_gather = Phase(
        needs=gated_streams(op, MLP_GATE, 1), stores={("X", 0): "MLP input"}, joins=True
    )

    def row_phases(row: tuple[int, ...], index: int) -> dict[str, list[Phase]]:
        kind, a, b = row
        check_operands(row, ranges, OPS, __file__)
        cta = ctas[index]
        before = []
        if not cta.mlp and is_mlp_row(op, kind, a, b):
            cta.mlp = True
            before += [mlp_prologue, BARRIER]
        if op.messages and kind < ROUTER and cta.gathered == 0:
            cta.gathered = 1
            before += [attention_gather, BARRIER]
        elif op.messages and ROUTER <= kind < MSGDOWN and cta.gathered < 2:
            cta.gathered = 2
            before += [mlp_gather, BARRIER]
        compute = ROW_PHASES[kind](op, pos, a, b, cta)
        load = expert_load(op, cta) if kind in (GATEUP, DOWN) else []
        return {"compute": before + compute, "load": load}

    attention_prologue = Phase(stores=prologue_stores(op, "attention", op.queries))
    return cta_programs(
        lists,
        row_phases,
        lambda index: {"compute": [attention_prologue, BARRIER]},
        lambda row: row_label(OPS, row),
    )

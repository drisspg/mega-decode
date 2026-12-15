"""Dependency spec of Qwen4's cooperative layer launches for ``schedule_liveness``.

One launch runs ``common.HalfKernel``'s mixer rows around a body (MLP, GDN or indexed attention),
or two halves in a visit. ``HalfSpec`` restates, per table row, what the kernel's compute and load
roles wait for (``needs``) and publish (``gives``). Each method names the kernel methods to
compare (see ``schedule_liveness``'s assumptions).

Words are ``(buffer, index)`` with the kernel's own index arithmetic, so the checker also sees a
row publishing another row's word. A visit's second half prefixes its buffers with ``mlp_``
(``HalfKernel.scratch_shapes``). The indexed body's int32 epoch flags (``iflags``, ``inodes``,
``istripes``) are words too. The payloads they guard carry no epoch, so the spec names them as
shared cells to check the logical order between writers and readers: ``irows``, a head's
``iq``, ``igate``, ``kcache``, ``vcache`` and ``iiq``, ``iraw``, ``ipool``, ``iscores``, ``itree``,
``igroups``, ``iprob``, ``ipartial`` and ``igated``. Role-local slots: ``xs`` (the GEMV input row,
with streamed FP8 experts also its block scales; ``HalfSpec.mlp``), the ``hc_red`` columns,
``normed`` and ``up_x``. ``h_out`` stands for the launch's untagged output columns, which nothing
waits for.

Run-time values: only the position the indexed body decodes (``Indexing``) changes a wait.
The expert format does at build time: BF16, direct FP8 and streamed FP8 routed rows wait in
different roles (``HalfSpec.mlp``).

Not modeled: ``iselect`` and other shared memory one row's warps use between that row's own
barriers; the conv and state rings that only stream order makes visible; how many ring stages
a row streams (``schedule_liveness``).
"""

import math
from dataclasses import dataclass

from mega_decode.megakernel.constants import COMPUTE_THREADS, COMPUTE_WARPS, ROWS
from mega_decode.qwen4 import common, gdn_half, indexed_half, mlp_half
from mega_decode.qwen4.gdn_state_kernel import DIM as GDN_DIM
from mega_decode.qwen4.gdn_state_kernel import K_HEADS, V_HEADS
from mega_decode.qwen4.hc import STREAMS
from mega_decode.qwen4.indexed_attn_kernel import (
    BUDGET,
    GQA,
    GROUP,
    HEADS,
    KV_HEADS,
    SPLIT,
    SPLITS,
)
from mega_decode.qwen4.indexed_attn_kernel import DIM as ATTN_DIM
from mega_decode.qwen4.indexer_kernel import INDEX_DIM, INDEX_HEADS

from .schedule_liveness import (
    NO_WORDS,
    Phase,
    Program,
    check_operands,
    cta_programs,
    tile_ranges,
    word_span,
)

MIXER_OPS = {common.DOWN: "DOWN", common.SCALE: "SCALE", common.UP: "UP", common.INJECT: "INJECT"}
MLP_OPS = {mlp_half.ROUTER: "ROUTER", mlp_half.GATEUP: "GATEUP", mlp_half.DOWN: "EXPERT_DOWN"}
GDN_OPS = {gdn_half.PROJ: "PROJ", gdn_half.STATE: "STATE", gdn_half.OUT: "OUT"}
INDEXED_OPS = {
    indexed_half.PROJ: "PROJ",
    indexed_half.APPEND: "APPEND",
    indexed_half.QSA: "QSA",
    indexed_half.SELECT: "SELECT",
    indexed_half.QK: "QK",
    indexed_half.SOFTMAX: "SOFTMAX",
    indexed_half.PV: "PV",
    indexed_half.GATE: "GATE",
    indexed_half.OPROJ: "OPROJ",
    indexed_half.QK_PV: "QK_PV",
    indexed_half.CONDITIONAL_FRONT: "CONDITIONAL_FRONT",
}


def words(name: str, start: int, stop: int) -> frozenset:
    """Words ``[start, stop)`` of buffer ``name``."""
    return word_span(name, start, stop - start)


def select_tile(op) -> int:
    """The ROUTER tile whose warp 7 polls every logit and routes (``MlpRows.compute_body``)."""
    return op.router_tiles - 1


def scale_column(tile: int) -> int:
    """The ``hc_red`` column holding SCALE row ``tile``'s warp partials
    (``HalfKernel.mixer_compute``)."""
    return tile


def gather_slot(op, row: tuple[int, ...]) -> str | None:
    """The slot whose content ``row``'s run gathers, or None for a row of no such run: a half's
    UP rows gather ``up_x``, a GDN half's PROJ rows the GEMV input ``xs``."""
    half, code = divmod(row[0], common.HALF_STRIDE)
    if code == common.UP:
        return "up_x"
    if code == gdn_half.PROJ and issubclass(op.half_kinds[half], gdn_half.GdnRows):
        return "xs"
    return None


def gathers(op, row: tuple[int, ...], grid: int) -> bool:
    """Whether ``row`` gathers its run's input on a grid of ``grid`` CTAs: the kernel compares
    the row's ordinal in the run with gridDim.x (``HalfKernel.mixer_compute``,
    ``GdnRows.compute_body``)."""
    slot, (_, a, b) = gather_slot(op, row), row
    if slot == "xs" and b == gdn_half.Z:  # QKV then Z is one run
        a += gdn_half.CHANNELS // ROWS
    return slot is not None and a < grid


def append_reads(head: int) -> frozenset:
    """The ``irows`` tiles APPEND row ``head`` reads (``AppendHeads.append_head``), whatever
    flags it waits for: a query head's Q and gate rows, a KV head's K and V rows, an index
    head's row or the raw key's."""
    offsets = indexed_half.PROJ_OFFSETS
    if head < HEADS:
        slices = [(offsets[0] + head * 2 * ATTN_DIM, 2 * ATTN_DIM)]
    elif head < HEADS + KV_HEADS:
        slices = [(offsets[m] + (head - HEADS) * ATTN_DIM, ATTN_DIM) for m in (1, 2)]
    else:
        slices = [(offsets[3] + (head - HEADS - KV_HEADS) * INDEX_DIM, INDEX_DIM)]
    return frozenset().union(*(word_span("irows", start, size, ROWS) for start, size in slices))


def gemv(needs: frozenset, content, gives: frozenset, **cells: frozenset) -> list[Phase]:
    """``HalfKernel.gather_row`` joins the compute warps, polls a tagged vector into the GEMV
    input and joins them again before the row's GEMV reads it."""
    return [
        Phase(needs, stores={"xs": content}, joins=True),
        Phase(gives=gives, loads={"xs": content}, joins=True, **cells),
    ]


@dataclass(frozen=True)
class Indexing:
    """What the indexed body reads at run time: the position being decoded (``ipos[0]``), the
    selection workspace sized from the cache capacity (``IndexedWorkspace``) and its budget,
    the groups ``itree`` holds a node (``itree.shape[1]``, which ``IndexedWorkspace`` sizes from
    ``config.index_budget``): more complete groups make the position sparse."""

    pos: int
    max_len: int
    budget: int

    @property
    def count(self) -> int:
        """The complete groups of cached positions."""
        return (self.pos + 1) // GROUP

    @property
    def n(self) -> int:
        """``indexed_attn_kernel.selected_rows``."""
        return min(self.count, BUDGET) * GROUP + (self.pos + 1) % GROUP

    @property
    def sparse(self) -> bool:
        return self.count > self.budget

    @property
    def pooled(self) -> bool:
        """Whether this position completes a group (``AppendHeads.append_head``)."""
        return (self.pos + 1) % GROUP == 0

    @property
    def newest(self) -> int:
        """The selected-list slot that can hold the row appended at this position: the last
        selected group's last row, or the implicit tail's (``IndexedRows.score_tile``)."""
        return min(self.count, self.budget) * GROUP - 1 if self.pooled else self.n - 1

    def front_row(self, dense: int, sparse: int) -> tuple[int, int, int]:
        """The active instruction in a CONDITIONAL_FRONT row (``IndexedRows.front_row``)."""
        packed = sparse if self.sparse else dense
        code = indexed_half.PROJ + (packed >> 28)
        if not indexed_half.PROJ <= code <= indexed_half.SELECT:
            raise ValueError(f"{__file__}: invalid packed front opcode {code} in {packed}")
        return code, (packed >> 16) & 4095, packed & 65535

    @property
    def nodes(self) -> int:
        return 2 * indexed_half.selection_shape(self.max_len)[0]  # itree.shape[0]

    @property
    def stripes(self) -> int:
        return indexed_half.selection_shape(self.max_len)[1]  # istripes.shape[0]


class HalfSpec:
    """The phases of ``op``'s rows; ``indexing`` for an indexed body."""

    def __init__(self, op, indexing: Indexing | None = None):
        self.op, self.indexing = op, indexing
        self.shapes = op.scratch_shapes
        self.rows = {}  # (row, whether it gathers its run's input) -> its phases
        # Unbound body methods: a spec holds no reference cycle, so a dropped one is freed at once.
        self.bodies, self.names, self.ranges = [], [], []
        for kind in op.half_kinds:
            ranges = tile_ranges(
                {
                    common.DOWN: (op.rank // common.DOWN_ROWS, 1),
                    common.SCALE: (STREAMS, 1),
                    common.UP: (op.hidden // (COMPUTE_WARPS * common.UP_TILES), 1),
                }
            )
            if not kind.body_injects:
                ranges[common.INJECT, 0] = range(op.hidden // COMPUTE_THREADS)
            if issubclass(kind, mlp_half.MlpRows):
                body, names = HalfSpec.mlp, MLP_OPS
                ranges |= tile_ranges(
                    {
                        mlp_half.ROUTER: (op.router_tiles, 1),
                        mlp_half.GATEUP: (2 * op.width // ROWS, op.top_k),
                    }
                )
                ranges[mlp_half.GATEUP, op.top_k] = range(op.width // ROWS)  # shared expert
                for slot in range(op.top_k + 1):
                    ranges[mlp_half.DOWN, slot] = range(0, op.hidden // ROWS, mlp_half.DOWN_TILES)
            elif issubclass(kind, gdn_half.GdnRows):
                body, names = HalfSpec.gdn, GDN_OPS
                ranges |= tile_ranges(
                    {
                        gdn_half.STATE: (
                            GDN_DIM // (COMPUTE_WARPS * gdn_half.STATE_COLS),
                            V_HEADS,
                        ),
                        gdn_half.OUT: (op.hidden // gdn_half.OUT_ROWS, 1),
                    }
                )
                for m, size in enumerate(gdn_half.PROJ_ROWS):
                    ranges[gdn_half.PROJ, m] = range(size // ROWS)
            elif issubclass(kind, indexed_half.IndexedRows):
                body, names = HalfSpec.indexed, INDEXED_OPS
                ranges |= tile_ranges(
                    {
                        indexed_half.PROJ: (indexed_half.F_APPEND, 1),
                        indexed_half.APPEND: (indexed_half.APPEND_HEADS, 1),
                        indexed_half.QSA: (indexing.stripes, 1),
                        indexed_half.QK: (indexed_half.QK_CHUNKS, KV_HEADS),
                        indexed_half.QK_PV: (indexed_half.QK_CHUNKS, KV_HEADS),
                        indexed_half.SOFTMAX: (HEADS, 1),
                        indexed_half.PV: (SPLITS, KV_HEADS),
                        indexed_half.GATE: (HEADS, ATTN_DIM // indexed_half.GATE_COLS),
                        indexed_half.OPROJ: (op.hidden // ROWS, indexed_half.O_PARTS),
                    }
                )
                leaves = indexing.nodes // 2
                for level in range(leaves.bit_length()):
                    ranges[indexed_half.SELECT, BUDGET << level] = range(leaves >> level)
            else:
                raise TypeError(f"no spec for the rows of {kind.__name__}")
            self.bodies.append(body)
            self.names.append(MIXER_OPS | names)
            self.ranges.append(ranges)

    def buffer(self, half: int, name: str, start: int = 0, stop: int | None = None) -> frozenset:
        size = self.shapes["mlp_" * half + name] if stop is None else stop
        return words("mlp_" * half + name, start, size)

    def label(self, row: tuple[int, ...]) -> str:
        """``UP(3, 0)``, or ``half 1 UP(3, 0)`` for a row of a visit's second half."""
        half, code = divmod(row[0], common.HALF_STRIDE)
        a, b = row[1:]
        front = code == indexed_half.CONDITIONAL_FRONT and self.bodies[half] is HalfSpec.indexed
        if front:
            code, a, b = self.indexing.front_row(a, b)
        name = self.names[half].get(code, str(code)) if half < len(self.names) else str(code)
        return f"{'half 1 ' * half}{name}({a}, {b}){' [front]' if front else ''}"

    def injected(self, half: int, first: int, count: int) -> tuple[frozenset, frozenset]:
        """What ``HalfKernel.inject_column`` polls besides ``inject``, and what it publishes, for
        columns ``[first, first + count)`` of every stream. A visit's first half publishes
        ``residual``, which its second half polls. A launch's last half writes the untagged
        output, ``h_out`` here, so that the checker sees a column two rows or no row write."""
        polls = gives = NO_WORDS
        last = half == len(self.op.half_kinds) - 1
        for s in range(STREAMS):
            start = s * self.op.hidden + first
            if half:
                polls |= words("residual", start, start + count)
            gives |= words("h_out" if last else "residual", start, start + count)
        return polls, gives

    def normalize(self, half: int) -> list[Phase]:
        """``HalfKernel.normalize_streams``: a visit's second half polls every ``residual`` word
        before its first row (``HalfKernel.compute``). Warp partials go through ``hc_red``
        columns 0-3 into ``normed``, between the method's barriers."""
        visit = len(self.op.half_kinds) == 2
        partials = {("hc_red", s): ("rms", half, s) for s in range(STREAMS)}
        residual = words("residual", 0, STREAMS * self.op.hidden) if half else NO_WORDS
        return [
            Phase(needs=residual, stores=partials, joins=visit),
            Phase(loads=partials, stores={"normed": half}, joins=True),
            Phase(joins=True),
        ]

    def programs(self, lists: list[list[list[int]]]) -> list[Program]:
        """The load and compute programs of the launch over the dealt per-CTA ``lists``."""
        grid = len(lists)
        started = set()  # CTAs past the first row of a visit's second half

        def row_phases(row: tuple[int, ...], cta: int) -> dict[str, list[Phase]]:
            code, a, b = row
            half, code = divmod(code, common.HALF_STRIDE)
            if not 0 <= half < len(self.bodies):
                raise ValueError(f"{__file__}: invalid half {half} in row {row}")
            gathered = gathers(self.op, row, grid)
            phases = self.rows.get((row, gathered))
            if phases is None:
                if (
                    code == indexed_half.CONDITIONAL_FRONT
                    and self.bodies[half] is HalfSpec.indexed
                ):
                    code, a, b = self.indexing.front_row(a, b)
                check_operands((code, a, b), self.ranges[half], self.names[half], __file__)
                if code < common.BODY:
                    phases = self.mixer(half, code, a, gathered)
                else:
                    phases = self.bodies[half](self, half, code, a, b, gathered)
                self.rows[row, gathered] = phases
            if half and cta not in started:
                started.add(cta)
                phases = phases | {"compute": self.normalize(half) + phases["compute"]}
            return phases

        return cta_programs(
            lists, row_phases, lambda cta: {"compute": self.normalize(0)}, self.label
        )

    def mixer(self, half: int, code: int, tile: int, gathers: bool) -> dict[str, list[Phase]]:
        """``HalfKernel.mixer_compute`` and ``mixer_load`` (the load role streams DOWN and UP
        without waiting), and INJECT in ``HalfKernel.compute_one``:

        - DOWN: nothing -> ``hc_down[4 * tile + warp]``, warps 0-3.
        - SCALE: nothing -> ``inject[tile]``, through an ``hc_red`` column with ``cta_sum``'s
          barrier between its store and its loads.
        - UP: a CTA's first UP (``tile < grid``) polls all of ``hc_down`` into ``up_x``; every UP
          publishes ``mixed[(2 * tile + j) * 8 + warp]``.
        - INJECT: the body's output of its 256 columns (``MlpRows.body_output``: every slot's
          ``weighted_down[col]`` -> ``y[col]``; ``IndexedRows.body_output``: both ``iout_partial``
          parts), then ``HalfKernel.inject_column``: ``inject[0:4]`` -> the columns' output
          (``HalfSpec.injected``). A GDN half injects in its OUT rows.
        """
        op, h = self.op, self.op.hidden
        normed = {"normed": half}
        match code:
            case common.DOWN:
                gives = self.buffer(half, "hc_down", tile * common.DOWN_ROWS,
                                    (tile + 1) * common.DOWN_ROWS)  # fmt: skip
                return {"compute": [Phase(gives=gives, loads=normed)]}
            case common.SCALE:
                partials = {("hc_red", scale_column(tile)): ("scale", half, tile)}
                gives = self.buffer(half, "inject", tile, tile + 1)
                return {
                    "compute": [
                        Phase(stores=partials, loads=normed),
                        Phase(gives=gives, loads=partials, joins=True),
                    ]
                }
            case common.UP:
                rank = {"up_x": half}
                first = tile * common.UP_TILES * COMPUTE_WARPS
                gives = self.buffer(half, "mixed", first, first + common.UP_TILES * COMPUTE_WARPS)
                compute = [Phase(gives=gives, loads=rank | normed)]
                if gathers:
                    compute = [
                        Phase(needs=self.buffer(half, "hc_down"), stores=rank),
                        Phase(gives=gives, loads=rank | normed, joins=True),
                    ]
                return {"compute": compute}
            case common.INJECT:
                first, kind = tile * COMPUTE_THREADS, op.half_kinds[half]
                polls, gives = self.injected(half, first, COMPUTE_THREADS)
                if issubclass(kind, mlp_half.MlpRows):
                    slots = NO_WORDS
                    for s in range(op.top_k + 1):
                        slots |= self.buffer(half, "weighted_down", s * h + first,
                                             s * h + first + COMPUTE_THREADS)  # fmt: skip
                    output = Phase(needs=slots,
                                   gives=self.buffer(half, "y", first, first + COMPUTE_THREADS))  # fmt: skip
                elif issubclass(kind, indexed_half.IndexedRows):
                    parts = NO_WORDS
                    for part in range(indexed_half.O_PARTS):
                        parts |= self.buffer(half, "iout_partial", part * h + first,
                                             part * h + first + COMPUTE_THREADS)  # fmt: skip
                    output = Phase(needs=parts)
                else:
                    raise TypeError(f"{kind.__name__} has no INJECT rows in this spec")
                return {"compute": [output, Phase(self.buffer(half, "inject") | polls, gives)]}
        raise ValueError(f"{__file__}: unknown mixer op {code}")

    def mlp(self, half: int, code: int, a: int, b: int, gathers: bool) -> dict[str, list[Phase]]:
        """``MlpRows.compute_body`` and ``load_body``:

        - ROUTER: ``mixed`` (``gather_row``) -> the tile's ``router_logits``
          (``project_router``) and, in tile 0, ``route_weights[top_k]``. Warp 7 of the last tile
          then polls every logit (``MlpRows.select``) -> ``expert_ids``,
          ``route_weights[0:top_k]``.
        - GATEUP: ``mixed`` -> ``activations``, 16 columns of a routed slot or 32 of the shared.
        - DOWN: the slot's ``activations``, ``route_weights[slot]`` -> ``weighted_down`` of four
          row tiles.

        A routed GATEUP or DOWN row needs ``expert_ids[slot]`` (``MlpRows.load_body``,
        ``compute_body``):

        - BF16: the load role polls it, then streams the expert's rows through the ring.
        - Direct FP8 (W8A16, GB10): the compute role polls it before its gather and loads the
          codes itself (``MlpRows.expert_tile``); the row streams nothing.
        - Streamed FP8 (W8A8, SM100, every FP8 visit): both roles poll it, the compute role
          before it gathers and consumes the ring. The load role streams the codes; the compute
          role gathers its input as E4M3 codes in ``xs`` and block scales in ``x_scale``
          (``MlpRows.gather_input``). Only that gather writes ``x_scale``, between the barriers
          that bracket its ``xs`` stores, and only the same row's ``stream_tile`` reads it, so
          the ``xs`` content stands for both."""
        op, h, width, k = self.op, self.op.hidden, self.op.width, self.op.top_k
        routed = self.buffer(half, "expert_ids", b, b + 1) if b < k else NO_WORDS
        # Only a routed row's load role waits; direct FP8 streams no expert rows.
        load = [Phase(needs=routed)] if routed and (not op.fp8 or op.stream_fp8) else []
        polls = [Phase(needs=routed)] if op.fp8 and routed else []  # first in ``compute_body``
        codes = ("e4m3",) if op.stream_fp8 and b < k else ()  # how a routed row holds its input
        mixed = ("mixed", half)
        match code:
            case mlp_half.ROUTER:
                gives = self.buffer(half, "router_logits", a * op.router_rows,
                                    min((a + 1) * op.router_rows, op.experts))  # fmt: skip
                if a == 0:
                    gives |= self.buffer(half, "route_weights", k, k + 1)
                compute = gemv(self.buffer(half, "mixed"), mixed, gives)
                if a == select_tile(op):
                    compute.append(
                        Phase(
                            needs=self.buffer(half, "router_logits"),
                            gives=self.buffer(half, "expert_ids")
                            | self.buffer(half, "route_weights", 0, k),
                        )
                    )
                return {"compute": compute}
            case mlp_half.GATEUP:
                first = b * width + (a * ROWS // 2 if b < k else a * ROWS)
                gives = self.buffer(half, "activations", first,
                                    first + (ROWS // 2 if b < k else ROWS))  # fmt: skip
                compute = [*polls, *gemv(self.buffer(half, "mixed"), (*codes, *mixed), gives)]
                return {"load": load, "compute": compute}
            case mlp_half.DOWN:
                slab = (*codes, "activations", half, b)
                first = b * h + a * ROWS
                gives = self.buffer(half, "weighted_down", first,
                                    first + mlp_half.DOWN_TILES * ROWS)  # fmt: skip
                compute = [
                    *polls,
                    Phase(self.buffer(half, "activations", b * width, (b + 1) * width),
                          stores={"xs": slab}, joins=True),
                    Phase(self.buffer(half, "route_weights", b, b + 1), gives,
                          loads={"xs": slab}, joins=True),
                ]  # fmt: skip
                return {"load": load, "compute": compute}
        raise ValueError(f"{__file__}: unknown MLP op {code}")

    def gdn(self, half: int, code: int, a: int, b: int, gathers: bool) -> dict[str, list[Phase]]:
        """``GdnRows.compute_body``; the load role streams PROJ and OUT without waiting
        (``GdnRows.load_body``):

        - PROJ: ``mixed`` only if its ordinal in the QKV, Z run is below the grid, otherwise the
          row reuses the CTA's GEMV input -> 32 words of ``a``, ``b``, ``qkv`` or ``z``.
        - STATE: the head's Q, K and V rows of ``qkv``, ``a[head]``, ``b[head]``
          (``GdnRows.state_row``, after a barrier), whose readout fills the GEMV input; behind
          the next barrier warp 0 polls the head's ``z`` (``GdnRows.norm_row``) -> the head's
          ``gated``.
        - OUT: ``gated`` (``GdnRows.release_dot``), ``inject[0:4]`` (``HalfKernel.inject_column``)
          -> the output of its 16 columns (``HalfSpec.injected``)."""
        mixed = ("mixed", half)
        match code:
            case gdn_half.PROJ:
                name = {gdn_half.QKV: "qkv", gdn_half.Z: "z", gdn_half.A: "a", gdn_half.B: "b"}[b]
                gives = self.buffer(half, name, a * ROWS, (a + 1) * ROWS)
                compute = [Phase(gives=gives, loads={"xs": mixed})]
                if gathers:
                    compute = gemv(self.buffer(half, "mixed"), mixed, gives)
                return {"compute": compute}
            case gdn_half.STATE:
                head, readout = b, ("readout", b)
                head_k = head // (V_HEADS // K_HEADS) * GDN_DIM
                values = 2 * K_HEADS * GDN_DIM + head * GDN_DIM
                needs = (
                    self.buffer(half, "qkv", head_k, head_k + GDN_DIM)
                    | self.buffer(half, "qkv", K_HEADS * GDN_DIM + head_k,
                                  K_HEADS * GDN_DIM + head_k + GDN_DIM)
                    | self.buffer(half, "qkv", values, values + GDN_DIM)
                    | self.buffer(half, "a", head, head + 1)
                    | self.buffer(half, "b", head, head + 1)
                )  # fmt: skip
                z = self.buffer(half, "z", head * GDN_DIM, (head + 1) * GDN_DIM)
                gated = self.buffer(half, "gated", head * GDN_DIM, (head + 1) * GDN_DIM)
                compute = [
                    Phase(needs, stores={"xs": readout}, joins=True),
                    Phase(z, gated, loads={"xs": readout}, joins=True),
                ]
                return {"compute": compute}
            case gdn_half.OUT:
                polls, gives = self.injected(half, a * gdn_half.OUT_ROWS, gdn_half.OUT_ROWS)
                compute = [
                    *gemv(self.buffer(half, "gated"), "gated", NO_WORDS),
                    Phase(self.buffer(half, "inject") | polls, gives),
                ]
                return {"compute": compute}
        raise ValueError(f"{__file__}: unknown GDN op {code}")

    def indexed(
        self, half: int, code: int, a: int, b: int, gathers: bool
    ) -> dict[str, list[Phase]]:
        """``IndexedRows.compute_body``. Rows wait for epoch flags (``IndexedRows.wait_for``: the
        polls, then a join) and release them (``ready``: a join, then one thread's store); a row
        the position leaves dead runs neither. A dense SELECT releases without waiting, and OPROJ
        waits but its owner lanes publish their own words. A CONDITIONAL_FRONT row decodes to its
        dense or sparse front row by position (``IndexedRows.front_row``). The load role streams
        PROJ and OPROJ without waiting (``IndexedRows.load_body``). With ``count`` complete groups
        and ``n`` selected rows:

        - PROJ: ``mixed`` -> ``iflags[tile]``.
        - APPEND (``append_indexed``): the PROJ flags of its head's rows -> ``iflags[F_APPEND +
          head]``; it reads the ``irows`` tiles ``append_reads`` names.
        - QSA (``score_stripe``), only when sparse and the stripe is live: the index heads'
          APPEND flags -> ``istripes[stripe]``.
        - SELECT: ``HalfSpec.select``.
        - QK and QK_PV (``score_tile``) for a live split: ``F_SELECT`` when sparse, the KV head's
          APPEND flag for the split holding the newest row, the eight query heads' APPEND
          flags -> ``iflags[F_QK + ...]``. QK_PV then stores its V rows in xs behind no barrier
          but the QK ``ready``'s, polls its eight SOFTMAX flags -> ``iflags[F_PV + ...]``.
        - SOFTMAX (``normalize_scores``): the live QK flags of its KV head -> ``iflags[F_SOFTMAX
          + head]``. It reads its scores before the maximum's reduction (``cta_reduce``) and
          writes them after it.
        - PV (``value_mma``) for a live split: its eight SOFTMAX flags -> ``iflags[F_PV + ...]``.
        - GATE (``gate_stripe``): the live PV flags of its KV head -> ``iflags[F_GATE + ...]``.
        - OPROJ (``output_projection``): the gate flags of its slab -> 32 words of
          ``iout_partial``."""
        ix = self.indexing
        count, n = ix.count, ix.n
        mixed = ("mixed", half)
        chosen = frozenset({"igroups"}) if ix.sparse else NO_WORDS
        heads = range(b * GQA, (b + 1) * GQA)  # the query heads of KV head b
        dead = {"compute": []}

        def flags(first: int, size: int = 1) -> frozenset:
            return words("iflags", first, first + size)

        def release(gives: frozenset) -> Phase:
            """``ready``: the compute warps join after their last access, then one releases."""
            return Phase(gives=gives, joins=True, releases=True)

        def waits(needs, gives, reads=NO_WORDS, writes=NO_WORDS):
            """``wait_for`` (a join after the polls), the row's accesses, then ``ready``."""
            return {
                "compute": [Phase(needs, joins=True, reads=reads, writes=writes), release(gives)]
            }

        match code:
            case indexed_half.PROJ:
                wrote = words("irows", a, a + 1)
                compute = gemv(self.buffer(half, "mixed"), mixed, NO_WORDS, writes=wrote)
                return {"compute": [*compute, release(flags(a))]}
            case indexed_half.APPEND:
                if a < HEADS:
                    needs = flags(a * 2 * ATTN_DIM // ROWS, 2 * ATTN_DIM // ROWS)
                    wrote = frozenset({("iq", a), ("igate", a)})
                elif a < HEADS + KV_HEADS:
                    needs = NO_WORDS
                    for m in (1, 2):
                        start = indexed_half.PROJ_OFFSETS[m] + (a - HEADS) * ATTN_DIM
                        needs |= flags(start // ROWS, ATTN_DIM // ROWS)
                    wrote = frozenset({("kcache", a - HEADS), ("vcache", a - HEADS)})
                else:
                    index = a - HEADS - KV_HEADS
                    start = indexed_half.PROJ_OFFSETS[3] + index * INDEX_DIM
                    needs = flags(start // ROWS, INDEX_DIM // ROWS)
                    wrote = frozenset({("iiq", index)})
                    if index == INDEX_HEADS:
                        wrote = frozenset({"iraw"} | ({"ipool"} if ix.pooled else set()))
                return waits(needs, flags(indexed_half.F_APPEND + a), append_reads(a), wrote)
            case indexed_half.QSA:
                if not (ix.sparse and a * COMPUTE_WARPS < count):
                    return dead
                queries = frozenset(("iiq", h) for h in range(INDEX_HEADS))
                if ix.pooled and (count - 1) // COMPUTE_WARPS % ix.stripes == a:
                    queries |= {"ipool"}
                needs = flags(indexed_half.F_APPEND + HEADS + KV_HEADS, INDEX_HEADS + 1)
                return waits(
                    needs, words("istripes", a, a + 1), queries, words("iscores", a, a + 1)
                )
            case indexed_half.SELECT:
                selected = self.select(a, b)
                if selected is None:
                    return dead
                needs, gives, _, writes = selected
                if not needs:  # dense: ``ready`` with no ``wait_for`` before the writes
                    return {"compute": [Phase(writes=writes), release(gives)]}
                return waits(*selected)
            case indexed_half.QK | indexed_half.QK_PV:
                if a * indexed_half.QK_CHUNK >= n:
                    return dead
                coupled = code == indexed_half.QK_PV
                needs = flags(indexed_half.F_SELECT) if ix.sparse else NO_WORDS
                cached = chosen
                if a == ix.newest // indexed_half.QK_CHUNK:
                    needs |= flags(indexed_half.F_APPEND + HEADS + b)
                    cached |= {("kcache", b)} | ({("vcache", b)} if coupled else set())
                keys, values, gid = ("k", a, b), ("v", a, b), {("hc_red", 0): ("gid", a, b)}
                scores = frozenset(("iprob", head, a) for head in heads)
                compute = [
                    Phase(needs=needs, stores={"xs": keys} | gid, joins=True, reads=cached),
                    Phase(
                        needs=flags(indexed_half.F_APPEND + b * GQA, GQA),
                        loads={"xs": keys} | gid,
                        joins=True,
                        reads=frozenset(("iq", head) for head in heads),
                        writes=scores,
                    ),
                    release(flags(indexed_half.F_QK + b * indexed_half.QK_CHUNKS + a)),
                ]
                if coupled:
                    compute += [
                        Phase(stores={"xs": values}),
                        Phase(
                            needs=flags(indexed_half.F_SOFTMAX + b * GQA, GQA),
                            loads={"xs": values},
                            joins=True,
                            reads=scores,
                            writes=frozenset(("ipartial", head, a) for head in heads),
                        ),
                        release(flags(indexed_half.F_PV + b * SPLITS + a)),
                    ]
                return {"compute": compute}
            case indexed_half.SOFTMAX:
                maximum = {("hc_red", 0): ("max", a)}
                live = math.ceil(n / indexed_half.QK_CHUNK)
                scores = frozenset(("iprob", a, split) for split in range(live))
                first = indexed_half.F_QK + (a // GQA) * indexed_half.QK_CHUNKS
                return {
                    "compute": [
                        Phase(needs=flags(first, live), stores=maximum, joins=True, reads=scores),
                        Phase(loads=maximum, joins=True, writes=scores),
                        release(flags(indexed_half.F_SOFTMAX + a)),
                    ]
                }
            case indexed_half.PV:
                if a * SPLIT >= n:
                    return dead
                values = {"xs": ("v", a, b)}
                cached = chosen | ({("vcache", b)} if a == ix.newest // SPLIT else set())
                return {
                    "compute": [
                        Phase(
                            needs=flags(indexed_half.F_SOFTMAX + b * GQA, GQA),
                            stores=values,
                            joins=True,
                            reads=cached,
                        ),
                        Phase(
                            loads=values,
                            joins=True,
                            reads=frozenset(("iprob", head, a) for head in heads),
                            writes=frozenset(("ipartial", head, a) for head in heads),
                        ),
                        release(flags(indexed_half.F_PV + b * SPLITS + a)),
                    ]
                }
            case indexed_half.GATE:
                live = math.ceil(n / SPLIT)
                stripes = ATTN_DIM // indexed_half.GATE_COLS
                return waits(
                    flags(indexed_half.F_PV + (a // GQA) * SPLITS, live),
                    flags(indexed_half.F_GATE + a * stripes + b),
                    frozenset(("ipartial", a, split) for split in range(live)) | {("igate", a)},
                    frozenset({("igated", a, b)}),
                )
            case indexed_half.OPROJ:
                stripes = HEADS * ATTN_DIM // indexed_half.O_PARTS // indexed_half.GATE_COLS
                first = b * self.op.hidden + a * ROWS
                per_head = ATTN_DIM // indexed_half.GATE_COLS
                gated = frozenset(
                    ("igated", stripe // per_head, stripe % per_head)
                    for stripe in range(b * stripes, (b + 1) * stripes)
                )
                # ``wait_for``, then the owner lanes publish their rows: no ``ready``.
                return {
                    "compute": [
                        Phase(
                            flags(indexed_half.F_GATE + b * stripes, stripes),
                            self.buffer(half, "iout_partial", first, first + ROWS),
                            joins=True,
                            reads=gated,
                        )
                    ]
                }
        raise ValueError(f"{__file__}: unknown indexed op {code}")

    def select(
        self, tile: int, span: int
    ) -> tuple[frozenset, frozenset, frozenset, frozenset] | None:
        """``IndexedRows.select_node``'s polls, the flag it releases, and the payloads it reads
        and writes, or None for a node that does nothing at this position. Dense, tile 0
        releases ``iflags[F_SELECT]``; up to 2048 groups it polls the live stripes first; beyond,
        a live leaf polls the stripes and an inner node its children's ``inodes``, then
        releases ``iflags[F_SELECT]`` if its span covers every group, else ``inodes[node]``."""
        ix = self.indexing
        count, leaf = ix.count, span == BUDGET
        groups = frozenset({"igroups"})
        done = words("iflags", indexed_half.F_SELECT, indexed_half.F_SELECT + 1)
        live = min(math.ceil(count / COMPUTE_WARPS), ix.stripes)
        scored, scores = words("istripes", 0, live), words("iscores", 0, live)
        if count <= ix.budget:
            return (NO_WORDS, done, NO_WORDS, groups) if tile == 0 and leaf else None
        if count <= 2048:
            return (scored, done, scores, groups) if tile == 0 and leaf else None
        base = tile * span
        if not (base < count and (leaf or count > span // 2)):
            return None
        node = ix.nodes * (BUDGET // 2) // span + tile
        needs, reads = scored, scores
        if not leaf:  # the payloads of the children it merges, whatever flags it polls
            children = range(2 * node, 2 * node + 1 + (base + span // 2 < count))
            needs = words("inodes", children.start, children.stop)
            reads = frozenset(("itree", child) for child in children)
        if count <= span:
            return needs, done, reads, groups
        return needs, words("inodes", node, node + 1), reads, frozenset({("itree", node)})

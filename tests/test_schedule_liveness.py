"""Deadlock and modeled-race freedom of the shipped cooperative tables, replayed on the CPU.

``schedule_liveness`` decides whether the modeled programs drain for every fair schedule, under
the assumptions its docstring lists, and finds races on role-local slots and, between programs,
on the shared cells the specs declare. Five kinds of test:

- The tables the shipped builders deal drain, on the grids and at the run-time values that
  change which row waits for which.
- Order checks on every grid: each CTA runs its rows in an order that carries the deadlock
  result to every position and, given the quantizers' partition, which the tests check on
  sampled routes, to every NVFP4 routing; the table deals every row it must, and each CTA
  gathers its scratch inputs before reading them. Qwen4's tables also deal the one-CTA table's
  rows in its order, which carries its replays to every grid.
- The scratch tests check the modeled publications against the kernel's buffer sizes.
- Spec tests: a table or a spec edited the way a past bug was is reported. They edit the dealt
  table or the spec, never the kernel, so they show that the checker sees a class of bug, not
  that a kernel is free of it.
- Tests of the checker itself, on hand-built programs.
"""

import ast
import contextlib
import gc
import importlib
import math
import os
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import cache, lru_cache, partial
from itertools import chain, combinations
from operator import le
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import mega_decode
from mega_decode.inkling import attn_half
from mega_decode.inkling import megakernel as inkling_megakernel
from mega_decode.inkling import mlp_half as inkling_mlp_half
from mega_decode.inkling import ref as inkling_ref
from mega_decode.inkling.common import GATEMIX, MSGDOWN
from mega_decode.inkling.dynamic_moe import InklingDynamicTcVisitKernel
from mega_decode.inkling.multi_kernel import (
    ATTN_GATHER,
    MLP_GATHER,
    REDUCE,
    InklingMultiVisitKernel,
)
from mega_decode.inkling.multi_tc_kernel import (
    SLOT_LINE_I64,
    UNION_EXPERTS,
    InklingMultiTcVisitKernel,
)
from mega_decode.megakernel import launch
from mega_decode.megakernel.constants import HEAD_DIM, ROWS, SMEM_BYTES
from mega_decode.megakernel.formats import NVFP4
from mega_decode.qwen4 import common, gdn_half, geometry, indexed_half, mlp_half, ref, visit_kernel
from mega_decode.qwen4.hc import STREAMS
from mega_decode.qwen4.indexed_attn_kernel import BUDGET, GQA, GROUP, HEADS, KV_HEADS

from . import inkling_block_liveness, inkling_liveness, qwen4_liveness, schedule_liveness
from .inkling_block_liveness import (
    COUNTERS,
    OPS,
    OUT_COLUMNS,
    TcCtaWalk,
    attention_splits,
    block_ranges,
    block_visit_programs,
    block_words,
    counter_word,
    distributed,
    gather_flags,
    gather_kind,
    head_rows,
    host_body,
    last_finisher_polls,
    mlp_prologue_token,
    quantized_tasks,
    quantizes,
    scratch_words,
    slot_counts,
    union_of,
)
from .inkling_liveness import (
    MLP_GATE,
    UNIT,
    gated_streams,
    is_mlp_row,
    positions,
    row_label,
    split_blocks,
    visit_programs,
    visit_ranges,
)
from .qwen4_liveness import HalfSpec, Indexing, gather_slot, gathers
from .schedule_liveness import (
    BARRIER,
    Phase,
    Program,
    SlotRace,
    Step,
    Unordered,
    check,
    cta_programs,
    dealt,
    distinct,
    published_span,
    show_words,
    word_span,
)

# Replaying every grid takes minutes of CPU time. By default Qwen4's tables and the one-token
# Inkling visit replay on a few CTAs, on both sides of grids at which their builders or kernels
# change what a CTA does, and every family replays on deployment grids: 48 (GB10), 148 (B200)
# and 152 (GB200). LIVENESS_GRIDS=all replays every grid up to the largest, and restores the
# positions and routings some tests replay on fewer grids by default. On every grid in both
# modes, the rows whose waits depend on the position or the routing are checked to follow the
# rows they wait for, and Qwen4's tables to deal the one-CTA table's rows in its order
# (``test_inkling_rows_keep_stage_order_on_every_grid``,
# ``test_qwen4_tables_keep_their_row_order_on_every_grid``).
ALL_GRIDS = range(1, 153)
EVERY_GRID = os.environ.get("LIVENESS_GRIDS") == "all"
# Four SCALE rows, 64 router tiles, indexed QK/PV cohorts of 73 and 146 CTAs; 132 and 144
# sample the single-cohort deal, whose CTAs run rows of both KV heads' cohorts.
QWEN4_GRIDS = (1, 2, 3, 4, 5, 7, 32, 48, 63, 64, 65, 72, 73, 132, 144, 145, 146, 148, 152)
# FP8 experts change the MLP half's waits, not its table (``QWEN4_FP8``): one CTA, the router
# tiles and the deployment grids.
QWEN4_FP8_GRIDS = (1, 48, 63, 64, 65, 148, 152)
# Block grids: a block's router tiles (8, 16 or 32 CTAs, the smallest a block table accepts),
# the native projection order from 108 CTAs, a CTA per ATTN item from 144 and the split-free
# CTAs of 152. The replays take the deployed ones (``DEPLOYED_GRIDS``); the stage-order test
# asserts on all that the warp-MMA formats deal one table.
INKLING_GRIDS = (8, 16, 32, 33, 48, 100, 107, 108, 132, 143, 144, 148, 151, 152)
# MXFP8 activations change the barriers of a one-token visit's expert rows, whatever the
# position, not its table (asserted on every grid by the stage-order test); the experts'
# format changes only the ring traffic.
INKLING_MXFP8_GRIDS = (1, 7, 132, 152)
# A one-token visit's replays sample the same grids plus GB10's and B200's; the stage-order test
# checks the order they rest on at every grid.
INKLING_VISIT_GRIDS = (1, 7, 48, 132, 148, 152)
if EVERY_GRID:
    QWEN4_GRIDS = QWEN4_FP8_GRIDS = INKLING_GRIDS = INKLING_MXFP8_GRIDS = ALL_GRIDS
    INKLING_VISIT_GRIDS = ALL_GRIDS
CONFIG = ref.Qwen4Config()
INKLING = inkling_ref.InklingConfig()
QWEN4_SPEC = "tests/qwen4_liveness.py"
INKLING_SPEC = "tests/inkling_liveness.py"
BLOCK_SPEC = "tests/inkling_block_liveness.py"


@pytest.fixture(autouse=True, scope="module")
def no_cycle_collection():
    """A replay allocates a few hundred thousand tuples and sets and no reference cycles;
    the cycle collector walking them makes this module 1.5 to 1.7 times slower (CPU and wall
    time at -n 6, measured under shared load in December 2026). Clearing the caches at
    the end frees them, so no later collection in this process walks a million objects."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        modules = (schedule_liveness, inkling_liveness, inkling_block_liveness, qwen4_liveness)
        for module in (*modules, sys.modules[__name__]):
            for value in vars(module).values():
                if hasattr(value, "cache_clear") and value.__module__ == module.__name__:
                    value.cache_clear()
        if enabled:
            gc.enable()


def assert_drains(programs: list[Program], spec: str, where: str = "") -> None:
    """Fail with the checker's report, which pytest cuts short as the operand of an assert."""
    report = check(programs)
    if not report.clean:
        pytest.fail(
            f"{where}{report}\n{spec} models this kernel (see schedule_liveness's assumptions).",
            pytrace=False,
        )


def first(found: Iterable, missing: str):
    """The first item of a search, or a failure naming what the search did not find."""
    for item in found:
        return item
    pytest.fail(f"found no {missing}", pytrace=False)


def table_rows(lists: list[list[list[int]]]) -> Counter:
    return Counter(tuple(row) for rows in lists for row in rows)


def miscounted(found: Counter, expected: Counter) -> tuple | None:
    """The least row that ``found`` and ``expected`` count differently, or None."""
    if found.items() == expected.items():  # Counter equality is slower
        return None
    return min((found - expected) | (expected - found))


def published(programs: list[Program]) -> Counter:
    """How often ``programs`` publish each word."""
    return Counter(
        word
        for program in programs
        for step in program.steps
        for phase in step.phases
        for word in phase.gives
    )


def assert_publishes(words: Counter, live: dict[str, range], spec: str) -> None:
    """Each live word is published once, and declared buffers have no other publications."""
    expected = {(name, index) for name, indices in live.items() for index in indices}
    mine = {word for word in words if word[0] in live}
    twice = [word for word in mine if words[word] > 1]
    if twice or mine != expected:
        issues = []
        if twice:
            issues.append(f"published twice: {show_words(twice)}")
        if missing := expected - mine:
            issues.append(f"never published: {show_words(missing)}")
        if extra := mine - expected:
            issues.append(f"published outside the live ranges: {show_words(extra)}")
        pytest.fail(f"{spec}: " + "; ".join(issues), pytrace=False)


# ---------------------------------------------------------------------------------- Qwen4


class TableLaunch:
    """Stands in for ``launch.Launch``: keeps a runner's kernel and table builder and allocates
    nothing on a device."""

    epoch_flags = ()

    def __init__(self, op, build, device):
        self.op, self.build = op, build

    def lists(self, ctas: int) -> list[list[list[int]]]:
        return dealt(self.build(self.op, ctas), ctas)


def qwen4_launch(kind: str, max_len: int = 4096, experts: str = "bf16") -> TableLaunch:
    """The launch of a Qwen4 runner as the chat builds it, on the CPU. ``experts``: "bf16",
    "w8a16" (direct FP8, GB10) or "w8a8" (streamed FP8, SM100, the only FP8 visit). A GB10 runs
    the same kernels with fewer ring stages, which change no modeled row dependency."""
    return launch_of(kind, max_len, experts)  # one runner however the call spells it


@cache
def launch_of(kind: str, max_len: int, experts: str) -> TableLaunch:
    """The runner's launch with the device boundary stood in for: ``launch.Launch``
    (``TableLaunch``), the device's shared memory and whether it streams FP8 experts."""
    fp8, sm100 = experts != "bf16", experts == "w8a8"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(launch, "Launch", TableLaunch)
        patch.setattr(mlp_half, "device_smem_bytes", lambda device: SMEM_BYTES)
        patch.setattr(launch, "device_smem_bytes", lambda device: SMEM_BYTES)
        patch.setattr(geometry, "streams_fp8", lambda device: sm100)
        match kind:
            case "mlp":
                runner = mlp_half.MlpHalf(CONFIG, device="cpu", fp8=fp8)
            case "gdn":
                runner = gdn_half.GdnHalf(CONFIG, device="cpu")
            case "indexed":
                runner = indexed_half.IndexedHalf(CONFIG, max_len=max_len, device="cpu")
            case "gdn-visit" | "indexed-visit":
                linear = kind == "gdn-visit"
                runner = visit_kernel.Visit(
                    CONFIG, linear=linear, max_len=max_len, device="cpu", fp8=fp8
                )
    if kind not in ("gdn", "indexed"):
        assert (runner.launch.op.fp8, runner.launch.op.stream_fp8) == (fp8, sm100)
    return runner.launch


@cache
def itree_budget(max_len: int) -> int:
    """``itree.shape[1]`` as the runner's ``IndexedWorkspace`` sizes it on the CPU."""
    workspace = indexed_half.IndexedWorkspace(CONFIG, max_len=max_len, device="cpu")
    return workspace.buffers["itree"].shape[-1]


def indexing_at(pos: int, max_len: int) -> Indexing:
    return Indexing(pos, max_len, itree_budget(max_len))


@lru_cache(maxsize=32)  # some tests replay dozens of positions once each
def half_spec(
    kind: str, max_len: int = 4096, pos: int | None = None, experts: str = "bf16"
) -> HalfSpec:
    indexing = None if pos is None else indexing_at(pos, max_len)
    return HalfSpec(qwen4_launch(kind, max_len, experts).op, indexing)


def busiest_position(max_len: int) -> int:
    """A position that keeps every indexed row live: past the selection budget and short of
    completing a group, so the implicit tail fills the last QK/PV split."""
    return max_len - 2


@pytest.mark.parametrize(
    ("kind", "experts", "ctas"),
    [
        *[(kind, "bf16", ctas) for kind in ("mlp", "gdn", "gdn-visit") for ctas in QWEN4_GRIDS],
        *[
            (kind, experts, ctas)
            for kind, experts in (("mlp", "w8a16"), ("mlp", "w8a8"), ("gdn-visit", "w8a8"))
            for ctas in QWEN4_FP8_GRIDS
        ],
    ],
)
def test_qwen4_table_drains(kind, experts, ctas):
    lists = qwen4_launch(kind, experts=experts).lists(ctas)
    assert_drains(half_spec(kind, experts=experts).programs(lists), QWEN4_SPEC)


# The front rows change shape past 2048 and past 32768 groups of four cached positions
# (``indexed_half.indexed_rows``).
@pytest.mark.parametrize("ctas", QWEN4_GRIDS)
@pytest.mark.parametrize("max_len", [8192, 131072, 1048576])
def test_qwen4_indexed_table_drains(max_len, ctas):
    launched = qwen4_launch("indexed", max_len)
    lists = launched.lists(ctas)
    rows = common.half_rows(launched.op, indexed_half.indexed_rows(max_len, ctas))
    assert table_rows(lists) == Counter(map(tuple, rows))
    assert_drains(
        half_spec("indexed", max_len, busiest_position(max_len)).programs(lists), QWEN4_SPEC
    )


@pytest.mark.parametrize(
    ("experts", "ctas"),
    [*[("bf16", ctas) for ctas in QWEN4_GRIDS], *[("w8a8", ctas) for ctas in QWEN4_FP8_GRIDS]],
)
def test_qwen4_indexed_visit_table_drains(experts, ctas):
    max_len = 1048576
    lists = qwen4_launch("indexed-visit", max_len, experts).lists(ctas)
    spec = half_spec("indexed-visit", max_len, busiest_position(max_len), experts)
    assert_drains(spec.programs(lists), QWEN4_SPEC)


@pytest.mark.parametrize("kind", ["indexed", "indexed-visit"])
@pytest.mark.parametrize("ctas", ALL_GRIDS if EVERY_GRID else [4, 8, 9, 16, 17, 18])
def test_short_indexed_table_drains(kind, ctas):
    """At capacity 32 the half deals one QK/PV chunk and eight SOFTMAX rows per KV head:
    independent rows below nine CTAs, one coupled cohort from nine, both from eighteen.
    The visit deals the independent order onto the same grids."""
    max_len = 32
    lists = qwen4_launch(kind, max_len).lists(ctas)
    assert_drains(half_spec(kind, max_len, max_len - 1).programs(lists), QWEN4_SPEC)


# At capacity 44 the second QK/PV chunk is partial: cohorts of 2 + GQA = 10 CTAs. The grids
# below and at one and two cohorts, and deployment grids.
@pytest.mark.parametrize("kind", ["indexed", "indexed-visit"])
@pytest.mark.parametrize("ctas", [9, 10, 19, 20, 48, 148])
def test_partial_last_indexed_chunk_drains(kind, ctas):
    max_len, pos = 44, 32  # first row of the partially allocated last chunk
    assert math.ceil(max_len / indexed_half.QK_CHUNK) + GQA == 10
    lists = qwen4_launch(kind, max_len).lists(ctas)
    assert_drains(half_spec(kind, max_len, pos).programs(lists), QWEN4_SPEC)


def selection_positions(max_len: int) -> list[int]:
    """The positions completing and following every count of complete groups at which the
    indexed body changes regime (dense up to the workspace's budget, ``itree_budget``, one
    selection tile, the last groups), and a position at and past every level of the selection
    tree."""
    groups, budget = max_len // GROUP, itree_budget(max_len)
    counts = {0, 1, budget - 1, budget, budget + 1, 2048, 2049, groups // 2, groups - 1, groups}
    levels = {(BUDGET << level) + more for level in range(1, 10) for more in (0, 1)}
    found = {count * GROUP + tail - 1 for count in counts for tail in (0, 1)}
    found |= {count * GROUP for count in levels}
    return sorted(pos for pos in found if 0 <= pos < max_len)


# Capacities on both sides of each change of the front rows (2048 and 32768 groups), and with one
# and with a partial second QK/PV chunk (32 and 44): samples of the regimes, not the deployed
# capacities (the CLI's 524288, Spark's 32768), which fall inside them.
INDEXED_CAPACITIES = (32, 44, 8192, 8196, 131072, 131076, 1048576)
# ``indexed_rows`` packs front rows up to this many groups; past it, the one-CTA visit runs the
# half's one-CTA table, then the MLP half's
# (``test_qwen4_tables_keep_their_row_order_on_every_grid``).
PACKED_GROUPS = 32768


def selection_grids(kind: str, max_len: int) -> tuple[int, ...]:
    """One CTA runs the table in the order ``qwen4_order_error`` ranks rows by, which carries
    the replay to every grid. Shared cells are ordered only between programs, so by default
    two CTAs replay one tree-selection capacity. Past ``PACKED_GROUPS`` the one-CTA visit runs
    the half's one-CTA table (an unpacked front and the independent order), then the MLP half's,
    whose first row polls every residual word the first half publishes. So by default only the
    half replays them, and the MLP half's own replays stand for the rest. With LIVENESS_GRIDS=all
    both do, and every case also replays the largest grid, which deals the conditional front
    and the QK_PV cohorts."""
    if EVERY_GRID:
        return (1, ALL_GRIDS[-1])
    if max_len // GROUP > PACKED_GROUPS:
        return (1,) if kind == "indexed" else ()
    return (1, 2) if (kind, max_len) == ("indexed", 8196) else (1,)


@pytest.mark.parametrize(
    ("kind", "max_len", "ctas"),
    [
        (kind, max_len, ctas)
        for kind in ("indexed", "indexed-visit")
        for max_len in INDEXED_CAPACITIES
        for ctas in selection_grids(kind, max_len)
    ],
)
def test_qwen4_indexed_table_drains_in_every_selection_regime(kind, max_len, ctas):
    """The table drains at each position, and its SELECT rows release ``iflags[F_SELECT]``
    once there: the dense regime's tile 0, which nothing polls before QK, too."""
    lists = qwen4_launch(kind, max_len).lists(ctas)
    selected = ("iflags", indexed_half.F_SELECT)
    for pos in selection_positions(max_len):
        programs = half_spec(kind, max_len, pos).programs(lists)
        assert_drains(programs, QWEN4_SPEC, f"position {pos}: ")
        count = published(programs)[selected]
        assert count == 1, f"position {pos}: iflags[F_SELECT] published {count} times, not once"


def newest_row_positions() -> list[int]:
    """A position for each QK/PV split that can hold the row the launch appends, whose QK row
    then waits for its KV head's APPEND (``Indexing.newest``): dense, the first row of every
    split and a group-completing row; past the selection budget, the last selected group
    (a completed group) and the implicit tail (an incomplete one)."""
    first = [split * indexed_half.QK_CHUNK for split in range(indexed_half.QK_CHUNKS)]
    completing = [pos + GROUP - 1 for pos in (first[0], first[1], first[-2])]
    selected = 2 * BUDGET * GROUP
    return [*first, *completing, selected - 1, selected + 1]


# One CTA, one CTA per QK/PV split and softmax of one KV head, and of both: the three orders
# ``indexed_rows`` deals those rows in. By default only both cohorts' order replays; the
# one-CTA order replays at the selection regimes' positions, and the grid-sweeping tests deal
# the single cohort at 73 CTAs.
COHORT = indexed_half.QK_CHUNKS + GQA


@pytest.mark.parametrize(
    "ctas", [1, COHORT, KV_HEADS * COHORT] if EVERY_GRID else [KV_HEADS * COHORT]
)
def test_qwen4_indexed_table_drains_with_the_newest_row_in_every_split(ctas):
    max_len = 1048576
    lists = qwen4_launch("indexed", max_len).lists(ctas)
    positions = newest_row_positions()
    newest = {indexing_at(pos, max_len).newest // indexed_half.QK_CHUNK for pos in positions}
    assert newest == set(range(indexed_half.QK_CHUNKS))
    for pos in positions:
        assert_drains(
            half_spec("indexed", max_len, pos).programs(lists), QWEN4_SPEC, f"position {pos}: "
        )


def test_qwen4_indexed_visit_table_drains_with_the_newest_row_in_sampled_splits():
    """The visit deals ``indexed_rows`` without a grid, the one-CTA order of the half. The
    newest row is in dense splits 0, 1 and 2, the implicit tail's split 64 and the last
    selected group's split 63."""
    max_len = 1048576
    lists = qwen4_launch("indexed-visit", max_len).lists(1)
    chunk = indexed_half.QK_CHUNK
    for pos in (0, chunk, 2 * chunk + 1, BUDGET * GROUP, 2 * BUDGET * GROUP - 1):
        programs = half_spec("indexed-visit", max_len, pos).programs(lists)
        assert_drains(programs, QWEN4_SPEC, f"position {pos}: ")


INDEXED_FRONT = {
    indexed_half.PROJ,
    indexed_half.APPEND,
    indexed_half.QSA,
    indexed_half.SELECT,
    indexed_half.CONDITIONAL_FRONT,
}
INDEXED_SCORING = {indexed_half.QK, indexed_half.QK_PV, indexed_half.SOFTMAX, indexed_half.PV}
# A position of each selection regime, which decodes a packed front row to its dense or its
# sparse row (``IndexedRows.front_row``).
INDEXED_REGIMES = {"dense": GROUP - 1, "sparse": (BUDGET + 2) * GROUP - 1}


def unfused(rows: Counter) -> Counter:
    """``rows`` with each QK_PV row counted as the QK and PV rows it fuses."""
    rows = rows.copy()
    for row in [row for row in rows if row[0] == indexed_half.QK_PV]:
        count = rows.pop(row)
        rows[indexed_half.QK, *row[1:]] += count
        rows[indexed_half.PV, *row[1:]] += count
    return rows


def indexed_label(kind: str, max_len: int, row: tuple[int, ...]) -> str:
    """``row`` named in both regimes if a packed front row decodes it to different rows."""
    dense, sparse = (half_spec(kind, max_len, pos).label(row) for pos in INDEXED_REGIMES.values())
    return dense if dense == sparse else f"{dense} (sparse: {sparse})"


def qwen4_label(kind: str, max_len: int, row: tuple[int, ...]) -> str:
    if kind.startswith("indexed"):
        return indexed_label(kind, max_len, row)
    return half_spec(kind, max_len).label(row)


@cache
def qwen4_reference(kind: str, max_len: int) -> tuple[dict, int, Counter, str | None]:
    """The rank of each row of the one-CTA table, the rank of an indexed table's first scoring
    row, its rows, and why it cannot rank the rows of other grids, or None."""
    (reference,) = qwen4_launch(kind, max_len).lists(1)
    reference = list(map(tuple, reference))
    rank = {row: (i,) for i, row in enumerate(reference)}
    if not kind.startswith("indexed"):
        return rank, len(reference), Counter(reference), None
    front = max(i for i, row in enumerate(reference) if row[0] in INDEXED_FRONT)
    scoring = min(i for i, row in enumerate(reference) if row[0] in INDEXED_SCORING)
    error = None
    if front > scoring:
        late, early = (indexed_label(kind, max_len, reference[i]) for i in (front, scoring))
        error = f"the one-CTA table runs the front row {late} after {early}"
    return rank, scoring, Counter(reference), error


# The rows of a coupled KV head's cohort, and its standalone QK rows (``qwen4_order_error``).
COHORT_CODES = {indexed_half.QK, indexed_half.QK_PV, indexed_half.SOFTMAX}


def qwen4_order_error(kind: str, max_len: int, lists: list[list[list[int]]]) -> str | None:
    """Why the dealt Qwen4 ``lists`` break the order that carries the one-CTA table's replays to
    every grid and position, or None.

    The one-CTA table is the reference. The grid must run the reference's rows, each as often,
    each CTA in increasing stage: a row's stage is its rank in the reference. In an indexed
    table a QK_PV row runs its QK and its PV row, and a packed row has one rank, whichever row
    it decodes to. The reference's front rows (projections, appends and selection) must rank
    below its scoring rows, so that each KV head's QK rows follow its APPEND whichever split
    holds the newest row, and the selection they wait for when sparse. A KV head with a QK_PV
    row is coupled: its QK_PV and SOFTMAX rows form its cohort, one stage just above the head's
    standalone QK rows (a head may fuse only some of its chunks), above the reference's front
    and first scoring row and below its later rows. The standalone QK rows keep their order
    by rank below the cohort, so a CTA may run several before a cohort row, and the head's
    standalone PV rows keep their ranks, above every cohort. A CTA runs at most one row of
    each cohort."""
    rank, scoring, reference, error = qwen4_reference(kind, max_len)
    if error:
        return error
    tables = [list(map(tuple, rows)) for rows in lists]
    found = Counter(chain.from_iterable(tables))
    indexed = kind.startswith("indexed")
    if indexed:
        found = unfused(found)
    if (row := miscounted(found, reference)) is not None:
        label = qwen4_label(kind, max_len, row)
        return f"the grid runs {label} {found[row]} times, the one-CTA table {reference[row]}"
    cohorts = {row[2] for rows in tables for row in rows if row[0] == indexed_half.QK_PV}

    def stage(row: tuple[int, ...]) -> tuple[int, ...]:
        code, a, b = row
        head = a // GQA if code == indexed_half.SOFTMAX else b
        if code in COHORT_CODES and head in cohorts:
            if code == indexed_half.QK:
                return (scoring, head, False, *rank[row])
            return (scoring, head, True)
        return rank[row]

    for cta, rows in enumerate(tables):
        stages = list(map(stage if cohorts else rank.__getitem__, rows))
        late = list(map(le, stages[1:], stages))  # whether each row's stage is not above the last
        if True in late:
            i = late.index(True) + 1
            labels = [qwen4_label(kind, max_len, rows[j]) for j in (i, i - 1)]
            return f"CTA {cta} runs {labels[0]} after {labels[1]}"
    return None


def gather_error(spec: HalfSpec, lists: list[list[list[int]]]) -> str | None:
    """Why a CTA of the Qwen4 table ``lists`` reads a run's input before gathering it, or gathers
    ``up_x`` again under its readers, or None. A CTA gathers at the rows
    ``qwen4_liveness.gathers`` names. In each half its first row of each run must gather: UP
    rows (into ``up_x``) and a GDN half's PROJ rows (into ``xs``). A GDN half's STATE and OUT
    rows leave other vectors in ``xs`` (``GdnRows.compute_body``), so a PROJ row after them
    starts another run. UP stores ``up_x`` with no barrier first (``HalfKernel.mixer_compute``),
    so no later UP row may gather; a PROJ row joins the compute warps before it does
    (``HalfKernel.gather_row``)."""
    grid, op = len(lists), spec.op
    codes = {row[0] for rows in lists for row in rows}
    slots = {code: slot for code in codes if (slot := gather_slot(op, (code, 0, 0)))}
    clobbers = {  # a GDN half's codes that overwrite its xs run's input
        code: (half, "xs")
        for code in codes
        for half, base in [divmod(code, common.HALF_STRIDE)]
        if base in (gdn_half.STATE, gdn_half.OUT)
        and issubclass(op.half_kinds[half], gdn_half.GdnRows)
    }
    for cta, rows in enumerate(lists):
        started = set()  # the runs the CTA has entered
        for row in rows:
            if row[0] in clobbers:
                started.discard(clobbers[row[0]])
            if (slot := slots.get(row[0])) is None:
                continue
            run, gathered = (row[0] // common.HALF_STRIDE, slot), gathers(op, row, grid)
            if run not in started:
                started.add(run)
                if not gathered:
                    return f"CTA {cta} reads {slot} unset at {spec.label(row)}, its first of a run"
            elif gathered and slot == "up_x":
                return f"CTA {cta} gathers up_x again at {spec.label(row)}"
    return None


QWEN4_ORDER_CASES = [
    *[(kind, 4096) for kind in ("mlp", "gdn", "gdn-visit")],
    *[(kind, max_len) for kind in ("indexed", "indexed-visit") for max_len in INDEXED_CAPACITIES],
]
# The FP8 experts of each kind, whose tables the row-order test asserts equal to BF16's on the
# replays' grids (every grid with LIVENESS_GRIDS=all), so that BF16's order checks cover them.
QWEN4_FP8 = {"mlp": ("w8a16", "w8a8"), "gdn-visit": ("w8a8",), "indexed-visit": ("w8a8",)}


@pytest.mark.parametrize(("kind", "max_len"), QWEN4_ORDER_CASES)
def test_qwen4_tables_keep_their_row_order_on_every_grid(kind, max_len):
    """The one-CTA table writes each output column once, against the model's width. On every
    grid through 152, each CTA of the dealt table gathers its GEMV inputs before reading them
    (``gather_error``), and the table passes ``qwen4_order_error``: an indexed table at
    capacities on both sides of each change of the front and of the cohort size, and the MLP
    and GDN tables. FP8 experts deal the BF16 table on the replays' grids (``QWEN4_FP8``).

    A plain table's rows wait for rows of lower rank in the one-CTA table, which drains in the
    replays: on one CTA a row's waits are met by the rows before it. The waits other grids add
    are first rows of a run gathering (``gathers``) and a visit's second half polling the
    residual, each for every word of an earlier run, which the one-CTA table's first row of
    the run waits for too. A grid that deals each CTA its rows in increasing rank therefore
    drains: the CTA holding the lowest unfinished row finds its producers finished.

    In an indexed table the position decides which row a packed front row runs (dense up to the
    workspace's budget of complete groups, ``itree_budget``, sparse past it), which selection tiles
    run and which rows wait for the newest row's APPEND and for the selection. At every position
    each row waits for rows of lower stages or of its own cohort: the one-CTA table, which runs
    every stage in order, drains at each regime's positions (the selection-regime replays; past
    ``PACKED_GROUPS``, the one-CTA visit runs this table, then the MLP half's), its front precedes
    its scoring rows, and a cohort's rows wait only for each other, for the front and for their
    head's standalone QK rows. Every grid runs the same rows, so the same output columns. So the
    CTA running the lowest unfinished stage finds its producers finished, or that stage is a cohort
    whose rows all run, each on its own CTA, and drain as the newest-row replays sample."""
    launched = qwen4_launch(kind, max_len)
    (reference,) = launched.lists(1)
    if kind == "indexed" and max_len // GROUP > PACKED_GROUPS:
        (visit,) = qwen4_launch("indexed-visit", max_len).lists(1)
        (mlp,) = qwen4_launch("mlp").lists(1)
        halves = reference + [[common.HALF_STRIDE + code, a, b] for code, a, b in mlp]
        if visit != halves:
            pytest.fail("the one-CTA visit does not run this table, then the MLP half's")
    spec = half_spec(kind, max_len, busiest_position(max_len) if launched.epoch_flags else None)
    output = {"h_out": range(STREAMS * launched.op.hidden)}
    assert_publishes(published(spec.programs([reference])), output, QWEN4_SPEC)
    fp8 = {experts: qwen4_launch(kind, max_len, experts) for experts in QWEN4_FP8.get(kind, ())}
    for ctas in ALL_GRIDS:
        table = launched.build(launched.op, ctas)
        if ctas in QWEN4_GRIDS:
            tables = {experts: other.build(other.op, ctas) for experts, other in fp8.items()}
            if error := format_error(table, tables):
                pytest.fail(f"{ctas} CTAs: {error}", pytrace=False)
        lists = dealt(table, ctas)
        if error := gather_error(spec, lists):
            pytest.fail(f"{ctas} CTAs: {error}", pytrace=False)
        if error := qwen4_order_error(kind, max_len, lists):
            proof = "this table needs another proof or a replay at every position"
            pytest.fail(f"{ctas} CTAs: {error}; {proof}", pytrace=False)


def row_dependencies(programs: list[Program]) -> tuple[dict, dict, dict]:
    """Which row publishes each word of ``programs``, the words each row waits for besides its
    own ring stages, and room for ``upstream`` to keep what it found."""
    made, needs = {}, defaultdict(set)
    for program in programs:
        for step in program.steps[program.steps[0].row == "prologue" :]:
            for phase in step.phases:
                needs[step.row] |= {word for word in phase.needs if word[0] != "ring"}
                made |= dict.fromkeys(phase.gives, step.row)
    return made, needs, {}


def upstream(dependencies: tuple[dict, dict, dict], row: tuple[int, ...]) -> set:
    """The rows whose words ``row`` waits for, directly or through other rows."""
    made, needs, found = dependencies
    key = frozenset(needs[row])
    if key not in found:
        rows, todo = set(), [row]
        while todo:
            for word in needs[todo.pop()]:
                if (producer := made.get(word)) is not None and producer not in rows:
                    rows.add(producer)
                    todo.append(producer)
        found[key] = rows
    return found[key]


# Dense up to 512 complete groups, sparse past them; a front row whose regimes differ is packed.
INDEXED_SPEC_CAPACITY = 8192


def indexed_regimes(lists: list[list[list[int]]]) -> tuple[tuple[HalfSpec, ...], list]:
    """The dense spec (position 0) and the sparse one (the busiest position) of the indexed
    spec tests, and the ``row_dependencies`` of ``lists`` in each."""
    max_len = INDEXED_SPEC_CAPACITY
    specs = half_spec("indexed", max_len, 0), half_spec("indexed", max_len, max_len - 2)
    return specs, [row_dependencies(spec.programs(lists)) for spec in specs]


def test_packed_front_rows_out_of_order_deadlock_in_one_regime():
    """Spec test: swapping two packed rows of a CTA (148 CTAs, capacity 8192) keeps the row
    multiset and the opcodes. Sparse, they decode to independent rows and the table drains;
    dense, to a row ahead of one it waits for. The order check rejects the swap whatever the
    replayed position."""
    lists = [rows.copy() for rows in qwen4_launch("indexed", INDEXED_SPEC_CAPACITY).lists(148)]
    (dense, sparse), (waits, sparse_waits) = indexed_regimes(lists)
    made, needs, _ = waits
    swaps = (
        (cta, i, j)
        for cta, rows in enumerate(lists)
        for i, j in combinations(range(len(rows)), 2)
        if rows[i][0] == rows[j][0] == indexed_half.CONDITIONAL_FRONT
        and tuple(rows[i]) in {made.get(word) for word in needs[tuple(rows[j])]}
        and tuple(rows[i]) not in upstream(sparse_waits, tuple(rows[j]))
    )
    cta, i, j = first(swaps, "packed row of a CTA waiting, dense only, for its later packed row")
    rows = lists[cta]
    rows[i], rows[j] = rows[j], rows[i]
    assert_drains(sparse.programs(lists), QWEN4_SPEC)
    report = check(dense.programs(lists))
    blocked = first((b for b in report.stuck if b.program.cta == cta), f"stall on CTA {cta}")
    assert blocked.program.steps[blocked.step].row == tuple(rows[i])
    assert [step.row for step in blocked.owed_by()] == [tuple(rows[j])]
    error = qwen4_order_error("indexed", INDEXED_SPEC_CAPACITY, lists)
    assert error is not None and error.startswith(f"CTA {cta} "), error


@pytest.mark.parametrize(
    "own", [False, True], ids=["moved-to-another-cta", "moved-within-its-cta"]
)
def test_gate_row_ahead_of_front_rows_deadlocks_in_one_regime(own):
    """Spec test: a GATE row moved to just before a CTA's last packed front row (148 CTAs,
    capacity 8192), from another CTA or from later on the same one. Sparse, the table drains.
    Dense, the GATE waits for a QK_PV row that waits, directly or not, for what that front
    row publishes: the order check covers every row a CTA runs."""
    lists = [rows.copy() for rows in qwen4_launch("indexed", INDEXED_SPEC_CAPACITY).lists(148)]
    (dense, sparse), (waits, sparse_waits) = indexed_regimes(lists)

    def moves():
        """``(gate's CTA, gate's row, target CTA, target row)`` of every such move."""
        gates = [
            (cta, i)
            for cta, rows in enumerate(lists)
            for i, row in enumerate(rows)
            if row[0] == indexed_half.GATE
        ]
        for target, rows in enumerate(lists):
            packed = [i for i, row in enumerate(rows) if row[0] == indexed_half.CONDITIONAL_FRONT]
            if not packed:
                continue
            for source, g in gates:
                if (source == target) != own or (own and g < packed[-1]):
                    continue
                gate = tuple(lists[source][g])
                behind = {tuple(row) for row in rows[packed[-1] :]} - {gate}
                if tuple(rows[packed[-1]]) in upstream(waits, gate) and not (
                    behind & upstream(sparse_waits, gate)
                ):
                    yield source, g, target, packed[-1]

    source, g, target, front = first(moves(), "GATE row waiting, dense only, for a front row")
    gate = lists[source].pop(g)
    lists[target].insert(front, gate)
    assert_drains(sparse.programs(lists), QWEN4_SPEC)
    report = check(dense.programs(lists))
    assert (target, tuple(gate)) in {
        (b.program.cta, b.program.steps[b.step].row) for b in report.stuck
    }
    error = qwen4_order_error("indexed", INDEXED_SPEC_CAPACITY, lists)
    assert error is not None and error.startswith(f"CTA {target} "), error


@pytest.mark.parametrize("ordered", [True, False], ids=["behind", "ahead"])
def test_softmax_row_of_an_uncoupled_head_keeps_its_rank(ordered):
    """Spec test: at capacity 32 on 9 CTAs, KV head 1's QK_PV row split into its QK and PV rows
    beside head 0's cohort, and one of head 1's SOFTMAX rows moved to their CTA. That row is
    not a cohort row: dealt behind the QK row it waits for, it drains; ahead, it deadlocks."""
    max_len = 32
    assert math.ceil(max_len / indexed_half.QK_CHUNK) + GQA == 9  # one cohort a head
    lists = [rows.copy() for rows in qwen4_launch("indexed", max_len).lists(9)]
    coupled, softmax = [indexed_half.QK_PV, 0, 1], [indexed_half.SOFTMAX, GQA, 0]
    qk, pv = [indexed_half.QK, 0, 1], [indexed_half.PV, 0, 1]
    (cta,) = [c for c, rows in enumerate(lists) if coupled in rows]
    for rows in lists:
        if softmax in rows:
            rows.remove(softmax)
    rows = lists[cta]
    i = rows.index(coupled)
    rows[i : i + 1] = [qk, softmax, pv] if ordered else [softmax, qk, pv]
    error = qwen4_order_error("indexed", max_len, lists)
    report = check(half_spec("indexed", max_len, max_len - 1).programs(lists))
    if ordered:
        assert error is None, error
        assert report.clean, str(report)
    else:
        assert error is not None and error.startswith(f"CTA {cta} "), error
        assert (cta, tuple(softmax)) in {
            (b.program.cta, b.program.steps[b.step].row) for b in report.stuck
        }


@pytest.mark.parametrize("ordered", [True, False], ids=["around-the-cohorts", "after-them"])
def test_standalone_chunk_of_a_coupled_head_keeps_out_of_its_cohort(ordered):
    """Spec test: at capacity 44 on 11 CTAs, KV head 0's second QK_PV row split into its QK and
    PV rows on CTA 4, which runs SOFTMAX rows of both heads' cohorts. Head 0 stays coupled
    through its first chunk, and its SOFTMAX rows wait for both chunks' QK rows. Dealt ahead of
    the cohorts, with the PV row behind them, it drains; behind them, CTA 4's SOFTMAX row of
    head 0 waits at the first row of the last chunk for its own later QK row."""
    max_len, ctas, cta, pos = 44, 11, 4, 32
    assert math.ceil(max_len / indexed_half.QK_CHUNK) + GQA == 10  # one cohort a head
    lists = [rows.copy() for rows in qwen4_launch("indexed", max_len).lists(ctas)]
    fused, qk, pv = (
        [code, 1, 0] for code in (indexed_half.QK_PV, indexed_half.QK, indexed_half.PV)
    )
    for rows in lists:
        if fused in rows:
            rows.remove(fused)
    rows = lists[cta]
    cohorts = [i for i, row in enumerate(rows) if row[0] == indexed_half.SOFTMAX]
    softmax = rows[cohorts[0]]
    assert softmax[1] // GQA == 0 and len(cohorts) == KV_HEADS, rows
    if ordered:
        rows[cohorts[-1] + 1 : cohorts[-1] + 1] = [pv]
        rows[cohorts[0] : cohorts[0]] = [qk]
    else:
        rows[cohorts[-1] + 1 : cohorts[-1] + 1] = [qk, pv]
    error = qwen4_order_error("indexed", max_len, lists)
    report = check(half_spec("indexed", max_len, pos).programs(lists))
    if ordered:
        assert error is None, error
        assert report.clean, str(report)
    else:
        assert error is not None and error.startswith(f"CTA {cta} "), error
        assert (cta, tuple(softmax)) in {
            (b.program.cta, b.program.steps[b.step].row) for b in report.stuck
        }


def test_standalone_chunks_of_a_coupled_head_may_share_a_cta():
    """Spec test: at capacity 96 on 11 CTAs, KV head 0's QK_PV rows of chunks 1 and 2 split into
    their QK and PV rows on a CTA that runs a SOFTMAX row of head 0's cohort, both QK rows ahead
    of its cohort rows in rank order and both PV rows behind them. Head 0 stays coupled through
    chunk 0. The table drains wherever the chunks are live and passes the order check."""
    max_len, ctas = 96, 11
    assert math.ceil(max_len / indexed_half.QK_CHUNK) + GQA == ctas  # one cohort a head
    split = [[indexed_half.QK_PV, chunk, 0] for chunk in (1, 2)]
    lists = [
        [row for row in rows if row not in split]
        for rows in qwen4_launch("indexed", max_len).lists(ctas)
    ]
    cta, rows = first(
        (
            (cta, rows)
            for cta, rows in enumerate(lists)
            if any(row[0] == indexed_half.SOFTMAX and row[1] // GQA == 0 for row in rows)
        ),
        "CTA running a SOFTMAX row of KV head 0",
    )
    softmax = [i for i, row in enumerate(rows) if row[0] == indexed_half.SOFTMAX]
    rows[softmax[-1] + 1 : softmax[-1] + 1] = [[indexed_half.PV, chunk, 0] for chunk in (1, 2)]
    rows[softmax[0] : softmax[0]] = [[indexed_half.QK, chunk, 0] for chunk in (1, 2)]
    error = qwen4_order_error("indexed", max_len, lists)
    assert error is None, error
    for pos in (2 * indexed_half.QK_CHUNK, max_len - 1):
        programs = half_spec("indexed", max_len, pos).programs(lists)
        assert_drains(programs, QWEN4_SPEC, f"CTA {cta}, position {pos}: ")


def test_a_table_without_the_reference_rows_fails_the_order_check():
    assert qwen4_order_error("indexed", 8192, [[] for _ in range(148)]) is not None


def test_pv_release_without_its_join_is_reported():
    """Spec test: a standalone PV row's ``ready`` without its compute barrier (2 CTAs, too few for
    a QK/PV cohort; capacity 8192): one thread releases ``F_PV`` before the other warps'
    ``ipartial`` writes are joined, so GATE's reads of them are unordered (``Phase.releases``)."""
    max_len = INDEXED_SPEC_CAPACITY
    spec = half_spec("indexed", max_len, max_len - 2)
    programs = spec.programs(qwen4_launch("indexed", max_len).lists(2))
    assert check(programs).clean

    def unjoined(step: Step) -> Step:
        if step.row[0] != indexed_half.PV:
            return step
        *body, release = step.phases
        assert release.releases and release.joins
        return replace(step, phases=(*body, replace(release, joins=False)))

    loosened = [replace(p, steps=tuple(map(unjoined, p.steps))) for p in programs]
    assert loosened != programs
    report = check(loosened)
    assert not report.stuck and report.races
    for race in report.races:
        assert isinstance(race, Unordered) and race.cell[0] == "ipartial", str(race)
        assert "PV(" in race.writer and "GATE(" in race.accessor, str(race)


def test_a_plain_qwen4_table_out_of_order_fails_the_order_check():
    """Spec test: the MLP table on 100 CTAs with a CTA's first two rows swapped, or with a row
    dropped, fails ``qwen4_order_error``, which carries the one-CTA replays to the grid."""
    shipped = qwen4_launch("mlp").lists(100)
    assert qwen4_order_error("mlp", 4096, shipped) is None
    swapped = [rows.copy() for rows in shipped]
    swapped[0][:2] = swapped[0][1::-1]
    error = qwen4_order_error("mlp", 4096, swapped)
    assert error is not None and error.startswith("CTA 0 runs "), error
    dropped = [rows[1:] if cta == 0 else rows for cta, rows in enumerate(shipped)]
    error = qwen4_order_error("mlp", 4096, dropped)
    assert error is not None and error.startswith("the grid runs "), error


def test_append_reads_its_projections_whatever_flags_it_waits_for():
    """Spec test: KV head 0's APPEND made to wait for its K rows' flags only (148 CTAs, capacity
    1048576, whose front is not packed) still reads its V rows (``qwen4_liveness.append_reads``),
    so the race check finds the PROJ rows writing them unordered with it."""
    max_len = 1048576
    spec = half_spec("indexed", max_len, busiest_position(max_len))
    programs = spec.programs(qwen4_launch("indexed", max_len).lists(148))
    first_v = indexed_half.PROJ_OFFSETS[2] // ROWS
    v_flags = qwen4_liveness.words("iflags", first_v, first_v + qwen4_liveness.ATTN_DIM // ROWS)

    def k_only(step: Step) -> Step:
        if step.row != (indexed_half.APPEND, HEADS, 0):
            return step
        phase, *rest = step.phases
        assert v_flags <= phase.needs
        return replace(step, phases=(replace(phase, needs=phase.needs - v_flags), *rest))

    loosened = [replace(p, steps=tuple(map(k_only, p.steps))) for p in programs]
    assert loosened != programs
    report = check(loosened)
    assert not report.stuck and report.races
    for race in report.races:
        assert isinstance(race, Unordered) and race.cell[0] == "irows", str(race)
        assert "APPEND(" in race.accessor and "PROJ(" in race.writer, str(race)


@pytest.mark.parametrize("ctas", [1, 152])
@pytest.mark.parametrize(
    ("kind", "max_len", "experts"),
    [
        ("mlp", 4096, "bf16"),
        ("mlp", 4096, "w8a8"),
        ("gdn", 4096, "bf16"),
        ("gdn-visit", 4096, "bf16"),
        ("indexed", 8192, "bf16"),
        ("indexed", 131072, "bf16"),
        ("indexed-visit", 1048576, "bf16"),
    ],
)
def test_qwen4_spec_publishes_every_kernel_word_once(kind, max_len, experts, ctas):
    """Ties the spec to the kernel's buffers by index: every word of the tagged scratch, every
    output column and, for an indexed body, every epoch flag."""
    launched = qwen4_launch(kind, max_len, experts)
    indexed = bool(launched.epoch_flags)
    pos = busiest_position(max_len) if indexed else None
    spec = half_spec(kind, max_len, pos, experts)
    sizes = dict(launched.op.scratch_shapes) | {"h_out": STREAMS * launched.op.hidden}
    live = {name: range(size) for name, size in sizes.items()}
    if indexed:
        inodes, istripes, iflags = (flags.numel() for flags in launched.epoch_flags)
        # Node 0 is unused and the root releases iflags[F_SELECT]; up to 2048 groups have no tree.
        nodes = range(2, inodes) if max_len // GROUP > 2048 else range(0)
        live |= {"iflags": range(iflags), "istripes": range(istripes), "inodes": nodes}
    words = published(spec.programs(launched.lists(ctas)))
    assert_publishes(words, live, QWEN4_SPEC)


@pytest.mark.parametrize("ctas", [1, 7, 32, 63, 64, 152])
def test_router_select_in_first_tile_deadlocks_small_grids(monkeypatch, ctas):
    """Spec test of the MLP router deadlock: with the select in tile 0 instead of the last
    tile (``qwen4_liveness.select_tile``), a CTA that holds tile 0 and a later router tile
    waits for logits its own later row publishes. 64 router tiles: 64 CTAs hold one each."""
    monkeypatch.setattr(qwen4_liveness, "select_tile", lambda op: 0)
    launched = qwen4_launch("mlp")
    assert launched.op.router_tiles == 64
    report = check(HalfSpec(launched.op).programs(launched.lists(ctas)))
    if ctas >= 64:
        assert report.clean, str(report)
        return
    selecting = [
        blocked
        for blocked in report.stuck
        if blocked.program.steps[blocked.step].row == (mlp_half.ROUTER, 0, 0)
    ]
    assert len(selecting) == 1
    assert {name for name, _ in selecting[0].missing} == {"router_logits"}
    owed = selecting[0].owed_by()
    assert owed and all(step.row[0] == mlp_half.ROUTER for step in owed)
    assert "runs after" in report.wait_cycle


@pytest.mark.parametrize("ctas", [1, 2, 3, 4, 152])
def test_scale_rows_sharing_a_reduction_column_race(monkeypatch, ctas):
    """Spec test of the one-CTA SCALE race: with every SCALE row's partials in ``hc_red`` column
    0 instead of a column each (``qwen4_liveness.scale_column``), a CTA that owns two SCALE rows
    rewrites the column its first row's threads may still be summing. Four SCALE rows: grids
    of four or more CTAs deal each to its own CTA."""
    monkeypatch.setattr(qwen4_liveness, "scale_column", lambda tile: 0)
    launched = qwen4_launch("mlp")
    report = check(HalfSpec(launched.op).programs(launched.lists(ctas)))
    assert not report.stuck and not report.republished
    if ctas >= 4:
        assert report.clean, str(report)
        return
    assert report.races
    for race in report.races:
        assert isinstance(race, SlotRace) and race.kind == "rewrite", str(race)
        assert race.slot == ("hc_red", 0)
        assert race.held[0] == race.expected[0] == "scale" and race.held != race.expected
        assert "SCALE(" in race.writer and "SCALE(" in race.reader


@pytest.mark.parametrize("released", [indexed_half.QK, indexed_half.SOFTMAX])
def test_scale_row_reuses_the_reduction_column_after_a_flag_release(released):
    """QK and SOFTMAX read ``hc_red`` column 0 last, then join the compute warps to release
    their flag (``common.signal_flag``), so a SCALE row right after them may overwrite it."""
    max_len = 32
    (rows,) = qwen4_launch("indexed", max_len).lists(1)
    scale = rows.pop(rows.index([common.SCALE, 0, 0]))
    rows.insert(rows.index([released, 0, 0]) + 1, scale)
    assert_drains(half_spec("indexed", max_len, 0).programs([rows]), QWEN4_SPEC)


def test_mlp_gateup_tile_cannot_spill_into_the_next_slot():
    spec = half_spec("mlp")
    # Physically the first tile of slot 1, but the load warp would fetch slot 0's weights.
    row = [mlp_half.GATEUP, 2 * spec.op.width // ROWS, 0]
    with pytest.raises(ValueError, match="GATEUP"):
        spec.programs([[row]])


@pytest.mark.parametrize(
    ("experts", "waits"),
    [
        ("bf16", {"load": {"expert_ids"}, "compute": {"ring"}}),
        ("w8a16", {"compute": {"expert_ids"}}),
        ("w8a8", {"load": {"expert_ids"}, "compute": {"expert_ids"}}),
    ],
)
def test_routed_row_ahead_of_routing_waits_in_the_roles_that_poll_routing(experts, waits):
    """Spec test: a routed GATEUP dealt ahead of the ROUTER rows waits for routing its own CTA
    publishes later. The load warp polls ``expert_ids`` before streaming BF16 or W8A8 weights,
    and BF16 compute warps wait for them; FP8 compute warps poll it before anything else."""
    (rows,) = qwen4_launch("mlp", experts=experts).lists(1)
    router = rows.index([mlp_half.ROUTER, 0, 0])
    routed = rows.index([mlp_half.GATEUP, 0, 0])
    moved = [[*rows[:router], rows[routed], *rows[router:routed], *rows[routed + 1 :]]]
    report = check(half_spec("mlp", experts=experts).programs(moved))
    assert {b.program.role: {word[0] for word in b.missing} for b in report.stuck} == waits


def test_newest_split_ahead_of_its_key_append_deadlocks():
    """Spec test of the newest-row dependency: QK split 1 dealt ahead of its KV head's APPEND
    waits for a flag its own CTA releases later, but only while split 1 holds the row the
    launch appends."""
    max_len = 1048576
    (rows,) = qwen4_launch("indexed", max_len).lists(1)
    append = rows.index([indexed_half.APPEND, HEADS, 0])
    qk = rows.index([indexed_half.QK, 1, 0])
    assert append < qk
    moved = [[*rows[:append], rows[qk], *rows[append:qk], *rows[qk + 1 :]]]
    chunk = indexed_half.QK_CHUNK
    for pos in (chunk - 1, 2 * chunk):  # split 1 is dead, or split 2 holds the newest row
        assert_drains(
            half_spec("indexed", max_len, pos).programs(moved), QWEN4_SPEC, f"position {pos}: "
        )
    report = check(half_spec("indexed", max_len, chunk).programs(moved))
    (blocked,) = report.stuck
    assert blocked.program.steps[blocked.step].row == (indexed_half.QK, 1, 0)
    assert blocked.missing == {("iflags", indexed_half.F_APPEND + HEADS)}
    assert [step.row for step in blocked.owed_by()] == [(indexed_half.APPEND, HEADS, 0)]


# -------------------------------------------------------------------------------- Inkling

LAYER_KINDS = {  # (full, messages)
    "sliding": (False, False),
    "sliding-gated": (False, True),
    "full": (True, False),
    "full-gated": (True, True),
}
LAYERS = pytest.mark.parametrize(
    ("full", "messages"), list(LAYER_KINDS.values()), ids=list(LAYER_KINDS)
)
CONTEXT = 4096


@cache
def inkling_kernel(full, messages, tokens=1, experts="nvfp4", native=False):
    """The visit kernel the decoder builds; ``native``: with the static tcgen05 expert schedule."""
    activations = "nvfp4" if experts == "bf16" else experts
    op = inkling_megakernel.visit_kernel_for(
        INKLING, full, messages, experts, activations, tokens=tokens, tcgen05=native
    )
    assert isinstance(op, InklingMultiTcVisitKernel) == native  # no fallback to warp-MMA
    return op


@lru_cache(maxsize=64)
def inkling_lists(op, ctas: int) -> list[list[list[int]]]:
    return dealt(inkling_megakernel.build_visit_table(op, ctas), ctas)


@cache
def cache_depths(op) -> list[int]:
    """One position per pattern of live attention splits, the only run-time value that changes
    a one-token visit's waits."""
    return positions(op, CONTEXT)


def reference_position(op) -> int:
    """The position the replays use on most grids, at which every attention split is live: for
    one token the deepest cache depth, at which every split reads cache blocks; for a block
    ``BLOCK_POS``, at which every split before the last reads them and the last owns the new
    keys."""
    if op.tokens == 1:
        pos = cache_depths(op)[-1]
        blocks = [split_blocks(op, pos, split) for split in range(op.splits)]
        live = sum(blk0 < blk1 for blk0, blk1, _ in blocks)
    else:
        pos = BLOCK_POS
        live = attention_splits(op, pos)[1] + 1
    assert live == op.splits, f"{live} of {op.splits} attention splits live at position {pos}"
    return pos


def test_one_token_attention_split_cannot_alias_the_next_head():
    op = inkling_kernel(False, False)
    # At position 0 both items publish empty partials: flat indices alone cannot tell
    # (head 0, splits + 1) from (head 1, split 1).
    with pytest.raises(ValueError, match="ATTN"):
        visit_programs(op, [[[attn_half.ATTN, 0, op.splits + 1]]], pos=0)


@pytest.mark.parametrize("ctas", INKLING_VISIT_GRIDS)
@LAYERS
def test_inkling_visit_table_drains(full, messages, ctas):
    op = inkling_kernel(full, messages)
    assert_drains(
        visit_programs(op, inkling_lists(op, ctas), pos=reference_position(op)), INKLING_SPEC
    )


@pytest.mark.parametrize("ctas", [1, 152])
@LAYERS
def test_inkling_visit_table_drains_at_every_cache_depth(full, messages, ctas):
    op = inkling_kernel(full, messages)
    lists = inkling_lists(op, ctas)
    for pos in {*cache_depths(op), 1024, 1088, CONTEXT - 1}:
        assert_drains(visit_programs(op, lists, pos=pos), INKLING_SPEC, f"position {pos}: ")


def test_quantizer_reading_an_unjoined_mlp_gather_is_reported():
    """Spec test: the MLP gather's closing barrier dropped before an NVFP4 GATEUP row (152 CTAs,
    a gated full layer). The quantizer reads X[0] before its ``cta_max`` join, so the gather's
    stores reach it unjoined (``inkling_liveness.gateup_row``)."""
    op = inkling_kernel(True, True)
    programs = visit_programs(op, inkling_lists(op, 152), pos=reference_position(op))
    gather = Phase(
        needs=gated_streams(op, MLP_GATE, 1), stores={("X", 0): "MLP input"}, joins=True
    )

    def elide(step: Step) -> Step:
        phases = list(step.phases)
        if gather in phases and step.row[0] == inkling_mlp_half.GATEUP:
            at = phases.index(gather)
            assert phases[at + 1] == BARRIER
            del phases[at + 1]
        return replace(step, phases=tuple(phases))

    elided = [replace(p, steps=tuple(map(elide, p.steps))) for p in programs]
    assert elided != programs
    report = check(elided)
    assert not report.stuck and report.races
    for race in report.races:
        assert isinstance(race, SlotRace) and race.kind == "unjoined", str(race)
        assert race.slot == ("X", 0) and "GATEUP(" in race.reader, str(race)


@pytest.mark.parametrize("ctas", INKLING_MXFP8_GRIDS)
@LAYERS
def test_inkling_mxfp8_visit_table_drains(full, messages, ctas):
    op = inkling_kernel(full, messages, 1, "mxfp8")
    assert_drains(
        visit_programs(op, inkling_lists(op, ctas), pos=reference_position(op)), INKLING_SPEC
    )


@pytest.mark.parametrize("ctas", [1, 152])
@LAYERS
def test_inkling_spec_publishes_every_tagged_scratch_unit_once(full, messages, ctas):
    """Ties the spec to the kernel's tagged buffers, in the units a row publishes together."""
    op = inkling_kernel(full, messages)
    live = {}
    for name, size in op.scratch_shapes.items():
        assert name in UNIT, f"inkling_liveness.UNIT has no unit for scratch buffer {name}"
        assert size % UNIT[name] == 0, f"{name} holds {size} words, not whole units"
        live[name] = range(size // UNIT[name])
    words = published(visit_programs(op, inkling_lists(op, ctas), pos=reference_position(op)))
    assert_publishes(words, live, INKLING_SPEC)


# (tokens, expert format, native tcgen05 experts). The selector uses warp-MMA for BF16,
# for ineligible quantized weights or without tcgen05. Eligible quantized visits use native
# experts; only T=8 NVFP4 assigns work dynamically instead of dealing a static table.
BLOCK_KERNELS = [
    (tokens, experts, native)
    for tokens in (2, 4, 8)
    for experts in ("bf16", "nvfp4", "mxfp8")
    for native in (False, True)
    if not native or (experts != "bf16" and (tokens, experts) != (8, "nvfp4"))
]
# A warp-MMA table does not depend on the experts' format (asserted on ``INKLING_GRIDS`` by the
# stage-order test), nor do its waits (``inkling_block_liveness``).
BLOCK_TABLES = [kernel for kernel in BLOCK_KERNELS if kernel[1] == "nvfp4" or kernel[2]]
STATIC_NVFP4 = [kernel for kernel in BLOCK_TABLES if kernel[1:] == ("nvfp4", True)]
BLOCK_POS = 1100


def block_grids(tokens: int, experts: str, native: bool) -> list[int]:
    """Grids the table builder accepts, not devices that can launch the kernel. In particular,
    GB10 has 48 CTAs but no tcgen05 and its 99-KiB shared-memory budget rules out T=8."""
    op = inkling_kernel(True, True, tokens, experts, native)
    grids = INKLING_GRIDS
    return [ctas for ctas in grids if inkling_megakernel.multi_grid_error(op, ctas) is None]


# Every layer kind on GB10's 48 CTAs, B200's 148 and GB200's 152, or on every grid of the sweep
# with LIVENESS_GRIDS=all. The grids a table accepts do not depend on the layer kind.
DEPLOYED_GRIDS = (48, 148, 152)


@pytest.mark.parametrize(
    ("layer", "tokens", "experts", "native", "ctas"),
    [
        (layer, *kernel, ctas)
        for layer in LAYER_KINDS
        for kernel in BLOCK_TABLES
        for ctas in block_grids(*kernel)
        if EVERY_GRID or ctas in DEPLOYED_GRIDS
    ],
)
def test_inkling_block_table_drains(layer, tokens, experts, native, ctas):
    """On the largest grid, where each ATTN item merges its head in place, the replay also
    publishes each dense scratch and output unit exactly once (``dense_block_buffers``): no
    drain sees a unit published but never read, among them REDUCE's output columns. Its
    sparse words fit their allocations (``assert_sparse_bounds``)."""
    op = inkling_kernel(*LAYER_KINDS[layer], tokens, experts, native)
    programs = block_visit_programs(op, inkling_lists(op, ctas), pos=reference_position(op))
    assert_drains(programs, BLOCK_SPEC)
    if ctas == ALL_GRIDS[-1]:
        words = published(programs)
        assert_publishes(words, dense_block_buffers(op), BLOCK_SPEC)
        assert_sparse_bounds(op, words)


# A CTA's rows of an Inkling table in the order they must run, by stage. A gate's GATEMIX rows
# poll the ``h_part`` its MSGDOWN rows publish; the OPROJ rows of the last o split reduce a
# tile's partials, and so do a one-token visit's DOWN rows of the last slot.
INKLING_STAGES = (
    "attention MSGDOWN",
    "attention GATEMIX",
    "QKV",
    "ATTN",
    "OPROJ",
    "reducing OPROJ",
    "MLP MSGDOWN",
    "MLP GATEMIX",
    "ROUTER",
    "GATEUP",
    "DOWN",
    "reducing DOWN",
    "REDUCE",
)
EXPERT_CODES = (inkling_mlp_half.GATEUP, inkling_mlp_half.DOWN)


def span_marker_error(op, lists: list[list[list[int]]]) -> str | None:
    """Why the expert span markers of the span table ``lists`` do not start every share of the
    expert tiles, or None. Each CTA holds one GATEUP marker and, unless the dynamic queue
    claims its tickets, one DOWN marker. A marker's first tile starts its CTA's share, every
    ``grid``-th tile from it (``TcCtaWalk.expert_tiles``): a static table's GATEUP and DOWN
    markers must start at each tile below the grid once. The dynamic queue claims tickets by
    CTA index instead (``InklingDynamicTcVisitKernel``): its markers below the grid are a
    representation constraint, not a liveness condition."""
    grid, dynamic = len(lists), isinstance(op, InklingDynamicTcVisitKernel)
    gateup, down = inkling_mlp_half.GATEUP, inkling_mlp_half.DOWN
    found, each = Counter(), sorted([gateup] if dynamic else [gateup, down])
    for cta, rows in enumerate(lists):
        mine = [row for row in rows if row[0] in (gateup, down)]
        held = sorted(row[0] for row in mine)
        if held != each:
            return (
                f"CTA {cta} holds {held.count(gateup)} GATEUP and {held.count(down)} DOWN "
                f"markers, not 1 and {int(not dynamic)}"
            )
        found.update(mine)
    if dynamic:
        outside = [row for row in found if not 0 <= row[1] < grid]
        return f"{row_label(OPS, outside[0])} starts outside the grid" if outside else None
    expected = Counter((code, tile, 0) for code in (gateup, down) for tile in range(grid))
    if (row := miscounted(found, expected)) is not None:
        return f"the CTAs hold {row_label(OPS, row)} {found[row]} times, not {expected[row]}"
    return None


def table_keys(table: np.ndarray) -> np.ndarray:
    """A key per row of an instruction table, ordered as the rows' (code, a, b) operands. Raises
    ValueError for a live row with an operand outside [0, 2**20), whose key another row's
    could equal."""
    rows = table.astype(np.int64)
    fields = rows[rows[:, 0] >= 0, :3]
    outside = ((fields < 0) | (fields >= 1 << 20)).any(1)
    if outside.any():
        row = row_label(OPS, fields[outside][0].tolist())
        raise ValueError(f"{row} has an operand outside [0, 2**20)")
    return rows[:, 0] << 40 | rows[:, 1] << 20 | rows[:, 2]


def cta_rows(table: np.ndarray, ctas: int, cta: int) -> list[tuple[int, ...]]:
    """CTA ``cta``'s rows of ``table`` as ``dealt`` takes them, as tuples."""
    return [tuple(row[:-1]) for row in table[cta::ctas].tolist() if row[0] >= 0]


def code_rows(table: np.ndarray, ctas: int, codes: tuple[int, ...]) -> list[list[tuple]]:
    """Each CTA's rows of ``table`` (``dealt``) whose op is one of ``codes``, as tuples."""
    (index,) = np.isin(table[:, 0], codes).nonzero()
    lists = [[] for _ in range(ctas)]
    for cta, row in zip((index % ctas).tolist(), table[index, :-1].tolist(), strict=True):
        lists[cta].append(tuple(row))
    return lists


def owner_error(op, grid: int, rows_of: Callable[[int], list]) -> str | None:
    """Why a CTA of a block table on ``grid`` CTAs, each running ``rows_of(cta)``, never
    publishes a word it owns, or None. CTA 0 of a static table publishes ``union`` at its
    first GATEUP or DOWN row (``CtaWalk.build_union``), which it must run. With message
    gates, each owner of ATTN_GATHER flags gathers them before its first row past the message
    items, which must be an attention row; each owner of an MLP_GATHER flag before its first
    expert-half row (``gather_kind``); the last CTAs publish MLP_PROLOGUE at their first MLP
    row (``mlp_prologue_token``)."""
    if not isinstance(op, InklingDynamicTcVisitKernel) and not any(
        row[0] in EXPERT_CODES for row in rows_of(0)
    ):
        return "CTA 0 runs no GATEUP or DOWN row, so it never publishes the union"
    if not op.messages:
        return None
    owners = {kind: gather_flags(op, kind) for kind in (ATTN_GATHER, MLP_GATHER)}
    for cta in sorted({*range(min(grid, max(owners.values()))), *range(grid)[-op.tokens :]}):
        owes = [kind for kind, flags in owners.items() if cta < flags]
        prologue = mlp_prologue_token(op, grid, cta) is not None
        if not owes and not prologue:
            continue
        rows = rows_of(cta)
        kinds = [kind for code, *_ in rows if (kind := gather_kind(code)) is not None]
        if ATTN_GATHER in owes and kinds[:1] != [ATTN_GATHER]:
            return f"CTA {cta} owns ATTN_GATHER flags but runs no attention row first"
        if MLP_GATHER in owes and MLP_GATHER not in kinds:
            return f"CTA {cta} owns an MLP_GATHER flag but runs no expert-half row"
        if prologue and not any(is_mlp_row(op, *row) for row in rows):
            return f"CTA {cta} owns an MLP_PROLOGUE flag but runs no MLP row"
    return None


def format_error(table: torch.Tensor, others: dict[str, torch.Tensor]) -> str | None:
    """Why another expert format's table is not ``table``, the one whose checks stand for it,
    or None."""
    for name, other in others.items():
        if not torch.equal(table, other):
            return f"{name} experts deal another table"
    return None


def span_markers(op) -> tuple[int, ...]:
    """The opcodes of a span table's expert markers (``span_marker_error``), or none."""
    spans = isinstance(op, InklingMultiTcVisitKernel) and op.expert_spans
    return EXPERT_CODES if spans else ()


def is_static_nvfp4(op) -> bool:
    """Whether ``op`` deals the static NVFP4 expert schedule, whose CTAs quantize routed rows
    (``TcCtaWalk.quantize_rows``)."""
    native = isinstance(op, InklingMultiTcVisitKernel)
    return (
        native and not isinstance(op, InklingDynamicTcVisitKernel) and op.experts_format == NVFP4
    )


@cache
def stage_ranks(op) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """The stage (``INKLING_STAGES``) of every row in the operand ranges of ``op``'s tables, and
    as arrays: those rows' sorted keys (``table_keys``), their stages, and the sorted keys of
    the rows a table deals once, all but expert span markers."""
    reducer = (attn_half.O_SPLITS if op.tokens == 1 else op.o_splits) - 1

    def stage(code: int, a: int, b: int) -> int:
        name = OPS[code]
        if code in (MSGDOWN, GATEMIX):
            name = f"{'MLP' if is_mlp_row(op, code, a, b) else 'attention'} {name}"
        elif code == attn_half.OPROJ and b == reducer:
            name = "reducing OPROJ"
        elif code == inkling_mlp_half.DOWN and op.tokens == 1 and b == op.top_k - 1:
            name = "reducing DOWN"
        return INKLING_STAGES.index(name)

    ranges = visit_ranges(op) if op.tokens == 1 else block_ranges(op, ALL_GRIDS[-1])
    rank = {(code, a, b): stage(code, a, b) for (code, b), tiles in ranges.items() for a in tiles}
    staged = sorted(rank)
    once = [row for row in staged if row[0] not in span_markers(op)]
    stages = np.array([rank[row] for row in staged])
    return rank, table_keys(np.array(staged)), stages, table_keys(np.array(once))


def stage_order_error(op, table: np.ndarray, ctas: int) -> str | None:
    """Why the table ``op`` deals on ``ctas`` CTAs breaks the order
    ``test_inkling_rows_keep_stage_order_on_every_grid`` rests on, or None. The checks run on
    the table's array, a row as its key (``table_keys``): the dealt keys sorted against the
    reference's, and each row's stage looked up by key. A CTA's padding rows end its rows
    (``table.layout_static``), so they take a stage after every other."""
    rank, keys, stages, expected = stage_ranks(op)
    markers, nvfp4 = span_markers(op), is_static_nvfp4(op)
    try:
        dealt_keys = table_keys(table)
    except ValueError as error:
        return str(error)
    live = table[:, 0] >= 0
    counted = dealt_keys[live & ~np.isin(table[:, 0], markers)]
    if not np.array_equal(np.sort(counted), expected):
        rows = (tuple(row) for rows in dealt(table, ctas) for row in rows)
        found = Counter(row for row in rows if row[0] not in markers)
        reference = Counter(row for row in rank if row[0] not in markers)
        row = miscounted(found, reference)
        return f"the table deals {row_label(OPS, row)} {found[row]} times, not {reference[row]}"
    expert_rows = code_rows(table, ctas, EXPERT_CODES) if markers or nvfp4 else None
    error = span_marker_error(op, expert_rows) if markers else None
    if error is None and op.tokens > 1:
        error = owner_error(op, ctas, partial(cta_rows, table, ctas))
    if error is None and nvfp4 and (error := quantizer_order_error(op, expert_rows)):
        error += "; this table needs another proof or a replay at every routing"
    if error is not None:
        return error
    at = np.searchsorted(keys, dealt_keys).clip(max=len(keys) - 1)
    if not (keys[at] == dealt_keys)[live].all():
        return "the table deals a row outside the spec's operand ranges"
    order = np.where(live, stages[at], len(INKLING_STAGES)).reshape(-1, ctas)
    late = (order[1:] < order[:-1]).any(0)
    if op.tokens > 1 and distributed(op, ctas):
        late |= (order == INKLING_STAGES.index("ATTN")).sum(0) > 1
    if not late.any():
        return None
    cta = int(late.argmax())
    codes = table[cta::ctas, 0]
    if ((codes[:-1] < 0) & (codes[1:] >= 0)).any():
        return f"CTA {cta} runs a live row after a padding row, which must end its rows"
    rows = cta_rows(table, ctas, cta)
    ranks = [rank[row] for row in rows]
    rule = "runs a stage after a later one"
    if ranks == sorted(ranks):
        rule = "runs more than one ATTN item on a grid with a CTA per item"
    runs = ", ".join(f"{row_label(OPS, row)} ({INKLING_STAGES[rank[row]]})" for row in rows)
    proof = "this table needs another proof or a replay at every split pattern"
    return f"CTA {cta} {rule}: {runs}; {proof}"


@pytest.mark.parametrize(
    ("tokens", "experts", "native"), [(1, "nvfp4", False), *BLOCK_TABLES, (8, "nvfp4", True)]
)
@LAYERS
def test_inkling_rows_keep_stage_order_on_every_grid(full, messages, tokens, experts, native):
    """On every grid through 152 that the builder accepts, each CTA of the dealt table runs its
    rows in ``INKLING_STAGES`` order (``megakernel.build_visit_table``,
    ``block_attention_lists``, ``mlp_lists_tokens``), and the table deals each row of the
    spec's operand ranges once, but for expert span markers (``stage_order_error``). The
    attention gates are the message items whose streams the projections read: those the
    kernel's ``is_mlp_row`` leaves in the attention half, including a block's folded m-half
    MSGDOWN rows. A block grid with a CTA per ATTN item gives each CTA at most one. Each CTA of
    a span table holds one GATEUP marker and, unless the dynamic queue claims its tickets, one
    DOWN marker (``span_marker_error``). Each block CTA that owns a word runs the row that
    publishes it (``owner_error``). The checks of the NVFP4 tables cover the other expert
    formats: the MXFP8 one-token table equals the NVFP4 one on every grid (MXFP8 activations
    change its barriers, not its table), and the BF16 one-token table and the BF16 and MXFP8
    warp-MMA block tables on ``INKLING_VISIT_GRIDS`` and ``INKLING_GRIDS`` (every grid with
    LIVENESS_GRIDS=all).

    A static NVFP4 table passes ``quantizer_order_error``. Which CTA quantizes which routed row,
    and so whose GATEUP tiles it waits for, depends on the union size and on the slots' token
    counts, which the replays only sample; at every union size, on sampled routes, thread zero
    of the CTAs requests each routed row once
    (``test_static_nvfp4_quantizers_partition_the_routed_rows``). In this
    order a quantizer has published its own tiles and waits only for GATEUP rows of other
    CTAs, which run before those CTAs quantize, and every DOWN row runs after its CTA
    quantized; so no routing closes a cycle through the quantization. The replays cover the
    other MLP tables.

    The position only changes waits of ATTN items on projections and on other CTAs' ATTN
    items, and of OPROJ rows on ATTN items (``split_patterns``). Every split is live at the
    replays' ``reference_position``. Another position drops some of those waits and adds only
    waits for projections or ATTN items, rows of an earlier stage on every CTA, whose inputs
    are earlier still. A distributed merge's waits for other ATTN items rest on the single-ATTN
    rule instead: each is its CTA's only ATTN item, which publishes its partial before its
    merge polls. So a table that keeps this order and drains at its reference position drains
    at every position. The replays check that it drains there on ``INKLING_VISIT_GRIDS`` for
    one token and on ``DEPLOYED_GRIDS`` for blocks; with LIVENESS_GRIDS=all, on every grid for
    every layer kind. The replays at every cache depth and split pattern check the argument
    empirically on a few grids."""
    op = inkling_kernel(full, messages, tokens, experts, native)
    formats = {}  # the expert formats that deal this table, and the grids that assert it
    if tokens == 1:
        formats = {"mxfp8": ALL_GRIDS, "bf16": INKLING_VISIT_GRIDS}
    elif not native:
        formats = dict.fromkeys(("bf16", "mxfp8"), INKLING_GRIDS)
    others = {
        inkling_kernel(full, messages, tokens, name): grids for name, grids in formats.items()
    }
    reference_position(op)  # asserts that every split is live there
    for ctas in ALL_GRIDS:
        if tokens > 1 and inkling_megakernel.multi_grid_error(op, ctas):
            continue
        table = inkling_megakernel.build_visit_table(op, ctas)
        tables = {
            other.experts_format: inkling_megakernel.build_visit_table(other, ctas)
            for other, grids in others.items()
            if ctas in grids
        }
        if error := format_error(table, tables) or stage_order_error(op, table.numpy(), ctas):
            pytest.fail(f"{ctas} CTAs: {error}", pytrace=False)


def test_another_formats_table_is_reported():
    table = inkling_megakernel.build_visit_table(inkling_kernel(False, False), 7)
    assert format_error(table, {"mxfp8": table.clone()}) is None
    other = table.clone()
    other[[0, 7]] = other[[7, 0]]  # CTA 0's first two rows
    assert format_error(table, {"mxfp8": other}) == "mxfp8 experts deal another table"


def test_stage_order_names_a_wide_operand_and_an_interior_padding_row():
    """Spec test of the packed stage-order check (148 CTAs, T=2): a ROUTER operand past the
    20-bit field of its key is reported, not read as another row's, and a CTA's padding row
    moved before its last live row is named as such."""
    op, ctas = inkling_kernel(False, False, 2), 148
    table = inkling_megakernel.build_visit_table(op, ctas).numpy()
    assert stage_order_error(op, table, ctas) is None
    wide = table.copy()
    router = np.flatnonzero(wide[:, 0] == inkling_mlp_half.ROUTER)[-1]
    wide[router, 2] = 1 << 20
    assert stage_order_error(op, wide, ctas).endswith("has an operand outside [0, 2**20)")
    padded = table.copy()
    cta = first(
        (c for c in range(ctas) if (padded[c::ctas, 0] < 0).any()), "CTA with a padding row"
    )
    rows = np.arange(cta, len(padded), ctas)
    live, pad = rows[padded[rows, 0] >= 0][-1], rows[padded[rows, 0] < 0][0]
    padded[[live, pad]] = padded[[pad, live]]
    error = stage_order_error(op, padded, ctas)
    assert error == f"CTA {cta} runs a live row after a padding row, which must end its rows"


def test_a_static_block_table_needs_cta_0_to_build_the_union():
    """Spec test: CTA 0's GATEUP and DOWN rows moved to CTA 8 (148 CTAs, T=2 warp-MMA): CTA 0
    never builds the union, which only it publishes (``owner_error``)."""
    op = inkling_kernel(False, False, 2)
    lists = [rows.copy() for rows in inkling_lists(op, 148)]
    assert owner_error(op, 148, lists.__getitem__) is None
    lists[8] += [row for row in lists[0] if row[0] in EXPERT_CODES]
    lists[0] = [row for row in lists[0] if row[0] not in EXPERT_CODES]
    error = owner_error(op, 148, lists.__getitem__)
    assert error == "CTA 0 runs no GATEUP or DOWN row, so it never publishes the union"


# (tokens, experts, native, grid) of the block attention placements: the plain deal (T=2 at
# 100, 148 and 152, T=8 at 100; T=4 at 100 deals T=2's attention rows), the native
# Q/REL-first order (T=4 at 148 and 152, T=8 at 148) and the T=8 split-free placement (152).
SPLIT_ROLE_CASES = [
    *[(2, "nvfp4", False, ctas) for ctas in (100, 148, 152)],
    *[(4, "nvfp4", True, ctas) for ctas in (148, 152)],
    *[(8, "mxfp8", True, ctas) for ctas in (100, 148, 152)],
]
# By default each placement on GB200's 152 CTAs, where each ATTN item has its own CTA.
SPLIT_ROLE_REPLAYS = [case for case in SPLIT_ROLE_CASES if EVERY_GRID or case[-1] == 152]


# The first token's position before, inside and past the first cache block and the sliding
# window; 100 CTAs merge a head in its last finisher, 152 give each item its own CTA and place
# native projections Q/REL first (T=4) or split-free (T=8). The fewest routed experts leave
# the attention waits unchanged and halve the replay. The full-gated layers of
# ``SPLIT_ROLE_REPLAYS`` replay every split pattern's waits below, position 0's included, so
# by default the others replay only the later two positions.
@pytest.mark.parametrize(
    ("full", "messages", "tokens", "experts", "native", "ctas"),
    [
        pytest.param(*layer, *case, id="-".join([name, *map(str, case)]))
        for name, layer in LAYER_KINDS.items()
        for case in [
            *[(tokens, "nvfp4", False, ctas) for tokens in (2, 4, 8) for ctas in (100, 152)],
            (4, "nvfp4", True, 152),
            (8, "mxfp8", True, 152),
        ]
        if name != "full-gated" or case not in SPLIT_ROLE_REPLAYS
    ],
)
def test_inkling_block_attention_drains_across_cache_boundaries(
    full, messages, tokens, experts, native, ctas
):
    op = inkling_kernel(full, messages, tokens, experts, native)
    lists = inkling_lists(op, ctas)
    for pos in (0, 65, 1088) if EVERY_GRID else (65, 1088):
        programs = block_visit_programs(op, lists, pos=pos, union=op.top_k)
        assert_drains(programs, BLOCK_SPEC, f"position {pos}: ")


def split_patterns(op) -> dict[tuple[int, int, int | None], int]:
    """The first position of each (cached splits, owner, reader) pattern (``attention_splits``).
    The position decides which splits have cached blocks (each polls its head's Q/REL
    projections and takes ring stages), which split owns the new keys (it also polls the K/V
    projections and taps), the partials a distributed merge polls (splits up to the owner) and
    the split OPROJ tile 0 polls as the reader of the block that holds the position."""
    first = {}
    for pos in range(CONTEXT - op.tokens + 1):
        first.setdefault(attention_splits(op, pos), pos)
    return first


# Full-gated layers, whose split patterns include every sliding layer's, and with
# LIVENESS_GRIDS=all sliding ones too. A sliding layer's waits at those patterns differ:
# ``test_block_attention_polls_only_published_words`` checks its merges' polls at each, and
# replays across cache boundaries the rest at a few positions.
@pytest.mark.parametrize("layer", ["sliding", "full-gated"] if EVERY_GRID else ["full-gated"])
@pytest.mark.parametrize(("tokens", "experts", "native", "ctas"), SPLIT_ROLE_REPLAYS)
def test_inkling_block_attention_drains_with_each_split_in_each_role(
    tokens, experts, native, ctas, layer
):
    """``SPLIT_ROLE_REPLAYS`` at every split pattern, with the fewest routed experts: with the
    replays across cache boundaries, the empirical check of the stage-order argument
    (``test_inkling_rows_keep_stage_order_on_every_grid``)."""
    op = inkling_kernel(*LAYER_KINDS[layer], tokens, experts, native)
    sliding = inkling_kernel(False, False, tokens, experts, native)
    assert split_patterns(sliding).keys() <= split_patterns(op).keys()
    lists = inkling_lists(op, ctas)
    for pos in split_patterns(op).values():
        programs = block_visit_programs(op, lists, pos=pos, union=op.top_k)
        assert_drains(programs, BLOCK_SPEC, f"position {pos}: ")


@pytest.mark.parametrize("tokens", [2, 4, 8])
@LAYERS
def test_block_attention_polls_only_published_words(full, messages, tokens):
    """At each split pattern, the partials that merges (``BlockWords.partials``) and OPROJ
    tile 0 (``pos_block_readers``) poll are those of ATTN items that publish one
    (``BlockWords.computes``), and the newest split's items publish the ``kv_new`` words OPROJ
    tile 0 polls. The grid only decides who merges."""
    op = inkling_kernel(full, messages, tokens)
    for pos in split_patterns(op).values():
        words = block_words(op, ALL_GRIDS[-1], pos, slot_counts(op, None))
        computed = {
            words.partial(hq, split)
            for hq in range(op.q_heads)
            for split in range(op.splits)
            if words.computes(split)
        }
        polled = union_of(words.partials) | union_of(
            map(words.pos_block_readers, range(op.o_splits))
        )
        newest = [(attn_half.ATTN, kvh, words.newest) for kvh in range(op.kv_heads)]
        stores = [(attn_half.OPROJ, 0, split) for split in range(op.o_splits)]
        walk = inkling_block_liveness.CtaWalk(words, 0, newest + stores)
        phases = [
            phase for slot, row in enumerate(walk.rows) for phase in walk.compute_row(slot, *row)
        ]
        kv_new = {word for phase in phases for word in phase.needs if word[0] == "kv_new"}
        if unpublished := (polled - computed) | (kv_new - union_of(p.gives for p in phases)):
            pytest.fail(f"position {pos}: polls {show_words(unpublished)}", pytrace=False)


def routings(op, union: int) -> list[tuple[int, ...]]:
    """Token counts of ``union`` routed experts that between them give every slot the larger
    count: at T=2, every row the static NVFP4 schedule can quantize at this union size."""
    counts = slot_counts(op, union)
    larger = counts.count(counts[0]) if counts[0] != counts[-1] else union
    return [counts[-shift:] + counts[:-shift] for shift in range(0, union, larger)]


# A block routing to the fewest experts it can, and one spreading its tokens unevenly over
# them. The union size and which slots get a second token decide the rows a native NVFP4
# CTA quantizes, so one table checks every union size with each slot that can receive a
# second token doubled in some routing. GB200's grid replays the routings: a routing changes
# which expert rows run and what they quantize after, whose order the stage-order test checks
# on every grid, as the quantizer partition test checks who quantizes. Where a head's last
# finisher merges, ``test_inkling_block_table_drains`` replays 48 CTAs with every slot live,
# and the cache-boundary replays 100 CTAs with the fewest. LIVENESS_GRIDS=all also replays the
# routings on 100 CTAs.
@pytest.mark.parametrize("ctas", [100, 152] if EVERY_GRID else [152])
@pytest.mark.parametrize(("tokens", "experts", "native"), BLOCK_TABLES)
def test_inkling_block_experts_drain_for_routed_slots(tokens, experts, native, ctas):
    op = inkling_kernel(False, False, tokens, experts, native)
    lists = inkling_lists(op, ctas)
    unions = [(1,) * op.tokens + (op.tokens,) * (op.top_k - 1), op.top_k]
    if (tokens, experts, native, ctas) == (2, "nvfp4", True, 152):
        unions += [
            counts for size in range(op.top_k, op.slots + 1) for counts in routings(op, size)
        ]
    for union in unions:
        programs = block_visit_programs(op, lists, pos=1001, union=union)
        assert_drains(programs, BLOCK_SPEC, f"union {union}: ")


def quantizer_order_error(op, lists: list[list[list[int]]]) -> str | None:
    """Why the static NVFP4 table ``lists`` breaks the order that carries the replays to every
    routing, or None. Each CTA must have exactly one GATEUP row after which it quantizes
    (``quantizes``), after its other GATEUP rows and before its DOWN rows, as
    ``mlp_row_tokens`` takes it to be: every CTA may own routed rows to quantize."""
    gateup, down = inkling_mlp_half.GATEUP, inkling_mlp_half.DOWN
    for cta, rows in enumerate(lists):
        experts = [row for row in rows if row[0] in (gateup, down)]
        triggers = [
            i
            for i, (code, a, b) in enumerate(experts)
            if code == gateup and quantizes(op, len(lists), a, b)
        ]
        if len(triggers) == 1:
            (i,) = triggers
            late = any(row[0] == gateup for row in experts[i + 1 :])
            if not late and not any(row[0] == down for row in experts[:i]):
                continue
        runs = ", ".join(row_label(OPS, row) for row in experts)
        if len(triggers) != 1:
            return f"CTA {cta} has {len(triggers)} GATEUP rows to quantize after: {runs}"
        return f"CTA {cta} quantizes after {row_label(OPS, experts[i])}: {runs}"
    return None


# The rows that run ``mlp_row_tokens`` (``InklingMultiVisitKernel.compute_rows``).
MLP_ROW_CODES = (inkling_mlp_half.ROUTER, inkling_mlp_half.GATEUP, inkling_mlp_half.DOWN, REDUCE)


def kernel_quantized(
    op, mlp_rows: list[list[tuple]], counts: tuple[int, ...]
) -> list[list[tuple]]:
    """Each CTA's events, in order, as it runs its MLP rows ``mlp_rows`` (a list per CTA of the
    rows of ``MLP_ROW_CODES``) when ``counts[slot]`` tokens routed to each slot of the union:
    ``("done", i)`` once the base class's work of its ``i``-th MLP row returns, and
    ``("quantized", i, slot, row)`` for each pair ``(slot, row)`` it quantizes during that row.
    The kernel's ``InklingMultiTcVisitKernel.mlp_row_tokens`` runs on the host for each row with
    its opcode, carrying the union it returns from row to row, around the integer body of the
    base class's ``InklingMultiVisitKernel.mlp_row_tokens``: ``cute.arch``, ``cutlass.select_``
    and ``Int32`` become host stubs, the union build returns the union's size, the base's GEMV,
    publishes and expert and reduction work do nothing, and ``publish_nvfp4_row`` records."""
    grid, cta, at = len(mlp_rows), [0], [0]
    events = [[] for _ in range(grid)]
    arch = SimpleNamespace(grid_dim=lambda: (grid, 1, 1), block_idx=lambda: (cta[0], 0, 0))
    cutlass = SimpleNamespace(const_expr=bool, select_=lambda c, a, b: a if c else b)
    base = host_body(
        InklingMultiVisitKernel.mlp_row_tokens, cutlass=cutlass, publish=lambda *_: None
    )

    def base_row(*args):
        out = base(*args)
        events[cta[0]].append(("done", at[0]))
        return out

    body = host_body(
        InklingMultiTcVisitKernel.mlp_row_tokens,
        cute=SimpleNamespace(arch=arch),
        cutlass=cutlass,
        Int32=int,
        InklingMultiVisitKernel=SimpleNamespace(mlp_row_tokens=base_row),
    )
    names = ("is_nvfp4", "gate_tiles", "slots", "tokens", "slot_words", "messages", "experts")
    kernel = SimpleNamespace(
        **{name: getattr(op, name) for name in (*names, "hidden_k_tiles", "router_kind")},
        handles_expert_row=op.handles_expert_row,
        build_union=lambda *_: len(counts),
        trace_region=lambda *_, **__: contextlib.nullcontext(),
        token_rows=lambda *_: None,
        gemv=lambda p, w, *_: (0.0, w),
        publish_rows=lambda *_: None,
        expert_row=lambda p, w, experts, *_: (w, experts),
        drain_down=lambda p, experts, *_: experts,
        reduce_tokens=lambda *_: None,
        publish_nvfp4_row=lambda p, slot, row, *_: events[cta[0]].append(
            ("quantized", at[0], slot, row)
        ),
    )
    first = UNION_EXPERTS + op.slot_words
    p = SimpleNamespace(
        uni={first + slot: count for slot, count in enumerate(counts)}, xs=None, logits=None
    )
    for cta[0], rows in enumerate(mlp_rows):
        union = -1  # compute_rows: until the CTA's first expert row builds it
        for at[0], (code, a, b) in enumerate(rows):
            _, _, union = body(kernel, p, None, None, code, a, b, union, *[0] * 6)
    return events


def quantizer_error(op, mlp_rows: list[list[tuple]], counts: tuple[int, ...]) -> str | None:
    """Why the kernel's quantizers (``kernel_quantized``) on the MLP rows ``mlp_rows`` of a
    dealt static NVFP4 table, with ``counts[slot]`` tokens routed to each slot, quantize during
    a row before that row's own work has run (its GATEUP tile, which a quantized row may need),
    do not quantize each routed row once, or do not each quantize the spec's share after the
    spec's GATEUP row and after no other row (``quantizes``, ``quantized_tasks``, as
    ``TcCtaWalk.quantize_rows``), or None."""
    grid, union = len(mlp_rows), len(counts)
    label = partial(row_label, OPS)
    events = kernel_quantized(op, mlp_rows, counts)
    for cta, rows in enumerate(mlp_rows):
        done = None
        for event in events[cta]:
            if event[0] == "done":
                done = event[1]
            elif event[1] != done:
                return (
                    f"CTA {cta} quantizes (slot, row) {event[2:]} during {label(rows[event[1]])}"
                    " before that row's own work"
                )
    found = [[event[1:] for event in cta if event[0] == "quantized"] for cta in events]
    quantized = Counter((slot, row) for pairs in found for _, slot, row in pairs)
    routed = Counter((slot, row) for slot, count in enumerate(counts) for row in range(count))
    if (row := miscounted(quantized, routed)) is not None:
        return f"(slot, row) {row} quantized {quantized[row]} times, not {routed[row]}"
    gateup = inkling_mlp_half.GATEUP
    for cta, rows in enumerate(mlp_rows):
        tasks = (divmod(task, union) for task in quantized_tasks(op, grid, union, cta))
        share = [(slot, row) for row, slot in tasks if row < counts[slot]]
        spec = [(i, *pair) for i, row in enumerate(rows)
                if row[0] == gateup and quantizes(op, grid, *row[1:]) for pair in share]  # fmt: skip
        if found[cta] != spec:
            kernel = [(label(rows[i]), slot, row) for i, slot, row in found[cta]]
            spec = [(label(rows[i]), slot, row) for i, slot, row in spec]
            return f"CTA {cta} quantizes (after, slot, row) {kernel}, the spec {spec}"
    return None


def short_rotations(counts: tuple[int, ...]) -> list[tuple[int, ...]]:
    """``counts`` rotated so that each slot holds the smaller count in one of them."""
    short = counts.count(counts[-1])
    return [counts[shift:] + counts[:shift] for shift in range(0, len(counts), short)]


def skewed_routes(op, union: int) -> list[tuple[int, ...]]:
    """Legal token counts of ``union`` routed experts with one expert taking a single token, the
    rest as even as they go, that expert's slot first and last (at T=4, ``(1, 3, 4, ...)``): a
    walk sized by one slot's count misses the others' rows. None if no such routing exists."""
    even, more = divmod(op.tokens * op.top_k - 1, union - 1)
    if even + (more > 0) > op.tokens:
        return []
    rest = (even,) * (union - 1 - more) + (even + 1,) * more
    return [slot_counts(op, (1, *rest)), slot_counts(op, (*rest, 1))]


@pytest.mark.parametrize(("tokens", "experts", "native"), STATIC_NVFP4)
def test_static_nvfp4_quantizers_partition_the_routed_rows(tokens, experts, native):
    """On every grid the builder accepts, at every union size and on sampled routes, thread zero
    of each CTA (``kernel_quantized``, the kernel's integer code run on the dealt table's MLP
    rows) requests each routed row's quantization once, so no routed row's ``act_ready`` flag
    is requested by nobody or twice. Each CTA requests the spec's share after the row the spec
    names (``quantizer_error``), the one ``quantizer_order_error`` places, once that row's
    base code has returned, with the union the kernel carries from its first expert row. The
    tiles' execution, the quantizer's body and the other threads' part in its collective are
    assumed. Every slot full checks who owns each task, and the legal routing of
    ``slot_counts`` the kernel's count of each slot. On the deployed grids (every grid with
    LIVENESS_GRIDS=all), so do that routing's rotations, each slot short in one, and
    ``skewed_routes``, a slot of one token first or last: every grid evaluates each task's
    count once."""
    op = inkling_kernel(False, False, tokens, experts, native)
    for ctas in ALL_GRIDS:
        if inkling_megakernel.multi_grid_error(op, ctas):
            continue
        table = inkling_megakernel.build_visit_table(op, ctas).numpy()
        mlp_rows = code_rows(table, ctas, MLP_ROW_CODES)
        for union in range(op.top_k, op.slots + 1):
            legal = slot_counts(op, union)
            routed = [(op.tokens,) * union, legal]
            if EVERY_GRID or ctas in DEPLOYED_GRIDS:
                routed += short_rotations(legal) + skewed_routes(op, union)
            for counts in dict.fromkeys(routed):
                if error := quantizer_error(op, mlp_rows, counts):
                    pytest.fail(f"{ctas} CTAs, counts {counts}: {error}", pytrace=False)


def quantization(op, lists: list[list[list[int]]], cta: int, union: int) -> list[Phase]:
    """The phases in which CTA ``cta`` of the static NVFP4 table ``lists`` quantizes its share of
    routed rows at union size ``union`` (``TcCtaWalk.quantize_rows``)."""
    grid, rows = len(lists), lists[cta]
    (trigger,) = [
        row for row in rows if row[0] == inkling_mlp_half.GATEUP and quantizes(op, grid, *row[1:])
    ]
    walk = TcCtaWalk(block_words(op, grid, BLOCK_POS, slot_counts(op, union)), cta, rows)
    return walk.quantize_rows(*trigger[1:])


def test_gateup_row_behind_the_quantizing_row_deadlocks_at_some_union_sizes():
    """Spec test: on a CTA of the 148-CTA full-gated T=4 table, a GATEUP row moved behind the
    row after which the CTA quantizes. With nine routed experts the CTA quantizes a row of the
    moved row's slot and waits for the tile its own later row publishes; the fewest and the
    most routed experts drain."""
    op = inkling_kernel(True, True, 4, "nvfp4", True)
    shipped = inkling_lists(op, 148)
    words = block_words(op, 148, BLOCK_POS, slot_counts(op, 9))

    def polled(cta: int, union: int) -> frozenset:
        return union_of(phase.needs for phase in quantization(op, shipped, cta, union))

    def moves():
        for cta, rows in enumerate(shipped):
            gateups = [i for i, row in enumerate(rows) if row[0] == inkling_mlp_half.GATEUP]
            for i in gateups[:-1]:
                tile = words.act(rows[i][2], rows[i][1])
                if tile in polled(cta, 9) and not any(
                    tile in polled(cta, union) for union in (op.top_k, op.slots)
                ):
                    yield cta, i, gateups[-1]

    cta, row, trigger = first(
        moves(), "GATEUP row polled by its CTA's quantization at nine experts only"
    )
    moved = moved_behind(shipped, cta, row, trigger)
    assert quantizer_order_error(op, shipped) is None
    error = quantizer_order_error(op, moved)
    assert error is not None and error.startswith(f"CTA {cta} "), error
    for union in (op.top_k, op.slots):
        assert_drains(block_visit_programs(op, moved, pos=BLOCK_POS, union=union), BLOCK_SPEC)
    report = check(block_visit_programs(op, moved, pos=BLOCK_POS, union=9))
    stalls = (b for b in report.stuck if (b.program.cta, b.program.role) == (cta, "compute"))
    blocked = first(stalls, f"stall of CTA {cta}'s compute role")
    assert blocked.program.steps[blocked.step].row == tuple(shipped[cta][trigger])
    assert [step.row for step in blocked.owed_by()] == [tuple(shipped[cta][row])]


def test_a_cta_without_a_row_to_quantize_after_stalls_at_some_union_sizes():
    """Spec test: without the row after which it quantizes, of a slot nine routed experts leave
    dead (147 CTAs, T=4), a CTA never quantizes its share of routed rows: DOWN rows wait
    forever for the ``act_ready`` flag of a row in that share."""
    op = inkling_kernel(False, False, 4, "nvfp4", True)
    lists = [rows.copy() for rows in inkling_lists(op, 147)]
    cta, trigger = first(
        (
            (cta, row)
            for cta, rows in enumerate(lists)
            for row in rows
            if row[0] == inkling_mlp_half.GATEUP
            and quantizes(op, 147, *row[1:])
            and row[2] >= 9
            and quantization(op, lists, cta, 9)
        ),
        "quantizing GATEUP row of a slot nine experts leave dead",
    )
    flags = union_of(phase.gives for phase in quantization(op, lists, cta, 9))
    lists[cta].remove(trigger)
    error = quantizer_order_error(op, lists)
    assert error is not None and error.startswith(f"CTA {cta} "), error
    report = check(block_visit_programs(op, lists, pos=BLOCK_POS, union=9))
    assert flags & union_of(b.missing for b in report.stuck)


# What ``BlockWords.act_ready`` holds: MXFP8 GATEUP tiles' counts, NVFP4 quantized rows' flags.
@pytest.mark.parametrize(("experts", "ready"), [("mxfp8", "act_done"), ("nvfp4", "act_ready")])
def test_native_down_row_ahead_of_its_slots_gateup_waits_for_act_ready(experts, ready):
    """Spec test: on a CTA of the 148-CTA full-gated T=4 table, its first DOWN row moved ahead of
    a GATEUP row of the same slot. With every slot live the DOWN row waits for the slot's
    ``act_ready`` flags, which need the GATEUP row behind it."""
    op = inkling_kernel(True, True, 4, experts, True)
    lists = [rows.copy() for rows in inkling_lists(op, 148)]
    for cta, rows in enumerate(lists):
        downs = [row for row in rows if row[0] == inkling_mlp_half.DOWN]
        if downs:
            down = downs[0]
            ahead = rows[: rows.index(down)]
            gateups = [row for row in ahead if row[::2] == [inkling_mlp_half.GATEUP, down[2]]]
            if gateups:
                gateup = gateups[0]
                break
    else:
        pytest.fail("no CTA runs a GATEUP row of its first DOWN row's slot ahead of it")
    rows.insert(rows.index(gateup), rows.pop(rows.index(down)))
    report = check(block_visit_programs(op, lists, pos=BLOCK_POS, union=op.slots))
    stalls = (b for b in report.stuck if (b.program.cta, b.program.role) == (cta, "compute"))
    blocked = first(stalls, f"stall of CTA {cta}'s compute role")
    assert blocked.program.steps[blocked.step].row == tuple(down)
    assert {missing[0] for missing in blocked.missing} == {ready}, str(blocked)


def dense_block_buffers(op) -> dict[str, range]:
    """Dense tagged scratch and output ranges, in the units a row publishes together."""
    buffers = {"out": range(op.hidden // OUT_COLUMNS)}
    for covered in scratch_words(op).values():
        if covered is not None:
            name, count = covered
            indices = buffers.setdefault(name, range(count))
            assert len(indices) == count  # attn_o and attn_ml agree
    return buffers


@pytest.mark.parametrize("grid", ["smallest", "largest"] if EVERY_GRID else ["smallest"])
@pytest.mark.parametrize(("full", "messages"), [(False, False), (True, True)])
@pytest.mark.parametrize(("tokens", "experts", "native"), BLOCK_KERNELS)
def test_inkling_block_spec_publishes_every_tagged_scratch_unit_once(
    tokens, experts, native, full, messages, grid
):
    """Dense scratch and output units are published once. Sparse words, native act_ready
    flags and the words of the atomic counters, must fit their host allocations, but padding
    on a slot's line need not be published. By default the replay runs on the smallest grid,
    where a head's last finisher merges and counts; the counters and flags are indexed by head
    and slot, not by CTA. On the largest grid ``test_inkling_block_table_drains`` checks the
    dense units of every layer kind. LIVENESS_GRIDS=all also replays the largest grid here."""
    op = inkling_kernel(full, messages, tokens, experts, native)
    ctas = block_grids(tokens, experts, native)[0] if grid == "smallest" else ALL_GRIDS[-1]
    words = published(block_visit_programs(op, inkling_lists(op, ctas), pos=BLOCK_POS))
    assert_publishes(words, dense_block_buffers(op), BLOCK_SPEC)
    assert_sparse_bounds(op, words)


def assert_sparse_bounds(op, words: Counter) -> None:
    """The sparse words a replay publishes, native act_ready flags and the words of the atomic
    counters, fit their host allocations."""
    sparse = defaultdict(set)  # a buffer -> the int64 words the spec's publishes reach
    for key in words:
        if key[0] in COUNTERS:
            name, index = counter_word(key)
            sparse[name].add(index)
    if isinstance(op, InklingMultiTcVisitKernel):
        if op.experts_format == NVFP4:
            flags = {key[1] for key in words if key[0] == "act_ready"}
        else:
            # MXFP8 models the slot's single ready flag by the counts of all its tiles.
            flags = {key[1] * SLOT_LINE_I64 for key in words if key[0] == "act_done"}
        assert flags, f"{BLOCK_SPEC}: native experts published no act_ready flags"
        sparse["act_ready"] = flags
    for name, indices in sparse.items():
        size = op.scratch_shapes[name]
        assert 0 <= min(indices) and max(indices) < size, (
            f"{BLOCK_SPEC}: {name} words {min(indices)}..{max(indices)}, allocation {size}"
        )


def reduce_rows(lists: list[list[list[int]]]) -> list[tuple[int, int]]:
    """``(cta, row)`` of every REDUCE row."""
    return [
        (c, i) for c, rows in enumerate(lists) for i, row in enumerate(rows) if row[0] == REDUCE
    ]


@pytest.mark.parametrize(
    ("tokens", "native", "columns"), [(2, False, 32), (2, True, 32), (4, True, 16), (8, True, 16)]
)
def test_reduce_rows_write_each_output_column_once(tokens, native, columns):
    """Spec test of the terminal reducers: a REDUCE row dealt twice writes its output columns
    twice, and one left out leaves them unwritten. Neither blocks a CTA."""
    op = inkling_kernel(False, False, tokens, "mxfp8" if tokens == 8 else "nvfp4", native)
    shipped = inkling_lists(op, 152)
    cta, row = reduce_rows(shipped)[-1]
    assert len(reduce_rows(shipped)) * columns == op.hidden

    twice = [rows + [shipped[cta][row]] * (c == (cta + 1) % 152) for c, rows in enumerate(shipped)]
    report = check(block_visit_programs(op, twice, pos=BLOCK_POS))
    assert not report.stuck and not report.races
    assert {name for name, _ in (again.word for again in report.republished)} == {"out"}
    assert len(report.republished) == columns // OUT_COLUMNS

    without = [
        rows[:row] + rows[row + 1 :] if c == cta else rows for c, rows in enumerate(shipped)
    ]
    programs = block_visit_programs(op, without, pos=BLOCK_POS)
    assert check(programs).clean
    expected = {(name, i) for name, indices in dense_block_buffers(op).items() for i in indices}
    unwritten = expected - published(programs).keys()
    assert {name for name, _ in unwritten} == {"out"}
    assert len(unwritten) == columns // OUT_COLUMNS


def test_dynamic_expert_queue_has_no_table_to_replay():
    op = inkling_kernel(False, False, 8, "nvfp4", True)
    assert isinstance(op, InklingDynamicTcVisitKernel)
    with pytest.raises(NotImplementedError, match="dynamic expert queue"):
        block_visit_programs(op, inkling_lists(op, 152), pos=BLOCK_POS)


def moved_behind(lists, cta: int, row: int, anchor: int) -> list[list[list[int]]]:
    """``lists`` with CTA ``cta``'s row ``row`` moved to just after its later row ``anchor``."""
    rows = lists[cta]
    moved = [*rows[:row], *rows[row + 1 : anchor + 1], rows[row], *rows[anchor + 1 :]]
    return [*lists[:cta], moved, *lists[cta + 1 :]]


def gate_rows_before(lists, kind: int):
    """``(cta, row, anchor)`` of each CTA's first GATE projection and last row of ``kind``."""
    for cta, rows in enumerate(lists):
        gates = [i for i, row in enumerate(rows) if row[::2] == [attn_half.QKV, attn_half.GATE]]
        anchors = [i for i, row in enumerate(rows) if row[0] == kind]
        if gates and anchors and gates[0] < anchors[-1]:
            yield cta, gates[0], anchors[-1]


def stuck_behind_its_own_row(report, cta: int, row: list[int]) -> bool:
    """Whether CTA ``cta``'s compute role is stuck ahead of its row ``row`` while a stuck program
    waits for projections that row publishes."""
    owner = next(
        (b for b in report.stuck if (b.program.cta, b.program.role) == (cta, "compute")), None
    )
    if owner is None:
        return False
    later = [step for step in owner.program.steps[owner.step + 1 :] if step.row == tuple(row)]
    owed = {word for step in later for phase in step.phases for word in phase.gives}
    return any(
        blocked.missing & owed and {word[0] for word in blocked.missing} == {"proj"}
        for blocked in report.stuck
    )


def test_out_of_range_split_cannot_alias_another_heads_count():
    """An empty ATTN item of head 3 past the last split increments head 3, not head 4, despite
    its flat index equal to ATTN(4, 5)'s."""
    op = inkling_kernel(False, False, 2)
    alias = [attn_half.ATTN, 3, op.splits + 5]
    with pytest.raises(ValueError, match=rf"ATTN\(3, {op.splits + 5}\)"):
        block_visit_programs(op, [[alias]], pos=0)


def test_last_finisher_waits_for_its_later_gate_projection():
    """Only the head's last finisher waits for GATE: dealt behind its CTA's last ATTN item of
    the head, empty at position 0 (100 CTAs, T=2), a GATE tile of the head stalls the split if
    it counts last, which it can."""
    op = inkling_kernel(False, False, 2)
    shipped = inkling_lists(op, 100)
    cta, candidate = first(
        (
            (cta, rows[i])
            for cta, rows in enumerate(shipped)
            for i in {row[1]: i for i, row in enumerate(rows) if row[0] == attn_half.ATTN}.values()
            if rows[i][2] > 0  # only split 0 holds keys at position 0
        ),
        "CTA whose last ATTN item of a head is empty at position 0",
    )
    gate = [attn_half.QKV, candidate[1] * op.group * HEAD_DIM // ROWS, attn_half.GATE]
    moved = [[row for row in rows if row != gate] for rows in shipped]
    moved[cta].insert(moved[cta].index(candidate) + 1, gate)
    assert table_rows(moved) == table_rows(shipped)
    report = check(block_visit_programs(op, moved, pos=0))
    blocked = next(
        (b for b in report.stuck if (b.program.cta, b.program.role) == (cta, "compute")), None
    )
    assert blocked is not None, str(report)
    assert blocked.program.steps[blocked.step].row == tuple(candidate)
    assert [step.row for step in blocked.owed_by()] == [tuple(gate)]
    assert "(a last-finisher poll: only the item that counts last polls here)" in str(blocked)


def test_a_conditional_last_finisher_poll_does_not_order_a_shared_read():
    """Even when GATE is ready, a candidate that need not win need not poll its writer."""
    cell, gate = frozenset({"payload"}), word("gate")
    mine, peer = word("count A"), word("count B")
    poll = Phase(needs=gate, conditional=True)
    report = check(
        programs_of(
            [Phase(gives=mine), poll, Phase(reads=cell)],
            [Phase(gives=peer), poll],
            [Phase(writes=cell, gives=gate)],
        )
    )
    assert not report.stuck and not report.republished
    (race,) = report.races
    assert race.cell == "payload" and race.access == "reads"


@pytest.mark.parametrize(("tokens", "ctas"), [(4, 152), (8, 152), (8, 100)])
def test_gate_projection_behind_its_merge_deadlocks(tokens, ctas):
    """Spec test: a block's attention merge polls the GATE projections of the heads it merges,
    so none may follow the ATTN row on its CTA (``megakernel.block_attention_lists``). Moving a
    CTA's GATE row there is caught as a stale input row until the first CTA that merges the
    row's head, which deadlocks."""
    op = inkling_kernel(False, False, tokens)
    shipped = inkling_lists(op, ctas)
    for cta, gate, attn in gate_rows_before(shipped, attn_half.ATTN):
        report = check(block_visit_programs(op, moved_behind(shipped, cta, gate, attn), pos=1001))
        if report.stuck:
            break
        races = {(race.slot[0], race.kind) for race in report.races}  # xs rows read stale
        assert races == {("xs", "stale")}, str(report)
    else:
        pytest.fail("no CTA merges the head of a GATE row moved behind its ATTN rows")
    assert stuck_behind_its_own_row(report, cta, shipped[cta][gate]), str(report)
    assert "runs after" in report.wait_cycle


def test_gate_projection_behind_its_output_merge_deadlocks():
    """Spec test: a one-token visit merges in OPROJ, which polls the GATE projections of its o
    split's heads (``AttentionHalf.merge_head``), and the last o split's rows reduce a tile
    over every o split (``reduce_attention``). A GATE row moved behind its CTA's OPROJ rows
    is never reached if one of them merges the row's head or reduces a tile; otherwise no row
    waits for it. One move of each kind."""
    op = inkling_kernel(False, False)
    shipped = inkling_lists(op, 152)
    moves = {}  # (merges the row's head, reduces a tile) -> the first such move
    for cta, gate, oproj in gate_rows_before(shipped, attn_half.OPROJ):
        head = shipped[cta][gate][1] * ROWS // HEAD_DIM
        ahead = shipped[cta][gate + 1 : oproj + 1]
        splits = {row[2] for row in ahead if row[0] == attn_half.OPROJ}
        kind = (head // op.heads_per_split in splits, attn_half.O_SPLITS - 1 in splits)
        moves.setdefault(kind, (cta, gate, oproj))
    assert {(True, False), (False, True), (False, False)} <= moves.keys()
    for (merges, reduces), (cta, gate, oproj) in moves.items():
        report = check(visit_programs(op, moved_behind(shipped, cta, gate, oproj), pos=1100))
        if not (merges or reduces):
            assert report.clean, str(report)
            continue
        assert stuck_behind_its_own_row(report, cta, shipped[cta][gate]), str(report)
        stuck_at = {blocked.program.steps[blocked.step].row[0] for blocked in report.stuck}
        assert attn_half.OPROJ in stuck_at
        assert "runs after" in report.wait_cycle


# ------------------------------------------------------------------------------- coverage

# The cooperative launches the specs replay, by the class holding the launch (module.Class
# under mega_decode, ``scan_launches``): ``qwen4_liveness`` replays HalfKernel's,
# ``inkling_liveness`` and ``inkling_block_liveness`` InklingVisitKernel's.
SPECCED_LAUNCHES = frozenset(
    {"qwen4.common.HalfKernel", "inkling.visit_kernel.InklingVisitKernel"}
)


@dataclass(frozen=True)
class Launches:
    """The ``.launch`` calls under a package: ``cooperative``, the owners (module.Class holding the
    call, the module outside a class) passing ``cooperative`` anything but a literal False ->
    their module:line sites; ``unread``, the sites passing ``**options`` other than
    ``**self.launch_config(...)`` and no ``cooperative=``, which may set the mode where the scan
    cannot see it."""

    cooperative: dict[str, list[str]]
    unread: list[str]


def is_own_launch_config(node: ast.expr) -> bool:
    """Whether ``node`` is ``self.launch_config(...)``, the audited source of launch options."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "launch_config"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
    )


def scan_launches(root: Path) -> Launches:
    cooperative, unread = defaultdict(list), []

    def visit(node: ast.AST, module: str, owner: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, module, f"{owner}.{child.name}")
                continue
            if isinstance(child, ast.Call) and getattr(child.func, "attr", None) == "launch":
                # Python rejects a ``cooperative`` from ``**`` beside the keyword itself.
                mode = next((k.value for k in child.keywords if k.arg == "cooperative"), None)
                if mode is not None:
                    if not (isinstance(mode, ast.Constant) and mode.value is False):
                        cooperative[owner].append(f"{module}:{mode.lineno}")
                else:
                    unread.extend(
                        f"{owner} ({module}:{k.value.lineno})"
                        for k in child.keywords
                        if k.arg is None and not is_own_launch_config(k.value)
                    )
            visit(child, module, owner)

    for path in sorted(root.rglob("*.py")):
        module = ".".join(path.relative_to(root).with_suffix("").parts)
        visit(ast.parse(path.read_text()), module, module)
    return Launches(dict(cooperative), unread)


def class_name(cls: type) -> str:
    """``cls`` named as ``scan_launches`` names an owner: module.Class under mega_decode."""
    return f"{cls.__module__.removeprefix('mega_decode.')}.{cls.__qualname__}"


def package_classes(root: Path) -> dict[str, type]:
    """Every class the modules under the package directory ``root`` define, by ``class_name``,
    once every file ``scan_launches`` reads is imported (a namespace package's too), so that
    ``type.__subclasses__`` sees every subclass whatever the import form."""
    classes = {}
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root.parent).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        for value in vars(importlib.import_module(name)).values():
            if isinstance(value, type) and value.__module__ == name:
                classes[class_name(value)] = value
    return classes


def subclasses(cls: type) -> set[type]:
    """Every class inheriting from ``cls``, directly or not."""
    found, frontier = set(), {cls}
    while frontier:
        frontier = {sub for c in frontier for sub in c.__subclasses__()} - found
        found |= frontier
    return found


def replayed_classes() -> set[type]:
    """The classes the replays build, with their bases: the Qwen4 kinds, the one-token Inkling
    visits in both formats and ``BLOCK_KERNELS``."""
    kinds = ("mlp", "gdn", "indexed", "gdn-visit", "indexed-visit")
    ops = [qwen4_launch(kind).op for kind in kinds]
    ops += [
        inkling_kernel(full, messages, experts=experts)
        for full, messages in LAYER_KINDS.values()
        for experts in ("nvfp4", "mxfp8")
    ]
    ops += [inkling_kernel(False, False, *kernel) for kernel in BLOCK_KERNELS]
    return {cls for op in ops for cls in type(op).__mro__}


def subject_and_reason(bullet: str) -> tuple[str, str]:
    """A "Not covered" bullet's first sentence, which names what it lists, and the rest."""
    subject, *reason = re.split(r"\.(?:\s|$)", bullet, maxsplit=1)
    return subject, "".join(reason)


def listed_owners(root: Path) -> dict[str, str]:
    """The launch owners (a module, or module.Class, under ``root``) that a bullet of the "Not
    covered" list of ``schedule_liveness``'s docstring names in double backticks in its first
    sentence, each with its bullet; a name in the rest of a bullet, its reason, lists nothing."""
    _, listed = schedule_liveness.__doc__.split("Not covered", 1)
    owners = {}
    for bullet in listed.split("\n- ")[1:]:
        subject, _ = subject_and_reason(bullet)
        for name in re.findall(r"``([\w.]+)``", subject):
            modules = (name, name.rpartition(".")[0])
            if any((root / m.replace(".", "/")).with_suffix(".py").is_file() for m in modules):
                owners[name] = bullet
    return owners


def reason_error(owner: str, bullet: str) -> str | None:
    """Why the "Not covered" bullet naming ``owner`` does not give its reason, or None: a
    bullet gives one in at least eight words, besides names, after the first sentence, and
    where it says that a check covers the launch (or rejects it), it names the check's tests,
    each one of this module's. Whether the reason holds is for its reviewers."""
    _, reason = subject_and_reason(bullet)
    tests = re.findall(r"``(test_\w+)``", reason)
    reason = re.sub(r"``[\w.]+``", "", reason)
    if len(re.findall(r"[A-Za-z]{2,}", reason)) < 8:
        return f"{owner} is listed without its reason"
    if re.search(r"\b(check|reject)", reason) and not tests:
        return f"{owner}'s reason says a check covers it, but names no test"
    if missing := [name for name in tests if not callable(globals().get(name))]:
        return f"{owner}'s reason names {', '.join(missing)}, not tests of {__name__}"
    return None


def test_launch_scan_names_owners_and_refuses_unread_options(tmp_path):
    """``scan_launches`` on a synthetic package: a cooperative launch is named by the class
    holding it, a literal ``cooperative=False`` is no cooperative launch, and options passed as
    ``**cfg`` or ``**self.policy.launch_config(...)`` rather than ``**self.launch_config(...)``
    are refused unless the launch also passes ``cooperative=``."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text(
        "class Direct:\n"
        "    def run(self):\n"
        "        self.kernel().launch(**self.launch_config(1), cooperative=True)\n"
        "class Indirect:\n"
        "    def run(self):\n"
        "        cfg = self.launch_config(1) | {'cooperative': True}\n"
        "        self.kernel().launch(**cfg)\n"
        "class Plain:\n"
        "    def run(self, cfg):\n"
        "        self.kernel().launch(**self.launch_config(1), cooperative=False)\n"
        "        self.kernel().launch(**cfg, cooperative=False)\n"
        "class Delegated:\n"
        "    def run(self):\n"
        "        self.kernel().launch(**self.policy.launch_config(1))\n"
    )
    launches = scan_launches(tmp_path)
    assert launches.cooperative == {"pkg.mod.Direct": ["pkg.mod:3"]}
    assert launches.unread == ["pkg.mod.Indirect (pkg.mod:7)", "pkg.mod.Delegated (pkg.mod:14)"]


def test_only_a_bullets_first_sentence_lists_modules_and_classes(tmp_path, monkeypatch):
    """``listed_owners`` on a synthetic package: a bullet's first sentence lists a module and a
    module.Class that exist under the root; a name only in the rest of the bullet, or one
    naming no module file, lists nothing."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("")
    doc = (
        "Not covered:\n\n"
        "- The helper (``pkg.mod``) and ``pkg.mod.Kernel`` need none. Unlike ``pkg.mod.Other``.\n"
        "- ``pkg.gone.Kernel`` has no module file.\n"
    )
    monkeypatch.setattr(schedule_liveness, "__doc__", doc)
    assert list(listed_owners(tmp_path)) == ["pkg.mod", "pkg.mod.Kernel"]


def test_a_bullets_reason_is_what_follows_its_first_sentence():
    """``reason_error``: a bullet of names whose first sentence is long gives no reason; the
    same bullet with eight words after its first sentence gives one."""
    names = "The module's helper kernels (``pkg.mod``) need no spec for any of their launches."
    assert reason_error("pkg.mod", names) == "pkg.mod is listed without its reason"
    reason = " Their CTAs meet only at grid barriers, so they drain in any order."
    assert reason_error("pkg.mod", names + reason) is None


def test_every_cooperative_launch_is_specced_or_listed():
    """Each owner of a cooperative launch in ``mega_decode`` (``scan_launches``) is replayed
    against a spec (``SPECCED_LAUNCHES``), at its one launch site, or the "Not covered" list of
    ``schedule_liveness``'s docstring names it in a bullet's first sentence (``listed_owners``),
    and each specced or listed owner launches cooperatively. This inventories owners, not launch
    sites: a listed owner's other launch sites go unchecked, and a second launch site in a specced
    owner is refused even if a bullet lists the owner. A listed owner's bullet gives its reason
    after its first sentence, and names the tests of the checks it says cover the launch
    (``reason_error``). Each subclass of a specced owner, which inherits its launch, is one the
    replays build (``replayed_classes``) or is listed; each subclass of a listed owner is listed,
    since the reason may not hold for it. Subclasses are found at run time, with every file the
    scan reads imported. A launch whose options the scan cannot read is refused. The scan reads
    only ``.launch`` calls' ``cooperative=`` keywords and their ``**`` options: it charges a launch
    made in a helper to the class or module defining the helper, not its callers, and does not see
    an aliased ``launch``, a positional mode or a ``launch_config`` override that sets the mode."""
    root = Path(mega_decode.__file__).parent
    launches, listed = scan_launches(root), listed_owners(root)
    errors = [
        f"{owner} launches cooperatively ({', '.join(sites)}), but no spec replays it and no "
        "first sentence of a 'Not covered' bullet names it (as module or module.Class)"
        for owner, sites in launches.cooperative.items()
        if owner not in SPECCED_LAUNCHES | listed.keys()
    ]
    errors += [
        f"{owner} launches cooperatively at {', '.join(sites)}, but its spec replays one launch"
        for owner, sites in launches.cooperative.items()
        if owner in SPECCED_LAUNCHES and len(sites) > 1
    ]
    errors += filter(None, (reason_error(owner, bullet) for owner, bullet in listed.items()))
    classes, replayed = package_classes(root), set(map(class_name, replayed_classes()))
    inherited = {  # a subclass -> the specced or listed owner whose launch it inherits
        class_name(cls): owner
        for owner in sorted(SPECCED_LAUNCHES | listed.keys())
        if owner in classes
        for cls in subclasses(classes[owner])
    }
    errors += [
        f"{cls} inherits {owner}'s cooperative launch, but "
        f"{'no replay builds it' if owner in SPECCED_LAUNCHES else 'the reason need not hold'}"
        " and the 'Not covered' list does not name it"
        for cls, owner in sorted(inherited.items())
        if cls not in listed and not (owner in SPECCED_LAUNCHES and cls in replayed)
    ]
    errors += [
        f"stale: {owner} {'is specced' if owner in SPECCED_LAUNCHES else 'is listed'} but "
        "launches nothing cooperatively"
        for owner in sorted(SPECCED_LAUNCHES | listed.keys())
        if owner not in launches.cooperative and owner not in inherited
    ]
    errors += [
        f"{site} passes launch options the scan cannot read; pass cooperative= to the launch"
        for site in launches.unread
    ]
    assert not errors, "\n".join(errors)


# ---------------------------------------------------------------------------- the checker


def programs_of(*steps: list[Phase]) -> list[Program]:
    """One compute program per CTA, each phase a row of its own."""
    return [
        Program(
            cta,
            "compute",
            tuple(Step((cta, row), (phase,), row) for row, phase in enumerate(phases)),
        )
        for cta, phases in enumerate(steps)
    ]


def word(name: str) -> frozenset:
    return frozenset({(name, 0)})


def test_a_word_nobody_publishes_is_named():
    report = check(programs_of([Phase(needs=word("a"))], [Phase(gives=word("b"))]))
    (blocked,) = report.stuck
    assert (blocked.program.cta, blocked.step, blocked.missing) == (0, 0, word("a"))
    assert not blocked.owed_by() and not blocked.caveat()
    assert '"never published" [label="a[0]"]' in report.wait_cycle


def test_a_stall_at_a_last_finisher_poll_is_marked_possibly_spurious():
    report = check(programs_of([Phase(needs=word("a"), conditional=True)]))
    (blocked,) = report.stuck
    assert blocked.missing == word("a")
    assert blocked.caveat() == " (a last-finisher poll: only the item that counts last polls here)"
    assert blocked.caveat() in str(blocked) and blocked.caveat() in report.wait_cycle


def test_a_wait_for_the_programs_own_later_row_names_the_row_and_phase():
    row = Step("row", (Phase(), Phase(needs=word("a"))), 0, "FIRST(0, 0)")
    later = Step("later", (Phase(gives=word("a")),), 1, "SECOND(0, 0)")
    report = check([Program(0, "compute", (row, later))])
    (blocked,) = report.stuck
    assert str(blocked) == "CTA 0 compute at FIRST(0, 0) (its row 0), phase 2 of 2 waits for a[0]"
    assert blocked.owed_by() == [later]
    assert '-> "CTA 0 compute at SECOND(0, 0) (its row 1)" [label="a[0]"]' in report.wait_cycle
    assert '[label="runs after"]' in report.wait_cycle


def test_a_chain_entering_a_program_at_its_later_row_names_the_row_order_once():
    report = check(
        programs_of(
            [Phase(needs=word("b"))], [Phase(needs=word("a")), Phase(gives=word("a") | word("b"))]
        )
    )
    assert report.wait_cycle.count('[label="runs after"]') == 1, report.wait_cycle


def test_a_word_published_twice_is_reported():
    report = check(programs_of([Phase(gives=word("a"))], [Phase(gives=word("a"))]))
    assert not report.stuck
    (again,) = report.republished
    assert again.word == ("a", 0)
    assert sorted(who[:5] for who in (again.first, again.second)) == ["CTA 0", "CTA 1"]


def test_an_empty_word_span_waits_for_nothing():
    assert not word_span("proj", 5, 0, unit=32)


def test_a_publish_of_part_of_a_unit_is_rejected():
    assert published_span("proj", 64, 64, 32, spec="spec") == {("proj", 2), ("proj", 3)}
    with pytest.raises(ValueError, match=r"spec: proj\[64:80\] is not whole 32-word units"):
        published_span("proj", 64, 16, 32, spec="spec")


def test_a_stale_slot_read_is_reported():
    phases = [Phase(stores={"xs": "mine"}), Phase(stores={"xs": "yours"}, joins=True)]
    report = check(programs_of([*phases, Phase(loads={"xs": "mine"}, joins=True)]))
    (race,) = report.races
    assert (race.slot, race.kind, race.expected, race.held) == ("xs", "stale", "mine", "yours")
    assert "(its row 1)" in race.writer and "(its row 2)" in race.reader


def test_load_phases_that_never_wait_are_rejected():
    def publishing_load(row, cta):
        return {"load": [Phase(gives=word("w"))], "compute": [Phase()]}

    with pytest.raises(ValueError, match="load phases that never wait are not modeled"):
        cta_programs([[[0, 0, 0]]], publishing_load)


def test_a_row_whose_load_role_waits_needs_compute_phases_to_take_the_ring():
    def load_only(row, cta):
        return {"load": [Phase(needs=word("expert_ids"))]}

    with pytest.raises(ValueError, match="the load role waits, compute does not"):
        cta_programs([[[0, 0, 0]]], load_only)


def test_a_store_over_unjoined_readers_is_reported():
    store, read = Phase(stores={"xs": "mine"}), Phase(loads={"xs": "mine"}, joins=True)
    report = check(programs_of([store, read, Phase(stores={"xs": "yours"})]))
    (race,) = report.races
    assert (race.slot, race.kind, race.expected, race.held) == ("xs", "rewrite", "yours", "mine")
    assert "(its row 2)" in race.writer and "(its row 1)" in race.reader
    assert check(programs_of([store, read, Phase(stores={"xs": "yours"}, joins=True)])).clean


def test_a_read_before_its_writers_join_is_reported():
    """Only a phase that joins publishes the role's stores to its threads. A phase that loads
    and stores has no barrier between them: its stores stay unjoined, and it does not join
    earlier ones; a store of the slot it loads overwrites what its own threads read."""
    store, read = Phase(stores={"xs": "mine"}), Phase(loads={"xs": "mine"})
    report = check(programs_of([store, read]))
    (race,) = report.races
    assert (race.slot, race.kind, race.expected) == ("xs", "unjoined", "mine")
    assert "(its row 0)" in race.writer and "(its row 1)" in race.reader
    assert check(programs_of([store, BARRIER, read])).clean
    a, b = {"a": 1}, {"b": 2}
    for phases in (
        [Phase(stores=a), Phase(stores=b, loads=a)],
        [Phase(stores=a), BARRIER, Phase(loads=a, stores=b), Phase(loads=b)],
    ):
        (race,) = check(programs_of(phases)).races
        assert race.kind == "unjoined", str(race)
    (race,) = check(programs_of([Phase(stores=a), BARRIER, Phase(loads=a, stores=a)])).races
    assert race.kind == "rewrite", str(race)


def test_two_unjoined_stores_to_a_slot_are_reported():
    """Either of two stores no barrier separates may land last: store(A); store(B); barrier;
    load(B) races, though the load expects what the model stored last."""
    phases = [Phase(stores={"xs": "zeros"}), Phase(stores={"xs": "row"}), BARRIER]
    (race,) = check(programs_of([*phases, Phase(loads={"xs": "row"})])).races
    assert (race.slot, race.kind, race.held, race.expected) == ("xs", "overwrite", "zeros", "row")
    assert "(its row 1)" in race.writer and "(its row 0)" in race.reader
    phases.insert(1, BARRIER)
    assert check(programs_of([*phases, Phase(loads={"xs": "row"})])).clean


def test_a_word_one_phase_publishes_twice_is_rejected():
    assert distinct([("o_in", 1), ("o_in", 2)], "spec") == {("o_in", 1), ("o_in", 2)}
    with pytest.raises(ValueError, match=r"spec: one phase publishes o_in\[1\] more than once"):
        distinct([("o_in", 1), ("o_in", 2), ("o_in", 1)], "spec")


def test_items_counting_on_another_heads_counter_are_rejected():
    """Spec test: the ATTN items of the shipped 48-CTA T=2 table counting on interleaved
    counters (item ``kvh * splits + split`` on counter ``item % kv_heads``). Every counter still
    gets ``splits`` distinct counts, but none is one head's alone (``counter_error``)."""
    op = inkling_kernel(False, False, 2)
    programs = block_visit_programs(op, inkling_lists(op, 48), pos=BLOCK_POS)
    newest = attention_splits(op, BLOCK_POS)[1]
    assert inkling_block_liveness.counter_error(op, newest, programs) is None

    def interleave(phase: Phase, kvh: int, split: int) -> Phase:
        if ("counted", kvh, split) not in phase.gives:
            return phase
        item = kvh * op.splits + split
        return replace(
            phase, gives=frozenset({("counted", item % op.kv_heads, item // op.kv_heads)})
        )

    def recount(step: Step) -> Step:
        if step.row[0] != attn_half.ATTN:
            return step
        return replace(step, phases=tuple(interleave(p, *step.row[1:]) for p in step.phases))

    moved = [replace(p, steps=tuple(map(recount, p.steps))) for p in programs]
    error = inkling_block_liveness.counter_error(op, newest, moved)
    assert error is not None and error.startswith("the ATTN items of kv head 0 count"), error


def test_heads_sharing_an_int32_merge_counter_are_rejected(monkeypatch):
    """Spec test: the shipped 48-CTA T=2 table with two kv heads on each int32 counter, as
    ``count + 2 * (kvh // 2)`` in ``merge_if_last`` and ``counter_word`` would put them. Each
    head's items still count once on their own logical counter (``counter_error``)."""
    op = inkling_kernel(False, False, 2)
    programs = block_visit_programs(op, inkling_lists(op, 48), pos=BLOCK_POS)
    last = op.splits - 1

    def items(kvh: int) -> tuple:  # in split order, the last merging the head's rows
        adds = ((2 * (kvh // 2), 1),)
        merged = tuple(head_rows(op, kvh))
        return tuple((split, adds, merged if split == last else ()) for split in range(op.splits))

    packed = tuple(((1, last, items(kvh)),) for kvh in range(op.kv_heads))
    monkeypatch.setattr(inkling_block_liveness, "merge_counters", lambda op, newest: packed)
    monkeypatch.setattr(
        inkling_block_liveness, "counter_word", lambda word: ("count", word[1] // 2)
    )
    newest = attention_splits(op, BLOCK_POS)[1]
    error = inkling_block_liveness.counter_error(op, newest, programs)
    assert error == "kv heads [0, 1] add to one int32 counter", error


def test_each_split_adds_one_to_its_heads_counter_whichever_split_is_newest():
    """The kernel's ``merge_if_last`` run on the host (``merge_counters``) with the newest
    split of position zero, of a position whose newest split is not the last, and of the last
    position: each item of a kv head adds one to the head's own counter
    (``merge_counter_error``), the count the last-finisher merge waits to fill, and whichever
    of the head's items arrives last, in epoch 1 and then epoch 2 on zeroed counters, it alone
    merges, and its compute warps write each of the head's rows once."""
    op = inkling_kernel(False, False, 2)
    newest = [attention_splits(op, pos)[1] for pos in (0, 65, CONTEXT - op.tokens)]
    assert newest[0] == 0 < newest[1] < newest[2] == op.splits - 1, newest
    for split in newest:
        assert inkling_block_liveness.merge_counter_error(op, split) is None


def test_a_merge_poll_leaves_the_winner_only_for_partials_published_before_counting():
    """``last_finisher_polls`` drops a candidate's conditional poll of a partial only if an ATTN
    item of the head publishes it in an earlier phase than the one in which it counts, and only
    on ATTN rows: another row's conditional poll is left whole."""
    partial, gate = word("attn"), word("gate")
    count, poll = (
        Phase(gives=frozenset({("counted", 0, 0)})),
        Phase(partial | gate, conditional=True),
    )

    def item(*phases: Phase) -> list[Program]:
        attention = Step((attn_half.ATTN, 0, 0), phases, 0)
        gating = Step("gate", (Phase(gives=gate),))
        return [Program(0, "compute", (attention,)), Program(1, "compute", (gating,))]

    (proven, _) = last_finisher_polls(item(Phase(gives=partial), count, poll))
    assert proven.steps[0].phases[2].needs == gate
    other = Program(2, "compute", (Step((attn_half.OPROJ, 0, 0), (poll,), 0),))
    (_, _, kept) = last_finisher_polls([*item(Phase(gives=partial), count, poll), other])
    assert kept == other
    report = check(last_finisher_polls(item(count, poll, Phase(gives=partial))))
    (blocked,) = report.stuck
    assert blocked.missing == partial and blocked.caveat()


def test_a_release_publishes_only_joined_cell_accesses():
    """One thread releasing a flag for its role (``Phase.releases``) orders the role's cell
    accesses only up to its last join: without one between the payload's writes and the
    release, the reader is unordered with them. Threads publishing their own words need none."""
    cell, flag = frozenset({"payload"}), word("flag")
    reader = [Phase(needs=flag, reads=cell)]
    for release, clean in ((Phase(gives=flag, releases=True), False),
                           (Phase(gives=flag, joins=True, releases=True), True),
                           (Phase(gives=flag), True)):  # fmt: skip
        report = check(programs_of([Phase(writes=cell), release], reader))
        assert report.clean == clean, str(report)
    report = check(
        programs_of([Phase(writes=cell, gives=flag, joins=True, releases=True)], reader)
    )
    (race,) = report.races
    assert (race.cell, race.access) == ("payload", "reads"), str(race)


def test_shared_cell_needs_a_wait_between_its_writer_and_reader():
    cell = frozenset({"payload"})
    writer = [Phase(writes=cell, gives=word("flag"))]
    report = check(programs_of(writer, [Phase(needs=word("flag"), reads=cell)]))
    assert report.clean, str(report)
    report = check(programs_of(writer, [Phase(reads=cell)]))
    assert not report.stuck
    (race,) = report.races
    assert (race.cell, race.access) == ("payload", "reads")
    assert race.writer.startswith("CTA 0") and race.accessor.startswith("CTA 1")

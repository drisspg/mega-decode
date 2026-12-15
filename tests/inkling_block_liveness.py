"""Dependency spec of Inkling's multi-token (block) visit launches for ``schedule_liveness``.

``block_visit_programs`` restates the waits and publishes of the warp-MMA kernels
``InklingMultiVisitKernel`` and ``InklingMultiQuantVisitKernel`` in ``CtaWalk`` (T = 2, 4, 8 share
one code path; bf16, NVFP4 and MXFP8 experts differ only in the ``meta`` ring, which no wait
depends on), and those of the static native schedule ``InklingMultiTcVisitKernel``, which
replaces their expert rows, in ``TcCtaWalk``. Each method names the kernel methods to compare
(see ``schedule_liveness``'s assumptions).

Words. A row publishes every token's words of a 32-word tile together, so a word is
``(buffer, tile)``: the tagged index of the kernel's own arithmetic within one token's part of
the buffer, divided by the tile (``span``; ``published`` rejects a publish of part of a tile).
``scratch_words`` maps each buffer of ``op.scratch_shapes`` to its words. The other words:

- ``attn``: both ``attn_o`` and ``attn_ml`` of an ATTN item.
- ``down`` is keyed by union slot, not by the routed entry ``token * top_k + rank`` the kernel
  indexes: every entry belongs to exactly one live slot and every live slot holds an entry,
  so REDUCE waits for exactly the live slots' DOWN items.
- ``out``: 16 columns of the untagged output (and of the convolution ring) that a REDUCE row
  writes. Nothing waits for them; the checker reports columns two rows write.
- ``counted`` and ``act_done`` stand for the atomic counts of ``merge_if_last`` and ``gateup_tc``,
  ``union_built`` and ``at union_built`` for the CTA's barrier of that name and the roles waiting
  at it, ``ring`` for the stages the load warp streams for one row, and ``acc``, ``down_b`` and
  their ``free`` words for the stages of the native kernel's two-stage rings, ``ew drained``
  for the ``ew`` ring.

Run-time values (``block_visit_programs``): ``pos``, the position of the block's first token,
decides which KV splits hold cached blocks, which split is the newest and which partial guards
the KV block holding ``pos``; ``union``, the distinct experts the block's tokens routed to,
decides which GATEUP and DOWN rows run, and the tokens routed to each of them (``slot_counts``)
which rows the static NVFP4 schedule quantizes and which CTA does. Block count, block
boundary, layer-0 embedding and the cache length change no wait.

Slots ``("xs", row)``, one per xs row, as the kernel writes them. QKV, MSGDOWN and warp-MMA GATEUP
rows read the rows a copy left in xs (rows ``0 .. tokens``, or a prologue query's); a native GATEUP
reads the W13 operand that the union build stages in ``EX`` over the first xs rows, as many as its
bytes cover. The attention prologue normalizes each of its rows into the xs row of the same index;
a ROUTER row keeps its token's input in row ``token`` and, tile 0 without messages, shares it, as
the MLP gather does with messages: quantized through row ``tokens + token`` (warp MMA) or straight
into ``xin`` (native). A warp-MMA DOWN stages its slot's activations in rows ``tokens ..``; a
native MXFP8 GATEUP stages its SwiGLU columns in ATT, ``("att", "swiglu")``, the only use of ATT
modeled here. A role's warps read each other's stores before most publications (the prologues, the
gathers, the shares, the scores, the epilogue): the stores, the loads behind a join and the
publication behind another are three phases. The third join is not enforced: a flag's payloads are
not cells (``schedule_liveness``), so the spec passes without it. Not modeled: RED (``cta_sum`` and
``cta_max``, the routing's chosen words, the last finisher's flag), UNI, ROUTE, AMAX, SCALES, ATT
as the GEMVs' ``finish`` and GATEMIX use it, the convolution rings ``ring_attn`` and ``ring_mlp``
(``block_conv``: the warps write rows, join, and read each other's rows before publishing), and the
alternation of the two SCORES buffers over an ATTN item's KV blocks. ATTN items keep their head
vectors and scores, OPROJ its inputs and a native DOWN its staged activations in buffers over xs
whose rows the spec does not resolve, so they rewrite every row, and a projection queued behind
them on its CTA reads other content (``megakernel.block_attention_lists``). Every reader ends at a
barrier before the row ends, so the storing phases join, and every copy into xs ends at one before
its readers. With messages the copies follow ``xs_src`` as the kernel does: it does not see ATTN,
OPROJ or ROUTER rewrite xs, which is what makes the order matter.

``schedule_liveness``'s docstring lists this spec's assumptions, among them those on the
native rings and the last-finisher counter, and the dynamic expert queue it rejects.
"""

from collections import defaultdict
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import replace
from functools import cache
from types import FunctionType, SimpleNamespace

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
    GATE_SPLITS,
    GATE_TILES,
    GATEMIX,
    GATES,
    MIX_STAGES,
    MLP_GATE,
    MSGDOWN,
)
from mega_decode.inkling.dynamic_moe import InklingDynamicTcVisitKernel
from mega_decode.inkling.mlp_half import DOWN, GATEUP, ROUTER
from mega_decode.inkling.multi_kernel import (
    ATTN_GATHER,
    ATTN_PROLOGUE,
    DOWN_TILES,
    MLP_GATHER,
    MLP_PROLOGUE,
    MSG_PROLOGUE,
    REDUCE,
    InklingMultiVisitKernel,
)
from mega_decode.inkling.multi_tc_kernel import (
    B_STAGE_BYTES,
    SLOT_LINE_I32,
    SLOT_LINE_I64,
    TC_M,
    InklingMultiTcVisitKernel,
)
from mega_decode.megakernel.constants import BLOCK, COMPUTE_WARPS, HEAD_DIM, ROWS
from mega_decode.megakernel.formats import NVFP4

from . import inkling_liveness
from .inkling_liveness import attention_ranges, is_mlp_row, row_label, split_span, stream_of
from .schedule_liveness import (
    BARRIER,
    NO_WORDS,
    Phase,
    Program,
    Step,
    check_operands,
    distinct,
    published_span,
    show_words,
    tile_ranges,
    word_span,
)

XS = "xs"
OPS = inkling_liveness.OPS | {REDUCE: "REDUCE"}
OUT_COLUMNS = ROWS // 2  # the columns of an ``out`` word: a native split REDUCE row's


def span(name: str, start: int, count: int, unit: int = ROWS) -> frozenset:
    """The ``unit``-word tiles of buffer ``name`` that hold words ``[start, start + count)``."""
    return word_span(name, start, count, unit)


def published(name: str, start: int, count: int, unit: int = ROWS) -> frozenset:
    """``span`` of a publish, which must cover whole tiles."""
    return published_span(name, start, count, unit, spec=__file__)


def union_of(sets: Iterable[frozenset]) -> frozenset:
    return frozenset().union(*sets)


def is_native(op: InklingMultiVisitKernel) -> bool:
    return isinstance(op, InklingMultiTcVisitKernel)


def scratch_words(op: InklingMultiVisitKernel) -> dict[str, tuple[str, int] | None]:
    """How the spec covers each buffer of ``op.scratch_shapes``: the name of its words here and
    how many of them a launch publishes when every split and slot is live, or None for a
    buffer whose words are not units of its index (an untagged payload, a counter, flags one
    slot publishes on a line of its own). Raises ValueError for a buffer the spec does not
    know, or one that does not hold whole units."""
    nt = op.tokens
    units = {
        "proj": nt * ROWS,
        "attn_o": nt * HEAD_DIM,
        "attn_ml": nt * 2,
        "o_part": nt * ROWS,
        "kv_new": nt * 2 * HEAD_DIM,  # a kv head's K row and V row
        "resid": nt * ROWS,
        "o_in": HEAD_DIM // 2,  # bf16 pairs of a (token, q head)
        "flags": 1,
        "logits": ROWS,
        "union": op.union_words,  # CTA 0 publishes it whole
        "act": nt * ROWS // 2,
        "down": ROWS,  # every routed entry in its slot's words
        "h_part": nt * ROWS,
        "gated": nt * MIX_STAGES * ROWS,
    }
    unindexed = {"count", "xin", "xraw", "msg_raw", "msg_xin"}
    if is_native(op):
        unindexed |= {"act_q", "act_s", "act_amax", "act_ready", "act_done"}
        if op.experts_format == NVFP4:
            units["act"] = nt * TC_M // 4  # a native GATEUP tile: TC_M rows of bf16 pairs
        else:
            unindexed.add("act")  # MXFP8 activations are stored untagged
    words = {}
    for name, size in op.scratch_shapes.items():
        if name in unindexed:
            words[name] = None
            continue
        if name not in units:
            raise ValueError(f"{__file__}: scratch_words has no unit for scratch buffer {name}")
        count, rest = divmod(size, units[name])
        if rest:
            raise ValueError(
                f"{__file__}: {name} holds {size} words, not whole units of {units[name]}"
            )
        if name == "o_part":  # sized for O_SPLITS splits; up to four tokens project in halves
            count = count * op.o_splits // O_SPLITS
        words[name] = ("attn" if name.startswith("attn_") else name, count)
    return words


def quantizes(op: InklingMultiTcVisitKernel, grid: int, tile: int, slot: int) -> bool:
    """Whether the static NVFP4 schedule's CTA quantizes its share of routed rows after
    GATEUP(tile, slot) (``InklingMultiTcVisitKernel.mlp_row_tokens``): the row is among the
    last ``grid`` W13 tiles, which the kernel takes to be its CTA's last GATEUP row."""
    return slot * op.gate_tiles + tile + grid >= op.slots * op.gate_tiles


def quantized_tasks(op: InklingMultiTcVisitKernel, grid: int, union: int, cta: int) -> range:
    """The routed-row tasks CTA ``cta`` of the static NVFP4 schedule quantizes at union size
    ``union`` (``InklingMultiTcVisitKernel.mlp_row_tokens``): task ``(cta - union * gate_tiles) %
    grid`` and every ``grid``-th after it. Task ``t`` is routed row ``t // union`` of slot
    ``t % union``, quantized if the slot holds that row."""
    first = (cta - union * op.gate_tiles) % grid
    return range(first, union * op.tokens, grid)


def distributed(op: InklingMultiVisitKernel, grid: int) -> bool:
    """Whether each ATTN item has a CTA of its own, so that the head's first splits merge it
    in place rather than its last finisher (``merge_if_last``)."""
    return grid >= op.kv_heads * op.splits


def gather_kind(code: int) -> int | None:
    """The gather a CTA of a launch with message gates runs before its first row of this kind
    (``compute_rows``): ATTN_GATHER before an attention row (``attn_gather_shared``),
    MLP_GATHER before an expert-half row (``InklingKernel.gather``), none before a message
    item. Once a CTA has run an expert-half row, an attention row gathers nothing."""
    if code in (MSGDOWN, GATEMIX):
        return None
    return ATTN_GATHER if code < ROUTER else MLP_GATHER


def gather_flags(op: InklingMultiVisitKernel, kind: int) -> int:
    """How many flags gather ``kind`` publishes (``flag_layout``): one per (stream, token) for
    ATTN_GATHER, per token for MLP_GATHER. Flag ``i`` is CTA ``i % grid``'s."""
    return op.flag_layout(kind)[1]


def mlp_prologue_token(op: InklingMultiVisitKernel, grid: int, cta: int) -> int | None:
    """The token whose MLP_PROLOGUE flag CTA ``cta`` publishes at its first MLP row with
    message gates (``mlp_token_rows``, ``publish_rows``): the last ``tokens`` CTAs'."""
    return grid - 1 - cta if cta >= grid - op.tokens else None


def attention_splits(op: InklingMultiVisitKernel, pos: int) -> tuple[int, int, int | None]:
    """The number of splits with cached blocks, the split holding the new keys, and the split
    reading the cache block to be overwritten (``split_blocks``, ``acquire_pos_block``)."""
    first, blocks, per = split_span(op, pos)
    cached = (blocks + per - 1) // per
    reader = (pos // BLOCK - first) // per if pos % BLOCK else None
    return cached, min(cached, op.splits - 1), reader


@cache
def counter_items(name: str, owner: int, items: int) -> frozenset:
    """Keep each atomic counter's contributions distinct from those of its neighbors."""
    return frozenset((name, owner, item) for item in range(items))


# The int32 counter each ``counter_items`` name adds to: its buffer of int64 words and the
# int32 stride between owners (``merge_if_last``: ``count + 2 * kvh``, which ``counter_error``
# compares with the kernel's own arithmetic; ``gateup_tc``: ``act_done + slot * SLOT_LINE_I32``).
COUNTERS = {"counted": ("count", 2), "act_done": ("act_done", SLOT_LINE_I32)}


def counter_word(word: tuple) -> tuple[str, int]:
    """The buffer and int64 word holding the counter a ``counter_items`` word adds to."""
    name, owner, _ = word
    buffer, stride = COUNTERS[name]
    return buffer, owner * stride // 2


def host_body(method, **stubs) -> FunctionType:
    """The integer body of the kernel method ``method`` to run on the host: its undecorated
    code (``__wrapped__``) over the module's globals with ``stubs`` (``cute``, ``cutlass``,
    ...) in their place."""
    raw = method.__wrapped__
    return FunctionType(raw.__code__, raw.__globals__ | stubs, raw.__name__)


def head_rows(op: InklingMultiVisitKernel, kvh: int) -> list[tuple[int, int, int]]:
    """``(q head, token, column)`` of each 32-column stripe that kv head ``kvh``'s merge writes."""
    heads = range(kvh * op.group, (kvh + 1) * op.group)
    return [(hq, t, d) for hq in heads for t in range(op.tokens) for d in range(0, HEAD_DIM, 32)]


@cache
def merge_counters(op: InklingMultiVisitKernel, newest: int) -> tuple[tuple[tuple, ...], ...]:
    """``(epoch, last, items)`` runs of kv head ``kvh``'s ATTN items, at ``[kvh]``, with split
    ``newest`` holding the new keys, from running the integer body of the kernel's
    ``merge_if_last`` on the host for a grid with fewer CTAs than items. For each split ``last``,
    the head's items arrive in split order but for ``last``, which arrives last, in epoch 1
    and then epoch 2 on counters that start at zero. ``items`` holds ``(split, adds, merged)``
    in arrival order: the int32 atomic adds ``(offset in count, increment)`` of the item's
    compute warps and the ``(q head, token, column)`` each warp's lane 0 merges. The warps run
    one after another, warp 0 first: ``csync.sync`` does nothing, ``cute``'s pointer and tensor
    calls become host stubs, ``Int32`` and ``Float32`` Python numbers, the atomic add a counter
    per offset that returns its old count, a pointer recast anywhere but in ``p.count`` an
    error, and ``merge_head_token`` a recorder."""
    count, flag, added, merged = defaultdict(int), {}, [], []

    def atomic_add(address: int, value: int, **_) -> int:
        added.append((address, value))
        count[address] += value
        return count[address] - value

    def recast_ptr(pointer: str, **_) -> int:  # offsets in ``p.count``, the only counters
        if pointer != "count":
            raise ValueError(f"{__file__}: merge_if_last counts in p.{pointer}, not p.count")
        return 0

    cute = SimpleNamespace(
        arch=SimpleNamespace(grid_dim=lambda: (1, 1, 1), atomic_add=atomic_add),
        make_tensor=lambda *_: flag,
        make_layout=lambda *_: None,
        size=lambda *_: 1,
        recast_ptr=recast_ptr,
    )
    cutlass = SimpleNamespace(
        range=lambda start, stop, step, **_: range(start, stop, step),
        select_=lambda c, a, b: a if c else b,
    )
    body = host_body(
        InklingMultiVisitKernel.merge_if_last, cute=cute, cutlass=cutlass, Int32=int, Float32=float
    )
    names = ("group_rows", "kv_heads", "splits", "mergers", "group", "head_token")
    kernel = SimpleNamespace(
        **{name: getattr(op, name) for name in names},
        csync=SimpleNamespace(sync=lambda: None),
        merge_head_token=lambda p, hq, t, newest, epoch, lane, d: merged.append((hq, t, d)),
    )
    p = SimpleNamespace(
        red=SimpleNamespace(iterator="red"), count=SimpleNamespace(iterator="count")
    )
    heads = []
    for kvh in range(op.kv_heads):
        runs = []
        for last in range(op.splits):
            count.clear()
            order = [split for split in range(op.splits) if split != last] + [last]
            for epoch in (1, 2):
                items = []
                for split in order:
                    for warp in range(COMPUTE_WARPS):
                        body(kernel, p, kvh, split, newest, epoch, 32 * warp, warp, 0)
                    items.append((split, tuple(added), tuple(sorted(merged))))
                    added.clear()
                    merged.clear()
                runs.append((epoch, last, tuple(items)))
        heads.append(tuple(runs))
    return tuple(heads)


def merge_counter_error(op: InklingMultiVisitKernel, newest: int) -> str | None:
    """Why the kernel's ATTN items (``merge_counters``), with split ``newest`` holding the new
    keys, do not each add one to their own head's int32 counter, the one ``counter_word``
    names and no other head's, with only the item that fills the counter, whichever split
    arrives last and in either epoch, merging, each of its head's rows once (``head_rows``);
    or None."""
    owners = defaultdict(list)  # an int32 counter -> the kv heads adding to it
    for kvh, runs in enumerate(merge_counters(op, newest)):
        for epoch, last, items in runs:
            for split, adds, merged in items:
                if len(adds) != 1 or adds[0][1] != 1:
                    return (
                        f"ATTN item ({kvh}, {split}) adds {list(adds)} (int32 counter, "
                        f"increment) with split {newest} the newest, not one unit increment"
                    )
                if list(merged) != (head_rows(op, kvh) if split == last else []):
                    return (
                        f"in epoch {epoch}, with split {last} of kv head {kvh} arriving last, "
                        f"split {split} merges (q head, token, column) {list(merged)}, not "
                        + ("each of the head's once" if split == last else "none")
                    )
        counters = sorted({adds[0][0] for _, _, items in runs for _, adds, _ in items})
        if len(counters) != 1:
            return f"the ATTN items of kv head {kvh} add to int32 counters {counters}"
        owners[counters[0]].append(kvh)
        if (word := counter_word(("counted", kvh, 0))) != ("count", counters[0] // 2):
            return f"kv head {kvh} adds to int32 counter {counters[0]}, not int64 word {word}"
    if shared := next((kvhs for kvhs in owners.values() if len(kvhs) > 1), None):
        return f"kv heads {shared} add to one int32 counter"
    return None


class BlockWords:
    """The words one launch's rows wait on and publish: ``op``'s index arithmetic on a grid of
    ``grid`` CTAs, at position ``pos`` of the block's first token, with ``counts[slot]`` tokens
    routed to each live expert slot."""

    def __init__(self, op: InklingMultiVisitKernel, grid: int, pos: int, counts: tuple[int, ...]):
        if pos < 0:
            raise ValueError(f"{__file__}: pos must not be negative, got {pos}")
        self.op, self.grid, self.counts = op, grid, counts
        self.union = union = len(counts)
        nt, proj = op.tokens, op.proj_offsets
        self.cached, self.newest, self.pos_reader = attention_splits(op, pos)
        self.distributed = distributed(op, grid)
        self.resid = span("resid", 0, op.hidden)
        self.logits = span("logits", 0, nt * op.experts)
        self.flags = {
            kind: self.flag_words(kind, 0, op.flag_layout(kind)[1])
            for kind in (ATTN_PROLOGUE, MLP_PROLOGUE, ATTN_GATHER, MLP_GATHER, MSG_PROLOGUE)
        }
        self.gated = [
            span("gated", s * op.hidden, op.hidden, MIX_STAGES * ROWS) for s in range(GATES)
        ]
        rank = GATE_TILES * ROWS
        self.h_part = [  # gatemix
            union_of(span("h_part", (k * GATES + s) * rank, rank) for k in range(2 * GATE_SPLITS))
            for s in range(GATES)
        ]
        self.queries = [  # prepare_queries
            union_of(
                span("proj", proj[Q] + head * HEAD_DIM, HEAD_DIM)
                | span("proj", proj[REL] + head * op.d_rel, op.d_rel)
                for head in self.heads(kvh)
            )
            for kvh in range(op.kv_heads)
        ]
        taps = op.conv_kernel
        self.new_keys = [  # prepare_conv
            union_of(
                [span("proj", proj[m] + kvh * HEAD_DIM, HEAD_DIM) for m in (K, V)]
                + [span("proj", proj[m] + kvh * taps, taps) for m in (KDYN, VDYN) if op.full]
            )
            for kvh in range(op.kv_heads)
        ]
        self.gate_sink = [  # merge_head_token
            span("proj", proj[GATE] + hq * HEAD_DIM, HEAD_DIM) | span("proj", proj[SINK] + hq, 1)
            for hq in range(op.q_heads)
        ]
        self.partials = [  # merge_head_token: lanes and splits past the newest repeat it
            frozenset(self.partial(hq, split) for split in range(self.newest + 1))
            for hq in range(op.q_heads)
        ]
        self.merge_polls = [  # what merging every query row of a kv head polls
            union_of(self.partials[hq] | self.gate_sink[hq] for hq in self.heads(kvh))
            for kvh in range(op.kv_heads)
        ]
        self.o_inputs = [  # fetch_o_inputs
            frozenset(
                self.o_in(split * op.heads_per_split + head, t)
                for head in range(op.heads_per_split)
                for t in range(nt)
            )
            for split in range(op.o_splits)
        ]
        self.o_parts = [  # reduce_attention_tokens
            frozenset(self.o_part(split, tile) for split in range(op.o_splits))
            for tile in range(op.row_tiles)
        ]
        self.slot_act = [  # fetch_act_tokens
            frozenset(self.act(slot, tile) for tile in range(op.gate_tiles))
            for slot in range(union)
        ]
        self.tile_down = [  # reduce_tokens: every entry's, so every live slot's
            frozenset(self.down(slot, tile) for slot in range(union))
            for tile in range(op.row_tiles)
        ]

    def flag_words(self, kind: int, first: int, count: int) -> frozenset:
        return span("flags", self.op.flag_layout(kind)[0] + first, count, 1)

    def flag(self, kind: int, index: int) -> frozenset:
        return self.flag_words(kind, index, 1)

    def stream_flags(self, kind: int, stream: int) -> frozenset:
        """``wait_flags`` of one stream's tokens."""
        return self.flag_words(kind, stream * self.op.tokens, self.op.tokens)

    def computes(self, split: int) -> bool:
        """Whether an ATTN item of ``split`` runs ``attention_group`` and publishes its partial:
        it has cached blocks or holds the new keys."""
        return split < self.cached or split == self.newest

    def heads(self, kvh: int) -> range:
        """The q heads of kv head ``kvh``."""
        return range(kvh * self.op.group, (kvh + 1) * self.op.group)

    def partial(self, hq: int, split: int) -> tuple:
        """``attn_o`` and ``attn_ml`` of ``attn_item(0, hq, split)``."""
        return ("attn", hq * self.op.splits + split)

    def item_partials(self, kvh: int, split: int) -> frozenset:
        """The partials ATTN item ``(kvh, split)`` publishes: its q heads', if it computes."""
        if not self.computes(split):
            return NO_WORDS
        return frozenset(self.partial(hq, split) for hq in self.heads(kvh))

    def o_in(self, hq: int, token: int) -> tuple:
        return ("o_in", token * self.op.q_heads + hq)  # merge_head_token

    def o_part(self, split: int, tile: int) -> tuple:
        return ("o_part", split * self.op.row_tiles + tile)  # attention_row

    def kv_new(self, o_split: int) -> frozenset:
        """The new K/V rows an OPROJ tile-0 item stores (``store_kv_tokens``)."""
        heads = self.op.heads_per_split // self.op.group
        return span("kv_new", o_split * heads * HEAD_DIM, heads * HEAD_DIM, HEAD_DIM)

    def pos_block_readers(self, o_split: int) -> frozenset:
        """The partials of the ATTN items that read the KV block holding ``pos``
        (``acquire_pos_block``)."""
        if self.pos_reader is None:
            return NO_WORDS
        heads = self.op.heads_per_split // self.op.group
        return frozenset(
            self.partial((o_split * heads + head) * self.op.group, self.pos_reader)
            for head in range(heads)
        )

    def act(self, slot: int, tile: int) -> tuple:
        return ("act", slot * self.op.gate_tiles + tile)  # expert_row

    def down(self, slot: int, tile: int) -> tuple:
        return ("down", slot * self.op.row_tiles + tile)  # expert_row

    def act_ready(self, slot: int) -> frozenset:
        """What a native DOWN item acquires before it stages the slot's activations
        (``prepare_down_b``): NVFP4, a flag per routed row; MXFP8, the slot's flag, which the
        GATEUP tile that counts last publishes (``gateup_tc``), so the word here is every
        tile's count."""
        if self.op.experts_format == NVFP4:
            return span("act_ready", slot * SLOT_LINE_I64, self.counts[slot], 1)
        return counter_items("act_done", slot, self.op.gate_tiles)


@cache
def block_words(
    op: InklingMultiVisitKernel, grid: int, pos: int, counts: tuple[int, ...]
) -> BlockWords:
    return BlockWords(op, grid, pos, counts)


def slot_counts(op: InklingMultiVisitKernel, union: int | Sequence[int] | None) -> tuple[int, ...]:
    """The tokens routed to each live union slot. Every token routes to ``top_k`` distinct
    experts, so the counts are 1 to ``tokens`` each and add up to ``tokens * top_k``; an int
    spreads them over that many slots as evenly as they go, None over every slot."""
    routed = op.tokens * op.top_k
    if union is None:
        union = op.slots
    if isinstance(union, int):
        if not op.top_k <= union <= op.slots:
            raise ValueError(
                f"{__file__}: a union holds {op.top_k} to {op.slots} experts, got {union}"
            )
        even, more = divmod(routed, union)
        return (even + 1,) * more + (even,) * (union - more)
    counts = tuple(union)
    if sum(counts) != routed or not all(1 <= count <= op.tokens for count in counts):
        raise ValueError(
            f"{__file__}: {op.tokens} tokens route to {op.top_k} slots each, got {counts}"
        )
    return counts


class CtaWalk:
    """One CTA's rows in both roles of the warp-MMA kernel, with the state ``compute_rows`` and
    ``load_rows`` carry from row to row. The load role (``load_rows``) streams QKV, OPROJ, ROUTER,
    MSGDOWN and GATEMIX rows and the cached blocks of an ATTN split (``load_attention``) without
    waiting; the compute phase that consumes a row's stages waits for its ``ring`` word."""

    readers = ("load",)  # the roles that wait at ``union_built`` for the compute warps

    def __init__(self, words: BlockWords, cta: int, rows: list[list[int]]):
        self.words, self.op, self.cta = words, words.op, cta
        self.rows = [tuple(row) for row in rows]
        self.mlp = False  # the CTA reached its first MLP row
        self.gathered = 0
        self.xs_src: Hashable = None  # the shared rows a copy left in xs (compute_rows)
        self.attn_f = self.mlp_f = self.msg_f = False
        self.union_built = frozenset({("union_built", cta)})
        self.built = False  # the compute warps built the union
        self.read = set()  # the roles that passed ``union_built``
        # The CTA's last ATTN item of each kv head: only it can be the head's last finisher.
        self.last_item = {row[1]: slot for slot, row in enumerate(self.rows) if row[0] == ATTN}

    def xs(self, rows: Iterable[int], content: Hashable) -> dict:
        """xs ``rows`` each holding ``content``: xs is a slot per row, as the kernel writes it,
        so that rows written apart never conflict."""
        return {(XS, row): content for row in rows}

    def all_xs(self, content: Hashable) -> dict:
        """Every xs row holding ``content``: a buffer laid over xs whose rows the spec does not
        resolve (the head vectors and scores, ``OIN``, the staged down activations)."""
        return self.xs(range(self.op.x_rows), content)

    def ring(self, slot: int) -> frozenset:
        """The stages the load warp streamed for the CTA's row ``slot``."""
        return frozenset({("ring", self.cta, slot)})

    def steps(self, row_phases) -> list[Step]:
        """A role's steps: its rows with any phase."""
        return [
            Step(row, tuple(phases), slot, row_label(OPS, row))
            for slot, row in enumerate(self.rows)
            if (phases := row_phases(slot, *row))
        ]

    def programs(self) -> list[Program]:
        compute = [Step("prologue", tuple(self.prologue())), *self.steps(self.compute_row)]
        return [
            Program(self.cta, "compute", tuple(compute)),
            Program(self.cta, "load", tuple(self.steps(self.load_row))),
        ]

    # ---------------------------------------------------------------- compute

    def prologue(self) -> list[Phase]:
        """The start of ``compute_rows``: the CTA's ``attn_prologue_row``s ``cta, cta + grid, ...``
        -> their ATTN_PROLOGUE flags and, with messages, its ``msg_prologue_row``s -> their
        MSG_PROLOGUE flags. An ``attn_prologue_row`` normalizes its row into the xs row of the
        same index (``normalize_states``) and shares it through ``xin`` behind a barrier; each
        prologue row publishes its flag behind another. Without messages ``copy_rows`` then
        polls every ATTN_PROLOGUE flag and fills xs rows ``0 .. queries * tokens``, ending at a
        barrier, as every copy into xs does."""
        op, w, grid = self.op, self.words, self.words.grid
        rows = op.queries * op.tokens
        mine = range(self.cta, rows, grid)
        own = [w.flag(ATTN_PROLOGUE, row) for row in mine]
        normalized = self.xs(mine, "attention prologue row")
        phases = [Phase(stores=normalized), Phase(loads=normalized, joins=True)] if mine else []
        if not op.messages:
            stores = self.xs(range(rows), "attention inputs")
            inputs = Phase(w.flags[ATTN_PROLOGUE], stores=stores, joins=True)
            return [*phases, Phase(gives=union_of(own), joins=bool(own)), inputs, BARRIER]
        # The CTAs past the prologue's rows share the folded messages; every block grid has them.
        folded = GATES * op.tokens
        mine = range(self.cta - rows, folded, grid - rows) if self.cta >= rows else range(0)
        own += [w.flag(MSG_PROLOGUE, index) for index in mine]
        return [*phases, Phase(gives=union_of(own), joins=bool(own))]

    def copy(self, needs: frozenset, content: Hashable, rows: range) -> list[Phase]:
        """A copy of shared rows into xs ``rows``, unless a copy left them there
        (``message_row``, ``copy_rows``, ``copy_stream``)."""
        if self.xs_src == content:
            return []
        self.xs_src = content
        return [Phase(needs, stores=self.xs(rows, content), joins=True), BARRIER]

    def message_phases(self, code: int, a: int, b: int) -> list[Phase]:
        """What a row of a launch with message gates does before its own work (``compute_rows``,
        ``message_row``):

        - a CTA's first MLP row: the last ``tokens`` CTAs poll the whole ``resid``
          (``mlp_token_rows``) -> their MLP_PROLOGUE flag (``publish_rows``).
        - MSGDOWN: a copy into xs unless xs holds it: the x half of gates 0-2 polls every
          ATTN_PROLOGUE flag, of the MLP gate every MLP_PROLOGUE flag, a folded m half its
          gate's MSG_PROLOGUE flags (``copy_stream``).
        - GATEMIX: once per CTA the ATTN_PROLOGUE (gates 0-2) or MLP_PROLOGUE flags and the
          MSG_PROLOGUE flags, which guard the untagged ``xraw`` and ``msg_raw``.
        - a CTA's first attention row (``attn_gather_shared``): owner ``cta, cta + grid, ...`` of
          a (stream, token) polls the stream's ``gated`` -> its ATTN_GATHER flag. A QKV row then
          polls its stream's ATTN_GATHER flags unless xs holds the stream.
        - a CTA's first ROUTER, GATEUP, DOWN or REDUCE row: CTA ``t < tokens`` polls the MLP
          stream's ``gated`` (``InklingKernel.gather``) -> its MLP_GATHER flag."""
        w, nt, grid = self.words, self.op.tokens, self.words.grid
        tokens = range(nt)
        phases = []
        if not self.mlp and is_mlp_row(self.op, code, a, b):
            self.mlp = True
            if (t := mlp_prologue_token(self.op, grid, self.cta)) is not None:
                row = self.xs([t], ("mlp prologue of token", t))
                phases += [
                    Phase(w.resid, stores=row, joins=True),
                    Phase(loads=row, joins=True),
                    Phase(gives=w.flag(MLP_PROLOGUE, t), joins=True),
                ]
        if code == MSGDOWN:
            if b >= GATE_SPLITS:
                s = a // GATE_TILES
                phases += self.copy(w.stream_flags(MSG_PROLOGUE, s), ("message", s), tokens)
            elif a < MLP_GATE * GATE_TILES:
                rows = range(self.op.queries * nt)
                phases += self.copy(w.flags[ATTN_PROLOGUE], "attention prologue", rows)
                self.attn_f = True
            else:
                phases += self.copy(w.flags[MLP_PROLOGUE], "mlp prologue", tokens)
                self.mlp_f = True
        elif code == GATEMIX:
            needs = NO_WORDS
            if b < MLP_GATE and not self.attn_f:
                needs, self.attn_f = w.flags[ATTN_PROLOGUE], True
            elif b >= MLP_GATE and not self.mlp_f:
                needs, self.mlp_f = w.flags[MLP_PROLOGUE], True
            if not self.msg_f:
                needs, self.msg_f = needs | w.flags[MSG_PROLOGUE], True
            if needs:
                phases.append(Phase(needs))
        elif gather_kind(code) == ATTN_GATHER:
            if self.gathered == 0:
                self.gathered = 1
                for index in range(self.cta, gather_flags(self.op, ATTN_GATHER), grid):
                    gathered = self.xs([0], ("gathered row", index))
                    phases += [
                        Phase(w.gated[index // nt], stores=gathered, joins=True),
                        Phase(loads=gathered, joins=True),
                        Phase(gives=w.flag(ATTN_GATHER, index), joins=True),
                    ]
            if code == QKV:
                s = stream_of(self.op, b)
                phases += self.copy(w.stream_flags(ATTN_GATHER, s), ("stream", s), tokens)
        elif self.gathered < 2:
            self.gathered = 2
            if (t := self.cta) < gather_flags(self.op, MLP_GATHER):
                # With messages the router's input kind, shared quantized (``share_expert_input``).
                row = self.xs([t], ("mlp input of token", t))
                phases.append(Phase(w.gated[MLP_GATE], stores=row, joins=True))
                phases += self.share_expert_input(t, row)
        return phases

    def compute_row(self, slot: int, code: int, a: int, b: int) -> list[Phase]:
        """A row of ``compute_rows``:

        - MSGDOWN (``msgdown``): xs -> its ``h_part`` tile.
        - GATEMIX (``gatemix``): all six splits of the gate's ``h_part`` -> 64 elements of
          ``gated``.
        - QKV (``attention_row``): xs -> the tile's ``proj`` words.
        - ATTN, OPROJ, ROUTER, GATEUP, DOWN and REDUCE: the methods below."""
        phases = self.message_phases(code, a, b) if self.op.messages else []
        ring = self.ring(slot)
        nt = self.op.tokens
        if code == MSGDOWN:
            gives = published("h_part", (b * GATES * GATE_TILES + a) * ROWS, ROWS)
            gate = a // GATE_TILES
            x_half = "mlp prologue" if gate == MLP_GATE else "attention prologue"
            if b < GATE_SPLITS:  # ``gate_input``: the gate's prologue query's rows
                query = self.op.gate_query[gate]
                rows = self.xs(range(query * nt, (query + 1) * nt), x_half)
            else:
                rows = self.xs(range(nt), ("message", gate))
            phases.append(Phase(ring, gives, loads=rows))
        elif code == GATEMIX:
            elements = MIX_STAGES * ROWS
            gives = published("gated", b * self.op.hidden + a * elements, elements, elements)
            phases.append(Phase(self.words.h_part[b] | ring, gives))
        elif code == QKV:
            s = stream_of(self.op, b)
            if self.op.messages:
                rows = self.xs(range(nt), ("stream", s))
            else:
                rows = self.xs(range(s * nt, (s + 1) * nt), "attention inputs")
            gives = published("proj", self.op.proj_offsets[b] + a * ROWS, ROWS)
            phases.append(Phase(ring, gives, loads=rows))
        elif code == ATTN:
            phases += self.attention(slot, a, b)
        elif code == OPROJ:
            phases += self.o_proj(slot, a, b)
        elif code == ROUTER:
            phases += self.router(slot, a, b)
        elif code in (GATEUP, DOWN):
            phases += self.expert(slot, code, a, b)
        elif code == REDUCE:
            phases += self.reduce(a)
        else:
            raise ValueError(f"{__file__}: a block visit has no op {code}")
        return phases

    def attention(self, slot: int, kvh: int, split: int) -> list[Phase]:
        """ATTN (``attention_row``). A split with cached blocks, or the newest, runs
        ``attention_group``: the kv head's Q and REL projections (``prepare_queries``) and, in
        the newest split, its K, V and dynamic taps (``prepare_conv``), into xs behind a barrier
        -> ``attn_o`` and ``attn_ml`` of its q heads and, newest split, ``kv_new``. Behind
        another, each warp reads the head vectors; with cached blocks it scores them into
        SCORES, after the head vectors in xs, which every warp reads behind a third barrier, the
        newest split with its new keys' head vectors. One store and one joined read stand for
        all of the split's KV blocks: the kernel alternates two score buffers over them, and
        that buffering is assumed.

        Then ``merge_if_last``. With a CTA per ATTN item, split ``s < mergers`` merges the head's
        query rows ``s (mod mergers)`` (``merge_head_token``): for each, the partials of splits
        ``0 .. newest`` and the q head's GATE and SINK projections -> ``o_in`` of the (q head,
        token). On a smaller grid each item counts itself after its partial and the head's last
        finisher merges all of its rows (``last_finisher_merges``). Only the last local item
        of a head can win, and it merges in its own row: it polls what the merge polls,
        conditionally on counting last (``Phase.conditional``), less the partials the head's
        items prove published before they count (``last_finisher_polls``)."""
        op, w = self.op, self.words
        heads = w.heads(kvh)
        phases = []
        if w.computes(split):
            needs = w.queries[kvh] | (self.ring(slot) if split < w.cached else NO_WORDS)
            gives = w.item_partials(kvh, split)
            if split == w.newest:
                needs |= w.new_keys[kvh]
                gives |= published("kv_new", kvh * HEAD_DIM, HEAD_DIM, HEAD_DIM)
            content = self.all_xs(("head vectors", kvh, split))
            phases.append(Phase(needs, stores=content, joins=True))
            if split < w.cached:
                scores = {(XS, "scores"): ("scores", kvh, split)}
                read = scores | (content if split == w.newest else {})  # and the new keys
                phases += [
                    Phase(loads=content, stores=scores, joins=True),
                    Phase(gives=gives, loads=read, joins=True),
                ]
            else:
                phases.append(Phase(gives=gives, loads=content, joins=True))
        if not w.distributed:
            phases.append(Phase(gives=frozenset({("counted", kvh, split)}), joins=True))
            if self.last_item[kvh] == slot:
                phases.append(Phase(w.merge_polls[kvh], conditional=True))
        elif split < op.mergers:  # four warps a row, in turns of two rows
            rows = [divmod(row, op.tokens) for row in range(split, op.group_rows, op.mergers)]
            needs = union_of(w.partials[heads[j]] | w.gate_sink[heads[j]] for j, _ in rows)
            phases.append(Phase(needs, distinct((w.o_in(heads[j], t) for j, t in rows), __file__)))
        return phases

    def o_proj(self, slot: int, tile: int, split: int) -> list[Phase]:
        """OPROJ (``attention_row``): its split's ``o_in`` into xs (``fetch_o_inputs``), which the
        GEMV reads behind a barrier -> ``o_part``; the last split polls every split's ``o_part`` of
        the tile (``reduce_attention_tokens``) -> ``resid``; tile 0 then polls the partials of the
        KV block holding ``pos`` (``acquire_pos_block``) and its heads' ``kv_new``
        (``store_kv_tokens``)."""
        op, w = self.op, self.words
        content = self.all_xs(("o_proj inputs", tile, split))
        gives = frozenset({w.o_part(split, tile)})
        needs = w.o_inputs[split] | self.ring(slot)
        phases = [
            Phase(needs, stores=content, joins=True),
            Phase(gives=gives, loads=content, joins=True),
        ]
        if split == op.o_splits - 1:
            phases.append(Phase(w.o_parts[tile], published("resid", tile * ROWS, ROWS)))
        if tile == 0:
            phases.append(Phase(w.pos_block_readers(split) | w.kv_new(split)))
        return phases

    def router(self, slot: int, tile: int, token: int) -> list[Phase]:
        """ROUTER (``mlp_row_tokens``): the whole ``resid`` (``mlp_token_rows``), with messages the
        MLP stream's ``gated`` -> the tile's ``logits`` and, tile 0 without messages, the token's
        MLP_PROLOGUE flag (``publish_rows``). The token's input row reaches xs row ``token``
        behind a barrier and the GEMV reads it behind another; tile 0 without messages then shares
        it (``share_expert_input``)."""
        op, w = self.op, self.words
        gives = published("logits", token * op.experts + tile * ROWS, ROWS)
        needs = (w.gated[MLP_GATE] if op.messages else w.resid) | self.ring(slot)
        content = self.xs([token], ("router input of token", token))
        phases = [
            Phase(needs, stores=content, joins=True),
            Phase(gives=gives, loads=content, joins=True),
        ]
        if not op.messages and tile == 0:
            phases += self.share_expert_input(token, content)
        return phases

    def share_expert_input(self, token: int, row: dict) -> list[Phase]:
        """``publish_rows`` of the router kind, once the token's input is in xs ``row``, behind a
        barrier: ``share_expert_input`` quantizes it into xs row ``tokens + token``, which
        ``store_xs_rows`` reads behind a barrier and shares through ``xin`` -> the token's flag
        of the router kind, behind another."""
        shared = self.xs([self.op.tokens + token], ("shared expert input of token", token))
        return [
            Phase(loads=row, stores=shared, joins=True),
            Phase(loads=shared, joins=True),
            Phase(gives=self.words.flag(self.op.router_kind, token), joins=True),
        ]

    def build_union(self) -> list[Phase]:
        """What the CTA's first GATEUP or DOWN row does before its own work
        (``mlp_row_tokens``, ``build_union``): every token's ``logits`` (``route``), then the
        router kind's flags (``copy_rows``), whose inputs it copies behind a barrier -> behind
        another, ``union_built``; CTA 0 also publishes ``union``."""
        if self.built:
            return []
        self.built = True
        w = self.words
        gives = self.union_built | (published("union", 0, 1, 1) if self.cta == 0 else NO_WORDS)
        needs = w.logits | w.flags[self.op.router_kind]
        return [
            Phase(needs, stores=self.expert_inputs(), joins=True),
            Phase(gives=gives, joins=True),
        ]

    def expert_inputs(self) -> dict:
        """The xs rows the union build copies the expert inputs into (``copy_expert_inputs``):
        rows ``0 .. tokens``."""
        return self.xs(range(self.op.tokens), "expert inputs")

    def expert(self, slot: int, code: int, tile: int, union_slot: int) -> list[Phase]:
        """GATEUP and DOWN (``expert_row``); rows of slots past the union do nothing more than
        build it (``handles_expert_row``). GATEUP: xs rows ``0 .. tokens`` -> ``act`` of 16
        columns of the slot. DOWN: behind the last GEMV's barrier (``finish``), the slot's
        ``act`` of its tokens into xs rows ``tokens ..`` (``fetch_act_tokens``), which the GEMVs
        read behind a barrier -> ``down`` of its DOWN_TILES tiles."""
        w, nt = self.words, self.op.tokens
        phases = self.build_union()
        if not self.op.handles_expert_row(code, union_slot, w.union):
            return phases
        if code == GATEUP:
            gives = frozenset({w.act(union_slot, tile)})
            return [*phases, Phase(self.ring(slot), gives, loads=self.expert_inputs())]
        gives = frozenset(w.down(union_slot, tile * DOWN_TILES + i) for i in range(DOWN_TILES))
        acts = self.xs(range(nt, nt + w.counts[union_slot]), ("activations of slot", union_slot))
        return [
            *phases,
            Phase(w.slot_act[union_slot], stores=acts, joins=True),
            Phase(self.ring(slot), gives, loads=acts, joins=True),
        ]

    def reduce(self, tile: int) -> list[Phase]:
        """REDUCE (``reduce_tokens``): the tile's ``down`` of every entry and ``resid`` -> its 32
        untagged output columns."""
        needs = self.words.tile_down[tile] | span("resid", tile * ROWS, ROWS)
        return [Phase(needs, published("out", tile * ROWS, ROWS, OUT_COLUMNS))]

    # ------------------------------------------------------------ other roles

    def read_union(self, role: str) -> list[Phase]:
        """A role's wait at ``union_built`` before its first GATEUP or DOWN row (``load_rows``,
        ``read_union``): the barrier opens once the compute warps arrived (``build_union``) and
        every reader role waits at it."""
        if role in self.read:
            return []
        self.read.add(role)
        waiting = frozenset(("at union_built", self.cta, reader) for reader in self.readers)
        here = frozenset({("at union_built", self.cta, role)})
        return [Phase(gives=here), Phase(self.union_built | waiting)]

    def load_row(self, slot: int, code: int, _a: int, b: int) -> list[Phase]:
        """``load_rows``: at its first GATEUP or DOWN row the load warp waits at ``union_built``,
        then streams the rows of live slots."""
        if code in (GATEUP, DOWN):
            phases = self.read_union("load")
            if self.op.handles_expert_row(code, b, self.words.union):
                phases.append(Phase(gives=self.ring(slot)))
            return phases
        if code == REDUCE or (code == ATTN and b >= self.words.cached):
            return []
        return [Phase(gives=self.ring(slot))]


class TcCtaWalk(CtaWalk):
    """A CTA of the static native schedule (``InklingMultiTcVisitKernel``). Attention, message,
    ROUTER and union rows are the warp-MMA kernel's. A third role, ``mma``, runs the expert MMAs
    between the ``ew`` ring of the load warp and the two-stage ``down_b`` and ``acc`` rings it
    shares with the compute warps, so here the ``mma`` role, not the compute role, waits for an
    expert row's ``ring`` word. ``union_built`` counts the load and MMA warps, so each waits for
    the other to reach its first expert row."""

    readers = ("load", "mma")

    def __init__(self, words: BlockWords, cta: int, rows: list[list[int]]):
        super().__init__(words, cta, rows)
        # Stages each role produced into or consumed from the rings, which are FIFO.
        self.made = self.taken = 0  # acc: by mma, by compute
        self.staged = self.fed = 0  # down_b: by compute, by mma
        self.pending: tuple[int, int] | None = None  # the DOWN tile whose epilogue is due

    def stage(self, ring: str, index: int) -> frozenset:
        """Stage ``index`` of a two-stage ring: its producer waits until the consumer released
        the stage two before it."""
        return frozenset({(ring, self.cta, index)}) if index >= 0 else NO_WORDS

    def share_expert_input(self, token: int, row: dict) -> list[Phase]:
        """The native ``share_expert_input`` quantizes xs ``row`` straight into ``xin`` ->
        the token's flag of the router kind, behind a barrier (``publish_rows``)."""
        return [
            Phase(loads=row, joins=True),
            Phase(gives=self.words.flag(self.op.router_kind, token), joins=True),
        ]

    def programs(self) -> list[Program]:
        compute, load = super().programs()
        if self.pending is not None:  # compute_rows drains after the CTA's last row
            drain = Step("drain of the last DOWN tile", (self.epilogue(),))
            compute = Program(self.cta, "compute", (*compute.steps, drain))
        return [compute, load, Program(self.cta, "mma", tuple(self.steps(self.mma_row)))]

    def expert_tiles(self, code: int, a: int, b: int) -> list[tuple[int, int]]:
        """The ``(tile, slot)`` items of an expert row: itself if its slot is live, or with
        ``expert_spans`` (MXFP8 at T=8) every ``grid``-th tile of the live slots from ``a``
        (``InklingMultiTcVisitKernel.expert_row``, ``mma``)."""
        w = self.words
        if not self.op.expert_spans:
            return [(a, b)] if b < w.union else []
        tiles = self.op.gate_tiles if code == GATEUP else self.op.down_items_per_slot
        return [divmod(flat, tiles)[::-1] for flat in range(a, w.union * tiles, w.grid)]

    def expert(self, slot: int, code: int, a: int, b: int) -> list[Phase]:
        phases = self.build_union()
        for tile, union_slot in self.expert_tiles(code, a, b):
            if code == GATEUP:
                phases += self.gate_up(tile, union_slot)
            else:
                phases += self.down(tile, union_slot)
        if code == GATEUP and self.op.experts_format == NVFP4:
            phases += self.quantize_rows(a, b)
        return phases

    def consumed(self) -> tuple[frozenset, frozenset]:
        """The next ``acc`` stage the compute warps consume (``load_accumulator``), and its
        release."""
        self.taken += 1
        return self.stage("acc", self.taken - 1), self.stage("acc free", self.taken - 1)

    def expert_inputs(self) -> dict:
        """The xs rows under the W13 operand the union build stages the native expert inputs in
        (``copy_expert_inputs``): ``EX`` starts where xs does and holds ``w13_k_stages`` B stages,
        then their scales, a stage of each as large as ``ex_bytes`` sizes them."""
        op = self.op
        size = op.w13_k_stages * (B_STAGE_BYTES + op.sfa_stage_bytes)
        return self.xs(range(-(-size // (2 * (op.hidden + op.x_pad)))), "expert inputs")

    def gate_up(self, tile: int, union_slot: int) -> list[Phase]:
        """GATEUP (``gateup_tc``): its ``acc`` stage, read by the MMA from the staged expert
        inputs -> NVFP4: the tile's ``act`` pairs. MXFP8 behind a barrier stages the tile's
        SwiGLU columns in ATT, which other warps quantize behind another into untagged stores;
        behind a third, the slot's count, whose last tile publishes ``act_ready[slot]``, so
        ``act_done`` of every tile stands for that flag."""
        w = self.words
        needs, free = self.consumed()
        if self.op.experts_format == NVFP4:
            gives = free | {w.act(union_slot, tile)}
            return [Phase(needs, gives, loads=self.expert_inputs())]
        staged = {("att", "swiglu"): ("swiglu", tile, union_slot)}
        return [
            Phase(needs, free, loads=self.expert_inputs()),
            Phase(stores=staged, joins=True),
            Phase(loads=staged, joins=True),
            Phase(gives=frozenset({("act_done", union_slot, tile)}), joins=True),
        ]

    def quantize_rows(self, a: int, b: int) -> list[Phase]:
        """NVFP4, after a CTA's last GATEUP row (``InklingMultiTcVisitKernel.mlp_row_tokens``):
        each task of the CTA's share (``quantized_tasks``) whose row the slot holds: the row's
        ``act`` pairs (``quantize_row_nvfp4``) -> behind a barrier, its ``act_ready`` flag
        (``publish_nvfp4_row``)."""
        op, w = self.op, self.words
        if not quantizes(op, w.grid, a, b):
            return []
        phases = []
        for task in quantized_tasks(op, w.grid, w.union, self.cta):
            row, union_slot = divmod(task, w.union)
            if row < w.counts[union_slot]:
                gives = published("act_ready", union_slot * SLOT_LINE_I64 + row, 1, 1)
                phases += [Phase(w.slot_act[union_slot]), Phase(gives=gives, joins=True)]
        return phases

    def down(self, tile: int, union_slot: int) -> list[Phase]:
        """DOWN (``expert_tile``): the slot's ``act_ready`` flags and a free ``down_b`` stage ->
        ``down_b`` (``prepare_down_b``); then the epilogue of the DOWN tile before it. The staged
        activations share shared memory with the expert inputs, so they rewrite slot xs for a
        GATEUP tile queued behind them."""
        self.staged += 1
        needs = self.words.act_ready(union_slot) | self.stage("down_b free", self.staged - 3)
        content = self.all_xs(("down activations", tile, union_slot))
        phases = [Phase(needs, self.stage("down_b", self.staged - 1), stores=content, joins=True)]
        if self.pending is not None:
            phases.append(self.epilogue())
        self.pending = (tile, union_slot)
        return phases

    def epilogue(self) -> Phase:
        """``down_epilogue``: the pending DOWN tile's ``acc`` stage -> its 128 rows of ``down``.
        The last tile's epilogue runs at the CTA's next REDUCE row or after its last row
        (``drain_down``)."""
        tile, union_slot = self.pending
        self.pending = None
        needs, free = self.consumed()
        rows = range(tile * TC_M // ROWS, (tile + 1) * TC_M // ROWS)
        return Phase(needs, frozenset(self.words.down(union_slot, row) for row in rows) | free)

    def reduce(self, tile: int) -> list[Phase]:
        """REDUCE (``InklingMultiTcVisitKernel.reduce_tokens``) after ``drain_down``: a split
        REDUCE row (T = 4 and 8) polls and writes 16 columns."""
        phases = [self.epilogue()] if self.pending is not None else []
        if not self.op.split_reduce:
            return phases + super().reduce(tile)
        first = tile * OUT_COLUMNS
        needs = self.words.tile_down[first // ROWS] | span("resid", first, OUT_COLUMNS)
        return [*phases, Phase(needs, published("out", first, OUT_COLUMNS, OUT_COLUMNS))]

    def mma_row(self, slot: int, code: int, a: int, b: int) -> list[Phase]:
        """The ``mma`` role (``mma``, ``mma_tile``), per tile: the row's ``ew`` stages and a free
        ``acc`` stage -> ``acc``; a DOWN tile first takes the ``down_b`` stage of the compute warps
        and releases it."""
        if code not in (GATEUP, DOWN):
            return []
        phases = self.read_union("mma")
        made = len(phases)
        for _ in self.expert_tiles(code, a, b):
            self.made += 1
            needs = self.ring(slot) | self.stage("acc free", self.made - 3)
            gives = self.stage("acc", self.made - 1)
            if code == DOWN:
                self.fed += 1
                needs |= self.stage("down_b", self.fed - 1)
                gives |= self.stage("down_b free", self.fed - 1)
            phases.append(Phase(needs, gives))
        if len(phases) > made:
            last = phases.pop()
            phases.append(Phase(last.needs, last.gives | self.stage("ew drained", slot)))
        return phases

    def load_row(self, slot: int, code: int, a: int, b: int) -> list[Phase]:
        """The load warp streams a row's tiles into ``ew`` (``load_expert_item``), whose stages
        are fewer than a tile's, so it leaves an expert row only as the MMA warp drains it:
        modeled as after the row's last tile, longer than the kernel holds it
        (``load_tc_tile``), which only delays later ``ring`` words."""
        phases = super().load_row(slot, code, a, b)
        if code in (GATEUP, DOWN) and self.expert_tiles(code, a, b):
            phases.append(Phase(self.stage("ew drained", slot)))
        return phases


def last_finisher_merges(words: BlockWords, walks: list[CtaWalk]) -> list[Program]:
    """The merges of a grid with fewer CTAs than ATTN items (``merge_if_last``): whichever item
    of a kv head counts last merges every query row of the head, so the merge runs once all
    have counted. A merge is a program of a CTA holding an item of the head, which names it in
    messages; ``schedule_liveness``'s docstring states what this assumes of the counter. The
    candidates poll on their own CTAs what counting last does not make ready
    (``last_finisher_polls``)."""
    op = words.op
    programs = []
    for kvh in range(op.kv_heads):
        host = next((walk.cta for walk in walks if kvh in walk.last_item), None)
        if host is None:
            continue
        needs = counter_items("counted", kvh, op.splits) | words.merge_polls[kvh]
        gives = frozenset(words.o_in(hq, t) for hq in words.heads(kvh) for t in range(op.tokens))
        step = Step(f"merge of kv head {kvh}", (Phase(needs, gives),))
        programs.append(Program(host, f"merge{kvh}", (step,)))
    return programs


def is_attn(step: Step) -> bool:
    """Whether ``step`` runs an ATTN item."""
    return isinstance(step.row, tuple) and step.row[0] == ATTN


def counter_error(op: InklingMultiVisitKernel, newest: int, programs: list[Program]) -> str | None:
    """Why the ATTN items of ``programs``, with split ``newest`` holding the new keys, do not
    each count once on their own head's counter, or None. The last-finisher proof
    (``last_finisher_polls``, ``last_finisher_merges``) rests on it: the items of kv head
    ``kvh`` publish exactly ``counter_items("counted", kvh, splits)``, one word each, so the
    counter fills only once every item of that head has counted. In the kernel each item adds
    one to its head's int32 counter, no other head's (``merge_counter_error``)."""
    if error := merge_counter_error(op, newest):
        return error
    counted = defaultdict(list)  # kv head -> the counter words its items publish
    for program in programs:
        for index, step in enumerate(program.steps):
            words = [word for phase in step.phases for word in phase.gives if word[0] == "counted"]
            if not words:
                continue
            if not is_attn(step) or len(words) != 1:
                return f"{program.at(index)} counts {show_words(words)}"
            counted[step.row[1]] += words
    for kvh in range(op.kv_heads):
        if sorted(counted[kvh]) != sorted(counter_items("counted", kvh, op.splits)):
            found = show_words(counted[kvh])
            return f"the ATTN items of kv head {kvh} count {found}, not each once on its counter"
    return None


def last_finisher_polls(programs: list[Program]) -> list[Program]:
    """``programs`` with each candidate's conditional merge poll (``CtaWalk.attention``) cut to
    what counting last does not make ready. A partial that an ATTN item of the head publishes
    in an earlier phase of its program than the one in which it counts is published once every
    item has counted, whichever counts last; every other polled word stays on the candidate's
    CTA. The proof reads the programs' phases, so an item that counts before it publishes keeps
    its partial polled."""
    proven = defaultdict(set)  # kv head -> partials published before one of its items counts
    for program in programs:
        done = set()  # partials this program published so far
        for step in filter(is_attn, program.steps):
            for phase in step.phases:
                if any(word[0] == "counted" for word in phase.gives):
                    proven[step.row[1]] |= done
                done |= {word for word in phase.gives if word[0] == "attn"}

    def cut(step: Step) -> Step:
        if not (is_attn(step) and any(phase.conditional for phase in step.phases)):
            return step
        less = proven[step.row[1]]
        phases = (replace(p, needs=p.needs - less) if p.conditional else p for p in step.phases)
        return replace(step, phases=tuple(phases))

    return [replace(program, steps=tuple(map(cut, program.steps))) for program in programs]


def block_ranges(op: InklingMultiVisitKernel, grid: int) -> dict[tuple[int, int], range]:
    """The operands of each row of a block visit on ``grid`` CTAs: an expert span marker's
    first tile is that of its CTA's share, below ``grid`` (``TcCtaWalk.expert_tiles``)."""
    native = is_native(op)
    spans = native and op.expert_spans
    down_tiles = op.down_items_per_slot if native else op.row_tiles // DOWN_TILES
    return attention_ranges(op, op.kv_heads, op.o_splits, 2 * GATE_SPLITS) | tile_ranges(
        {
            ROUTER: (op.experts // ROWS, op.tokens),
            GATEUP: (grid, 1) if spans else (op.gate_tiles, op.slots),
            DOWN: (grid, 1) if spans else (down_tiles, op.slots),
            REDUCE: (2 * op.row_tiles if native and op.split_reduce else op.row_tiles, 1),
        }
    )


def block_visit_programs(
    op: InklingMultiVisitKernel,
    lists: list[list[list[int]]],
    *,
    pos: int,
    union: int | Sequence[int] | None = None,
) -> list[Program]:
    """The programs of a block visit launch of ``op`` whose CTAs run ``lists`` (``dealt``).
    ``pos``: the position of the block's first token; ``union``: the number of distinct experts
    its tokens routed to (``top_k .. op.slots``, default all slots live), or the tokens routed
    to each of them (``slot_counts``), which decide the row quantizers of the static NVFP4
    schedule."""
    if isinstance(op, InklingDynamicTcVisitKernel):
        raise NotImplementedError(
            "the dynamic expert queue deals its tickets at run time: no static table to replay"
        )
    native = is_native(op)
    grid = len(lists)
    ranges = block_ranges(op, grid)
    for rows in lists:
        for row in rows:
            check_operands(row, ranges, OPS, __file__)
    walk = TcCtaWalk if native else CtaWalk
    words = block_words(op, grid, pos, slot_counts(op, union))
    walks = [walk(words, cta, rows) for cta, rows in enumerate(lists)]
    programs = [program for walk in walks for program in walk.programs()]
    if not words.distributed:
        if error := counter_error(op, words.newest, programs):
            raise ValueError(f"{__file__}: {error}")
        programs = last_finisher_polls(programs) + last_finisher_merges(words, walks)
    return programs

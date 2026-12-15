"""A deadlock and slot-race checker for megakernel instruction tables.

A cooperative launch's CTAs each run their rows of the table in order and spin on the tagged
words and epoch flags other CTAs publish (``mega_decode.megakernel.tagged.fetch``). A wait never
ends before its words are published and a published word stays published for the launch. For
a fixed set of waits, one greedy run to a fixpoint decides whether the modeled table drains
for every fair interleaving. The checker replays the table as the launch deals it against the
specs ``qwen4_liveness``, ``inkling_liveness`` and ``inkling_block_liveness``. Warpdrive's
``checks().liveness`` verifies the roles of one CTA and leaves cross-CTA protocols out; these
waits between CTAs, which the table order decides, are what this module checks.

A ``Program`` is one role of one CTA (its compute warps, or its load warp): ``Step``s in table
order, each a sequence of ``Phase``s. A phase waits until every word of ``needs`` is published,
then publishes ``gives``. Warps of a role that run ahead of a waiting warp only publish earlier
than this in-order model does. A clean replay proves progress under the spec's assumptions,
not that the kernel implements the spec. A last-finisher poll is conditional: only the item
counting last runs it. The replay makes every candidate poll, a superset of the winner's waits,
so a drain remains a proof; a stall at such a poll may be spurious, since an item that cannot
count last never polls.

``cta_programs`` does not model the weight ring's back-pressure. A load warp waiting for a free
stage waits only for its own CTA's compute role at the same or an earlier row, and a load role
publishes nothing but the stages of its own row, so that wait closes no cycle the model lacks.
A load role that does not wait is not modeled at all. Only the native expert ``acc`` and
``down_b`` rings are modeled stage by stage.

Untagged memory carries no epoch, so the checker orders its accesses instead. A role-local slot
(``hc_red``, the GEMV input row): a phase ``loads`` what it expects in a slot, then ``stores``
a slot's content; a slot is one unit, so an in-place update (each thread rewriting what it
read) is two slots, or two phases with a join between them. A read is stale if the slot holds
something else, or if no barrier has joined the threads that stored it since: only a phase that
``joins`` the role's threads at a barrier does, so a kernel that stores, syncs and loads is two
phases, the second joining. A store races when threads of an earlier phase may still be reading
the slot, or may still be storing to it (either store may land last), until such a join. A cell
every CTA can address (a flag-guarded payload): the phases of two programs that touch it, one
of them writing, must be logically ordered by the programs' row order and waits; a flag one
thread releases for the role (``Phase.releases``) orders only the accesses before the role's
last join. The specs place every join by hand where the kernel syncs (``BARRIER``, ``joins``):
a kernel sync deleted is caught only when the spec drops its join with it, and then only for
the accesses the specs model. The checker does not distinguish readiness from memory ordering.

Assumed, not checked:

- The specs restate the kernels' waits and publishes by hand, but take these rules from the
  kernels' own code, so they follow a change there unchecked: which rows run in a visit's MLP
  half (``is_mlp_row``); in a block, which expert rows run at a union size
  (``handles_expert_row``), where the message flags lie (``flag_layout``), which flags the
  union build polls (``router_kind``), how many splits merge a head (``mergers``), whether
  expert rows are span markers (``expert_spans``) and REDUCE rows split (``split_reduce``);
  Qwen4's selection tree and stripes (``indexed_half.selection_shape``) and the complete groups
  past which it selects sparsely, ``itree.shape[1]`` as the runner's ``IndexedWorkspace`` sizes
  it (``Indexing.budget``). The tests run ``InklingMultiTcVisitKernel.mlp_row_tokens`` around
  the base ``InklingMultiVisitKernel.mlp_row_tokens``, and
  ``InklingMultiVisitKernel.merge_if_last``, on the host with ``cute`` and the CTA's barriers
  stubbed, so their joins too are by hand. The quantizer run is thread zero's: it checks which
  rows thread zero requests after the base row's code returns, and assumes the tiles'
  execution, the quantizer's body (``publish_nvfp4_row``) and the other threads' part in its
  collective. The scratch tests compare published indices with buffer sizes; they do not
  inspect device polls, indices or barriers. The native W13 operand's extent over xs restates
  ``ex_bytes``' formula with the kernel's stage sizes.
- Qwen4's selected rows (``selected_rows``, restated as ``Indexing.n``) and SELECT's tree
  spans and nodes (``select_node``) use the fixed ``BUDGET`` groups, whatever the workspace;
  the spec keeps the constant by hand.
- No word starts with this launch's generation tag. Publishers and pollers agree on the tag,
  index and payload.
- An Inkling block's last-finisher merge, on a grid with fewer CTAs than ATTN items, picks the
  item whose atomic count reads ``epoch * splits - 1``. The host run of ``merge_if_last``
  (``merge_counter_error``) checks, whichever split of a head arrives last, in epoch 1 and then
  epoch 2 on zeroed counters, that it alone merges and its warps write each of the head's rows
  once. It runs lane 0 of each compute warp, one warp after another, and requires the counters
  to be ``p.count``'s; the other lanes, the barriers' ordering and what the merge writes in
  each row are assumed. That is the head's last finisher only while the counter has advanced
  ``splits`` per epoch: ``count`` and the launch's epochs must be cleared together
  (``LaunchEpochs`` zeroes scratch and state in one step, as the host test
  ``test_chat_backend_retires_all_launch_epochs`` checks) and every launch on that scratch must
  take the counting path. Divergence can skip, duplicate or start a merge early.
- The kernel supplies the release/acquire operations required by a logical handoff. Inkling's
  one-token KV handoff polls ``attn_ml`` published *after* the async-proxy and GPU fences in
  ``attn_half.py``; ``attn_o`` is published before them and cannot substitute. The merge needs
  its acquire fence before overwriting the cache. Native experts fence before publishing
  ``act_ready`` in ``multi_tc_kernel.py``; NVFP4 ``prepare_down_b`` polls it with acquire. Qwen4's
  ``signal_flag`` uses a release store and its payload readers acquire the flag.
- Within-row barriers and ring stage counts match the spec. In particular the ordinary weight
  ring's producer and consumer agree on stage count. Inkling's native expert weight ring
  (``ew``) is one ``ew drained`` word per row rather than individual stage handoffs. Its
  ``acc`` and ``down_b`` rings are FIFO and two stages deep: the compute warps consume ``acc``
  stages in the order the MMA warp made them, whatever tiles they hold, and a producer waits
  for the release of the stage two before. The MMA warp's reads of a staged tile are not
  loads: a row that only stores xs behind a native DOWN of its CTA is not reported as a race.
  Every such row is upstream of the CTA's own union build, so that table is reported stuck.
- Only the shared cells a spec declares are ordered: Qwen4's flag-guarded payloads and the
  cache blocks of Inkling's one-token visit. They are ordered only between programs: one
  program stands for a role's warps, whose accesses to a cell are assumed ordered. The payloads
  an Inkling block's flags guard (``xin``, ``xraw``, ``msg_raw``, ``msg_xin``, ``act_q``,
  ``act_s``) and its KV cache blocks are not cells: a read there that no flag wait orders is
  not reported. An ordered access is not checked for direction: a reversed handoff, whose
  writer publishes its flag before writing, passes. Payloads must be written before they are
  read, but a one-token visit reads a cache block before overwriting it.

Not covered, each owner of a cooperative launch (the class or module holding it) named in its
bullet's first sentence, the rest giving the reason
(``test_every_cooperative_launch_is_specced_or_listed``). The list names owners, not launch
sites: a listed owner's other launch sites go unchecked, and a second launch site in a specced
owner is refused, listed or not.

- Glimmer's layer and normed projection kernels (``glimmer.layer.LayerKernel``,
  ``glimmer.mlp.Projection``) and its B200 context kernel (``glimmer.draft_sm100.ContextKernel``)
  need no replay. They poll no tagged words: every CTA meets at each
  ``layer_sync.grid_sync``, so they progress when the cooperative launch makes all CTAs
  co-resident, whatever their work order.
- Glimmer's B200 draft and verify layers (``glimmer.draft_sm100.DraftKernel``,
  ``glimmer.target_sm100.TargetKernel``) need none either. Their CTAs meet at counted edges
  (``layer_sync.join_groups``, ``TargetKernel.handoff``): every CTA, writer or not, adds to its
  cohort's counter once per edge before it waits there, and a reader waits only for the
  writer cohorts' counts on that edge. The edges have one order, the order their code
  reaches them, and a CTA's count on an edge follows only its own work and its waits on
  earlier edges; so by induction over the edges every CTA counts on every edge once all are
  co-resident. The verifier adds one word, ``KV_READY``: CTAs 64-67 add to it after
  appending K and V, behind their wait on ``PROJECTED`` only, and the attention CTAs wait for
  it after their own ``PROJECTED`` count and before the attention handoff; so it is an edge
  between those two, and the induction holds. The two CTAs of a verifier cluster consume
  the same multicast B activation tiles: both are active for the same projections (owner
  counts and tile offsets are even), so a CTA's ring waits for its partner only at a tile
  the partner loads behind the same edge.
- The native NVFP4 T=8 expert queue (``inkling.dynamic_moe.InklingDynamicTcVisitKernel``)
  admits none. Its CTAs claim expert tickets from a grid-wide atomic counter, so which CTA
  runs which tile depends on the interleaving: there is no per-CTA row order to replay, and
  one fixpoint proves nothing about the other assignments. ``block_visit_programs`` rejects
  it (``test_dynamic_expert_queue_has_no_table_to_replay``). Its statically dealt rows
  (message gates, attention, ROUTER, the GATEUP markers that start each CTA's claims, REDUCE)
  are checked only by their order, by the table dealing each row once, and by which CTAs hold
  markers and the rows that publish their message flags
  (``test_inkling_rows_keep_stage_order_on_every_grid``).
- No spec yet: Qwen4's TMA block halves (``qwen4.tma_block_common.TmaBlockKernel`` and its
  ``qwen4.tma_mlp.TmaMlpKernel``, ``qwen4.tma_gdn.TmaGdnKernel`` and
  ``qwen4.tma_indexed.TmaIndexedKernel``, run by ``qwen4/block.py``) and Inkling's DSpark draft
  kernels (``inkling.draft_common.DraftKernel`` and its
  ``inkling.draft_backbone_kernel.DraftBackboneKernel``,
  ``inkling.draft_ctx_kernel.DraftCtxKernel`` and ``inkling.draft_head_kernel.DraftHeadKernel``).
  They poll tagged words across CTAs as the specced kernels do, so they need specs; none is
  written yet. Each needs one before its table order, waits or publishes change, and until
  then a deadlock, race or dropped publication in them is not reported. The TMA halves verify
  speculative blocks, among them the default chat backend's three-token target.
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Literal

import numpy as np

Word = Hashable
Row = tuple[int, ...] | str
NO_WORDS: frozenset = frozenset()


@cache
def word_span(name: str, start: int, count: int = 1, unit: int = 1) -> frozenset:
    """The words ``(name, i)`` of the ``unit``-word units of buffer ``name`` that hold its
    words ``[start, start + count)``."""
    if count <= 0:
        return NO_WORDS
    return frozenset((name, i) for i in range(start // unit, (start + count - 1) // unit + 1))


def published_span(name: str, start: int, count: int, unit: int, *, spec: str) -> frozenset:
    """``word_span`` of a publish, which must cover whole units: a unit half published would
    release the consumers of its other words early."""
    if start % unit or count % unit:
        raise ValueError(f"{spec}: {name}[{start}:{start + count}] is not whole {unit}-word units")
    return word_span(name, start, count, unit)


def distinct(words: Iterable[Word], spec: str) -> frozenset:
    """The words one phase publishes, each of which a single owner may publish: a frozenset
    would hide a word two of the phase's threads publish (``Republished`` compares phases)."""
    found = Counter(words)
    if twice := [word for word, count in found.items() if count > 1]:
        raise ValueError(f"{spec}: one phase publishes {show_words(twice)} more than once")
    return frozenset(found)


@dataclass(frozen=True)
class Phase:
    """One wait of a role and what it publishes and touches once the wait ends. Within a phase
    the loads precede the stores (read, then write, in the kernel's order); a load of a slot
    the role stored needs a phase that ``joins`` in between, and so does a store over a slot the
    role loaded or stored: an in-place update is two slots, or two phases with a join.
    ``joins``: the phase starts at a barrier every thread of the role passes after its earlier
    reads and stores. ``reads`` and ``writes`` are cells shared by all CTAs, touched after the
    wait and before ``gives`` is published. Each thread publishes its own words after its own
    accesses, unless ``releases``: one thread publishes ``gives`` for the role
    (``qwen4.common.signal_flag``), which orders only the cell accesses a join has published,
    those of phases before the role's last ``joins``; a release needs a join after the accesses
    it publishes."""

    needs: frozenset = frozenset()
    gives: frozenset = frozenset()
    stores: Mapping[Hashable, Hashable] = field(default_factory=dict)
    loads: Mapping[Hashable, Hashable] = field(default_factory=dict)
    joins: bool = False
    reads: frozenset = frozenset()
    writes: frozenset = frozenset()
    releases: bool = False
    # A last-finisher poll: the replay waits here in every candidate, reports a stall here as
    # possibly spurious, and orders no cell.
    conditional: bool = False


# A barrier the role's threads pass after their stores, which publishes those to the role.
BARRIER = Phase(joins=True)
# How a slot access races (``SlotRace``).
RaceKind = Literal["stale", "unjoined", "rewrite", "overwrite"]


@dataclass(frozen=True)
class Step:
    """A table row (or a named prologue) and its phases in one role; ``slot`` is the row's index
    in its CTA's list and ``label`` the row with its op named, for messages."""

    row: Row
    phases: tuple[Phase, ...]
    slot: int | None = None
    label: str = ""


@dataclass(frozen=True)
class Program:
    cta: int
    role: str
    steps: tuple[Step, ...]

    def at(self, step: int, phase: int | None = None) -> str:
        """Where the program is, naming ``phase`` if its step has several."""
        current = self.steps[step]
        row = current.label or (current.row if isinstance(current.row, str) else list(current.row))
        where = "" if current.slot is None else f" (its row {current.slot})"
        if phase is not None and len(current.phases) > 1:
            where += f", phase {phase + 1} of {len(current.phases)}"
        return f"CTA {self.cta} {self.role} at {row}{where}"


@dataclass(frozen=True)
class Blocked:
    """A program that cannot leave ``phase`` of its step ``step`` without ``missing``."""

    program: Program
    step: int
    phase: int
    missing: frozenset

    def __str__(self) -> str:
        where = self.program.at(self.step, self.phase)
        return f"{where} waits for {show_words(self.missing)}{self.caveat()}"

    def caveat(self) -> str:
        """A note on a conditional wait, which may not stall the kernel: only the item counting
        last polls it."""
        if not self.program.steps[self.step].phases[self.phase].conditional:
            return ""
        return " (a last-finisher poll: only the item that counts last polls here)"

    def owed_by(self) -> list[Step]:
        """The later steps of the blocked program that would publish a missing word: a table
        order no co-resident CTA can repair."""
        later = self.program.steps[self.step + 1 :]
        return [step for step in later if any(phase.gives & self.missing for phase in step.phases)]


@dataclass(frozen=True)
class Republished:
    word: Word
    first: str
    second: str

    def __str__(self) -> str:
        return f"{show_words([self.word])} is published by {self.first} and again by {self.second}"


@dataclass(frozen=True)
class SlotRace:
    """``stale``: the reader expected ``expected`` and found ``held``. ``unjoined``: it found
    ``expected`` stored by threads of its role that no barrier has joined since. ``rewrite``:
    the writer stored ``expected`` over ``held``, whose readers no barrier has joined.
    ``overwrite``: it stored ``expected`` over ``held``, which ``reader`` stored and no barrier
    has joined, so either store may land last."""

    slot: Hashable
    writer: str
    reader: str
    kind: RaceKind
    expected: Hashable = None
    held: Hashable = None

    def __str__(self) -> str:
        if self.kind == "unjoined":
            return (
                f"{self.reader} reads slot {self.slot!r} for {self.expected!r} with no barrier "
                f"after the stores of {self.writer}"
            )
        if self.kind == "stale":
            return (
                f"{self.reader} reads slot {self.slot!r} for {self.expected!r} but it holds "
                f"{self.held!r}, last written by {self.writer}"
            )
        if self.kind == "overwrite":
            return (
                f"{self.writer} stores {self.expected!r} in slot {self.slot!r} with no barrier "
                f"after {self.reader} stored {self.held!r} there"
            )
        return (
            f"{self.writer} rewrites slot {self.slot!r} ({self.held!r} with {self.expected!r}) "
            f"with no barrier after the readers of {self.reader}"
        )


@dataclass(frozen=True)
class Unordered:
    """``writer`` writes a shared cell that ``accessor``, a phase of another program, reads or
    writes (``access``), and nothing orders the two."""

    cell: Hashable
    writer: str
    accessor: str
    access: str

    def __str__(self) -> str:
        return (
            f"{self.accessor} {self.access} {self.cell!r} in no fixed order with its writer "
            f"{self.writer}"
        )


@dataclass(frozen=True)
class Report:
    stuck: tuple[Blocked, ...]
    republished: tuple[Republished, ...]
    races: tuple[SlotRace | Unordered, ...]
    wait_cycle: str  # DOT text of a wait-for cycle among the stuck programs, or ""

    @property
    def clean(self) -> bool:
        return not (self.stuck or self.republished or self.races)

    def __str__(self) -> str:
        if self.clean:
            return "the table drains without republished words or slot races"
        lines = []
        kinds = ("stuck program", "republished word", "slot or shared-cell race")
        for kind, found in zip(kinds, (self.stuck, self.republished, self.races)):
            if not found:
                continue
            lines.append(f"{len(found)} {kind}{'s' * (len(found) > 1)}:")
            lines += [f"  {item}" for item in found[:8]]
            if len(found) > 8:
                lines.append(f"  ... and {len(found) - 8} more")
            if found is self.stuck:
                lines.append(self.wait_cycle)
        return "\n".join(lines)


def word_order(word: Word) -> tuple:
    """A sort key for words of any buffers: by buffer name, then by index, with indices of
    different types (a scalar, a tuple) kept apart."""
    name, *index = word if isinstance(word, tuple) else (word,)
    return str(name), len(index), tuple((type(part).__name__, part) for part in index)


def show_words(words: Iterable[Word]) -> str:
    """Words grouped by buffer: ``router_logits[0, 1, 2, 3, ... 60 more]``."""
    groups = defaultdict(list)
    for word in sorted(words, key=word_order):
        name, *index = word if isinstance(word, tuple) else (word,)
        groups[str(name)].append(index[0] if len(index) == 1 else tuple(index))
    shown = []
    for name, indices in groups.items():
        head = ", ".join(str(i) for i in indices[:4])
        more = f", ... {len(indices) - 4} more" if len(indices) > 4 else ""
        shown.append(f"{name}[{head}{more}]" if indices != [()] else name)
    return ", ".join(shown)


def tile_ranges(shapes: dict[int, tuple[int, int]]) -> dict[tuple[int, int], range]:
    """Valid tiles of each (opcode, operand b) for rectangular (tiles, slots) operands."""
    return {
        (code, b): range(tiles) for code, (tiles, slots) in shapes.items() for b in range(slots)
    }


def check_operands(
    row: Sequence[int], ranges: dict[tuple[int, int], range], names: dict[int, str], spec: str
) -> None:
    """Reject a malformed row before flattening its operands into another row's scratch index."""
    code, a, b = row
    if a not in ranges.get((code, b), ()):
        raise ValueError(
            f"{spec}: invalid operands or opcode in {names.get(code, code)}({a}, {b})"
        )


def dealt(table, ctas: int) -> list[list[list[int]]]:
    """Each CTA's rows of an instruction table (``mega_decode.megakernel.launch.table_of``) as a
    launch of ``ctas`` CTAs runs them: CTA c takes rows c, c + ctas, ..., skips the padding rows
    (a negative op) and ignores each row's last word, its index in the table."""
    rows = table.tolist()
    return [[row[:-1] for row in rows[cta::ctas] if row[0] >= 0] for cta in range(ctas)]


def cta_programs(
    lists: list[list[list[int]]],
    row_phases: Callable[[tuple[int, ...], int], Mapping[str, list[Phase]]],
    prologue: Callable[[int], Mapping[str, list[Phase]]] | None = None,
    label: Callable[[tuple[int, ...]], str] = lambda row: "",
) -> list[Program]:
    """Every CTA's programs for its dealt rows. ``row_phases(row, cta)`` and ``prologue(cta)``
    (what a role does before its first row) map each role to its phases; ``label(row)`` names
    the row in messages. A row whose ``load`` role waits streams weights through the ring,
    which its ``compute`` role cannot consume before the load role has passed those waits: the
    load role hands over a ring word after them, and the compute role polls it after its
    leading pure polls, the order that names the word a stall is missing first. A row whose
    load role does not wait declares no load phases, which are not modeled: it takes no word,
    and its compute role runs after the earlier rows' ring words, which carry every wait of
    the load role before it."""
    programs = []
    for cta, rows in enumerate(lists):
        steps = defaultdict(list)
        if prologue is not None:
            for role, phases in prologue(cta).items():
                steps[role].append(Step("prologue", tuple(phases)))
        for slot, row in enumerate(rows):
            row = tuple(row)
            phases = row_phases(row, cta)
            load, ring = phases.get("load"), None
            if load and not any(phase.needs for phase in load):
                name = label(row) or row
                raise ValueError(f"{name}: load phases that never wait are not modeled")
            if load:
                if not phases.get("compute"):  # later rows would have to take the ring word
                    raise ValueError(f"{label(row) or row}: the load role waits, compute does not")
                ring = frozenset({("ring", cta, slot)})
                waits = (*load[:-1], replace(load[-1], gives=load[-1].gives | ring))
                steps["load"].append(Step(row, waits, slot, label(row)))
            for role, found in phases.items():
                if role == "load" or not found:
                    continue
                if role == "compute" and ring is not None:
                    polls = 0
                    while polls < len(found) and found[polls] == Phase(found[polls].needs):
                        polls += 1
                    found = (*found[:polls], Phase(needs=ring), *found[polls:])
                steps[role].append(Step(row, tuple(found), slot, label(row)))
        programs += [Program(cta, role, tuple(found)) for role, found in steps.items()]
    return programs


class CellOrder:
    """Vector clocks over the phases of ``programs`` programs, to order their accesses to shared
    cells: after a phase, ``clock[p][q]`` counts the phases of program q that happen before
    program p's next one, through row order and the waits between programs."""

    def __init__(self, programs: int):
        self.clock = np.zeros((programs, programs), dtype=np.int32)
        self.joined_at = np.zeros(programs, dtype=np.int32)  # each program's last joining phase
        self.stamps: dict[Word, np.ndarray] = {}  # a word -> its publishing phase's clock
        self.joined = {}  # a phase's needs -> the join of their words' stamps
        self.accesses = []  # (program, clock, place, reads, writes) of the phases touching cells

    def tick(self, index: int, phase: Phase, place: tuple[int, int]) -> None:
        mine = self.clock[index]
        if phase.needs and not phase.conditional:  # a skipped poll cannot prove logical order
            before = self.joined.get(phase.needs)
            if before is None:
                stamps = {id(s): s for s in map(self.stamps.__getitem__, phase.needs)}
                before = self.joined[phase.needs] = np.maximum.reduce([*stamps.values()])
            np.maximum(mine, before, out=mine)
        mine[index] += 1
        if phase.joins:
            self.joined_at[index] = mine[index]
        if phase.gives or phase.reads or phase.writes:
            stamp = mine.copy()
            if phase.releases:  # the releasing thread has seen its peers' accesses only to a join
                released = stamp.copy()
                released[index] = self.joined_at[index] - 1
                self.stamps.update(dict.fromkeys(phase.gives, released))
            else:
                self.stamps.update(dict.fromkeys(phase.gives, stamp))
            if phase.reads or phase.writes:
                self.accesses.append((index, stamp, place, phase.reads, phase.writes))

    def unordered(self) -> list[tuple[Hashable, tuple[int, int], tuple[int, int], str]]:
        """``(cell, writer's place, accessor's place, "reads" or "writes")`` of every write and
        access of another program that neither row order nor a chain of waits puts one before
        the other; two unordered writes are reported once."""
        writers = defaultdict(list)
        for access in self.accesses:
            for cell in access[4]:
                writers[cell].append(access)
        found = {}
        for index, stamp, place, reads, writes in self.accesses:
            for cells, access in ((reads, "reads"), (writes, "writes")):
                for cell in cells:
                    for other, written, there, _, _ in writers.get(cell, ()):
                        before = stamp[other] >= written[other]
                        if other != index and not before and written[index] < stamp[index]:
                            found.setdefault(
                                (cell, *sorted((place, there))), (cell, there, place, access)
                            )
        return list(found.values())


@dataclass(slots=True)
class Poll:
    """One shared scan of a wait set; wake all parked programs once its last word is ready."""

    remaining: Iterator[Word]
    parked: list[int] | None = field(default_factory=list)  # None once satisfied


@dataclass
class Fixpoint:
    """Where each program stopped and what ran before it stopped."""

    at: list[tuple[int, int]]
    published: set[Word]
    republished: list[Republished]
    races: list[SlotRace | Unordered]


def fixpoint(programs: list[Program]) -> Fixpoint:
    """Run until no role can advance."""
    at = [(0, 0)] * len(programs)  # each program's (step, phase)
    published: set[Word] = set()
    duplicates: set[Word] = set()
    publishes = []  # (words, place), to identify writers if any word is republished
    waiters = defaultdict(list)  # a missing word -> the polls waiting on it
    republished, races = [], []
    content = [{} for _ in programs]  # slot -> (content, the (program, step) that stored it)
    readers = [{} for _ in programs]  # slot -> a reading (program, step) no barrier has joined
    unjoined = [set() for _ in programs]  # slots stored since the role's last barrier
    # Row order orders the cell accesses of a single program (a one-CTA replay's compute role).
    accessors = sum(
        any(phase.reads or phase.writes for step in program.steps for phase in step.phases)
        for program in programs
    )
    order = CellOrder(len(programs)) if accessors > 1 else None
    runnable = list(range(len(programs)))
    polls = {}  # a phase's needs -> its Poll

    def advance(poll: Poll) -> None:
        for word in poll.remaining:
            if word not in published:
                waiters[word].append(poll)
                return
        runnable.extend(poll.parked)
        poll.parked = None

    def park(index: int, needs: frozenset) -> bool:
        poll = polls.get(needs)
        if poll is None:
            poll = polls[needs] = Poll(iter(needs))
            advance(poll)
        if poll.parked is None:
            return False
        poll.parked.append(index)
        return True

    def where(place: tuple[int, int] | None) -> str:
        return "nothing" if place is None else programs[place[0]].at(place[1])

    def stored(index: int, slot: Hashable) -> tuple[Hashable, tuple[int, int] | None]:
        return content[index].get(slot, (None, None))

    def touch(index: int, phase: Phase, here: tuple[int, int]) -> None:
        if phase.joins:
            readers[index].clear()
            unjoined[index].clear()
        for slot, value in phase.loads.items():
            held, writer = stored(index, slot)
            if held != value or slot in unjoined[index]:
                kind = "stale" if held != value else "unjoined"
                races.append(SlotRace(slot, where(writer), where(here), kind, value, held))
            readers[index][slot] = here
        for slot, value in phase.stores.items():
            held, writer = stored(index, slot)
            if slot in readers[index]:
                reader = readers[index].pop(slot)
                races.append(SlotRace(slot, where(here), where(reader), "rewrite", value, held))
            elif slot in unjoined[index]:
                races.append(SlotRace(slot, where(here), where(writer), "overwrite", value, held))
            content[index][slot] = (value, here)
        unjoined[index].update(phase.stores)

    while runnable:
        index = runnable.pop()
        program = programs[index]
        step, phase = at[index]
        while step < len(program.steps):
            current = program.steps[step].phases[phase]
            needs = current.needs
            if needs and park(index, needs):
                break
            here = (index, step)
            if current.joins or current.stores or current.loads:
                touch(index, current, here)
            if order is not None:
                order.tick(index, current, here)
            gives = current.gives
            if gives:
                if not published.isdisjoint(gives):
                    duplicates.update(published & gives)
                publishes.append((gives, here))
                published.update(gives)
                for word in waiters.keys() & gives:
                    for poll in waiters.pop(word):
                        advance(poll)
            phase += 1
            if phase == len(program.steps[step].phases):
                step, phase = step + 1, 0
        at[index] = (step, phase)

    if duplicates:
        first = {}
        for words, here in publishes:
            for word in words & duplicates:
                if word in first:
                    republished.append(Republished(word, where(first[word]), where(here)))
                else:
                    first[word] = here
    if order is not None:
        races += [
            Unordered(cell, where(writer), where(accessor), access)
            for cell, writer, accessor, access in order.unordered()
        ]
    return Fixpoint(at, published, republished, races)


def check(programs: list[Program]) -> Report:
    """Replay the whole grid, every CTA resident as a cooperative launch guarantees."""
    run = fixpoint(programs)
    stuck = []
    for index, (step, phase) in enumerate(run.at):
        program = programs[index]
        if step == len(program.steps):
            continue
        current = program.steps[step].phases[phase]
        stuck.append(Blocked(program, step, phase, current.needs - run.published))
    stuck.sort(key=lambda b: b.program.cta)
    cycle = wait_cycle(programs, run.at, stuck)
    return Report(tuple(stuck), tuple(run.republished), tuple(run.races), cycle)


def wait_cycle(programs: list[Program], at: list[tuple[int, int]], stuck: list[Blocked]) -> str:
    """DOT text of the wait-for chain from the first stuck program: each edge names a word the
    source is missing (and whether a last-finisher poll waits for it) and the stuck program
    whose later phase would publish it. The chain ends in a cycle or in a word no remaining
    phase publishes."""
    if not stuck:
        return ""
    later = {}  # a word -> the stuck program and step that would publish it
    waiting = {id(blocked.program): blocked for blocked in stuck}
    for index, program in enumerate(programs):
        step, phase = at[index]
        for s in range(step, len(program.steps)):
            for current in program.steps[s].phases[phase if s == step else 0 :]:
                for word in current.gives:
                    later.setdefault(word, (program, s))
    edges, seen, blocked = [], set(), stuck[0]  # (source, target, the edge's label)
    while blocked is not None and id(blocked.program) not in seen:
        seen.add(id(blocked.program))
        word = min(blocked.missing, key=word_order)
        source, missing = blocked.program.at(blocked.step), show_words([word]) + blocked.caveat()
        if word not in later:
            edges.append((source, "never published", missing))
            break
        owner, step = later[word]
        blocked = waiting[id(owner)]
        edges.append((source, owner.at(step), missing))
        if step != blocked.step:
            edges.append((owner.at(step), owner.at(blocked.step), "runs after"))
    lines = ["digraph stuck {"]  # a chain entering a program at a later step repeats its edge
    lines += [f'  "{s}" -> "{t}" [label="{label}"];' for s, t, label in dict.fromkeys(edges)]
    return "\n".join([*lines, "}"])

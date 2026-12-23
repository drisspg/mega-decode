"""Bind request histories to the solo graph and independent batch slots.

A slot is not a session: even idle rows get overwritten on every replay. Park a
private prefix before the next tick. Only extend a complete saved prefix, never
rewind into it: the recurrent state belongs to its last fed token.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch

from .batch import DecodeBatch
from .chat import extends
from .dynamic import DynamicPool, PageSpan, Reserve, SharedPrefix
from .paging import DetachedPages, Page, current_pool

type Views = Iterable[torch.Tensor]
type Prefix = Callable[[int], Views]


def transfer(source: Views, destination: Views, histories: "Histories | None" = None) -> None:
    """Move live solo state. A target-only destination omits the trailing draft views."""
    src = iter(source)
    pairs = [(next(src), dest) for dest in destination]
    if histories and histories.dynamic:
        pairs = histories.dynamic.move(pairs)
        histories.resize(dest for _, dest in pairs)
    for view, dest in pairs:
        dest.copy_(view)


@dataclass
class _History:
    ids: list[int]
    state: list[torch.Tensor | DetachedPages | SharedPrefix]
    nbytes: int
    shared: bool
    slot: int | None

    def charge(self, charged: set[Page]) -> int:
        """Bill each physical page once, even across several continuations of a fork."""
        cost = self.nbytes
        for part in self.state:
            if isinstance(part, torch.Tensor):
                continue
            saved = part.pages if isinstance(part, SharedPrefix) else part
            for page in saved.pages:
                if page in charged:
                    cost -= page.size
                charged.add(page)
        return cost


class Histories:
    """Byte-bounded LRU. Only immutable prompt checkpoints can be reused across slots."""

    def __init__(self, device: torch.device, reserve: int = 0):
        self.pool = current_pool.get()
        self.dynamic = self.pool if isinstance(self.pool, DynamicPool) else None
        self.saved: list[_History] = []
        # Leave half of post-capture free memory for prefill and temporary allocations, besides
        # what the caller will need later (``reserve`` bytes).
        self.budget = 2**63
        if device.type == "cuda":
            self.budget = max(0, torch.cuda.mem_get_info(device)[0] - reserve) // 2

    def allocate[T](self, allocate: Callable[[], T]) -> T:
        """Run ``allocate``, giving up saved histories while GPU memory is short."""
        while True:
            try:
                return allocate()
            except torch.OutOfMemoryError:
                if not self.saved:
                    raise
                self.saved.pop()

    def resize(self, views: Views, *, reset: bool = False, start: int = 0) -> None:
        if self.dynamic:
            live = list(views)
            if start and self.dynamic.sliding:
                self.allocate(lambda: self.dynamic.ensure(live, start=start))
            else:
                resize = self.dynamic.reset if reset else self.dynamic.ensure
                self.allocate(lambda: resize(live))

    def _make_room(
        self, ids: list[int], cost: int, spans: list[PageSpan], restoring: _History | None
    ) -> bool:
        # The outgoing turn and the pinned incoming state can own some of the same pages.
        charged = {page for span in spans for page in span.saved.pages}
        remaining = self.budget - cost
        if restoring:
            remaining -= restoring.charge(charged)
        if remaining < 0:
            return False
        # Release a superseded entry and any LRU victims before allocating replacements.
        self.saved = [h for h in self.saved if h.ids != ids]
        for i, entry in enumerate(self.saved):
            remaining -= entry.charge(charged)
            if remaining < 0:
                del self.saved[i:]
                break
        return True

    def park(
        self,
        ids: list[int],
        views: Views,
        *,
        restoring: _History | None = None,
        shared: bool = False,
        slot: int | None = None,
    ) -> None:
        live = list(views)
        if not ids or not live:
            return
        pool = self.pool
        dynamic = self.dynamic
        plans = [dynamic.plan(t, shared=shared) if dynamic else None for t in live]
        spans = [span for span in plans if span is not None]
        if pool and not dynamic and not shared:
            cost = sum(pool.page_bytes(t) or t.nbytes for t in live)
        else:
            cost = sum(
                span.cost(t) if span else t.nbytes for t, span in zip(live, plans, strict=True)
            )
        if not self._make_room(ids, cost, spans, restoring):
            return

        def save(
            view: torch.Tensor, span: PageSpan | None
        ) -> torch.Tensor | DetachedPages | SharedPrefix:
            if span:
                return span.copy_tail(view) if shared else span.saved
            if pool and not dynamic and not shared:
                return pool.detach(view) or view.clone()
            return view.clone()

        try:
            if spans:
                if shared:
                    dynamic.publish(spans)
                else:
                    self.allocate(lambda: dynamic.detach_many(spans, idle_tokens=64))
            # Retry only the plane under pressure. Earlier ones may already be detached.
            state = [
                self.allocate(lambda t=t, span=span: save(t, span))
                for t, span in zip(live, plans, strict=True)
            ]
        except torch.OutOfMemoryError:
            # A completed slot can be discarded. Never advertise a partial snapshot.
            return
        self.saved.insert(0, _History(ids, state, cost, shared, slot))

    def branch_point(self, ids: list[int], minimum: int, waiting: list[list[int]]) -> int:
        """Where to save state during prefill, never where to rewind an existing state."""
        if len(ids) <= minimum:
            return 0
        prefix = ids[:minimum]

        def fork(other: list[int]) -> int:
            if len(other) <= minimum or other[:minimum] != prefix:
                return 0
            for i in range(minimum, min(len(ids), len(other))):
                if ids[i] != other[i]:
                    return i
            return 0

        # A deeper snapshot learned from one sibling cannot serve an earlier split.
        shared = min(filter(None, map(fork, waiting)), default=0)
        return shared or max((fork(h.ids) for h in self.saved), default=0)

    def preferred_slot(self, ids: list[int], free: list[int]) -> int:
        """Prefer the longest matching snapshot's slot if free, otherwise the first hole."""
        best = max(
            (history for history in self.saved if extends(ids, history.ids)),
            key=lambda history: len(history.ids),
            default=None,
        )
        return best.slot if best and best.slot in free else free[0]

    def _compatible(
        self, dest: torch.Tensor, src: torch.Tensor | DetachedPages | SharedPrefix
    ) -> bool:
        if isinstance(src, torch.Tensor):
            return src.shape == dest.shape and src.dtype == dest.dtype
        if isinstance(src, SharedPrefix):
            return src.compatible(self.dynamic, dest)
        return self.pool.compatible(dest, src)

    def _match(
        self, ids: list[int], prefix: Prefix, current: list[int] | None
    ) -> tuple[list[int], int | None]:
        best = current if current and extends(ids, current) else []
        incoming = None
        for i, history in enumerate(self.saved):
            length = len(history.ids)
            if length <= len(best) or not extends(ids, history.ids):
                continue
            views = list(prefix(length))
            # Never promote a target-only history into a speculative one.
            if not views or len(views) > len(history.state):
                continue
            if all(
                self._compatible(dest, src)
                for dest, src in zip(views, history.state, strict=False)
            ):
                best, incoming = history.ids, i
        return best, incoming

    def resume(
        self, ids: list[int], prefix: Prefix, current: list[int] | None = None
    ) -> list[int]:
        # Do not retain the last inspected snapshot while evicting for a swap.
        best, incoming = self._match(ids, prefix, current)
        if current and best is current:
            return current
        saved = self.saved.pop(incoming) if incoming is not None else None
        if current:
            self.park(current, prefix(len(current)), restoring=saved)
            self.resize(prefix(64), reset=True)
        if saved:
            if saved.shared:
                self.saved.insert(0, saved)
            pairs = list(zip(prefix(len(best)), saved.state, strict=False))
            # Bind immutable pages before growing the tail. Reversing this would
            # allocate a throwaway private copy of every page we just shared.
            bindings, tails, copies = [], [], []
            for dest, src in pairs:
                if isinstance(src, SharedPrefix):
                    bindings.append(src.binding(dest))
                    tails.append(dest)
                elif isinstance(src, DetachedPages):
                    bindings.append((dest, src))
                else:
                    copies.append(dest)
            if bindings and not self.pool.restore_many(bindings):
                raise RuntimeError("Incompatible KV pages after restore preflight")
            # A shared tail never reaches discarded pages. A dense copy writes every row.
            if tails:
                self.resize(tails, start=len(best))
            if copies:
                self.resize(copies)
            for dest, src in pairs:
                if isinstance(src, torch.Tensor):
                    dest.copy_(src)
                elif isinstance(src, SharedPrefix):
                    src.restore_tail(dest)
        return best


@dataclass
class RequestCache:
    """One live history. Graphs lend it an address range until it moves or finishes."""

    histories: Histories
    solo: Prefix | None
    batch: DecodeBatch | None = None
    slot: int | None = None
    reserved: int = 0

    def views(self, length: int) -> Views:
        if self.batch is not None:
            return self.batch.session_tensors(self.slot, length)
        return self.solo(length) if self.solo else ()

    def bind(self, batch: DecodeBatch | None, slot: int | None, committed: int = 0) -> None:
        """The same slot across widths aliases storage, but may drop the draft planes."""
        if self.slot != slot:
            if committed:
                if self.batch is not None and batch is not None:
                    # A live compaction also needs transient state rebuilt by prefill.
                    source = self.batch.live_tensors(self.slot, committed)
                    dest = batch.live_tensors(slot, committed)
                else:
                    source = self.views(committed)
                    dest = (
                        batch.session_tensors(slot, committed) if batch else self.solo(committed)
                    )
                transfer(source, dest, self.histories)
                self.reset()
            self.reserved = 0
        elif self.histories.dynamic and self.batch is not batch:
            # Wider graphs alias the leading target planes, not necessarily the draft.
            target = sum(1 for _ in batch.session_tensors(slot, 64))
            dropped = list(self.views(64))[target:]
            if dropped:
                self.histories.resize(dropped, reset=True)
        self.batch, self.slot = batch, slot

    def reserve_prompt(self, length: int) -> dict[str, Reserve]:
        """Back the full prompt or pass a sliding model a callback for its native chunks."""
        if self.histories.dynamic and self.histories.dynamic.sliding:
            return {"reserve": self.reserve}
        self.reserve(0, length)
        return {}

    def reserve(self, start: int, end: int) -> None:
        """Back writes in [start, end) and the first query's attention window."""
        # Include speculative writes and the next solo replay already in flight.
        # Each plane clips to its own (possibly padded) capacity.
        if self.histories.dynamic and end + 32 > self.reserved:
            self.reserved = end + 64
            self.histories.resize(self.views(self.reserved), start=start)

    def reset(self) -> None:
        if self.histories.dynamic:
            self.histories.resize(self.views(64), reset=True)
        self.reserved = 0

    def save(self, ids: list[int], *, shared: bool = False) -> None:
        self.histories.park(ids, self.views(len(ids)), shared=shared, slot=self.slot)

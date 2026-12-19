"""Move completed histories between the solo graph and independent batch slots.

A slot is not a session: even idle rows get overwritten on every replay. Park a
private prefix before the next tick. Only extend a complete saved prefix, never
rewind into it: the recurrent state belongs to its last fed token.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import torch

from .chat import extends
from .dynamic import DynamicPool
from .paging import DetachedPages, current_pool

type Views = Iterable[torch.Tensor]
type Prefix = Callable[[int], Views]


def transfer(source: Views, destination: Views, histories: "Histories | None" = None) -> None:
    """Move live solo state. A target-only destination omits the trailing draft views."""
    pool = histories.dynamic if histories else None
    src = iter(source)
    for dest in destination:
        view = next(src)
        if pool and pool.page_bytes(dest):
            pages = pool.detach(view)
            if pages is not None:
                if pool.restore(dest, pages):
                    continue
                # A smaller destination can place a read-only page under its dummy write.
                if not pool.restore(view, pages):
                    raise RuntimeError("Cannot restore the original solo mapping")
        if pool:
            histories.resize([dest])
        dest.copy_(view)


@dataclass
class _History:
    ids: list[int]
    state: list[torch.Tensor | DetachedPages]
    nbytes: int
    shared: bool
    slot: int | None


class Histories:
    """Byte-bounded LRU. Only immutable prompt checkpoints can be reused across slots."""

    def __init__(self, device: torch.device, capacity: int):
        self.capacity = capacity
        self.pool = current_pool.get()
        self.dynamic = self.pool if isinstance(self.pool, DynamicPool) else None
        self.saved: list[_History] = []
        # Leave half of post-capture free memory for prefill and temporary allocations.
        self.budget = torch.cuda.mem_get_info(device)[0] // 2 if device.type == "cuda" else 2**63

    def resize(self, views: Views, *, reset: bool = False) -> None:
        if not self.dynamic:
            return
        resize = self.dynamic.reset if reset else self.dynamic.ensure
        live = list(views)
        try:
            resize(live)
        except torch.OutOfMemoryError:
            self.saved.clear()
        else:
            return
        resize(live)

    def park(
        self,
        ids: list[int],
        views: Views,
        *,
        restoring: _History | None = None,
        shared: bool = False,
        copy_only: bool = False,
        slot: int | None = None,
    ) -> None:
        live = list(views)
        if not ids or not live:
            return
        pool = self.pool
        # Which views the snapshot keeps as whole pages; it copies the rest. A shared one
        # keeps the first two pooled views, target K and V. Keep draft state private:
        # Qwen's MTP suffix also writes the preceding row.
        paged = range(len(live)) if pool else ()
        if shared and (copy_only or not self.dynamic):
            paged = ()
        elif shared:
            pooled = [
                i for i, t in enumerate(live) if t.untyped_storage().data_ptr() in pool.regions
            ]
            paged = pooled[:2]
            # Decide before evicting or making any page read-only.
            if not all(self.dynamic.can_share(live[i]) for i in paged):
                return
        cost = sum(((i in paged) and pool.page_bytes(t)) or t.nbytes for i, t in enumerate(live))
        # A solo swap needs both snapshots until the old state is parked.
        available = self.budget - (restoring.nbytes if restoring else 0)
        slots = self.capacity - int(restoring is not None and restoring.shared)
        if not slots or cost > available:
            return
        self.saved = [h for h in self.saved if h.ids != ids]
        while len(self.saved) >= slots or sum(h.nbytes for h in self.saved) + cost > available:
            self.saved.pop()
        try:
            state = []
            for i, view in enumerate(live):
                pages = None
                if i in paged:
                    pages = self.dynamic.share(view) if shared else pool.detach(view)
                state.append(pages if pages is not None else view.clone())
        except torch.OutOfMemoryError:
            # The outgoing slot is dead. Never advertise a partially saved history.
            self.saved.clear()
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
                (src.shape == dest.shape and src.dtype == dest.dtype)
                if isinstance(src, torch.Tensor)
                else self.pool.compatible(dest, src)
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
            self.resize(dest for dest, src in pairs if isinstance(src, torch.Tensor))
            for dest, src in pairs:
                if isinstance(src, torch.Tensor):
                    dest.copy_(src)
                else:
                    if saved.shared:
                        src = replace(src, pages=src.pages.copy())
                    if not self.pool.restore(dest, src):
                        raise RuntimeError("Incompatible KV pages after restore preflight")
        return best

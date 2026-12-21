"""Grow KV backing between graph launches without changing any tensor addresses.

Masked reads can touch any token. Unused pages alias a single read-only zero page;
only a slot's live prefix and the dummy write at the end of an MTP row need storage.
The executor orders all writes and mapping changes on its current stream.
"""

import math
from collections.abc import Callable, Iterable, Iterator, Sized
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from itertools import chain
from typing import Literal
from weakref import WeakSet

import torch
from cuda.bindings import driver as cu

from .paging import (
    DetachedPages,
    Page,
    PagePool,
    PageTable,
    Region,
    checked,
    current_pool,
    segment_pool,
)


class _SparseRegion(Region):
    def __init__(self, nbytes: int, zero: Page, read: cu.CUmemAccessDesc):
        self.size = math.ceil(nbytes / zero.size) * zero.size
        self.base = int(checked(cu.cuMemAddressReserve(self.size, 0, 0, 0)))
        self.pages: PageTable = {}
        try:
            for address in range(self.base, self.base + self.size, zero.size):
                self.map(address, zero)
            checked(cu.cuMemSetAccess(self.base, self.size, [read], 1))
        except BaseException:
            self.release()
            raise


type _Rows = Iterable[tuple[Region, int, int]]  # region, row start, prefix end in bytes


@dataclass
class SharedPrefix:
    """Immutable full pages and the exact, privately copied remainder of each KV row."""

    pages: DetachedPages
    axis: int
    tail: torch.Tensor

    def head(self, view: torch.Tensor) -> torch.Tensor:
        return view.narrow(self.axis, 0, self.pages.shape[self.axis])

    def compatible(self, pool: PagePool, view: torch.Tensor) -> bool:
        shape = list(self.pages.shape)
        shape[self.axis] += self.tail.size(self.axis)
        return list(view.shape) == shape and pool.compatible(self.head(view), self.pages)

    def binding(self, view: torch.Tensor) -> tuple[torch.Tensor, DetachedPages]:
        # Restore consumes its page list. The checkpoint itself is reusable.
        return self.head(view), replace(self.pages, pages=self.pages.pages.copy())

    def restore_tail(self, view: torch.Tensor) -> None:
        if self.tail.numel():
            start = self.pages.shape[self.axis]
            view.narrow(self.axis, start, self.tail.size(self.axis)).copy_(self.tail)


@dataclass
class PageSpan:
    """A live plane's proposed snapshot. Valid only until the next mapping change."""

    region: Region
    addresses: list[int]
    saved: DetachedPages

    def cost(self, view: torch.Tensor) -> int:
        # A shared snapshot narrows the saved shape and copies the partial page.
        tail = view.numel() - self.saved.shape.numel()
        return self.saved.nbytes + tail * view.element_size()

    def copy_tail(self, view: torch.Tensor) -> SharedPrefix:
        axis = view.ndim - len(self.region.inner_strides)
        start = self.saved.shape[axis]
        return SharedPrefix(
            self.saved, axis, view.narrow(axis, start, view.size(axis) - start).clone()
        )


class DynamicPool(PagePool):
    """Private writable slots, with immutable complete pages shared by explicit request."""

    sliding = False

    def __init__(self, device: torch.device):
        super().__init__(device)
        self.read = cu.CUmemAccessDesc()
        self.read.location = self.prop.location
        self.read.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ
        with torch.cuda.device(device):
            # Initialize the shared page once, before creating any read-only aliases.
            scratch = Region(self.size, self.size, self.prop, self.access)
            try:
                self.zero = scratch.pages[scratch.base]
                stream = torch.cuda.current_stream(device)
                checked(cu.cuMemsetD8Async(scratch.base, 0, self.size, stream.cuda_stream))
                stream.synchronize()
            finally:
                scratch.release()
        self.readonly = WeakSet([self.zero])
        self.sparse = segment_pool(
            device, self.regions, partial(_SparseRegion, zero=self.zero, read=self.read)
        )

    @property
    def mapped_bytes(self) -> int:
        """Distinct mapped physical bytes, including zero, excluding detached-only pages."""
        return self.size * len({p for r in self.regions.values() for p in r.pages.values()})

    def footprint(self, planes: Iterable[torch.Tensor], chunk: int) -> int:
        """Peak backing for a full history, including one prefill chunk and decode slack."""
        total = 0
        for plane in planes:
            region = self.regions.get(plane.data_ptr())
            total += plane.nbytes
            if region is not None and region.windows:
                length = region.row_bytes // region.token_bytes
                # A chunk can start at the last token of a page.
                page = self.size // region.token_bytes
                start = max(0, length - chunk - 64 - (page - 1))
                for row in range(region.rows):
                    total -= region.expired(row, start, self.size) * self.size
        return total

    def allocate(self, shape: tuple[int, ...], axis: int, dtype: torch.dtype) -> torch.Tensor:
        # If one page can cover two slots, leave this tensor on private static backing.
        if math.prod(shape[axis:]) * dtype.itemsize % self.size:
            return super().allocate(shape, axis, dtype)
        with (
            torch.cuda.device(self.device),
            torch.cuda.use_mem_pool(self.sparse, device=self.device),
        ):
            tensor = torch.empty(shape, device=self.device, dtype=dtype)
        region = self.regions[tensor.data_ptr()]
        region.bind(tensor, axis)
        region.pin_last = False
        # PyTorch can reuse a dirty segment, even for a different row layout.
        with torch.cuda.device(self.device):
            self._remap({a: self.zero for a, p in region.pages.items() if p is not self.zero}, {})
        self._resize(self._all_rows(region, 64), "ensure")
        return tensor

    def _all_rows(self, region: Region, length: int) -> _Rows:
        if region.row_bytes % self.size:
            return
        width = min(region.row_bytes, region.token_bytes * length)
        for i in range(region.rows):
            start = region.base + i * region.row_bytes
            yield region, start, start + width

    def _selection(
        self, view: torch.Tensor, saved: DetachedPages | None = None, *, tail: int = 0
    ) -> tuple[Region, list[int]] | None:
        selection = super()._selection(view, saved, tail=tail)
        if selection is not None and saved is not None:
            # A smaller destination might put an immutable page under the MTP dummy write.
            region, addresses = selection
            for addr, page in zip(addresses, saved.pages, strict=True):
                last = (addr - region.base + self.size) % region.row_bytes == 0
                if region.pin_last and last and page in self.readonly:
                    return None
        return selection

    def _rows(self, views: Iterable[torch.Tensor]) -> _Rows:
        for view in views:
            region = self.regions.get(view.untyped_storage().data_ptr())
            if region is None or region.row_bytes % self.size:
                continue  # dense session state or an unaligned static allocation
            axis = view.ndim - len(region.inner_strides)
            # Select row origins even if the live window no longer includes page zero.
            if axis < 0 or view.size(axis) * region.token_bytes > region.row_bytes:
                raise ValueError("Expected a row-aligned KV prefix")
            shape = list(view.shape)
            shape[axis] = 1
            selection = self._selection(view.as_strided(shape, view.stride()))
            if selection is None:
                raise ValueError("Expected a row-aligned KV prefix")
            width = view.size(axis) * region.token_bytes
            for start in selection[1][:: math.ceil(region.token_bytes / self.size)]:
                yield region, start, start + width

    def pin_last(self, views: Iterable[torch.Tensor]) -> None:
        """MTP writes the predecessor of position zero at the end of its row."""
        for view in views:
            region = self.regions.get(view.untyped_storage().data_ptr())
            if region is not None and not region.pin_last:
                region.pin_last = True
                self._resize(self._all_rows(region, 0), "ensure")

    def ensure_all(self, length: int) -> None:
        """Reserve startup prefill space before the executor exposes session views."""
        rows = (row for r in self.regions.values() for row in self._all_rows(r, length))
        self._resize(rows, "ensure")

    def ensure(self, views: Iterable[torch.Tensor], *, start: int = 0) -> None:
        """Back upcoming writes, retiring sliding pages before the earliest query."""
        self._resize(self._rows(views), "ensure", start_token=start)

    def trim(self, views: Iterable[torch.Tensor]) -> None:
        """Discard whole pages beyond selected prefixes except the MTP dummy row."""
        self._resize(self._rows(views), "trim")

    def reset(self, views: Iterable[torch.Tensor]) -> None:
        """Prepare idle slots for writes from token zero, never through a shared alias."""
        self._resize(self._rows(views), "reset")

    def _resize(
        self,
        rows: _Rows,
        mode: Literal["ensure", "trim", "reset"],
        *,
        parked: set[int] | frozenset[int] = frozenset(),
        start_token: int = 0,
    ) -> None:
        needed: set[int] = set()
        drop: PageTable = {}
        spare: list[Page] = []
        with torch.cuda.device(self.device):
            for region, start, end in rows:
                last = start + region.row_bytes - (self.size if region.pin_last else 0)
                first = start
                if start_token and region.windows:
                    row = (start - region.base) // region.row_bytes
                    first += region.expired(row, start_token, self.size) * self.size
                    for addr in range(start, first, self.size):
                        page = region.pages[addr]
                        if page is not self.zero:
                            drop[addr] = self.zero
                            if page not in self.readonly:
                                spare.append(page)
                if mode != "trim":
                    for addr in chain(
                        range(first, min(end, last), self.size), (last,) if region.pin_last else ()
                    ):
                        page = region.pages[addr]
                        if (
                            page is self.zero
                            or addr in parked
                            or (mode == "reset" and page in self.readonly)
                        ):
                            needed.add(addr)
                if mode != "ensure":
                    stop = start + math.ceil((end - start) / self.size) * self.size
                    for addr in range(stop, last, self.size):
                        page = region.pages[addr]
                        if page is not self.zero:
                            drop[addr] = self.zero
                            if (
                                mode == "reset"
                                and addr not in parked
                                and page not in self.readonly
                            ):
                                spare.append(page)
            # A disposable suffix can replace either a shared head or a parked one.
            fresh = {addr: spare.pop() if spare else self.new_page() for addr in needed}
            self._remap(drop | fresh, fresh)

    def plan(self, view: torch.Tensor, *, shared: bool = False) -> PageSpan | None:
        """Select backing without changing ownership or allocating replacement storage."""
        tail = 0
        if shared:
            region = self.regions.get(view.untyped_storage().data_ptr())
            if region is None or not region.append_only or self.size % region.token_bytes:
                return None
            axis = view.ndim - len(region.inner_strides)
            if axis < 0 or view.size(axis) * region.token_bytes >= region.row_bytes:
                return None  # a full sliding ring may overwrite any position
            width = self.size // region.token_bytes
            length = view.size(axis)
            tail = length % width
            view = view.narrow(axis, 0, length - tail)
        selection = self._selection(view, tail=tail)
        if selection is None:
            return None
        region, addresses = selection
        pages = [region.pages[a] for a in addresses]
        if shared and self.zero in pages:
            return None
        saved = DetachedPages(self.device, view.dtype, view.shape, region.token_shape, pages, tail)
        return PageSpan(region, addresses, saved)

    def move(
        self, pairs: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Exchange live pages with idle backing in one remap. Return the dense copies."""
        replacements: PageTable = {}
        copies = []
        for source, dest in pairs:
            span = self.plan(source)
            destination = self._selection(dest, span.saved) if span else None
            if destination is None:
                copies.append((source, dest))
                continue
            idle, targets = destination
            for addr, target in zip(span.addresses, targets, strict=True):
                replacements[addr] = idle.pages[target]
                replacements[target] = span.region.pages[addr]
        with torch.cuda.device(self.device):
            self._remap(replacements, {})
        return copies

    def detach(self, view: torch.Tensor) -> DetachedPages | None:
        """Park a prefix without allocating replacement storage. Reset before idle replay."""
        span = self.plan(view)
        if span is None:
            return None
        with torch.cuda.device(self.device):
            self._remap(dict.fromkeys(span.addresses, self.zero), {})
        return span.saved

    def detach_many(self, spans: list[PageSpan], *, idle_tokens: int) -> None:
        """Keep the committed pages, recycle the speculative suffix, and reset in one remap."""
        rows = set()
        parked = set()
        for span in spans:
            region = span.region
            width = min(region.row_bytes, idle_tokens * region.token_bytes)
            for addr in span.addresses:
                start = addr - (addr - region.base) % region.row_bytes
                rows.add((region, start, start + width))
            parked.update(span.addresses)
        self._resize(rows, "reset", parked=parked)

    def publish(self, spans: list[PageSpan]) -> None:
        """Protect all new immutable pages together, before copying any private tails."""
        changes = []
        for span in spans:
            region = span.region
            addrs = [a for a in span.addresses if region.pages[a] not in self.readonly]
            if addrs:
                changes.append((sorted(addrs), span.saved.pages))
        if changes:
            with torch.cuda.device(self.device), self._mapping():
                for addresses, pages in changes:
                    self._set_access(addresses, self.read)
                    self.readonly.update(pages)

    def share(self, view: torch.Tensor) -> DetachedPages | None:
        """Publish a complete-page prefix. All owners must extend it, never rewind into it."""
        span = self.plan(view)
        if span is None or self.zero in span.saved.pages:
            return None
        region = span.region
        width = view.size(view.ndim - len(region.inner_strides)) * region.token_bytes
        if width % self.size or width == region.row_bytes:
            return None
        self.publish([span])
        return span.saved

    def _set_access(self, addresses: list[int], access: cu.CUmemAccessDesc) -> None:
        """Set permissions once per contiguous run within one reservation."""
        if not addresses:
            return
        start = end = addresses[0]
        for addr in addresses:
            if addr != end:
                checked(cu.cuMemSetAccess(start, end - start, [access], 1))
                start = addr
            end = addr + self.size
        checked(cu.cuMemSetAccess(start, end - start, [access], 1))

    @contextmanager
    def _mapping(self) -> Iterator[torch.cuda.Stream]:
        stream = torch.cuda.current_stream(self.device)
        stream.synchronize()
        try:
            yield stream
        except RuntimeError as error:
            # An OOM after a mapping change is no longer recoverable by eviction.
            raise RuntimeError("CUDA KV remap failed; restart the executor") from error

    def _remap(self, replacements: PageTable, fresh: PageTable) -> None:
        if not replacements:
            return
        with self._mapping() as stream:
            for region in self.regions.values():
                changed = region.pages.keys() & replacements.keys()
                if not changed:
                    continue
                readonly, writable = [], []
                for addr in sorted(changed):
                    page = replacements[addr]
                    if region.pages[addr] is page:
                        continue
                    checked(cu.cuMemUnmap(addr, self.size))
                    del region.pages[addr]
                    region.map(addr, page)
                    (readonly if page in self.readonly else writable).append(addr)
                self._set_access(readonly, self.read)
                self._set_access(writable, self.access)
            for addr in fresh:
                checked(cu.cuMemsetD8Async(addr, 0, self.size, stream.cuda_stream))


type Reserve = Callable[[int, int], None]


def prefill_parts[T: Sized](
    parts: Iterable[T], start: int, reserve: Reserve | None
) -> Iterator[tuple[int, T]]:
    """Reserve each native prefill chunk without changing the model's rounding boundaries."""
    for part in parts:
        end = start + len(part)
        if reserve is not None:
            reserve(start, end)
        yield start, part
        start = end


def draft_capacity(length: int, token_bytes: int) -> int:
    """Pad a draft's lookahead so adjacent slots never share a physical page."""
    pool = current_pool.get()
    if isinstance(pool, DynamicPool) and pool.size % token_bytes == 0:
        page = pool.size // token_bytes
        return math.ceil(length / page) * page
    return length


def mark_append_only(planes: Iterable[torch.Tensor], *, windows: tuple[int, ...] = ()) -> None:
    """Share committed pages. Optional per-layer lookbacks fit [layer, (slot), token, ...].

    Zero keeps all tokens. Only independent, page-aligned rows can release old pages.
    """
    pool = current_pool.get()
    if not isinstance(pool, DynamicPool):
        return
    for plane in planes:
        region = pool.regions[plane.untyped_storage().data_ptr()]
        region.append_only = True
        if (
            any(windows)
            and region.row_bytes % pool.size == 0
            and pool.size % region.token_bytes == 0
        ):
            slots = region.rows // len(windows)
            region.windows = tuple(window for window in windows for _ in range(slots))
            pool.sliding = True


@contextmanager
def dynamic_kv(device: torch.device) -> Iterator[DynamicPool]:
    """Scope dynamic KV allocation to a model, its drafter and batch slots."""
    pool = DynamicPool(device)
    token = current_pool.set(pool)
    try:
        yield pool
    finally:
        current_pool.reset(token)

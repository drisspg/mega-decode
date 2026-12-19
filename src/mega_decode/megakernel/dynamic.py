"""Grow KV backing between graph launches without changing any tensor addresses.

Masked reads can touch any token. Unused pages alias a single read-only zero page;
only a slot's live prefix and the dummy write at the end of an MTP row need storage.
The executor orders all writes and mapping changes on its current stream.
"""

import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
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


class DynamicPool(PagePool):
    """Private writable slots, with immutable complete pages shared by explicit request."""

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
        self, view: torch.Tensor, saved: DetachedPages | None = None
    ) -> tuple[Region, list[int]] | None:
        selection = super()._selection(view, saved)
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
            # A one-token view selects row starts even for trim-to-zero views.
            if axis >= 0 and view.size(axis) == 0:
                shape = list(view.shape)
                shape[axis] = 1
                selection = self._selection(view.as_strided(shape, view.stride()))
            else:
                selection = self._selection(view)
            if selection is None:
                raise ValueError("Expected a row-aligned KV prefix")
            width = view.size(axis) * region.token_bytes
            pages = math.ceil(max(width, region.token_bytes) / self.size)
            for start in selection[1][::pages]:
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

    def ensure(self, views: Iterable[torch.Tensor]) -> None:
        """Grow selected rows, preserving already shared immutable prefixes."""
        self._resize(self._rows(views), "ensure")

    def trim(self, views: Iterable[torch.Tensor]) -> None:
        """Discard whole pages beyond selected prefixes except the MTP dummy row."""
        self._resize(self._rows(views), "trim")

    def reset(self, views: Iterable[torch.Tensor]) -> None:
        """Prepare idle slots for writes from token zero, never through a shared alias."""
        self._resize(self._rows(views), "reset")

    def _resize(self, rows: _Rows, mode: Literal["ensure", "trim", "reset"]) -> None:
        needed: set[int] = set()
        drop: PageTable = {}
        with torch.cuda.device(self.device):
            for region, start, end in rows:
                last = start + region.row_bytes - (self.size if region.pin_last else 0)
                if mode != "trim":
                    for addr in chain(
                        range(start, min(end, last), self.size), (last,) if region.pin_last else ()
                    ):
                        page = region.pages[addr]
                        if page is self.zero or (mode == "reset" and page in self.readonly):
                            needed.add(addr)
                if mode != "ensure":
                    stop = start + math.ceil((end - start) / self.size) * self.size
                    for addr in range(stop, last, self.size):
                        if region.pages[addr] is not self.zero:
                            drop[addr] = self.zero
            # An OOM traceback must not hold partially allocated pages during an eviction retry.
            fresh = {addr: self.new_page() for addr in needed}
            self._remap(drop | fresh, fresh)

    def detach(self, view: torch.Tensor) -> DetachedPages | None:
        """Park a prefix without allocating replacement storage. Reset before idle replay."""
        selection = self._selection(view)
        if selection is None:
            return None
        region, addresses = selection
        pages = [region.pages[addr] for addr in addresses]
        with torch.cuda.device(self.device):
            self._remap(dict.fromkeys(addresses, self.zero), {})
        return DetachedPages(self.device, view.dtype, view.shape, region.token_shape, pages)

    def _shareable(self, view: torch.Tensor) -> tuple[Region, list[int], list[Page]] | None:
        selection = self._selection(view)
        if selection is None:
            return None
        region, addresses = selection
        width = view.size(view.ndim - len(region.inner_strides)) * region.token_bytes
        if width % self.size or width == region.row_bytes:
            return None
        pages = [region.pages[addr] for addr in addresses]
        if self.zero in pages:
            return None
        return region, addresses, pages

    def can_share(self, view: torch.Tensor) -> bool:
        """Whether ``share`` publishes this view: a mapped complete-page prefix of a row."""
        return self._shareable(view) is not None

    def share(self, view: torch.Tensor) -> DetachedPages | None:
        """Publish a complete-page prefix. All owners must extend it, never rewind into it."""
        selection = self._shareable(view)
        if selection is None:
            return None
        region, addresses, pages = selection
        with torch.cuda.device(self.device), self._mapping():
            for addr, page in zip(addresses, pages, strict=True):
                if page not in self.readonly:
                    self.readonly.add(page)
                    checked(cu.cuMemSetAccess(addr, self.size, [self.read], 1))
        return DetachedPages(self.device, view.dtype, view.shape, region.token_shape, pages)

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
                for addr in region.pages.keys() & replacements.keys():
                    page = replacements[addr]
                    if region.pages[addr] is page:
                        continue
                    checked(cu.cuMemUnmap(addr, self.size))
                    del region.pages[addr]
                    region.map(addr, page)
                    access = self.read if page in self.readonly else self.access
                    checked(cu.cuMemSetAccess(addr, self.size, [access], 1))
            for addr in fresh:
                checked(cu.cuMemsetD8Async(addr, 0, self.size, stream.cuda_stream))


@contextmanager
def dynamic_kv(device: torch.device) -> Iterator[DynamicPool]:
    """Scope dynamic KV allocation to a model, its drafter and batch slots."""
    pool = DynamicPool(device)
    token = current_pool.set(pool)
    try:
        yield pool
    finally:
        current_pool.reset(token)

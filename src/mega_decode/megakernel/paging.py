"""CUDA virtual pages for a decode executor.

The graph, TMA descriptors and instruction tables all keep the original tensor addresses.
Only between launches, exchange the physical pages behind those addresses. Every row stays
mapped: some kernels read masked rows beyond the live prefix. No prefix is shared writable.
"""

import math
import weakref
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from itertools import product

import torch
from cuda.bindings import driver as cu


def checked(result: tuple):
    code, *values = result
    if code == cu.CUresult.CUDA_ERROR_OUT_OF_MEMORY:
        raise torch.OutOfMemoryError("CUDA KV page allocation failed")
    if code != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA virtual memory: {code.name}")
    return values[0] if values else None


class Page:
    def __init__(self, size: int, prop: cu.CUmemAllocationProp):
        self.size = size
        self.handle = checked(cu.cuMemCreate(size, prop, 0))
        weakref.finalize(self, cu.cuMemRelease, self.handle).atexit = False


PageTable = dict[int, Page]


@dataclass
class DetachedPages:
    """Single-use KV prefix in logical row order, independent of slot and capacity."""

    device: torch.device
    dtype: torch.dtype
    shape: torch.Size
    token_shape: torch.Size
    pages: list[Page]
    tail: int = 0  # privately copied tokens after a shared, page-aligned prefix

    @property
    def nbytes(self) -> int:
        return sum(page.size for page in self.pages)


class Region:
    """One unsplit PyTorch segment. Its backing can be larger than the KV tensor."""

    pin_last = False

    def __init__(
        self, nbytes: int, size: int, prop: cu.CUmemAllocationProp, access: cu.CUmemAccessDesc
    ):
        self.size = math.ceil(nbytes / size) * size
        self.base = int(checked(cu.cuMemAddressReserve(self.size, 0, 0, 0)))
        self.pages: PageTable = {}
        try:
            for address in range(self.base, self.base + self.size, size):
                self.map(address, Page(size, prop))
            checked(cu.cuMemSetAccess(self.base, self.size, [access], 1))
        except BaseException:
            self.release()
            raise

    def release(self) -> None:
        for address, page in self.pages.items():
            checked(cu.cuMemUnmap(address, page.size))
        checked(cu.cuMemAddressFree(self.base, self.size))

    def bind(self, tensor: torch.Tensor, axis: int) -> None:
        self.append_only = False
        self.windows: tuple[int, ...] = ()
        self.dtype = tensor.dtype
        self.rows = math.prod(tensor.shape[:axis])
        self.token_shape = tensor.shape[axis + 1 :]
        self.inner_strides = tensor.stride()[axis:]
        self.token_bytes = tensor.stride(axis) * tensor.element_size()
        self.row_bytes = tensor.size(axis) * self.token_bytes

    def map(self, address: int, page: Page) -> None:
        checked(cu.cuMemMap(address, page.size, 0, page.handle, 0))
        self.pages[address] = page

    def expired(self, row: int, length: int, size: int) -> int:
        """Whole pages before the first key needed at position length."""
        if not self.windows or not (window := self.windows[row]):
            return 0
        return max(0, (length - window) * self.token_bytes // size)

    def prefix(
        self, length: int, size: int, rows: Iterable[int], *, tail: int = 0
    ) -> Iterator[int]:
        # Adjacent heads can occupy parts of the same physical page in the serial executor.
        for i in rows:
            offset = i * self.row_bytes
            # A shared checkpoint's private tail counts towards its window, too.
            first = offset // size + self.expired(i, length + tail, size)
            # A sliding-window ring holds fewer rows than a history has tokens.
            live = min(length * self.token_bytes, self.row_bytes)
            end = math.ceil((offset + live) / size)
            for index in range(first, end):
                yield self.base + index * size


def segment_pool(
    device: torch.device,
    regions: dict[int, Region],
    create: Callable[[int], Region],
) -> torch.cuda.MemPool:
    # The callbacks must outlive any tensors, without retaining the MemPool that owns them.
    def allocate(nbytes: int, ordinal: int, stream: int) -> int | None:
        with torch.cuda.device(device):
            try:
                region = create(nbytes)
            except torch.OutOfMemoryError:
                return None  # let PyTorch reclaim cached segments and retry
            regions[region.base] = region
            return region.base

    def free(ptr: int, nbytes: int, ordinal: int, stream: int) -> None:
        with torch.cuda.device(device):
            # Unlike cudaFree, cuMemUnmap doesn't retire pending work on the allocation stream.
            checked(cu.cuStreamSynchronize(stream or 0))
            regions.pop(ptr).release()

    with torch.cuda.device(device):
        return torch.cuda.MemPool.from_py_allocator(allocate, free, no_split=True)


class PagePool:
    def __init__(self, device: torch.device):
        if device.type != "cuda" or device.index is None:
            raise ValueError("paged KV requires an indexed CUDA device")
        self.device = device
        self.prop = cu.CUmemAllocationProp()
        self.prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        self.prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        self.prop.location.id = device.index
        self.access = cu.CUmemAccessDesc()
        self.access.location = self.prop.location
        self.access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        with torch.cuda.device(device):
            self.size = checked(cu.cuMemGetAllocationGranularity(self.prop, 0))
        self.regions: dict[int, Region] = {}
        self.memory = segment_pool(
            device,
            self.regions,
            partial(Region, size=self.size, prop=self.prop, access=self.access),
        )

    def new_page(self) -> Page:
        try:
            return Page(self.size, self.prop)
        except torch.OutOfMemoryError:
            # cuMemCreate cannot reuse cached PyTorch blocks (including evicted tails).
            # Retry only allocation, never a partially applied mapping change.
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
                return Page(self.size, self.prop)

    def allocate(self, shape: tuple[int, ...], axis: int, dtype: torch.dtype) -> torch.Tensor:
        with (
            torch.cuda.device(self.device),
            torch.cuda.use_mem_pool(self.memory, device=self.device),
        ):
            tensor = torch.zeros(shape, device=self.device, dtype=dtype)
        self.regions[tensor.data_ptr()].bind(tensor, axis)
        return tensor

    def prefix(self, length: int) -> PageTable:
        return {
            address: region.pages[address]
            for region in self.regions.values()
            for address in region.prefix(length, self.size, range(region.rows))
        }

    def _selection(
        self, view: torch.Tensor, saved: DetachedPages | None = None, *, tail: int = 0
    ) -> tuple[Region, list[int]] | None:
        if view.device != self.device or not view.numel():
            return None
        region = self.regions.get(view.untyped_storage().data_ptr())
        # A partial final page may cover the tail of this row, but never another slot.
        if region is None or view.dtype != region.dtype or region.row_bytes % self.size:
            return None
        axis = view.ndim - len(region.inner_strides)
        if (
            axis < 0
            or view.shape[axis + 1 :] != region.token_shape
            or view.stride()[axis:] != region.inner_strides
            or view.size(axis) * region.token_bytes > region.row_bytes
        ):
            return None
        if saved is not None and (
            (not saved.pages and not saved.tail)
            or saved.device != self.device
            or saved.dtype != view.dtype
            or saved.shape != view.shape
            or saved.token_shape != region.token_shape
        ):
            return None

        # Selecting a slot can remove a batch dimension or slice a packed head dimension.
        # Walk only the selected rows, in logical order rather than address order.
        row_elements = region.row_bytes // view.element_size()
        strides = view.stride()[:axis]
        if view.storage_offset() % row_elements or any(s % row_elements for s in strides):
            return None
        first = view.storage_offset() // row_elements
        rows = [
            first + sum(i * s for i, s in zip(index, strides)) // row_elements
            for index in product(*(range(n) for n in view.shape[:axis]))
        ]
        if max(rows) >= region.rows or len(set(rows)) != len(rows):
            return None
        if saved is not None:
            tail = saved.tail
        addresses = list(region.prefix(view.size(axis), self.size, rows, tail=tail))
        if saved is not None and len(saved.pages) != len(addresses):
            return None
        return region, addresses

    def page_bytes(self, view: torch.Tensor) -> int | None:
        """Whole-page snapshot cost, or None if the caller must copy this view."""
        selection = self._selection(view)
        return len(selection[1]) * self.size if selection else None

    def detach(self, view: torch.Tensor) -> DetachedPages | None:
        """Replace this prefix with zeroed pages. Allocation OOM leaves the view intact."""
        selection = self._selection(view)
        if selection is None:
            return None
        region, addresses = selection
        pages = [region.pages[addr] for addr in addresses]
        with torch.cuda.device(self.device):
            fresh = {addr: self.new_page() for addr in addresses}
            self._remap(fresh, fresh)
        return DetachedPages(self.device, view.dtype, view.shape, region.token_shape, pages)

    def compatible(self, view: torch.Tensor, saved: DetachedPages) -> bool:
        return self._selection(view, saved) is not None

    def restore(self, view: torch.Tensor, saved: DetachedPages) -> bool:
        """Consume saved pages on success. An incompatible destination changes nothing."""
        return self.restore_many([(view, saved)])

    def restore_many(self, bindings: list[tuple[torch.Tensor, DetachedPages]]) -> bool:
        """Validate all planes before changing any mapping or consuming a page list."""
        replacements: PageTable = {}
        sources = set()
        for view, saved in bindings:
            selection = self._selection(view, saved)
            if selection is None or id(saved.pages) in sources:
                return False
            sources.add(id(saved.pages))
            _, addresses = selection
            if replacements.keys() & set(addresses):
                return False
            replacements.update(zip(addresses, saved.pages, strict=True))
        with torch.cuda.device(self.device):
            self._remap(replacements, {})
        for _, saved in bindings:
            saved.pages.clear()
        return True

    def exchange(self, outgoing: PageTable, incoming: PageTable) -> bool:
        """Restore incoming pages. If fresh backing won't fit, discard the outgoing history."""
        with torch.cuda.device(self.device):
            try:
                fresh = {addr: self.new_page() for addr in outgoing.keys() - incoming.keys()}
            except torch.OutOfMemoryError:
                # No mapping has changed yet. Reuse the live tail as scratch instead.
                fresh = {}
                outgoing = {}
            replacements = incoming | fresh
            if not replacements:
                return False
            self._remap(replacements, fresh)
            return bool(outgoing)

    def _remap(self, replacements: PageTable, fresh: PageTable) -> None:
        # cuMemUnmap is not stream ordered. Retire all work on the executor stream first.
        stream = torch.cuda.current_stream(self.device)
        stream.synchronize()
        try:
            for region in self.regions.values():
                changed = region.pages.keys() & replacements.keys()
                if not changed:
                    continue
                for addr in changed:
                    checked(cu.cuMemUnmap(addr, self.size))
                    del region.pages[addr]
                    region.map(addr, replacements[addr])
                checked(cu.cuMemSetAccess(region.base, region.size, [self.access], 1))
            for addr in fresh:
                checked(cu.cuMemsetD8Async(addr, 0, self.size, stream.cuda_stream))
        except torch.OutOfMemoryError as error:
            # Once unmapping starts, the executor cannot safely recover by evicting history.
            raise RuntimeError("CUDA KV remap failed; restart the executor") from error


current_pool: ContextVar[PagePool | None] = ContextVar("kv_pool", default=None)


@contextmanager
def paged_kv(device: torch.device) -> Iterator[PagePool]:
    """Scope allocation to one model load, including its independently built drafter."""
    pool = PagePool(device)
    token = current_pool.set(pool)
    try:
        yield pool
    finally:
        current_pool.reset(token)


def kv_alloc(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device | str,
    *,
    axis: int,
    zero: bool = False,
) -> torch.Tensor:
    """One tensor of a KV cache with positions along ``axis``: on the current pool's pages, which
    start zeroed, or else an ordinary tensor. Pass ``zero`` for rows that are read before they
    are written, and for every E4M3 scale: an uninitialized byte can be NaN."""
    pool = current_pool.get()
    if pool is None:
        allocate = torch.zeros if zero else torch.empty
        return allocate(shape, device=device, dtype=dtype)
    if torch.device(device) != pool.device:
        raise ValueError("KV cache must be allocated on the executor device")
    return pool.allocate(shape, axis, dtype)


def kv_pair(
    shape: tuple[int, ...], device: torch.device | str, *, axis: int, zero: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 keys and values."""
    return (
        kv_alloc(shape, torch.bfloat16, device, axis=axis, zero=zero),
        kv_alloc(shape, torch.bfloat16, device, axis=axis, zero=zero),
    )

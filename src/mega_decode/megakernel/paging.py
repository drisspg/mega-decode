"""CUDA virtual pages for a serial decode executor.

The graph, TMA descriptors and instruction tables all keep the original tensor addresses.
Only between requests, exchange the physical pages behind those addresses. Every row stays
mapped: some kernels read masked rows beyond the live prefix. No prefix is shared writable.
"""

import math
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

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


class Region:
    """One unsplit PyTorch segment. Its backing can be larger than the KV tensor."""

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
        self.rows = math.prod(tensor.shape[:axis])
        self.token_bytes = tensor.stride(axis) * tensor.element_size()
        self.row_bytes = tensor.size(axis) * self.token_bytes

    def map(self, address: int, page: Page) -> None:
        checked(cu.cuMemMap(address, page.size, 0, page.handle, 0))
        self.pages[address] = page

    def prefix(self, length: int, size: int) -> Iterator[int]:
        # Adjacent heads can occupy parts of the same physical page.
        for i in range(self.rows):
            offset = i * self.row_bytes
            first = offset // size
            end = math.ceil((offset + length * self.token_bytes) / size)
            for index in range(first, end):
                yield self.base + index * size


def segment_pool(
    device: torch.device,
    regions: dict[int, Region],
    size: int,
    prop: cu.CUmemAllocationProp,
    access: cu.CUmemAccessDesc,
) -> torch.cuda.MemPool:
    # The callbacks must outlive any tensors, without retaining the MemPool that owns them.
    def allocate(nbytes: int, ordinal: int, stream: int) -> int | None:
        with torch.cuda.device(device):
            try:
                region = Region(nbytes, size, prop, access)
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
        self.memory = segment_pool(device, self.regions, self.size, self.prop, self.access)

    def new_page(self) -> Page:
        return Page(self.size, self.prop)

    def allocate(self, shape: tuple[int, ...], axis: int) -> torch.Tensor:
        with (
            torch.cuda.device(self.device),
            torch.cuda.use_mem_pool(self.memory, device=self.device),
        ):
            tensor = torch.zeros(shape, device=self.device, dtype=torch.bfloat16)
        self.regions[tensor.data_ptr()].bind(tensor, axis)
        return tensor

    def prefix(self, length: int) -> PageTable:
        return {
            address: region.pages[address]
            for region in self.regions.values()
            for address in region.prefix(length, self.size)
        }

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
            # cuMemUnmap is not stream ordered. Retire all work on the executor stream first.
            stream = torch.cuda.current_stream(self.device)
            stream.synchronize()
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
            return bool(outgoing)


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


def kv_pair(
    shape: tuple[int, ...], device: torch.device | str, *, axis: int, zero: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    pool = current_pool.get()
    if pool is None:
        allocate = torch.zeros if zero else torch.empty
        return (
            allocate(shape, device=device, dtype=torch.bfloat16),
            allocate(shape, device=device, dtype=torch.bfloat16),
        )
    if torch.device(device) != pool.device:
        raise ValueError("KV cache must be allocated on the executor device")
    return pool.allocate(shape, axis), pool.allocate(shape, axis)

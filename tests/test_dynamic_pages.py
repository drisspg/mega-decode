"""Dynamic KV backing, including real CUDA permissions and graph-visible remaps."""

from contextlib import nullcontext
from types import SimpleNamespace
from weakref import WeakSet

import pytest
import torch
from cuda.bindings import driver as cu

from mega_decode.megakernel.device import capture_graph, current_device
from mega_decode.megakernel.dynamic import DynamicPool, dynamic_kv
from mega_decode.megakernel.paging import Page, Region, checked, current_pool, kv_pair


def host_pool(k: torch.Tensor, monkeypatch) -> DynamicPool:
    """Real noncontiguous slots and prefix selection, without a CUDA context."""
    pool = DynamicPool.__new__(DynamicPool)
    pool.device = k.device
    pool.size = 64
    pool.zero = Page.__new__(Page)
    region = Region.__new__(Region)
    region.base = k.data_ptr()
    region.bind(k, k.ndim - 2)
    region.pages = dict.fromkeys(
        region.prefix(k.size(-2), pool.size, range(region.rows)), pool.zero
    )
    pool.regions = {region.base: region}
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    return pool


def test_growth_oom_does_not_change_any_slot(monkeypatch):
    k = torch.empty((2, 3, 20, 8), dtype=torch.bfloat16)
    pool = host_pool(k, monkeypatch)
    pages = WeakSet()

    def allocate():
        if len(pages) == 11:
            raise torch.OutOfMemoryError
        page = Page.__new__(Page)
        pages.add(page)
        return page

    monkeypatch.setattr(pool, "new_page", allocate)
    before = pool.mapped_bytes
    with pytest.raises(torch.OutOfMemoryError) as caught:
        pool.ensure([k[:, 1, :9], k[:, 2, :9]])
    # The scheduler can retry while the original exception still holds its traceback.
    assert caught.value and not pages
    assert pool.mapped_bytes == before
    with pytest.raises(ValueError, match="row-aligned"):
        pool.ensure([k[:, 1, 4:8]])


def test_remap_oom_is_fatal(monkeypatch):
    k = torch.empty((1, 20, 8), dtype=torch.bfloat16)
    pool = host_pool(k, monkeypatch)
    monkeypatch.setattr(pool, "new_page", lambda: SimpleNamespace(handle=1, size=pool.size))
    monkeypatch.setattr(cu, "cuMemUnmap", lambda *_: (cu.CUresult.CUDA_SUCCESS,))
    monkeypatch.setattr(cu, "cuMemMap", lambda *_: (cu.CUresult.CUDA_ERROR_OUT_OF_MEMORY,))
    with pytest.raises(RuntimeError, match="restart") as caught:
        pool.ensure([k[:, :4]])
    assert not isinstance(caught.value, torch.OutOfMemoryError)
    assert isinstance(caught.value.__cause__, torch.OutOfMemoryError)


def access(pool: DynamicPool, token: torch.Tensor) -> int:
    return checked(cu.cuMemGetAccess(pool.prop.location, token.data_ptr()))


READ = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ
WRITE = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE


def test_graph_growth_overrun_and_trim_in_one_noncontiguous_slot(requires_cuda):
    device = current_device()
    with dynamic_kv(device) as pool:
        n = pool.size // (128 * 2)
        k, v = kv_pair((2, 3, 5 * n, 1, 128), device, axis=2, zero=False)
    assert access(pool, k[0, 1, -1]) == READ
    pool.pin_last([k, v])
    assert current_pool.get() is None
    assert k.is_contiguous() and v.is_contiguous()
    assert not k.count_nonzero() and not v.count_nonzero()
    assert access(pool, k[0, 1, n]) == READ
    assert access(pool, k[0, 1, -1]) == WRITE
    ptr = k.data_ptr()
    initial = pool.mapped_bytes
    assert initial == (1 + 2 * 2 * 3 * 2) * pool.size
    pool.ensure_all(n + 1)
    k[:, :, n].fill_(2)
    v[:, :, n].fill_(9)
    pool.trim([k[:, :, :64], v[:, :, :64]])
    assert pool.mapped_bytes == initial

    def step():
        k[:, 0, :64].fill_(4)  # idle slots still write during capture and replay
        k[:, :, -1].fill_(7)  # MTP predecessor of position zero
        return k[:, 1, n : 3 * n].clone()

    graph, observed = capture_graph(device, step, step)
    slot = k[:, 1]
    assert not slot.is_contiguous()
    pool.ensure([slot[:, : n + 1], torch.empty(1, device=device)])
    slot[:, n].fill_(3)
    # A speculative block crosses another page; keep only the preceding committed prefix.
    pool.ensure([slot[:, : 2 * n + 1]])
    slot[:, 2 * n].fill_(5)
    assert pool.mapped_bytes == initial + 4 * pool.size
    graph.replay()
    assert (observed[:, 0] == 3).all() and (observed[:, n] == 5).all()
    pool.trim([slot[:, : 2 * n]])
    graph.replay()
    assert (observed[:, 0] == 3).all() and not observed[:, n:].count_nonzero()
    assert access(pool, slot[0, 2 * n]) == READ
    assert pool.mapped_bytes == initial + 2 * pool.size
    pool.ensure([slot[:, : 2 * n + 1]])
    assert not slot[:, 2 * n : 3 * n].count_nonzero()
    assert (k[:, 0, :64] == 4).all() and (k[:, :, -1] == 7).all()
    assert not k[:, 2, :-1].count_nonzero() and not v.count_nonzero()
    assert k.data_ptr() == ptr
    pool.trim([slot[:, :0]])
    assert access(pool, slot[0, 0]) == READ and access(pool, slot[0, -1]) == WRITE


def test_shared_prefix_private_extension_park_and_idle_reset(requires_cuda, monkeypatch):
    device = current_device()
    with dynamic_kv(device) as pool:
        n = pool.size // (128 * 2)
        k = pool.allocate((2, 3, 2, 4 * n, 128), axis=3)
        tiny = pool.allocate((2, 2, n, 128), axis=2)
    a, b, c = k.unbind(dim=1)
    a[:, :, :n].fill_(7)
    initial = pool.mapped_bytes
    assert pool.share(a[:, :, : n - 1]) is None
    saved = pool.share(a[:, :, :n])
    assert saved is not None and pool.compatible(tiny, saved)
    pool.pin_last([tiny])
    assert not pool.compatible(tiny, saved)
    assert not pool.restore(tiny, saved)  # shared prefix would cover its dummy last row
    assert pool.restore(b[:, :, :n], saved)
    assert not pool.restore(c[:, :, :n], saved)
    assert pool.mapped_bytes == initial - 4 * pool.size
    assert access(pool, a[0, 0, 0]) == access(pool, b[0, 0, 0]) == READ
    pool.ensure([a[:, :, : n + 1], b[:, :, : n + 1]])
    a[:, :, n].fill_(3)
    b[:, :, n].fill_(5)
    with monkeypatch.context() as patch:
        patch.setattr(pool, "new_page", lambda: pytest.fail("detach allocated a replacement"))
        parked = pool.detach(b[:, :, : n + 1])
        assert parked is not None and pool.restore(c[:, :, : n + 1], parked)
    assert not b.count_nonzero()
    assert access(pool, c[0, 0, 0]) == READ and access(pool, c[0, 0, n]) == WRITE
    pool.reset([a[:, :, :64], b[:, :, :64]])
    a[:, :, :64].fill_(1)
    b[:, :, :64].fill_(2)
    assert (a[:, :, :64] == 1).all() and not a[:, :, n].count_nonzero()
    assert (c[:, :, :n] == 7).all() and (c[:, :, n] == 5).all()


def test_unaligned_rows_stay_private_and_static(requires_cuda):
    device = current_device()
    with dynamic_kv(device) as pool:
        n = pool.size // (128 * 2)
        k = pool.allocate((2, 3, n + 1, 128), axis=2)
    k.fill_(4)
    slot = k[:, 1]
    pool.trim([slot[:, :1]])
    assert pool.share(slot[:, :n]) is None and pool.detach(slot) is None
    slot.fill_(7)
    assert (k[:, 0] == 4).all() and (k[:, 2] == 4).all()


def test_reused_storage_starts_zero_and_view_outlives_pool(requires_cuda):
    device = current_device()
    with dynamic_kv(device) as pool:
        n = pool.size // (128 * 2)
        k = pool.allocate((1, 6 * n, 128), axis=1)
        k[:, :n].fill_(3)
        pool.pin_last([k])
        k[:, -n:].fill_(5)
        del k
        k = pool.allocate((1, 6 * n, 128), axis=1)
        assert not k.count_nonzero()
        assert access(pool, k[0, -1]) == READ
        regions = pool.regions
        view = k[:, :64]
    del k, pool
    torch.cuda.empty_cache()
    view.fill_(9)
    assert (view == 9).all()
    del view
    torch.cuda.empty_cache()
    assert not regions

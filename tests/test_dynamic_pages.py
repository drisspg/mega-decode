"""Dynamic KV backing, including real CUDA permissions and graph-visible remaps."""

from contextlib import nullcontext
from types import SimpleNamespace
from weakref import WeakSet

import pytest
import torch
from cuda.bindings import driver as cu

from mega_decode.megakernel.device import capture_graph, current_device
from mega_decode.megakernel.dynamic import DynamicPool, dynamic_kv
from mega_decode.megakernel.history import Histories, transfer
from mega_decode.megakernel.kv_cache import NVFP4Planes, quantize_nvfp4_kv
from mega_decode.megakernel.paging import (
    Page,
    Region,
    checked,
    current_pool,
    kv_alloc,
    kv_pair,
)


def host_pool(k: torch.Tensor, monkeypatch, *planes: torch.Tensor) -> DynamicPool:
    """Real noncontiguous slots and prefix selection, without a CUDA context."""
    pool = DynamicPool.__new__(DynamicPool)
    pool.device = k.device
    pool.size = 64
    pool.zero = Page.__new__(Page)
    pool.regions = {}
    for plane in (k, *planes):
        region = Region.__new__(Region)
        region.base = plane.data_ptr()
        region.bind(plane, plane.ndim - 2)
        region.pages = dict.fromkeys(
            region.prefix(plane.size(-2), pool.size, range(region.rows)), pool.zero
        )
        pool.regions[region.base] = region
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    return pool


def test_scale_plane_pages_only_as_its_own_dtype(monkeypatch):
    scales = torch.empty((1, 16, 8), dtype=torch.float8_e4m3fn)
    pool = host_pool(scales, monkeypatch)
    assert pool.page_bytes(scales) == scales.nbytes
    assert pool.page_bytes(scales.view(torch.uint8)) is None


def test_unshareable_checkpoint_evicts_nothing_and_keeps_pages_writable(monkeypatch):
    """NVFP4 K codes fill whole pages at a prefix where their scales fill part of one: a shared
    checkpoint of both is skipped before it evicts a history or publishes the codes' pages."""
    codes = torch.empty((1, 2, 32, 16), dtype=torch.uint8)
    scales = torch.empty((1, 2, 32, 2), dtype=torch.uint8)
    pool = host_pool(codes, monkeypatch, scales)
    for region in pool.regions.values():
        region.pages = {addr: Page.__new__(Page) for addr in region.pages}
    pool.readonly = WeakSet([pool.zero])
    pool.read = None
    published = []
    monkeypatch.setattr(
        cu, "cuMemSetAccess", lambda *args: published.append(args) or (cu.CUresult.CUDA_SUCCESS,)
    )
    token = current_pool.set(pool)
    try:
        histories = Histories(torch.device("cpu"), capacity=1)
    finally:
        current_pool.reset(token)
    histories.park([7], [torch.zeros(4)])
    n = 8
    views = [codes[:, :, :n], scales[:, :, :n]]
    histories.park([1] * n, views, shared=True)
    assert [h.ids for h in histories.saved] == [[7]]
    histories.park([1] * n, views, shared=True, copy_only=True)
    assert [h.ids for h in histories.saved] == [[1] * n]
    assert not published and set(pool.readonly) == {pool.zero}
    assert pool.share(views[1]) is None and pool.share(views[0]) is not None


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
        k = pool.allocate((2, 3, 2, 4 * n, 128), axis=3, dtype=torch.bfloat16)
        tiny = pool.allocate((2, 2, n, 128), axis=2, dtype=torch.bfloat16)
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


def test_nvfp4_planes_move_between_slots_by_page(requires_cuda, monkeypatch):
    """Codes and scales page like BF16 rows of their own widths, and trade pages only with
    their own dtype."""
    device = current_device()
    with dynamic_kv(device) as pool:
        n = pool.size // 32  # tokens in a page of scales, and in eight pages of codes
        slots = NVFP4Planes.empty((1, 2, 2 * n, 2, 256), device, axis=2)
        solo = NVFP4Planes.empty((1, 2 * n, 2, 256), device, axis=1)
        bf16 = kv_alloc((1, 2 * n, 2, 128), torch.bfloat16, device, axis=1)
        histories = Histories(device, 2)
    assert not slots.codes.count_nonzero()
    assert not slots.scales.view(torch.uint8).count_nonzero()
    length = n + 1
    source = [t[:, 1, :length] for t in (slots.codes, slots.scales)]
    dest = [t[:, :length] for t in (solo.codes, solo.scales)]
    initial = pool.mapped_bytes
    histories.resize(source)
    assert pool.mapped_bytes == initial + (8 + 1) * pool.size
    written = quantize_nvfp4_kv(torch.randn((1, length, 2, 256), device=device).bfloat16())
    source[0].copy_(written.codes)
    source[1].copy_(written.scales)
    with monkeypatch.context() as patch:
        patch.setattr(pool, "new_page", lambda: pytest.fail("copied instead of moving pages"))
        transfer(source, dest, histories)
    # The slot's pages replace the solo's first page of codes and of scales.
    assert pool.mapped_bytes == initial + (8 + 1 - 2) * pool.size
    assert torch.equal(solo.codes[:, :length], written.codes)
    assert torch.equal(solo.scales[:, :length].view(torch.uint8), written.scales.view(torch.uint8))
    assert not slots.codes.count_nonzero()
    assert not slots.scales.view(torch.uint8).count_nonzero()
    saved = pool.detach(dest[0])
    assert saved.dtype == torch.uint8 and saved.shape == bf16[:, :length].shape
    assert not pool.compatible(bf16[:, :length], saved)  # the same shape at twice the bytes
    assert pool.restore(source[0], saved)
    assert torch.equal(slots.codes[:, 1, :length], written.codes)


def test_shared_checkpoint_charges_the_bytes_it_keeps(requires_cuda):
    """A shared checkpoint keeps target K and V as pages but copies a hybrid cache's further
    planes, here NVFP4 scales an eighth of a page long, so a budget that holds those copies
    holds the checkpoint."""
    device = current_device()
    with dynamic_kv(device) as pool:
        n = pool.size // 256  # positions in a page of K, V or codes
        k, v = kv_pair((1, 8 * n, 1, 128), device, axis=1, zero=False)
        planes = NVFP4Planes.empty((1, 8 * n, 2, 256), device, axis=1)
        histories = Histories(device, 2)
    views = [t[:, :n] for t in (k, v, planes.codes, planes.scales)]
    assert all(t.untyped_storage().data_ptr() in pool.regions for t in views)
    histories.resize(views)
    for t in views:
        t.view(torch.uint8).fill_(1)
    kept = 2 * pool.size + views[2].nbytes + views[3].nbytes
    assert views[3].nbytes == pool.size // 8
    histories.budget = kept
    histories.park([1] * n, views, shared=True)
    [saved] = histories.saved
    assert saved.nbytes == kept
    assert [isinstance(t, torch.Tensor) for t in saved.state] == [False, False, True, True]


def test_unaligned_rows_stay_private_and_static(requires_cuda):
    device = current_device()
    with dynamic_kv(device) as pool:
        n = pool.size // (128 * 2)
        k = pool.allocate((2, 3, n + 1, 128), axis=2, dtype=torch.bfloat16)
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
        k = pool.allocate((1, 6 * n, 128), axis=1, dtype=torch.bfloat16)
        k[:, :n].fill_(3)
        pool.pin_last([k])
        k[:, -n:].fill_(5)
        del k
        k = pool.allocate((1, 6 * n, 128), axis=1, dtype=torch.bfloat16)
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

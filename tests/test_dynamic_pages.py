"""Dynamic KV backing, including real CUDA permissions and graph-visible remaps."""

from contextlib import nullcontext
from types import SimpleNamespace
from weakref import WeakSet, ref

import pytest
import torch
from cuda.bindings import driver as cu

from mega_decode.megakernel.device import capture_graph, current_device
from mega_decode.megakernel.dynamic import DynamicPool, dynamic_kv, mark_append_only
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


def test_sliding_footprint_bounds_a_misaligned_chunk_in_each_slot(monkeypatch):
    # 32 tokens/page. A 33-token window, 32-token chunk and 64 speculative rows
    # need five pages even when misaligned. The other layer keeps all eight.
    k = torch.empty((2, 3, 256, 1), dtype=torch.bfloat16)
    pool = host_pool(k, monkeypatch)
    token = current_pool.set(pool)
    try:
        mark_append_only((k,), windows=(33, 0))
    finally:
        current_pool.reset(token)
    assert pool.footprint([k], 32) == 3 * (5 + 8) * pool.size
    for slot in k.unbind(1):
        assert pool.page_bytes(slot[:, :161]) == (2 + 6) * pool.size


def test_scale_plane_pages_only_as_its_own_dtype(monkeypatch):
    scales = torch.empty((1, 16, 8), dtype=torch.float8_e4m3fn)
    pool = host_pool(scales, monkeypatch)
    assert pool.page_bytes(scales) == scales.nbytes
    assert pool.page_bytes(scales.view(torch.uint8)) is None


def test_private_checkpoint_preserves_pages_and_obeys_budget(monkeypatch):
    """Private planes stay writable regardless of alignment. An oversize save evicts nothing."""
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
        histories = Histories(torch.device("cpu"))
    finally:
        current_pool.reset(token)
    histories.park([7], [torch.zeros(4)])
    n = 8
    views = [codes[:, :, :n], scales[:, :, :n]]
    histories.budget = sum(t.nbytes for t in views) - 1
    histories.park([1] * n, views, shared=True)
    assert [h.ids for h in histories.saved] == [[7]]
    histories.budget += 1
    histories.park([1] * n, views, shared=True)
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
        histories = Histories(device)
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
        # The source inherits the solo graph's idle pages. Reset needs no replacement.
        pool.reset([t[:, 1, :64] for t in (slots.codes, slots.scales)])
    assert pool.mapped_bytes == initial + (8 + 1) * pool.size
    assert torch.equal(solo.codes[:, :length], written.codes)
    assert torch.equal(solo.scales[:, :length].view(torch.uint8), written.scales.view(torch.uint8))
    assert not slots.codes.count_nonzero()
    assert not slots.scales.view(torch.uint8).count_nonzero()
    saved = pool.detach(dest[0])
    assert saved.dtype == torch.uint8 and saved.shape == bf16[:, :length].shape
    assert not pool.compatible(bf16[:, :length], saved)  # the same shape at twice the bytes
    assert pool.restore(source[0], saved)
    assert torch.equal(slots.codes[:, 1, :length], written.codes)


def test_sliding_pages_expire_without_losing_a_fork_or_full_attention(requires_cuda):
    device = current_device()
    with dynamic_kv(device) as pool:
        n = pool.size // 256
        k = pool.allocate((2, 2, 8 * n, 128), axis=2, dtype=torch.bfloat16)
        mark_append_only((k,), windows=(n + 1, 0))
        histories = Histories(device)
    parent, child = k.unbind(1)
    for page in range(5):
        start = page * n
        pool.ensure([parent[:, : start + n]], start=start)
        parent[:, start : start + n].fill_(page + 1)
    assert not parent[0, : 2 * n].count_nonzero()
    assert (parent[0, 2 * n : 3 * n] == 3).all()  # earliest page for query 4n
    assert (parent[1, :n] == 1).all()
    # Zero page, two idle child pages, three local and five full parent pages.
    assert pool.mapped_bytes == 11 * pool.size
    end = 4 * n + 7
    ids = [1] * end
    histories.budget = 5 * pool.size + 2 * 7 * 256
    histories.park(ids, [parent[:, :end]], shared=True)
    assert histories.saved[0].nbytes == histories.budget
    pool.ensure([parent], start=7 * n)
    assert not parent[0, : 5 * n].count_nonzero()
    assert histories.resume(ids + [2], lambda length: [child[:, :length]]) == ids
    assert not child[0, : 3 * n].count_nonzero()
    assert (child[:, 3 * n : 4 * n] == 4).all()
    assert (child[:, 4 * n : end] == 5).all()
    assert (child[1, :n] == 1).all()
    assert access(pool, child[0, 0]) == READ
    assert access(pool, child[0, end]) == WRITE
    histories.budget += 8 * pool.size
    child[:, end].fill_(6)
    histories.park(ids + [2], [child[:, : end + 1]])
    assert access(pool, child[0, 0]) == WRITE  # idle graph writes position zero
    assert histories.resume(ids + [2, 3], lambda length: [child[:, :length]]) == ids + [2]
    assert (child[:, end] == 6).all()


def test_shared_checkpoint_charges_the_bytes_it_keeps(requires_cuda):
    """A hybrid target shares full BF16 and code pages, but copies sub-page scales."""
    device = current_device()
    with dynamic_kv(device) as pool:
        n = pool.size // 256  # positions in a page of K, V or codes
        k, v = kv_pair((1, 8 * n, 1, 128), device, axis=1, zero=False)
        planes = NVFP4Planes.empty((1, 8 * n, 2, 256), device, axis=1)
        mark_append_only((k, v, planes.codes, planes.scales))
        histories = Histories(device)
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
    assert access(pool, planes.codes[0, 0]) == READ
    assert access(pool, planes.scales[0, 0]) == WRITE
    # The continuation owns a tail page per plane. The three shared pages
    # must be charged only once for the checkpoint to survive for a sibling.
    histories.budget += 4 * pool.size
    continuation = [t[:, : n + 1] for t in (k, v, planes.codes, planes.scales)]
    histories.resize(continuation)
    for t in continuation:
        t[:, -1].view(torch.uint8).fill_(2)

    def prefix(length):
        return [t[:, :length] for t in continuation]

    current = [1] * n + [2]
    assert histories.resume([1] * n + [3], prefix, current) == [1] * n
    assert all((t.view(torch.uint8) == 1).all() for t in views)
    assert histories.resume(current + [4], prefix) == current
    assert all((t[:, -1].view(torch.uint8) == 2).all() for t in continuation)


def test_exact_checkpoint_shares_whole_pages_and_restores_private_tail(requires_cuda, monkeypatch):
    device = current_device()
    with dynamic_kv(device) as pool:
        n = pool.size // 256
        target = kv_pair((2, 3, 4 * n, 128), device, axis=2)
        draft = kv_pair((1, 3, 4 * n, 128), device, axis=2)
        mark_append_only(target)
        histories = Histories(device)
    rolling = torch.zeros((3, 2), device=device)
    length = 2 * n + 7
    ids = [1] * length

    def views(slot, end):
        return [rolling[slot], *(t[:, slot, :end] for t in (*target, *draft))]

    source = views(0, length)
    histories.resize(source)
    for view in source:
        view.fill_(7)
    waits = []
    sync = torch.cuda.Stream.synchronize

    def record(stream):
        waits.append(stream)
        sync(stream)

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda.Stream, "synchronize", record)
        histories.park(ids, source, shared=True)
    assert len(waits) == 1
    for t in target:
        assert access(pool, t[0, 0, n]) == READ
        assert access(pool, t[0, 0, 2 * n]) == WRITE
        t[:, 0, 2 * n : length].fill_(4)
    rolling[0].fill_(4)
    for t in draft:
        t[:, 0, :length].fill_(4)
    for slot in (1, 2):
        assert histories.resume(ids + [slot], lambda end, slot=slot: views(slot, end)) == ids
        assert all((t == 7).all() for t in views(slot, length))
        for t in target:
            assert access(pool, t[0, slot, 0]) == READ
            assert access(pool, t[0, slot, 2 * n]) == WRITE
            t[:, slot, 2 * n : length + 1].fill_(slot)
        for t in draft:
            t[:, slot, :length].fill_(slot)
        rolling[slot].fill_(slot)
    assert (target[0][:, 1, 2 * n : length + 1] == 1).all()
    assert (draft[0][:, 1, :length] == 1).all()
    assert (rolling[1] == 1).all()


def test_park_leaves_private_idle_pages_or_keeps_the_live_turn(requires_cuda, monkeypatch):
    device = current_device()
    with dynamic_kv(device) as pool:
        n = pool.size // 256
        planes = kv_pair((2, 3 * n, 128), device, axis=1)
        pool.pin_last(planes)
        histories = Histories(device)
    ids = [1] * (2 * n + 1)

    def prefix(slot, length):
        return [t[slot, :length] for t in planes]

    live = prefix(0, len(ids))
    histories.resize(live)
    for t in live:
        t.fill_(7)

    def full():
        raise torch.OutOfMemoryError

    with monkeypatch.context() as patch:
        patch.setattr(pool, "new_page", full)
        histories.park(ids, live)
    assert not histories.saved and all((t == 7).all() for t in live)
    histories.park(ids, live)
    for t in planes:
        assert access(pool, t[0, 0]) == access(pool, t[0, -1]) == WRITE
        assert access(pool, t[0, n]) == READ and not t[0].count_nonzero()
        # Replay can write both idle positions before another slot resumes the turn.
        t[0, 0].fill_(4)
        t[0, -1].fill_(4)
    assert histories.resume(ids + [2], lambda length: prefix(1, length)) == ids
    assert all((t == 7).all() for t in prefix(1, len(ids)))


def test_park_reuses_reservation_past_the_last_committed_page(requires_cuda, monkeypatch):
    device = current_device()
    with dynamic_kv(device) as pool:
        n = pool.size // 256
        planes = kv_pair((2, 2, 3 * n, 128), device, axis=2)
        pool.pin_last(planes)
        histories = Histories(device)
    ids = [1] * n
    histories.resize(t[:, 0, : n + 64] for t in planes)
    for t in planes:
        t[:, 0, : n + 64].fill_(7)
        t[:, 0, -1].fill_(3)
        t[:, 1, 0].fill_(4)
    with monkeypatch.context() as patch:
        patch.setattr(pool, "new_page", lambda: pytest.fail("discarded writable suffix"))
        histories.park(ids, (t[:, 0, :n] for t in planes))
        histories.resize((t[:, 0, :64] for t in planes), reset=True)
    for t in planes:
        assert access(pool, t[0, 0, 0]) == WRITE and access(pool, t[0, 0, n]) == READ
        assert not t[:, 0, : 2 * n].count_nonzero()
        assert (t[:, 0, -1] == 3).all() and (t[:, 1, 0] == 4).all()
    assert histories.resume(ids + [2], lambda length: [t[:, 1, :length] for t in planes]) == ids
    assert all((t[:, 1, :n] == 7).all() for t in planes)


@pytest.mark.parametrize("needs_eviction", [False, True])
def test_growth_reclaims_cached_tensor_storage(requires_cuda, monkeypatch, needs_eviction):
    device = current_device()
    with dynamic_kv(device) as pool:
        n = pool.size // 256
        k = pool.allocate((1, 2 * n, 128), 1, torch.bfloat16)
        histories = Histories(device)
    dense = torch.ones(1, device=device)
    histories.park([1], [dense])
    snapshot = ref(histories.saved[0].state[0])
    dense.zero_()
    create = cu.cuMemCreate
    empty = torch.cuda.empty_cache
    reclaimed = False

    def reclaim():
        nonlocal reclaimed
        empty()
        # Some blocks only become available to the driver after LRU eviction.
        reclaimed = not needs_eviction or snapshot() is None

    def under_pressure(*args):
        if not reclaimed:
            return (cu.CUresult.CUDA_ERROR_OUT_OF_MEMORY,)
        return create(*args)

    monkeypatch.setattr(torch.cuda, "empty_cache", reclaim)
    monkeypatch.setattr(cu, "cuMemCreate", under_pressure)
    histories.resize([k])
    assert access(pool, k[0, n]) == WRITE
    cached = histories.resume([1, 2], lambda _: [dense])
    assert (cached, dense.item()) == (([], 0) if needs_eviction else ([1], 1))


def test_interrupted_fork_recycles_its_private_suffix_under_pressure(requires_cuda, monkeypatch):
    device = current_device()
    with dynamic_kv(device) as pool:
        n = pool.size // 256
        k = pool.allocate((1, 3 * n, 128), 1, torch.bfloat16)
        mark_append_only([k])
        histories = Histories(device)
    histories.resize([k[:, : n + 2]])
    k[:, : n + 2].fill_(3)
    ids = [1] * (n + 1)
    histories.park(ids, [k[:, : n + 1]], shared=True)
    assert access(pool, k[0, 0]) == READ

    def full():
        raise torch.OutOfMemoryError

    with monkeypatch.context() as patch:
        patch.setattr(pool, "new_page", full)
        histories.resize([k[:, :64]], reset=True)
    assert access(pool, k[0, 0]) == WRITE and not k.count_nonzero()
    assert histories.resume(ids + [2], lambda end: [k[:, :end]]) == ids
    assert (k[:, : n + 1] == 3).all()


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

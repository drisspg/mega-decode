"""Portable KV snapshots exchange whole pages of one slot, never its neighbors."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from cuda.bindings import driver as cu

from mega_decode.megakernel.device import capture_graph, current_device
from mega_decode.megakernel.paging import PagePool, Region, kv_pair, paged_kv


def host_pool(k: torch.Tensor, axis: int) -> PagePool:
    """Use real tensor storage offsets and strides without allocating CUDA memory."""
    pool = PagePool.__new__(PagePool)
    pool.device = k.device
    pool.size = 64
    region = Region.__new__(Region)
    region.base = k.data_ptr()
    region.bind(k, axis)
    pool.regions = {region.base: region}
    return pool


@pytest.mark.parametrize("packed", [False, True])
def test_slot_prefix_cost_counts_only_selected_rows(packed):
    k = torch.empty((2, 3, 2, 12, 8), dtype=torch.bfloat16)
    if packed:
        k = k.flatten(1, 2)  # Inkling folds sequence into the head dimension.
    pool = host_pool(k, k.ndim - 2)
    slot = k[:, 2:4] if packed else k[:, 1]
    assert pool.page_bytes(slot[:, :, :4]) == 4 * pool.size
    assert pool.page_bytes(slot[:, :, :5]) == 8 * pool.size


def test_unsafe_views_fall_back_to_copy():
    k = torch.empty((2, 3, 12, 8), dtype=torch.bfloat16)
    pool = host_pool(k, 2)
    slot = k[:, 1]
    for view in (
        slot.clone(),
        slot[:, :0],
        slot[:, 4:],  # Starts on a page boundary, but not on a row boundary.
        slot[:, ::2],
        slot[:, :, :4],
        slot[:1].expand_as(slot),
    ):
        assert pool.page_bytes(view) is None
        assert pool.detach(view) is None

    # The first slot starts aligned but its final page covers part of the next slot.
    shared = torch.empty((2, 3, 11, 8), dtype=torch.bfloat16)
    pool = host_pool(shared, 2)
    for slot in shared.unbind(dim=1):
        assert pool.page_bytes(slot) is None
        assert pool.detach(slot) is None


def test_oom_during_remap_is_not_recoverable(monkeypatch):
    k = torch.empty((1, 4, 8), dtype=torch.bfloat16)
    pool = host_pool(k, 1)
    region = pool.regions[k.data_ptr()]
    region.pages = {region.base: object()}
    monkeypatch.setattr(pool, "new_page", lambda: SimpleNamespace(handle=1, size=pool.size))
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    monkeypatch.setattr(cu, "cuMemUnmap", lambda *_: (cu.CUresult.CUDA_SUCCESS,))
    monkeypatch.setattr(cu, "cuMemMap", lambda *_: (cu.CUresult.CUDA_ERROR_OUT_OF_MEMORY,))
    with pytest.raises(RuntimeError) as caught:
        pool.detach(k)
    assert not isinstance(caught.value, torch.OutOfMemoryError)
    assert isinstance(caught.value.__cause__, torch.OutOfMemoryError)


@pytest.mark.parametrize("axis", [1, 2])
def test_slot_to_solo_to_new_slot_under_graph_replay(requires_cuda, axis):
    device = current_device()
    with paged_kv(device) as pool:
        boundary = pool.size // (2 * 128)
        capacity = 3 * boundary
        shape = (2, 3, capacity, 1, 128) if axis == 1 else (2, 3, 2, capacity, 128)
        k, v = kv_pair(shape, device, axis=axis + 1)
        solo_shape = (2, 2 * boundary, 1, 128) if axis == 1 else (2, 2, 2 * boundary, 128)
        solo, _ = kv_pair(solo_shape, device, axis=axis)

    length = boundary + 1
    src = k[:, 1].narrow(axis, 0, length)
    dst = k[:, 2].narrow(axis, 0, length)
    middle = solo.narrow(axis, 0, length)
    graph, out = capture_graph(device, dst.clone, dst.clone)
    k.fill_(7)
    v.fill_(9)
    src.normal_()
    expected = src.clone()
    cost = pool.page_bytes(src)
    saved = pool.detach(src)
    assert saved is not None and saved.nbytes == cost == solo.nbytes
    assert not src.count_nonzero()
    assert (dst == 7).all()
    src.fill_(3)
    assert not pool.restore(solo, saved)  # Different prefix length, even with the same page count.
    assert pool.compatible(middle, saved)
    assert pool.restore(middle, saved)
    assert torch.equal(middle, expected)
    assert not pool.restore(dst, saved)  # No second writable mapping.

    saved = pool.detach(middle)
    assert pool.restore(dst, saved)
    graph.replay()
    assert torch.equal(out, expected)
    assert (src == 3).all()
    assert (k[:, 0] == 7).all()
    assert (k.narrow(axis + 1, 2 * boundary, boundary) == 7).all()
    assert (v == 9).all()


def test_restore_rejects_invalid_bundles_without_consuming_any_plane(requires_cuda):
    device = current_device()
    with paged_kv(device) as pool:
        k, v = kv_pair((2, pool.size // 256, 128), device, axis=1)
    k[0].fill_(3)
    v[0].fill_(7)
    a, b = pool.detach(k[0]), pool.detach(v[0])
    assert not pool.restore_many([(k[1], a), (v[1, :-1], b)])
    assert not pool.restore_many([(k[1], a), (v[1], a)])
    assert not pool.restore_many([(k[1], a), (k[1], b)])
    assert not k.count_nonzero() and not v.count_nonzero()
    assert pool.restore_many([(k[1], a), (v[1], b)])
    assert (k[1] == 3).all() and (v[1] == 7).all()
    assert not pool.restore(k[0], a) and not pool.restore(v[0], b)


def test_detach_allocation_oom_keeps_all_slots_live(requires_cuda, monkeypatch):
    device = current_device()
    with paged_kv(device) as pool:
        boundary = pool.size // (2 * 128)
        k, _ = kv_pair((2, 2, boundary, 128), device, axis=2)
    k.fill_(5)
    pages = [pool.new_page()]

    def no_second_page():
        if pages:
            return pages.pop()
        raise torch.OutOfMemoryError

    monkeypatch.setattr(pool, "new_page", no_second_page)
    with pytest.raises(torch.OutOfMemoryError):
        pool.detach(k[:, 1, :1])
    assert (k == 5).all()

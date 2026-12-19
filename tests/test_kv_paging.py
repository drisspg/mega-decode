"""KV backing must change without rebinding any graph operand."""

import pytest
import torch

from mega_decode.megakernel.device import capture_graph, current_device
from mega_decode.megakernel.kv_cache import NVFP4Planes, dequantize_nvfp4_kv, quantize_nvfp4_kv
from mega_decode.megakernel.paging import kv_alloc, kv_pair, paged_kv


@pytest.mark.parametrize("axis", [1, 2])
def test_alternating_page_tables_under_graph_replay(requires_cuda, axis, monkeypatch):
    device = current_device()
    with paged_kv(device) as pool:
        # Uneven rows put the end of one head and start of the next in the same page.
        boundary = pool.size // (2 * 128)
        capacity = 2 * boundary + 7
        shape = (2, capacity, 1, 128) if axis == 1 else (1, 2, capacity, 128)
        k, v = kv_pair(shape, device, axis=axis)
    assert (k.data_ptr(), v.data_ptr()) == tuple(pool.regions)
    k.fill_(1)
    v.fill_(2)
    graph, out = capture_graph(device, lambda: k + v, lambda: k + v)
    long = pool.prefix(boundary + 1)
    assert len(pool.prefix(boundary)) < len(long)
    assert pool.exchange(long, {})
    graph.replay()
    assert not out.narrow(axis, 0, boundary + 1).count_nonzero()
    k.fill_(5)
    v.fill_(6)
    short = pool.prefix(1)
    assert pool.exchange(short, long)
    graph.replay()
    assert (out.narrow(axis, 0, boundary + 1) == 3).all()

    def no_memory():
        raise torch.OutOfMemoryError

    monkeypatch.setattr(pool, "new_page", no_memory)
    assert not pool.exchange(long, short)
    graph.replay()
    assert (out.select(axis, 0) == 11).all()


def test_kv_view_outlives_pool(requires_cuda):
    device = current_device()
    with paged_kv(device) as pool:
        k, v = kv_pair((1, 2, 5000, 128), device, axis=2)
        regions = pool.regions
        view = k[:, :, :10]
    del pool, k, v
    torch.cuda.empty_cache()
    view.fill_(3)
    assert (view == 3).all()
    assert set(regions) == {view.data_ptr()}
    del view
    torch.cuda.empty_cache()
    assert not regions


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e4m3fn, torch.bfloat16])
def test_unpaged_kv_alloc_zeroes_on_request(dtype):
    plane = kv_alloc((3, 5, 16), dtype, "cpu", axis=1, zero=True)
    assert plane.dtype == dtype and plane.shape == (3, 5, 16)
    assert not plane.view(torch.uint8).any()
    assert kv_alloc((3, 5, 16), dtype, "cpu", axis=1).dtype == dtype
    k, v = kv_pair((3, 5, 16), "cpu", axis=1)
    assert k.dtype == v.dtype == torch.bfloat16 and k.data_ptr() != v.data_ptr()
    assert not k.any() and not v.any()


def test_paged_nvfp4_planes_start_zero_and_exchange(requires_cuda):
    """Fresh pages hold zero scale bytes, never an E4M3 NaN, also behind a parked history."""
    device = current_device()
    with paged_kv(device) as pool:
        capacity = 3 * pool.size // (2 * 128)  # a layer: 3 pages of codes, 3/8 of scales
        planes = NVFP4Planes.empty((2, capacity, 2, 256), device, axis=-3)
        with pytest.raises(ValueError, match="executor device"):
            kv_alloc((1, 16), torch.uint8, "cpu", axis=0)
    assert set(pool.regions) == {planes.codes.data_ptr(), planes.scales.data_ptr()}
    assert not planes.codes.any() and not planes.scales.view(torch.uint8).any()
    assert not dequantize_nvfp4_kv(planes).any()

    generator = torch.Generator().manual_seed(0)
    rows = torch.randn(2, capacity, 2, 256, generator=generator).bfloat16()
    written = quantize_nvfp4_kv(rows.to(device))
    on_host = quantize_nvfp4_kv(rows)
    assert torch.equal(written.codes.cpu(), on_host.codes)
    assert torch.equal(written.scales.cpu().view(torch.uint8), on_host.scales.view(torch.uint8))
    planes.codes.copy_(written.codes)
    planes.scales.copy_(written.scales)
    history = pool.prefix(capacity)
    assert len(history) == 2 * 3 + 1  # each layer's codes, and both layers' scales
    assert pool.exchange(history, {})
    assert not planes.codes.any() and not planes.scales.view(torch.uint8).any()
    assert pool.exchange(pool.prefix(1), history)
    assert torch.equal(planes.codes, written.codes)
    assert torch.equal(dequantize_nvfp4_kv(planes), dequantize_nvfp4_kv(written))


def test_ring_prefix_stops_at_its_capacity(requires_cuda):
    """A history longer than a sliding-window ring owns the ring, not its neighbour's pages."""
    device = current_device()
    with paged_kv(device) as pool:
        window = pool.size // 256
        ring = kv_alloc((3, window, 1, 128), torch.bfloat16, device, axis=-3)
        full = kv_alloc((1, 4 * window, 1, 128), torch.bfloat16, device, axis=-3)
    whole = {ring.data_ptr() + i * pool.size for i in range(3)}
    assert set(pool.prefix(window)) == whole | {full.data_ptr()}
    assert set(pool.prefix(3 * window)) == whole | {
        full.data_ptr() + i * pool.size for i in range(3)
    }


@torch.no_grad()
def test_paged_server_resumes_qwen4_decode(requires_qwen4_gpu):
    from types import SimpleNamespace

    from mega_decode.qwen4 import ref
    from mega_decode.qwen4.runner import Qwen4Megakernel
    from mega_decode.qwen4.serve import Qwen4Server

    device = current_device()
    config = ref.KERNEL_TEST_CONFIG
    weights = ref.random_weights(config, seed=0, device=device)
    with paged_kv(device):
        cache = ref.Qwen4Cache.empty(config, 64, device=device)
        backend = SimpleNamespace(cache=cache, prefill_context=None)
        model = SimpleNamespace(backend=backend, tokenizer=None)
        chat = SimpleNamespace(model=model, cached=[])
        server = Qwen4Server(chat)
    runner = Qwen4Megakernel(weights, cache)
    runner.epochs.reserve_steps(8)
    token = torch.zeros(1, device=device, dtype=torch.long)
    pos = torch.zeros(1, device=device, dtype=torch.int32)

    def step():
        return runner.step(token, pos)

    graph, logits = capture_graph(device, step, step)

    def feed(value):
        token.fill_(value)
        pos.fill_(len(chat.cached))
        chat.cached.append(value)
        graph.replay()
        return logits

    feed(7)
    expected = feed(13).clone()
    chat.cached = []
    feed(7)
    server.activate([23], 2)
    feed(23)
    feed(31)
    server.activate([7, 13], 2)
    assert chat.cached == [7]
    torch.testing.assert_close(feed(13), expected, atol=0, rtol=0)

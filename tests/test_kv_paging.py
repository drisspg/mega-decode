"""KV backing must change without rebinding any graph operand."""

import pytest
import torch

from mega_decode.megakernel.device import capture_graph, current_device
from mega_decode.megakernel.paging import kv_pair, paged_kv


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

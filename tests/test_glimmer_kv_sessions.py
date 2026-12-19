"""An NVFP4 KV cache under the production target: graph replay in one slot of a batch, a rewind
and a session switch, bit for bit against an eager control on a cache of its own."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from mega_decode.glimmer import ref, runner, serve
from mega_decode.megakernel.device import capture_graph, current_device
from mega_decode.megakernel.formats import BF16, NVFP4
from mega_decode.megakernel.paging import paged_kv

from .test_glimmer_chat import checkpoint  # noqa: F401
from .test_glimmer_layer import NAN_SCALE, hybrid

WIDTH = 3


def saved(cache: ref.Cache, length: int) -> list[torch.Tensor]:
    """Copies of the bytes a server saves for a ``length``-token history."""
    return [plane.view(torch.uint8).clone() for plane in cache.session_views(length)]


def assert_holds(cache: ref.Cache, length: int, expected: list[torch.Tensor]) -> None:
    for plane, saved_plane in zip(saved(cache, length), expected, strict=True):
        assert torch.equal(plane, saved_plane)


def poison_from(cache: ref.Cache, length: int) -> None:
    """Make every row past a ``length``-token history unreadable."""
    for i in range(len(cache.where)):
        fmt, *stored = cache.layer(i)
        for store in stored:
            if fmt == BF16:
                store[length:] = torch.nan
            else:
                store.codes[length:] = 0x99
                store.scales[length:].view(torch.uint8).fill_(NAN_SCALE)


@pytest.mark.parametrize("allocate", [nullcontext, paged_kv], ids=["unpaged", "paged"])
@torch.no_grad()
def test_nvfp4_kv_graph_replays_rewinds_and_resumes_a_session(checkpoint, allocate):  # noqa: F811
    """A captured target on slot 1 of an NVFP4 batch cache, unpaged or on a page pool, matches an
    eager target on a solo cache in logits and live planes: through changed tokens, a rewind
    from 21 to 15 rows over an unreadable tail, and another session parked and resumed in
    between. Slot 0 keeps its bytes."""
    device = current_device()
    weights = hybrid(ref.load_weights(checkpoint, device=device))
    config, capacity = weights.config, 47
    with allocate(device):
        batch = ref.Cache.empty(config, capacity, device=device, sequences=2, kv=NVFP4)
        cache, sibling = batch.slot(1), batch.slot(0)
        chat = SimpleNamespace(
            model=SimpleNamespace(cache=cache, drafter=None, tokenizer=None), cached=[]
        )
        server = serve.GlimmerServer(chat)
    for plane in sibling.session_views(capacity):
        plane.view(torch.uint8).fill_(23)
    untouched = saved(sibling, capacity)
    solo = ref.Cache.empty(config, capacity, device=device, kv=NVFP4)
    target, control = runner.Target(weights, cache, WIDTH), runner.Target(weights, solo, WIDTH)
    assert any("_kvnvfp4" in op.get_name() for _, op, _ in target.kernels())
    ids = torch.arange(WIDTH, device=device)
    pos = torch.zeros(1, dtype=torch.long, device=device)

    def step() -> torch.Tensor:
        return target(ids, pos)[0]

    graph, logits = capture_graph(device, step, step)

    def advance(start: int, first_id: int) -> None:
        """Replay the block ``first_id...`` at ``start`` and compare with the control's."""
        ids.copy_(torch.arange(first_id, first_id + WIDTH, device=device))
        pos.fill_(start)
        graph.replay()
        expected = control(ids, pos)[0]
        assert logits.isfinite().all()
        assert torch.equal(logits.view(torch.int32), expected.view(torch.int32))
        assert_holds(cache, start + WIDTH, saved(solo, start + WIDTH))
        assert_holds(sibling, capacity, untouched)

    for start in range(0, 21, WIDTH):
        advance(start, start)
    # Reject the last nine tokens and decode three others: the control keeps its stale rows.
    poison_from(cache, 15)
    advance(12, 45)
    history = [*range(12), 45, 46, 47]
    live = saved(cache, len(history))

    # Another conversation takes the cache over from position 0, then the first one resumes.
    chat.cached = history
    server.activate([74, 75, 76], 2)
    assert chat.cached == []
    ids.copy_(torch.arange(74, 74 + WIDTH, device=device))
    pos.zero_()
    graph.replay()
    chat.cached = [74, 75, 76]
    server.activate([*history, 50], 2)
    assert chat.cached == history
    assert_holds(cache, len(history), live)
    assert_holds(sibling, capacity, untouched)
    advance(15, 50)

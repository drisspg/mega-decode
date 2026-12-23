"""Exercise the continuous batch scheduler with a CPU graph that advances every row."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext
from functools import partial
from threading import Barrier, Event, current_thread
from types import SimpleNamespace
from weakref import ref

import pytest
import torch

from mega_decode.megakernel import sampling
from mega_decode.megakernel.chat import Reply
from mega_decode.megakernel.device import current_device
from mega_decode.megakernel.dynamic import dynamic_kv, mark_append_only, prefill_parts
from mega_decode.megakernel.history import Histories, RequestCache, transfer
from mega_decode.megakernel.paging import kv_pair
from mega_decode.megakernel.scheduler import Scheduler


class FakeBatch:
    """Greedy replies count up from the last prompt ID. Idle positions start stale."""

    prefill_chunk = None
    decode_handoff = False
    wider = None
    output = None

    def __init__(self, width=2):
        self.tokens = torch.zeros(width, dtype=torch.long)
        self.positions = torch.full((width,), 99, dtype=torch.int32)
        self.slots = [SimpleNamespace(max_len=65536) for _ in range(width)]
        self.owners = set()
        self.prefills = []
        self.replays = []

    def session_tensors(self, index, length):
        return ()

    def prefill(self, index, ids, start=0):
        self.owners.add(current_thread())
        self.prefills.append((index, ids))
        logits = torch.zeros(32)
        logits[ids[-1]] = 1
        return logits

    def readout(self):
        return self.tokens[:, None].tolist()

    def advance(self):
        self.owners.add(current_thread())
        self.replays.append(self.positions.tolist())
        self.tokens.add_(1)
        self.positions.add_(1)


class StatefulBatch(FakeBatch):
    """Each replay overwrites even idle rows, as a captured batch does."""

    def __init__(self):
        super().__init__()
        self.cache = torch.full((2, 32), -1)

    def session_tensors(self, index, length):
        yield self.cache[index, :length]

    def prefill(self, index, ids, start=0):
        self.cache[index, start : start + len(ids)] = torch.tensor(ids)
        return super().prefill(index, ids, start)

    def advance(self):
        self.cache[torch.arange(2), self.positions.long()] = self.tokens
        super().advance()


def test_sliding_batch_reserves_native_chunks_then_the_unfed_anchor():
    class SlidingBatch(StatefulBatch):
        prefill_chunk = 16

        def prefill(self, index, ids, start=0, *, reserve=None):
            parts = (ids[i : i + 64] for i in range(0, len(ids), 64))
            for offset, part in prefill_parts(parts, start, reserve):
                logits = super().prefill(index, part, offset)
            return logits

    batch = SlidingBatch()
    batch.cache = torch.full((2, 256), -1)
    prompt = [3] * 128
    starts = []

    def ensure(views, *, start=0):
        if start >= len(prompt):
            assert start == len(prompt) + len(batch.replays)
        starts.append(start)

    with closing(Scheduler(batch, set(), sampling.GREEDY)) as scheduler:
        scheduler.histories.dynamic = SimpleNamespace(
            sliding=True, ensure=ensure, reset=lambda views: None, plan=lambda *a, **kw: None
        )
        reply = scheduler.submit(prompt, 40, lambda *_: None).result(timeout=5)
    assert [len(ids) for _, ids in batch.prefills] == [64, 64]
    assert starts[:2] == [0, 64] and starts[-1] >= len(prompt)
    fed = prompt + reply.tokens[:-1]
    assert batch.cache[0, : len(fed)].tolist() == fed


def test_dynamic_slots_share_prompt_but_not_draft_or_continuation(requires_cuda):
    device = current_device()
    n = 8192

    class PagedBatch(FakeBatch):
        def __init__(self):
            super().__init__()
            self.tokens = self.tokens.to(device)
            self.positions = self.positions.to(device)
            self.k, self.v = kv_pair((2, 4 * n, 128), device, axis=1)
            self.draft, _ = kv_pair((2, 4 * n, 128), device, axis=1)

        def session_tensors(self, index, length):
            for tensor in (self.k, self.v, self.draft):
                yield tensor[index, :length]

        def prefill(self, index, ids, start=0):
            for tensor in (self.k, self.v):
                tensor[index, start : start + len(ids)].fill_(ids[-1])
            # MTP writes the preceding row, even at a page boundary.
            self.draft[index, start - 1 : start + len(ids) if start else None].fill_(ids[-1])
            return super().prefill(index, ids, start)

        def advance(self):
            self.k[torch.arange(2, device=device), self.positions.long()] = 9
            super().advance()

    with dynamic_kv(device) as pool:
        batch = PagedBatch()
        mark_append_only((batch.k, batch.v))
        pool.pin_last([batch.draft])
        initial = pool.mapped_bytes
        scheduler = Scheduler(batch, set(), sampling.GREEDY)
    prompt = [1] * n
    ready = Event()

    def inspect():
        assert batch.k[:, n - 1, 0].tolist() == [1, 1]
        assert batch.k[:, n, 0].tolist() == [2, 3]
        assert batch.draft[:, n - 1, 0].tolist() == [2, 3]
        # Six additional writable suffix pages, two fewer physical prefix pages.
        assert pool.mapped_bytes == initial + 4 * pool.size

    with closing(scheduler):
        first = scheduler.submit(
            prompt + [2], 5, lambda *_: None, on_prefill=lambda: ready.wait(5)
        )
        second = scheduler.submit(prompt + [3], 2, lambda *_: None, on_prefill=inspect)
        ready.set()
        assert first.result(timeout=10).prompt_tokens == n + 1
        assert second.result(timeout=10).prompt_tokens == 1
        third = scheduler.submit(prompt + [4], 1, lambda *_: None)
        assert third.result(timeout=10).prompt_tokens == 1
    assert pool.mapped_bytes == initial


def test_handoff_moves_pages_before_growing_destination(requires_cuda, monkeypatch):
    device = current_device()
    started, ready = Event(), Event()
    with dynamic_kv(device) as pool:
        n = pool.size // 256
        source = pool.allocate((1, n * 4, 128), axis=1, dtype=torch.bfloat16)
        dest = pool.allocate((2, n * 4, 128), axis=1, dtype=torch.bfloat16)
        batch = FakeBatch()
        batch.session_tensors = lambda i, length: (dest[i : i + 1, :length],)
        solo = SimpleNamespace(model=SimpleNamespace(device=device), cached=[])

        def generate(ids, cap, sampling, on_token, *, on_prefill):
            started.set()
            assert ready.wait(5)
            source[:, : len(ids)].fill_(7)
            assert not on_token([3], 0.1)
            return Reply([3], len(ids), 0.01, 0.1, False)

        solo.generate = generate
        solo.prefill = lambda ids: source[:, : len(ids)].fill_(7)
        scheduler = Scheduler(
            batch,
            set(),
            sampling.GREEDY,
            solo=solo,
            solo_prefix=lambda length: (source[:, :length],),
        )
    seen = []
    original = pool.ensure

    def check(views):
        views = list(views)
        if any(
            t.untyped_storage().data_ptr() == dest.data_ptr() and t.shape[1] > n for t in views
        ):
            seen.append(dest[0, n, 0].item())
        original(views)

    monkeypatch.setattr(pool, "ensure", check)
    with closing(scheduler):
        first = scheduler.submit([1] * (n + 1), 6, lambda *_: None)
        assert started.wait(5)
        second = scheduler.submit([2], 2, lambda *_: None)
        ready.set()
        first.result(timeout=10)
        second.result(timeout=10)
    assert seen == [7]


def test_tool_return_after_idle_replay_restores_only_the_fed_prefix():
    batch = StatefulBatch()
    ready = Event()
    with closing(Scheduler(batch, {7}, sampling.GREEDY)) as scheduler:
        a = scheduler.submit([1, 4], 8, lambda *_: None, on_prefill=lambda: ready.wait(5))
        b = scheduler.submit([8, 9], 6, lambda *_: None)
        ready.set()
        assert a.result(timeout=5).tokens == [4, 5, 6]
        assert b.result(timeout=5).tokens == [9, 10, 11, 12, 13, 14]
        assert batch.cache[0, 0] != 1  # idle replay destroyed the original prefix
        resumed = scheduler.submit([1, 4, 4, 5, 6, 7, 3], 1, lambda *_: None).result(timeout=5)
        assert resumed.prompt_tokens == 2
        assert batch.prefills[-1] == (0, [7, 3])
        assert batch.cache[0, :7].tolist() == [1, 4, 4, 5, 6, 7, 3]
        # A length-limited reply's last emitted token has not been fed yet.
        resumed = scheduler.submit([8, 9, 9, 10, 11, 12, 13, 14, 1], 1, lambda *_: None).result(
            timeout=5
        )
        assert resumed.prompt_tokens == 2
        assert batch.prefills[-1] == (1, [14, 1])
        assert batch.cache[1, :9].tolist() == [8, 9, 9, 10, 11, 12, 13, 14, 1]


@pytest.mark.parametrize("serial_fallback", [False, True])
def test_solo_only_splits_short_prompts_after_a_repeated_prefix(serial_fallback):
    common = [2] * 1024
    cache = torch.empty(len(common) + 1, dtype=torch.long)
    solo = SimpleNamespace(model=SimpleNamespace(device=cache.device), cached=[])
    chunks = []

    def prefill(ids):
        start = len(solo.cached)
        assert cache[:start].tolist() == ids[:start]
        chunks.append(len(ids) - start)
        cache[start : len(ids)] = torch.tensor(ids[start:])
        solo.cached = ids

    def generate(ids, cap, sampling, on_token, *, on_prefill):
        prefill(ids)
        return Reply([ids[-1]], len(ids), 0.01, 0.01, True)

    solo.prefill = prefill
    solo.generate = generate
    with closing(
        Scheduler(
            None if serial_fallback else FakeBatch(),
            set(),
            sampling.GREEDY,
            solo=solo,
            solo_prefix=lambda n: (cache[:n],),
        )
    ) as scheduler:
        for last, expected in [(3, 1025), (4, 1025), (5, 1025 if serial_fallback else 1)]:
            reply = scheduler.submit(common + [last], 1, lambda *_: None).result(timeout=5)
            assert reply.prompt_tokens == expected
            assert cache.tolist() == common + [last]
    assert chunks == ([1025] * 3 if serial_fallback else [1025, 1024, 1, 1])


def test_two_families_keep_their_exact_forks_and_the_returning_parent(monkeypatch):
    monkeypatch.setattr("mega_decode.megakernel.scheduler.ADMISSION_CHUNK", 4)
    batch = StatefulBatch()
    common = [2] * 4
    first, second = common + [3] * 5, common + [4] * 7
    parent = first + [1]
    with closing(Scheduler(batch, set(), sampling.GREEDY)) as scheduler:

        def run(ids):
            reply = scheduler.submit(ids, 2, lambda *_: None).result(timeout=5)
            assert batch.cache[0, : len(ids)].tolist() == ids
            return reply

        reply = run(parent)
        # Learn each deeper fork on a real prefill, not by rewinding a later state.
        assert run(first + [5]).prompt_tokens == 6
        assert run(second + [6]).prompt_tokens == 8
        assert run(second + [7]).prompt_tokens == 8
        assert run(first + [8]).prompt_tokens == 1
        assert run(second + [9]).prompt_tokens == 1
        assert run(parent + reply.tokens + [10]).prompt_tokens == 2


def test_queued_siblings_reuse_the_branch_on_first_admission(monkeypatch):
    monkeypatch.setattr("mega_decode.megakernel.scheduler.ADMISSION_CHUNK", 4)
    batch = StatefulBatch()
    ready = Event()
    common = [3] * 11
    with closing(Scheduler(batch, set(), sampling.GREEDY)) as scheduler:
        parent = scheduler.submit([1], 12, lambda *_: None, on_prefill=lambda: ready.wait(5))
        siblings = [scheduler.submit(common + [i], 2, lambda *_: None) for i in range(4, 10)]
        ready.set()
        assert [call.result(timeout=5).prompt_tokens for call in siblings] == [12, 1, 1, 1, 1, 1]
        assert [call.result().tokens for call in siblings] == [[i, i + 1] for i in range(4, 10)]
        assert parent.result(timeout=5).tokens == list(range(1, 13))


@pytest.mark.parametrize("duplicate", [False, True])
def test_decode_handoff_shares_only_an_existing_admission_boundary(monkeypatch, duplicate):
    monkeypatch.setattr("mega_decode.megakernel.scheduler.ADMISSION_CHUNK", 4)
    batch = StatefulBatch()
    batch.decode_handoff = True
    batch.prefill_chunk = 2
    ready = Event()
    common = [3] * 11
    last = 4 if duplicate else 5
    with closing(Scheduler(batch, set(), sampling.GREEDY)) as scheduler:
        parent = scheduler.submit([1], 12, lambda *_: None, on_prefill=lambda: ready.wait(5))
        siblings = [scheduler.submit(common + [i], 2, lambda *_: None) for i in (4, last)]
        ready.set()
        replies = [call.result(timeout=5) for call in siblings]
        assert parent.result(timeout=5).tokens == list(range(1, 13))
    assert [r.prompt_tokens for r in replies] == [12, 2]
    assert [r.tokens for r in replies] == [[4, 5], [last, last + 1]]
    assert [len(ids) for _, ids in batch.prefills] == [1] + [2] * 7


def test_idle_handoff_does_not_split_a_restored_prompt_for_a_queued_peer(monkeypatch):
    monkeypatch.setattr("mega_decode.megakernel.scheduler.ADMISSION_CHUNK", 4)
    monkeypatch.setattr("mega_decode.megakernel.scheduler.CHECKPOINT", 8)
    batch = StatefulBatch()
    batch.decode_handoff = True
    with closing(Scheduler(batch, set(), sampling.GREEDY)) as scheduler:
        scheduler.histories.park([3] * 4, [torch.full((4,), 3)], shared=True)
        with scheduler._ready:
            calls = [scheduler.submit([3] * 10, 1, lambda *_: None) for _ in range(2)]
        assert [call.result(timeout=5).prompt_tokens for call in calls] == [6, 6]
    assert [len(ids) for _, ids in batch.prefills] == [6, 6]


def test_queued_group_shares_the_earlier_fork(monkeypatch):
    monkeypatch.setattr("mega_decode.megakernel.scheduler.ADMISSION_CHUNK", 4)
    batch = StatefulBatch()
    common = [3] * 11
    with closing(Scheduler(batch, set(), sampling.GREEDY)) as scheduler:
        with scheduler._ready:
            calls = [
                scheduler.submit(common + suffix, 2, lambda *_: None)
                for suffix in ([4, 7], [4, 8], [5, 9])
            ]
        replies = [call.result(timeout=5) for call in calls]
    assert [r.prompt_tokens for r in replies] == [13, 2, 2]
    assert [r.tokens for r in replies] == [[7, 8], [8, 9], [9, 10]]


def test_idle_pair_starts_together_without_solo_replay():
    batch = StatefulBatch()
    batch.output = torch.empty(2, 3)
    cache = torch.zeros(32, dtype=torch.long)
    solo = SimpleNamespace(model=SimpleNamespace(device=cache.device), cached=[])
    with closing(
        Scheduler(batch, set(), sampling.GREEDY, solo=solo, solo_prefix=lambda n: (cache[:n],))
    ) as scheduler:
        with scheduler._ready:
            first = scheduler.submit([3, 4], 3, lambda *_: None)
            second = scheduler.submit([5], 3, lambda *_: None)
        assert first.result(timeout=5).tokens == [4, 5, 6]
        assert second.result(timeout=5).tokens == [5, 6, 7]
    assert batch.replays[0] == [2, 1]


def test_idle_wave_waits_for_the_earliest_fork(monkeypatch):
    monkeypatch.setattr("mega_decode.megakernel.scheduler.ADMISSION_CHUNK", 4)
    monkeypatch.setattr("mega_decode.megakernel.scheduler.RENDER_GRACE_S", 5)
    batch = StatefulBatch()
    batch.output = torch.empty(2, 3)
    cache = torch.zeros(32, dtype=torch.long)
    solo = SimpleNamespace(model=SimpleNamespace(device=cache.device), cached=[])
    common = [3] * 11
    waiting = Event()
    with closing(
        Scheduler(batch, set(), sampling.GREEDY, solo=solo, solo_prefix=lambda n: (cache[:n],))
    ) as scheduler:
        wait = scheduler._ready.wait_for

        def signal_wait(predicate, timeout=None):
            if timeout is not None and not predicate():
                waiting.set()
            return wait(predicate, timeout)

        monkeypatch.setattr(scheduler._ready, "wait_for", signal_wait)
        with scheduler.rendering():
            with scheduler.rendering(), scheduler._ready:
                with scheduler.rendering():
                    first = scheduler.submit(common + [4, 7], 2, lambda *_: None)
                second = scheduler.submit(common + [4, 8], 4, lambda *_: None)
            assert waiting.wait(2)
            third = scheduler.submit(common + [5, 9], 2, lambda *_: None)
        replies = [call.result(timeout=2) for call in (first, second, third)]
    assert [r.prompt_tokens for r in replies] == [13, 2, 2]
    assert [r.tokens for r in replies] == [[7, 8], [8, 9, 10, 11], [9, 10]]


def test_lone_render_never_waits_for_a_future_request(monkeypatch):
    monkeypatch.setattr("mega_decode.megakernel.scheduler.ADMISSION_CHUNK", 4)
    monkeypatch.setattr("mega_decode.megakernel.scheduler.RENDER_GRACE_S", 10)
    cache = torch.zeros(32, dtype=torch.long)
    solo = SimpleNamespace(
        model=SimpleNamespace(device=cache.device),
        cached=[],
        generate=lambda *args, **kwargs: Reply([8], 5, 0, 0, False),
    )
    with (
        closing(
            Scheduler(
                StatefulBatch(),
                set(),
                sampling.GREEDY,
                solo=solo,
                solo_prefix=lambda n: (cache[:n],),
            )
        ) as scheduler,
        scheduler.rendering(),
    ):
        request = scheduler.submit([3] * 5, 1, lambda *_: None)
        assert request.result(timeout=2).tokens == [8]


@pytest.mark.parametrize("accepted_peer", [False, True])
def test_rejected_render_does_not_extend_the_wait_to_a_later_arrival(monkeypatch, accepted_peer):
    monkeypatch.setattr("mega_decode.megakernel.scheduler.ADMISSION_CHUNK", 4)
    monkeypatch.setattr("mega_decode.megakernel.scheduler.RENDER_GRACE_S", 10)
    cache = torch.zeros(32, dtype=torch.long)
    solo = SimpleNamespace(
        model=SimpleNamespace(device=cache.device),
        cached=[],
        generate=lambda *args, **kwargs: Reply([8], 5, 0, 0, False),
    )
    with (
        closing(
            Scheduler(
                StatefulBatch(),
                set(),
                sampling.GREEDY,
                solo=solo,
                solo_prefix=lambda n: (cache[:n],),
            )
        ) as scheduler,
        ExitStack() as later,
    ):
        with scheduler._ready, scheduler.rendering():
            with scheduler.rendering() if accepted_peer else nullcontext():
                with scheduler.rendering():
                    # Keep the first slot live until the peer can join the batch.
                    request = scheduler.submit([3] * 5, 2, lambda *_: None)
                if accepted_peer:
                    peer = scheduler.submit([4], 1, lambda *_: None)
            later.enter_context(scheduler.rendering())
        if accepted_peer:
            assert request.result(timeout=2).tokens == [3, 4]
            assert peer.result(timeout=2).tokens == [4]
        else:
            assert request.result(timeout=2).tokens == [8]


def test_history_survives_more_than_two_waves_when_memory_allows():
    batch = StatefulBatch()
    with closing(Scheduler(batch, set(), sampling.GREEDY)) as scheduler:

        def ask(ids):
            return scheduler.submit(ids, 2, lambda *_: None).result(timeout=5)

        for root in range(1, 13):
            assert ask([root, 4]).tokens == [4, 5]
        reply = ask([1, 4, 4, 5, 7])
    assert reply.prompt_tokens == 2
    assert reply.tokens == [7, 8]


def test_short_prompt_forks_keep_independent_suffixes():
    batch = StatefulBatch()
    batch.cache = torch.full((2, 1100), -1)
    common = [2] * 1024
    with closing(Scheduler(batch, set(), sampling.GREEDY)) as scheduler:
        for last, expected in [(3, 1025), (4, 1), (5, 1)]:
            reply = scheduler.submit(common + [last], 1, lambda *_: None).result(timeout=5)
            assert reply.prompt_tokens == expected
            assert reply.tokens == [last]
            assert batch.cache[0, :1025].tolist() == common + [last]


@pytest.mark.parametrize("decode_handoff", [False, True])
def test_live_tail_preserves_anchor_and_callbacks(decode_handoff):
    batch = StatefulBatch()
    batch.decode_handoff = decode_handoff
    batch.output = torch.empty(2, 3)
    started, ready = Event(), Event()
    cache = torch.zeros(32, dtype=torch.long)
    solo = SimpleNamespace(model=SimpleNamespace(device=cache.device), cached=[])
    calls = []

    def generate(ids, cap, sampling, on_token, *, on_prefill):
        calls.append(ids)
        if len(calls) == 1:
            started.set()
            assert ready.wait(5)
            cache[0] = ids[0]
            assert on_prefill()
            assert not on_token([2], 0.01)
            return Reply([2], 1, 0.01, 0.01, False)
        assert on_prefill is None
        assert solo.cached == ids[:-1] == cache[: len(ids) - 1].tolist()
        assert cap == 20 - (len(ids) - 1)
        assert on_token([8], 0.005)
        assert on_token([8, 9], 0.01)
        return Reply([8, 9], 1, 0.01, 0.01, True)

    solo.generate = generate
    seen = []
    starts = []
    with closing(
        Scheduler(batch, set(), sampling.GREEDY, solo=solo, solo_prefix=lambda n: (cache[:n],))
    ) as scheduler:
        first = scheduler.submit(
            [1], 20, lambda tokens, _: seen.append(tokens[:]), on_prefill=lambda: starts.append(1)
        )
        assert started.wait(5)
        second = scheduler.submit([6], 2, lambda *_: None)
        ready.set()
        reply = first.result(timeout=5)
        assert second.result(timeout=5).tokens == [6, 7]
    if decode_handoff:
        assert len(calls) == 1 and reply.tokens == list(range(2, 22))
        return
    assert len(calls) == 2 and starts == [1]
    assert reply.tokens == seen[-1] == seen[-2] + [9] == seen[-3] + [8, 9]
    assert reply.stopped and reply.prompt_tokens == 1


def test_prefix_selection_requires_the_whole_state_and_a_nonempty_suffix():
    histories = Histories(torch.device("cpu"))
    target, draft = torch.arange(4), torch.arange(4) + 10

    def views(n):
        return target[:n], draft[:n]

    histories.park([1, 2], views(2))
    histories.park([1, 2, 3], (target[:3],))  # target-only promotion
    target.fill_(-1)
    draft.fill_(-1)
    assert not histories.resume([1, 2], views)
    assert not histories.resume([1, 3, 4], views)
    assert histories.resume([1, 2, 3, 4], views) == [1, 2]
    assert target.tolist() == [0, 1, -1, -1]
    assert draft.tolist() == [10, 11, -1, -1]
    assert not histories.resume([1, 2, 3, 4], views)
    assert histories.resume([1, 2, 3, 4], lambda n: (target[:n],)) == [1, 2, 3]
    assert target.tolist() == [0, 1, 2, -1]


@pytest.mark.parametrize("handoff", [False, True])
def test_restore_oom_can_release_last_inspected_history_before_retry(handoff):
    histories = Histories(torch.device("cpu"))
    cache = torch.arange(3)
    histories.park([2], (cache[:1],))
    evicted = ref(histories.saved[0].state[0])
    histories.park([1], (cache[:1],))
    attempts = []

    def ensure(views):
        attempts.append(evicted() is None)
        if not attempts[-1]:
            raise torch.OutOfMemoryError

    histories.dynamic = SimpleNamespace(ensure=ensure, move=lambda pairs: pairs)
    if handoff:
        dest = torch.full_like(cache, -1)
        transfer((cache,), (dest,), histories)
        assert torch.equal(dest, cache)
    else:
        assert histories.resume([1, 3], lambda n: (cache[:n],)) == [1]
    assert attempts == [False, True]


def test_solo_switch_and_eviction_never_alias_live_rows():
    histories = Histories(torch.device("cpu"))
    cache = torch.arange(5)
    histories.budget = cache.nbytes

    def views(n):
        return (cache[:n],)

    histories.park([1, 2], views(2))
    cache.fill_(8)
    assert histories.resume([1, 2, 3], views, [8, 8, 8]) == [1, 2]
    assert cache.tolist() == [0, 1, 8, 8, 8]
    cache.fill_(6)
    histories.park([6, 6], views(2))
    histories.park([7, 7], views(2))
    assert not histories.resume([8, 8, 8, 8], views)
    assert histories.resume([6, 6, 6], views) == [6, 6]
    assert cache[:2].tolist() == [6, 6]


def test_sampling_stream_stop_and_idle_rows(monkeypatch):
    batch = FakeBatch()
    streamed = []
    # Force a draw different from the prefill argmax. Subsequent draws belong to advance().
    monkeypatch.setattr(sampling, "categorical", lambda weights: torch.tensor(7))
    with closing(Scheduler(batch, {10}, sampling.Sampling(0.7))) as scheduler:
        reply = scheduler.submit(
            [2, 3], 8, lambda out, elapsed: streamed.append((out[:], elapsed))
        ).result(timeout=5)
    assert reply.tokens == [7, 8, 9] and reply.stopped
    assert reply.prompt_tokens == 2 and reply.prefill_s >= 0
    assert streamed[0][0] == [7] and streamed[-1][0] == reply.tokens
    for tokens, elapsed in streamed:
        assert tokens == reply.tokens[: len(tokens)] and 0 <= elapsed <= reply.decode_s
    assert [sorted(row) for row in batch.replays] == [[0, 2], [0, 3], [0, 4]]


def test_admission_uses_the_promoted_verifier_width():
    pair, wide = FakeBatch(), FakeBatch(4)
    pair.wider = wide
    pair.tokens, pair.positions = wide.tokens[:2], wide.positions[:2]
    pair.output, wide.output = torch.empty(2, 5), torch.empty(4, 3)
    for slot in pair.slots + wide.slots:
        slot.max_len = 10
    ready = Event()

    def generate(ids, cap, sampling, on_token, *, on_prefill):
        assert ready.wait(5)
        assert ids == [1], "a wide request was unnecessarily queued for solo"
        on_token([1], 0.1)
        return Reply([1], 1, 0.01, 0.1, False)

    solo = SimpleNamespace(model=SimpleNamespace(device=pair.tokens.device), generate=generate)
    with closing(Scheduler(pair, set(), sampling.GREEDY, solo=solo)) as scheduler:
        calls = [
            scheduler.submit([i], cap, lambda *_: None) for i, cap in enumerate((7, 7, 9, 9), 1)
        ]
        ready.set()
        assert [len(c.result(timeout=5).tokens) for c in calls] == [7, 7, 9, 9]
    assert wide.prefills == [(2, [3]), (3, [4])]


def test_disconnect_frees_one_slot_while_another_keeps_decoding():
    batch = FakeBatch()
    started, finish = Event(), Event()
    with closing(Scheduler(batch, set(), sampling.GREEDY)) as scheduler:
        long = scheduler.submit(
            [1, 2],
            10_000,
            lambda *_: not finish.is_set(),
            on_prefill=started.set,
        )
        try:
            assert started.wait(5)
            cut = scheduler.submit([5], 8, lambda out, _: len(out) < 2).result(timeout=5)
            replacement = scheduler.submit([5, 6, 7], 3, lambda *_: None).result(timeout=5)
        finally:
            finish.set()
        reply = long.result(timeout=5)

    assert cut.tokens == [5, 6] and not cut.stopped
    assert replacement.tokens == [7, 8, 9] and not replacement.stopped
    assert replacement.prompt_tokens == 3
    assert reply.tokens == list(range(2, 2 + len(reply.tokens)))
    (a, _), (b, _), (c, ids) = batch.prefills
    assert a != b == c and ids == [5, 6, 7]
    assert [row[a] for row in batch.replays] == list(range(2, len(reply.tokens) + 1))
    assert [row[b] for row in batch.replays if row[b]] == [1, 3, 4]
    assert len(batch.owners) == 1 and current_thread() not in batch.owners


@pytest.mark.parametrize("promote", [False, True])
def test_fifth_request_refills_first_finished_slot_while_three_keep_decoding(promote):
    batch = FakeBatch(width=4)
    if promote:
        pair = FakeBatch()
        pair.wider = batch
        pair.tokens = batch.tokens[:2]
        pair.positions = batch.positions[:2]
        pair.prefills = batch.prefills
        pair.replays = batch.replays
    ready = Event()
    with closing(Scheduler(pair if promote else batch, set(), sampling.GREEDY)) as scheduler:
        caps = [8, 5, 8, 8, 3]
        calls = [
            scheduler.submit([i], cap, lambda *_: None, on_prefill=lambda: ready.wait(5))
            for i, cap in enumerate(caps, 1)
        ]
        ready.set()
        *replies, fifth = [call.result(timeout=5) for call in calls]

    assert fifth.tokens == [5, 6, 7]
    for i, reply in enumerate(replies, 1):
        assert reply.tokens == list(range(i, i + caps[i - 1]))
    assert [len(row) for row in batch.replays[:3]] == ([2, 2, 4] if promote else [4, 4, 4])
    slot, _ = batch.prefills[1]
    assert batch.prefills[4] == (slot, [5])
    assert [row[slot] for row in batch.replays[1:6]] == [1, 2, 3, 4, 1]
    assert sorted(batch.replays[5]) == [1, 3, 4, 6]


@pytest.mark.parametrize("disconnect", [False, True])
def test_waiter_does_not_repeatedly_interrupt_solo_decode(disconnect):
    batch = FakeBatch()
    ready, closed = Event(), Event()
    for slot in batch.slots:
        slot.max_len = 4

    def generate(ids, cap, sampling, on_token, *, on_prefill):
        assert ready.wait(5)
        for n in range(1, cap + 1):
            if not on_token([1] * n, 0.1):
                break
        return Reply([1] * n, len(ids), 0.1, 0.1, False)

    solo = SimpleNamespace(model=SimpleNamespace(device=batch.tokens.device), generate=generate)
    with closing(Scheduler(batch, set(), sampling.GREEDY, solo=solo)) as scheduler:
        first = scheduler.submit([1], 5, lambda *_: None)
        second = scheduler.submit([2], 3, lambda *_: None, disconnected=closed)
        if disconnect:
            closed.set()
        else:
            third = scheduler.submit([3], 2, lambda *_: None)
        ready.set()
    assert first.result().tokens == [1] * 5
    if disconnect:
        assert second.result().tokens == []
    else:
        # The smaller second and third requests can share the arena.
        assert second.result().tokens == [1, 1, 2]
        assert third.result().tokens == [3, 4]


def test_disconnect_between_prompt_chunks_skips_remaining_prefill():
    closed, ready = Event(), Event()

    class Chunked(FakeBatch):
        prefill_chunk = 2

        def prefill(self, index, ids, start=0):
            if index == 1:
                closed.set()
            return super().prefill(index, ids, start)

    batch = Chunked()
    with closing(Scheduler(batch, set(), sampling.GREEDY)) as scheduler:
        first = scheduler.submit([1], 5, lambda *_: None, on_prefill=lambda: ready.wait(5))
        second = scheduler.submit([2, 3, 4, 5, 6], 2, lambda *_: None, disconnected=closed)
        ready.set()
    assert first.result().tokens == [1, 2, 3, 4, 5]
    assert second.result().tokens == []
    assert batch.prefills == [(0, [1]), (1, [2, 3])]


def test_long_admission_yields_to_decode_at_chunk_boundaries():
    # The fixed graph also advances the incoming row. The next prefill must
    # overwrite this disposable suffix, not skip it or restart at position zero.
    events = []
    ready = Event()

    class Chunked(FakeBatch):
        prefill_chunk = 3

        def prefill(self, index, ids, start=0):
            events.append((index, start, ids))
            return super().prefill(index, ids)

        def advance(self):
            events.append(self.positions.tolist())
            super().advance()

    with closing(Scheduler(Chunked(), set(), sampling.GREEDY)) as scheduler:
        first = scheduler.submit([1], 5, lambda *_: None, on_prefill=lambda: ready.wait(5))
        incoming = scheduler.submit([8, 7, 6, 5, 4, 3, 2], 2, lambda *_: None)
        ready.set()
    assert first.result().tokens == [1, 2, 3, 4, 5]
    other = incoming.result()
    assert other.tokens == [2, 3]
    assert events == [
        (0, 0, [1]),
        [1, 0],
        (1, 0, [8, 7, 6]),
        [2, 3],
        (1, 3, [5, 4, 3]),
        [3, 6],
        (1, 6, [2]),
        [4, 7],
    ]


def test_speculative_readout_stops_at_first_stop_cap_or_disconnect():
    class Verified(FakeBatch):
        def readout(self):
            return [[5, 6, 7], [11]]

    with closing(Scheduler(Verified(), {6}, sampling.GREEDY)) as scheduler:
        stopped = scheduler.submit([1], 6, lambda *_: None).result(timeout=5)
        limited = scheduler.submit([1], 2, lambda *_: None).result(timeout=5)
        cut = scheduler.submit([1], 6, lambda ids, _: len(ids) < 2).result(timeout=5)
    assert stopped.stopped and stopped.tokens == [1, 5]
    assert not limited.stopped and limited.tokens == [1, 5]
    assert not cut.stopped and cut.tokens == [1, 5]


def test_prefill_disconnect_and_first_token_stop_need_no_replay():
    batch = FakeBatch()
    with closing(Scheduler(batch, {8}, sampling.GREEDY)) as scheduler:
        cut = scheduler.submit(
            [1], 5, lambda *_: pytest.fail("streamed after disconnect"), on_prefill=lambda: False
        ).result(timeout=5)
        stopped = scheduler.submit([8], 5, lambda *_: None).result(timeout=5)
    assert cut.tokens == [] and not cut.stopped and cut.decode_s == 0
    assert stopped.tokens == [] and stopped.stopped
    assert not batch.replays


def test_callback_failure_does_not_poison_the_batch():
    def fail(out, elapsed):
        if len(out) == 2:
            raise ValueError("parser failed")

    with closing(Scheduler(FakeBatch(), set(), sampling.GREEDY)) as scheduler:
        with pytest.raises(ValueError, match="parser failed"):
            scheduler.submit([1], 4, fail).result(timeout=5)
        assert scheduler.submit([2], 1, lambda *_: None).result(timeout=5).tokens == [2]


@pytest.mark.parametrize("phase", ["prefill", "replay"])
def test_batch_failure_wakes_callers_and_closes_admission(phase):
    class BrokenBatch(FakeBatch):
        def prefill(self, index, ids, start=0):
            if phase == "prefill":
                raise RuntimeError("batch failed")
            return super().prefill(index, ids)

        def advance(self):
            if all(self.positions.tolist()):
                raise RuntimeError("batch failed")
            super().advance()

    start = Barrier(4)

    def generate():
        start.wait(timeout=5)
        return scheduler.submit([1], 10_000, lambda *_: None).result(timeout=5)

    with (
        closing(Scheduler(BrokenBatch(), set(), sampling.GREEDY)) as scheduler,
        ThreadPoolExecutor(4) as pool,
    ):
        calls = [pool.submit(generate) for _ in range(4)]
        errors = [call.exception(timeout=5) for call in calls]
        # A racing caller either joined the failed batch/queue or saw admission close.
        assert all(isinstance(error, RuntimeError) for error in errors)
        active = 1 if phase == "prefill" else 2
        assert sum(str(error) == "batch failed" for error in errors) >= active
        with pytest.raises(RuntimeError, match="closed"):
            scheduler.submit([1], 1, lambda *_: None).result(timeout=5)


def test_close_drains_accepted_work_and_rejects_new_calls():
    started = Event()
    with closing(Scheduler(FakeBatch(), set(), sampling.GREEDY)) as scheduler:
        call = scheduler.submit([1], 20, lambda *_: None, on_prefill=started.set)
        assert started.wait(5)
    assert call.result(timeout=5).tokens == list(range(1, 21))
    with pytest.raises(RuntimeError, match="closed"):
        scheduler.submit([1], 1, lambda *_: None).result(timeout=5)


@pytest.mark.parametrize("case", ["overlap", "oom", "oversized active", "oversized queued"])
def test_auto_handoff_preserves_stream_and_returns_to_solo(case):
    batch = FakeBatch()
    solo_calls = []
    streamed = []

    if case.startswith("oversized"):
        for slot in batch.slots:
            slot.max_len = 5 if case == "oversized active" else 6

    def generate(ids, cap, sampling, on_token, *, on_prefill):
        solo_calls.append(ids)
        if ids == [1]:
            assert queued.wait(5)
        out = [ids[0], ids[0] + 1]
        if on_token(out, 0.1) is not False:
            out.extend(range(out[-1] + 1, ids[0] + cap))
            on_token(out, 0.2)
        return Reply(out, len(ids), 0.01, 0.2, False)

    solo = SimpleNamespace(model=SimpleNamespace(device=batch.tokens.device), generate=generate)
    queued = Event()
    with closing(
        Scheduler(None if case == "oom" else batch, set(), sampling.GREEDY, solo=solo)
    ) as scheduler:
        assert scheduler.submit([3], 3, lambda *_: None).result(timeout=5).tokens == [3, 4, 5]
        first = scheduler.submit([1], 5, lambda out, _: streamed.append(out[:]))
        cap = 7 if case == "oversized queued" else 3
        second = scheduler.submit([6], cap, lambda *_: None)
        queued.set()
        assert second.result(timeout=5).tokens == list(range(6, 6 + cap))
        reply = first.result(timeout=5)
        assert scheduler.submit([9], 3, lambda *_: None).result(timeout=5).tokens == [9, 10, 11]
    serial = case != "overlap"
    if not serial:
        assert not solo.cached
    assert reply.tokens == ([1, 2, 3, 4, 5] if serial else [1, 2, 2, 3, 4])
    assert all(out == reply.tokens[: len(out)] for out in streamed)
    assert solo_calls == ([[3], [1], [6], [9]] if serial else [[3], [1], [9]])
    assert batch.prefills == ([] if serial else [(0, [1, 1, 2]), (1, [6])])
    if not serial:
        assert batch.replays[0] == [3, 1]


@pytest.mark.parametrize(
    "capacity, handoff", [(6, None), (7, None), (8, "prefill"), (8, "decode")]
)
def test_handoff_reserves_the_last_verifier_block(capacity, handoff):
    """A four-row graph may run with only one token left. The final two rows need slack."""
    started, ready = Event(), Event()

    class Verified(FakeBatch):
        output = torch.empty(2, 5, dtype=torch.long)  # [count, token, token, token, token]

        def session_tensors(self, index, length):
            yield self.cache[index, :length]

    def generate(ids, cap, sampling, on_token, *, on_prefill):
        started.set()
        assert ready.wait(5)
        out = [3, 4]
        if on_token(out, 0.1) is not False:
            out.extend([5] * (cap - len(out)))
        return Reply(out, len(ids), 0.01, 0.2, False)

    batch = Verified()
    batch.decode_handoff = handoff == "decode"
    batch.cache = torch.zeros(2, capacity, dtype=torch.long)
    for slot in batch.slots:
        slot.max_len = capacity
    solo = SimpleNamespace(model=SimpleNamespace(device=batch.tokens.device), generate=generate)
    solo.cached = []
    source = torch.tensor([1, 3])
    with closing(
        Scheduler(batch, set(), sampling.GREEDY, solo=solo, solo_prefix=lambda n: (source[:n],))
    ) as scheduler:
        first = scheduler.submit([1], 5, lambda *_: None)
        assert started.wait(5)
        second = scheduler.submit([6], 3, lambda *_: None)
        ready.set()
        assert len(first.result(timeout=5).tokens) == 5
        assert len(second.result(timeout=5).tokens) == 3
    if handoff == "decode":
        assert first.result().tokens == [3, 4, 5, 6, 7]
        assert batch.replays[0] == [2, 0]  # Feed 4 after [1, 3], with the other slot idle.
        assert batch.prefills == [(1, [6])]
    else:
        assert batch.prefills == ([(0, [4]), (1, [6])] if handoff else [])
    if handoff:
        assert torch.equal(batch.cache[0, :2], source)


@pytest.mark.parametrize(
    "decode_handoff, stopped, expected",
    [(True, False, [3, 4, 5]), (True, True, [3, 4]), (False, False, [3, 4, 4])],
    ids=["decode-cap", "decode-stop", "prefill-cap"],
)
def test_handoff_finishes_before_admitting_the_peer(decode_handoff, stopped, expected):
    batch = StatefulBatch()
    batch.decode_handoff = decode_handoff
    source = torch.tensor([1, 3])
    streamed = []

    def generate(ids, cap, sampling, on_token, *, on_prefill):
        nonlocal peer
        if ids == [6]:
            return Reply([6], 1, 0.01, 0.1, False)
        peer = scheduler.submit([6], 1, lambda *_: None)
        out = [3, 4]
        assert on_token(out, 0.1) is False
        return Reply(out, 1, 0.01, 0.1, False)

    peer = None
    solo = SimpleNamespace(
        model=SimpleNamespace(device=batch.tokens.device), generate=generate, cached=[]
    )
    with closing(
        Scheduler(
            batch,
            {5} if stopped else set(),
            sampling.GREEDY,
            solo=solo,
            solo_prefix=lambda n: (source[:n],),
        )
    ) as scheduler:
        first = scheduler.submit([1], 5 if stopped else 3, lambda out, _: streamed.append(out[:]))
        reply = first.result(timeout=5)
        assert peer.result(timeout=5).tokens == [6]
    assert reply.stopped is stopped
    assert reply.tokens == expected
    assert streamed == [[3, 4], reply.tokens]
    assert batch.cache[0, :3].tolist() == [1, 3, 4]
    # Slot zero was freed, so the peer ran solo.
    assert batch.replays == ([[2, 0]] if decode_handoff else [])
    assert batch.prefills == ([] if decode_handoff else [(0, [4])])


@pytest.mark.parametrize("phase", ["prefill", "decode", "disconnect"])
def test_interrupted_solo_does_not_reuse_abandoned_state_or_close_admission(phase):
    def generate(ids, cap, sampling, on_token, *, on_prefill):
        solo.cached = ids[:]
        if on_prefill is None or on_prefill() is not False:
            solo.cached.append(9)
            on_token([9], 0.1)
        return Reply([9], len(ids), 0.01, 0.1, False)

    def fail(*args):
        raise ValueError("client left")

    solo = SimpleNamespace(model=SimpleNamespace(device=torch.device("cpu")), generate=generate)
    with closing(Scheduler(None, set(), sampling.GREEDY, solo=solo)) as scheduler:
        if phase == "disconnect":
            scheduler.submit([2], 3, lambda *_: False).result(timeout=5)
        else:
            with pytest.raises(ValueError, match="client left"):
                scheduler.submit(
                    [2], 3, fail, on_prefill=fail if phase == "prefill" else None
                ).result(timeout=5)
        assert not solo.cached
        assert scheduler.submit([7], 1, lambda *_: None).result(timeout=5).tokens == [9]
        assert solo.cached == [7, 9]


def test_replacement_prefills_at_the_width_of_the_survivor_and_new_turn():
    class Batch(FakeBatch):
        live_tensors = FakeBatch.session_tensors

    pair, wide = Batch(), Batch(4)
    pair.wider = wide
    pair.tokens, pair.positions = wide.tokens[:2], wide.positions[:2]
    pair.prefill_chunk = wide.prefill_chunk = 2
    ready = Event()
    with closing(Scheduler(pair, set(), sampling.GREEDY, solo_prefix=lambda _: ())) as scheduler:
        calls = [
            scheduler.submit([i], cap, lambda *_: None, on_prefill=lambda: ready.wait(5))
            for i, cap in enumerate([5, 4, 3, 8], 1)
        ]
        replacement = scheduler.submit([5, 6, 7], 2, lambda *_: None)
        ready.set()
        assert replacement.result(timeout=5).tokens == [7, 8]
        assert calls[-1].result(timeout=5).tokens == list(range(4, 12))
    assert [ids for _, ids in pair.prefills[-2:]] == [[5, 6], [7]]


def test_shrink_moves_live_state_without_reactivating_a_draft():
    class Batch(FakeBatch):
        def live_tensors(self, index, length):
            return (state[index],)

    pair, triple, wide = map(Batch, (2, 3, 4))
    pair.wider, triple.wider = triple, wide
    state = torch.arange(4).view(4, 1)
    for batch in (pair, triple):
        batch.tokens = wide.tokens[: len(batch.slots)]
        batch.positions = wide.positions[: len(batch.slots)]
    wide.tokens.copy_(torch.arange(10, 14))
    wide.positions.copy_(torch.arange(20, 24))
    with closing(Scheduler(pair, set(), sampling.GREEDY)) as scheduler:
        requests = [
            SimpleNamespace(
                ids=[i], tokens=[i], cache=RequestCache(scheduler.histories, None, wide, i)
            )
            for i in range(4)
        ]
        slots = [None, *requests[1:]]
        assert scheduler._shrink(wide, slots, [1, 2, 3], None) == (triple, None)
        assert slots == [requests[3], requests[1], requests[2]]
        slots[1] = None
        pair.output = torch.empty(2, 3)
        assert scheduler._shrink(triple, slots, [0, 2], None) == (triple, None)
        pair.output = None
        assert scheduler._shrink(triple, slots, [0, 2], None) == (pair, None)
        assert slots == [requests[3], requests[2]]
        assert state[:2, 0].tolist() == [3, 2]
        assert pair.tokens.tolist() == [13, 12]
        assert pair.positions.tolist() == [23, 22]


def encoding(log: list, *pieces, fail: Exception | None = None):
    """Encoders that log the suffix they are asked about, then each piece as it runs."""

    def run(piece):
        log.append(piece)
        if fail:
            raise fail

    def encoders(suffix):
        log.append(suffix)
        return [partial(run, piece) for piece in pieces]

    return encoders


def test_streams_decode_between_images_and_the_anchor_is_a_vocabulary_token():
    """A chunk can end inside an image, whose rows have negative IDs."""
    log = []
    ready = Event()

    class Chunked(FakeBatch):
        prefill_chunk = 3

        def prefill(self, index, ids, start=0):
            log.append((start, ids))
            return super().prefill(index, ids)

        def advance(self):
            assert min(self.tokens) >= 0
            log.append(self.positions.tolist())
            super().advance()

    prompt = [8, -1, -2, -3, -4, 6]
    with closing(Scheduler(Chunked(), set(), sampling.GREEDY)) as scheduler:
        first = scheduler.submit([1], 6, lambda *_: None, on_prefill=lambda: ready.wait(5))
        encoders = encoding(log, "a", "b")
        second = scheduler.submit(prompt, 1, lambda *_: None, encoders=encoders)
        ready.set()
    assert first.result().tokens == [1, 2, 3, 4, 5, 6] and second.result().tokens == [6]
    assert log[:10] == [
        (0, [1]),
        [1, 0],
        prompt,
        [2, 0],
        "a",
        [3, 0],
        "b",
        (0, [8, -1, -2]),
        [4, 3],
        (3, [-3, -4, 6]),
    ]


@pytest.mark.parametrize("solo", [False, True])
@pytest.mark.parametrize(
    "error, message",
    [
        (ValueError("bad"), "could not encode an image: bad"),
        (torch.OutOfMemoryError("CUDA"), "not enough free GPU memory"),
    ],
)
def test_a_failed_image_ends_only_its_own_request(solo, error, message):
    batch = None if solo else FakeBatch()
    prefills = []

    def generate(ids, cap, policy, on_token, *, on_prefill):
        prefills.append(ids)
        on_token([4], 0.1)
        return Reply([4], len(ids), 0.1, 0.1, True)

    chat = SimpleNamespace(
        model=SimpleNamespace(device=torch.device("cpu")), cached=[], generate=generate
    )
    with closing(
        Scheduler(batch, set(), sampling.GREEDY, solo=chat if solo else None)
    ) as scheduler:
        bad = scheduler.submit([1, 2], 3, lambda *_: None, encoders=encoding([], 0, fail=error))
        assert message in bad.result(timeout=5).error
        assert scheduler.submit([4], 1, lambda *_: None).result(timeout=5).tokens == [4]
    assert ([ids for _, ids in batch.prefills] if batch else prefills) == [[4]]


def test_a_client_that_leaves_stops_the_remaining_images():
    log, gone = [], Event()
    batch = FakeBatch()

    def encoders(suffix):
        return [lambda: (log.append("a"), gone.set()), lambda: log.append("b")]

    with closing(Scheduler(batch, set(), sampling.GREEDY)) as scheduler:
        cut = scheduler.submit([1], 3, lambda *_: None, disconnected=gone, encoders=encoders)
        assert cut.result(timeout=5).tokens == []
    assert log == ["a"] and not batch.prefills


def test_an_image_that_does_not_fit_releases_saved_histories():
    batch = StatefulBatch()
    attempts = []

    def encode():
        attempts.append(len(scheduler.histories.saved))
        if attempts[-1]:
            raise torch.OutOfMemoryError

    with closing(Scheduler(batch, set(), sampling.GREEDY)) as scheduler:
        for prompt in ([1, 2], [3, 4]):
            scheduler.submit(prompt, 2, lambda *_: None).result(timeout=5)
        reply = scheduler.submit([5, 6], 1, lambda *_: None, encoders=lambda _: [encode])
        assert reply.result(timeout=5).tokens == [6]
    assert attempts == [2, 1, 0]


@pytest.mark.parametrize("same", [True, False])
def test_an_image_resumes_only_under_its_own_ids(same):
    batch = StatefulBatch()
    log = []
    first = [1, -1, -2, -3, 7]
    with closing(Scheduler(batch, set(), sampling.GREEDY)) as scheduler:
        out = scheduler.submit(first, 3, lambda *_: None).result(timeout=5).tokens
        scheduler.submit([20], 1, lambda *_: None).result(timeout=5)  # another conversation
        image = first[1:4] if same else [-9, -10, -11]
        prompt = [1, *image, 7, *out, 5]
        reply = scheduler.submit(prompt, 1, lambda *_: None, encoders=encoding(log))
        cached = len(prompt) - reply.result(timeout=5).prompt_tokens
    assert cached == (len(first) + 2 if same else 0)
    assert log == [prompt[cached:]]  # nothing cached is encoded again
    index = batch.prefills[-1][0]
    assert batch.cache[index, : len(prompt)].tolist() == prompt

"""Exercise the continuous batch scheduler with a CPU graph that advances every row."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier, Event, current_thread
from types import SimpleNamespace

import pytest
import torch

from mega_decode.megakernel import sampling
from mega_decode.megakernel.chat import Reply
from mega_decode.megakernel.scheduler import Scheduler


class FakeBatch:
    """Greedy replies count up from the last prompt ID. Idle positions start stale."""

    prefill_chunk = None
    wider = None
    output = None

    def __init__(self, width=2):
        self.tokens = torch.zeros(width, dtype=torch.long)
        self.positions = torch.full((width,), 99, dtype=torch.int32)
        self.slots = [SimpleNamespace(max_len=65536) for _ in range(width)]
        self.owners = set()
        self.prefills = []
        self.replays = []

    def import_solo(self, index, length):
        return 0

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
    with closing(Scheduler(lambda _: pair, set(), sampling.GREEDY, solo=solo)) as scheduler:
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
    attempts = []

    def build(needed):
        attempts.append(needed)
        return batch if needed <= 4 else None

    def generate(ids, cap, sampling, on_token, *, on_prefill):
        assert ready.wait(5)
        for n in range(1, cap + 1):
            if not on_token([1] * n, 0.1):
                break
        return Reply([1] * n, len(ids), 0.1, 0.1, False)

    solo = SimpleNamespace(model=SimpleNamespace(device=batch.tokens.device), generate=generate)
    with closing(Scheduler(build, set(), sampling.GREEDY, solo=solo)) as scheduler:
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
        assert not attempts
    else:
        # The smaller second and third requests can share the arena.
        assert attempts == [6, 4]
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
    builds = []
    solo_calls = []
    streamed = []

    def build(needed):
        assert needed == (8 if case == "oversized queued" else 6)
        builds.append(True)
        if case == "oom":
            raise torch.OutOfMemoryError()
        if case.startswith("oversized"):
            for slot in batch.slots:
                slot.max_len = 5 if case == "oversized active" else 6
        return batch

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
    with closing(Scheduler(build, set(), sampling.GREEDY, solo=solo)) as scheduler:
        assert scheduler.submit([3], 3, lambda *_: None).result(timeout=5).tokens == [3, 4, 5]
        assert not builds
        first = scheduler.submit([1], 5, lambda out, _: streamed.append(out[:]))
        cap = 7 if case == "oversized queued" else 3
        second = scheduler.submit([6], cap, lambda *_: None)
        queued.set()
        assert second.result(timeout=5).tokens == list(range(6, 6 + cap))
        reply = first.result(timeout=5)
        assert scheduler.submit([9], 3, lambda *_: None).result(timeout=5).tokens == [9, 10, 11]
    assert builds == [True]
    serial = case != "overlap"
    if not serial:
        assert not solo.cached
    assert reply.tokens == ([1, 2, 3, 4, 5] if serial else [1, 2, 2, 3, 4])
    assert all(out == reply.tokens[: len(out)] for out in streamed)
    assert solo_calls == ([[3], [1], [6], [9]] if serial else [[3], [1], [9]])
    assert batch.prefills == ([] if serial else [(0, [1, 1, 2]), (1, [6])])
    if not serial:
        assert batch.replays[0] == [3, 1]


@pytest.mark.parametrize("capacity, handoff", [(6, False), (7, False), (8, True)])
def test_handoff_reserves_the_last_verifier_block(capacity, handoff):
    """A four-row graph may run with only one token left. The final two rows need slack."""
    ready = Event()

    class Verified(FakeBatch):
        output = torch.empty(2, 5, dtype=torch.long)  # [count, token, token, token, token]

        def import_solo(self, index, length):
            assert index == 0 and length == 2
            return length

    def generate(ids, cap, sampling, on_token, *, on_prefill):
        assert ready.wait(5)
        out = [3, 4]
        if on_token(out, 0.1) is not False:
            out.extend([5] * (cap - len(out)))
        return Reply(out, len(ids), 0.01, 0.2, False)

    batch = Verified()
    for slot in batch.slots:
        slot.max_len = capacity
    solo = SimpleNamespace(model=SimpleNamespace(device=batch.tokens.device), generate=generate)
    with closing(Scheduler(lambda _: batch, set(), sampling.GREEDY, solo=solo)) as scheduler:
        first = scheduler.submit([1], 5, lambda *_: None)
        second = scheduler.submit([6], 3, lambda *_: None)
        ready.set()
        assert len(first.result(timeout=5).tokens) == 5
        assert len(second.result(timeout=5).tokens) == 3
    assert batch.prefills == ([(0, [4]), (1, [6])] if handoff else [])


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
    with closing(Scheduler(lambda _: None, set(), sampling.GREEDY, solo=solo)) as scheduler:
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

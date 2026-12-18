"""Continuous batching for a fixed-width decode graph, with optional speculative solo turns."""

import sys
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass, field
from threading import Condition, Event, Thread
from time import perf_counter

import torch

from mega_decode.megakernel import chat
from mega_decode.megakernel.batch import DecodeBatch, UnsupportedBatch
from mega_decode.megakernel.sampling import Sampling


@dataclass
class _Request:
    """A live slot with no output tokens still needs its prompt prefilled."""

    ids: list[int]
    cap: int
    on_token: Callable[[list[int], float], bool | None]
    on_prefill: Callable[[], bool | None] | None
    disconnected: Event | None
    future: Future[chat.Reply] = field(default_factory=Future)
    tokens: list[int] = field(default_factory=list)
    prefill_s: float = 0.0
    start: float = 0.0

    @property
    def required(self) -> int:
        return len(self.ids) + self.cap

    def finish_if_disconnected(self) -> bool:
        if self.disconnected is None or not self.disconnected.is_set():
            return False
        self.future.set_result(chat.Reply(self.tokens, len(self.ids), self.prefill_s, 0, False))
        return True

    def emit(self, token: int, stops: set[int]) -> bool:
        """Keep the slot only while the caller wants more tokens."""
        try:
            if not self.tokens:
                if self.on_prefill is not None and self.on_prefill() is False:
                    self.future.set_result(chat.Reply([], len(self.ids), self.prefill_s, 0, False))
                    return False
                self.start = perf_counter()
            stopped = token in stops
            if not stopped:
                self.tokens.append(token)
            resume = self.on_token(self.tokens, perf_counter() - self.start)
        except Exception as error:  # noqa: BLE001 -- propagate callback errors to their caller
            self.future.set_exception(error)
            return False
        if resume is not False and not stopped and len(self.tokens) < self.cap:
            return True
        decode_s = perf_counter() - self.start
        self.future.set_result(
            chat.Reply(self.tokens, len(self.ids), self.prefill_s, decode_s, stopped)
        )
        return False


AUTO_WIDTH = 4


class Scheduler:
    """One GPU thread prefills free slots in FIFO order and replays all slots together.

    Callbacks run on that thread and must not block on another generation. A callback
    failure affects only its caller; a batch failure shuts down the shared executor.
    """

    def __init__(
        self,
        batch: DecodeBatch | Callable[[int], DecodeBatch | None],
        stops: set[int],
        sampling: Sampling,
        *,
        solo: chat.Chat | None = None,
    ):
        if callable(batch) != (solo is not None):
            raise ValueError("automatic batching needs both a solo chat and a batch factory")
        self.solo, self.stops, self.sampling = solo, stops, sampling
        self.batch = None if callable(batch) else batch
        self.build = batch if callable(batch) else None
        self._pending: deque[_Request] = deque()
        self._ready = Condition()
        self._closed = False
        self._worker = Thread(target=self._run, name="batch-decode")
        self._worker.start()

    @property
    def closed(self) -> bool:
        with self._ready:
            return self._closed

    def submit(
        self,
        ids: list[int],
        cap: int,
        on_token: Callable[[list[int], float], bool | None],
        *,
        on_prefill: Callable[[], bool | None] | None = None,
        disconnected: Event | None = None,
    ) -> Future[chat.Reply]:
        """Enqueue without waiting, so prompt rendering and admission stay in FIFO order."""
        if not ids or cap <= 0:
            raise ValueError("expected a nonempty prompt and positive token limit")
        request = _Request(ids, cap, on_token, on_prefill, disconnected)
        with self._ready:
            if self._closed:
                raise RuntimeError("scheduler is closed")
            # Cancellation is cooperative through the stream callbacks, not Future.cancel().
            request.future.set_running_or_notify_cancel()
            self._pending.append(request)
            self._ready.notify()
        return request.future

    def close(self) -> None:
        """Stop accepting requests and wait for all accepted requests to finish."""
        with self._ready:
            self._closed = True
            self._ready.notify()
        self._worker.join()

    def _next(self) -> _Request | None:
        # Only the decode worker removes entries. Drop abandoned prompts before
        # they can trigger graph capture, a solo handoff or a wider batch.
        while self._pending and self._pending[0].finish_if_disconnected():
            self._pending.popleft()
        return self._pending[0] if self._pending else None

    def _run(self) -> None:
        batch = self.batch
        slots: list[_Request | None] = [None] * (len(batch.tokens) if batch is not None else 1)
        try:
            device = self.solo.model.device if self.solo is not None else self.batch.tokens.device
            with (
                torch.no_grad(),
                torch.cuda.device(device) if device.type == "cuda" else nullcontext(),
            ):
                while True:
                    with self._ready:
                        idle = not any(slots)
                        if idle:
                            self._ready.wait_for(lambda: self._closed or bool(self._pending))
                        head = self._next()
                        if idle and head is None:
                            if self._closed:
                                return
                            continue
                        solo = idle and self.solo is not None
                        # Admit at most one prompt before sharing the next tick with
                        # every live stream, even when several slots just opened up.
                        incoming = None
                        candidate = batch if None in slots else batch.wider
                        admit = head is not None and (solo or self._fits(candidate, head))
                        if admit and candidate is not batch:
                            # The wider graph shares the live prefix. Stay wide until
                            # drain: a target-only fallback stops updating draft state.
                            batch = candidate
                            slots.extend([None] * (len(batch.tokens) - len(slots)))
                        if admit and None in slots:
                            incoming = slots.index(None)
                            slots[incoming] = self._pending.popleft()
                    if solo:
                        if self._solo(slots[0]):
                            slots[0] = None
                        batch = self.batch
                        if batch is not None:
                            slots = [slots[0]] + [None] * (len(batch.tokens) - 1)
                        continue
                    if incoming is not None:
                        self._prefill(batch, incoming, slots[incoming], slots)
                        if slots[incoming].future.done():
                            slots[incoming] = None
                    if any(slots):
                        self._tick(batch, slots)
        except BaseException as error:  # noqa: BLE001 -- no caller can outlive a failed worker
            # Close admission atomically with failing the queue, including a racing submitter.
            with self._ready:
                self._closed = True
                for request in (*slots, *self._pending):
                    if request is not None and not request.future.done():
                        request.future.set_exception(error)
                self._pending.clear()

    def _fits(self, batch: DecodeBatch | None, request: _Request) -> bool:
        # Explicit batches always have the full advertised context. Only automatic
        # mode can keep an oversized turn queued for the full-size solo graph.
        if batch is None:
            return False
        if self.solo is None:
            return True
        # The last replay can start two rows before the requested end: the last
        # emitted anchor plus one remaining output. Even rejected rows write KV.
        output = batch.output
        steps = 1 if output is None else output.shape[1] - 1  # [count, tokens...]
        return request.required + max(0, steps - 2) <= batch.slots[0].max_len

    def _solo(self, request: _Request) -> bool:
        """Yield only at a committed token boundary. Import or rebuild the emitted prefix."""
        handoff = False
        attempted = None
        interrupted = False
        callback_error = None

        def notify(callback, *args):
            nonlocal interrupted, callback_error
            try:
                interrupted = callback is not None and callback(*args) is False
            except Exception as error:  # noqa: BLE001 -- let the chat drain its in-flight replay
                callback_error = error
                interrupted = True
            return not interrupted

        def stream(tokens, elapsed):
            nonlocal handoff, attempted
            if not notify(request.on_token, tokens, elapsed):
                return False
            head = self._next()
            if head is None or head is attempted or len(tokens) >= request.cap or not tokens:
                return True
            if self.build is not None:
                attempted = head
                try:
                    self.batch = self.build(max(request.required, head.required))
                    if self.batch is None:
                        return True
                except torch.OutOfMemoryError:
                    print(
                        "Not enough memory for concurrent decode; continuing serially.",
                        file=sys.stderr,
                    )
                except UnsupportedBatch as error:
                    print(f"{error}; continuing serially.", file=sys.stderr)
                self.build = None
            handoff = (
                self.batch is not None
                and self._fits(self.batch, request)
                and self._next() is head
                and self._fits(self.batch, head)
            )
            return not handoff

        reply = self.solo.generate(
            request.ids,
            request.cap,
            self.sampling,
            stream,
            on_prefill=lambda: notify(request.on_prefill),
        )
        if interrupted or handoff:
            # The drained replay may already have overwritten the predecessor ring
            # needed to resume from the emitted prefix. Only this thread owns it.
            self.solo.cached = []
        if callback_error is not None:
            request.future.set_exception(callback_error)
            return True
        if not handoff or reply.stopped:
            request.future.set_result(reply)
            return True
        request.tokens = reply.tokens
        request.start = perf_counter() - reply.decode_s
        request.prefill_s = reply.prefill_s
        self._prefill(self.batch, 0, request)
        return request.future.done()

    def _prefill(
        self,
        batch: DecodeBatch,
        index: int,
        request: _Request,
        slots: list[_Request | None] | None = None,
    ) -> None:
        start = perf_counter()
        ids = request.ids + request.tokens if request.tokens else request.ids
        chunk = batch.prefill_chunk or len(ids)
        offset = 0
        if request.tokens:
            # Refeed the emitted anchor to get the next distribution, not the
            # speculative suffix left in the drained solo graph's buffers.
            offset = batch.import_solo(index, len(ids) - 1)
        while len(ids) - offset > chunk:
            if slots is None or not any(other for other in slots if other is not request):
                break
            end = offset + chunk
            batch.prefill(index, ids[offset:end], offset)
            # The shared replay must not reset this row to position zero. Feed the
            # next anchor at the chunk boundary and overwrite its uncommitted rows
            # when the next prompt chunk resumes from the same position.
            batch.tokens[index] = ids[end]
            batch.positions[index] = end
            self._tick(batch, slots, paused=index)
            offset = end
            if request.finish_if_disconnected():
                return
        logits = batch.prefill(index, ids[offset:], offset)
        token = chat.sample(logits, self.sampling)
        batch.tokens[index].copy_(token[0])
        batch.positions[index] = len(ids)
        first = int(token.item())
        if not request.tokens:
            request.prefill_s = perf_counter() - start
        request.emit(first, self.stops)

    def _tick(
        self, batch: DecodeBatch, slots: list[_Request | None], paused: int | None = None
    ) -> None:
        # Replay also writes idle histories. Never let an unused row run off its cache.
        for index, request in enumerate(slots):
            if request is None:
                batch.positions[index] = 0
        batch.advance()
        for index, tokens in enumerate(batch.readout()):
            request = slots[index]
            if request is None or index == paused:
                continue
            for token in tokens:
                if not request.emit(token, self.stops):
                    slots[index] = None
                    break

"""Continuous batching for a fixed-width decode graph, with optional speculative solo turns."""

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from threading import Condition, Event, Thread
from time import perf_counter

import torch

from mega_decode.megakernel import chat
from mega_decode.megakernel.batch import DecodeBatch
from mega_decode.megakernel.history import Histories, Prefix, transfer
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
    cached: int = 0
    reusable: int = 0
    mapped: int = 0

    @property
    def required(self) -> int:
        return len(self.ids) + self.cap

    def finish_if_disconnected(self) -> bool:
        if self.disconnected is None or not self.disconnected.is_set():
            return False
        self.future.set_result(
            chat.Reply(self.tokens, len(self.ids) - self.cached, self.prefill_s, 0, False)
        )
        return True

    def emit(self, token: int, stops: set[int]) -> bool:
        """Keep the slot only while the caller wants more tokens."""
        try:
            if not self.tokens:
                if self.on_prefill is not None and self.on_prefill() is False:
                    self.future.set_result(
                        chat.Reply([], len(self.ids) - self.cached, self.prefill_s, 0, False)
                    )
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
        if resume is not False:
            # A stop consumed its predecessor. At a cap the final emitted anchor
            # might not have been fed; conservatively refeed it on continuation.
            self.reusable = len(self.ids) + len(self.tokens) - int(not stopped)
        decode_s = perf_counter() - self.start
        self.future.set_result(
            chat.Reply(self.tokens, len(self.ids) - self.cached, self.prefill_s, decode_s, stopped)
        )
        return False


AUTO_WIDTH = 4
# Yield to active decoders between pieces, even if the model supports longer prefill.
ADMISSION_CHUNK = 1024
# Whole 2 MiB pages for both 128- and 256-wide BF16 heads.
CHECKPOINT = 8192


class Scheduler:
    """One GPU thread prefills free slots in FIFO order and replays all slots together.

    Callbacks run on that thread and must not block on another generation. A callback
    failure affects only its caller; a batch failure shuts down the shared executor.
    """

    def __init__(
        self,
        batch: DecodeBatch | None,
        stops: set[int],
        sampling: Sampling,
        *,
        solo: chat.Chat | None = None,
        solo_prefix: Prefix | None = None,
    ):
        if batch is None and solo is None:
            raise ValueError("expected a batch or a solo chat")
        self.solo, self.stops, self.sampling = solo, stops, sampling
        self.batch, self.solo_prefix = batch, solo_prefix
        device = solo.model.device if solo is not None else batch.tokens.device
        self.histories = Histories(device, max(AUTO_WIDTH, len(batch.slots) if batch else 0))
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
        # they can trigger a solo handoff or a wider batch.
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
                            self._park(batch, incoming, slots[incoming])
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

    def _grow(self, request: _Request, prefix: Prefix, used: int) -> None:
        # Cover speculative writes, including the next replay already in flight
        # during a solo callback. Each view clips to its own (possibly padded) capacity.
        if self.histories.dynamic and used + 32 > request.mapped:
            request.mapped = used + 64
            self.histories.resize(prefix(request.mapped))

    def _solo(self, request: _Request) -> bool:
        """Yield only at a committed token boundary. Import or rebuild the emitted prefix."""
        handoff = False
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
            nonlocal handoff
            if not notify(request.on_token, tokens, elapsed):
                return False
            head = self._next()
            handoff = (
                head is not None
                and bool(tokens)
                and len(tokens) < request.cap
                and self._fits(self.batch, request)
                and self._fits(self.batch, head)
            )
            if not handoff:
                self._grow(request, self.solo_prefix, len(request.ids) + len(tokens))
            return not handoff

        if self.solo_prefix is not None:
            self.solo.cached = self.histories.resume(
                request.ids, self.solo_prefix, self.solo.cached
            )
        start = perf_counter()
        self._grow(request, self.solo_prefix, len(request.ids))
        cached = len(self.solo.cached) if self.histories.dynamic else 0
        if self.histories.dynamic and cached < CHECKPOINT < len(request.ids):
            self.solo.prefill(request.ids[:CHECKPOINT])
            self.histories.park(self.solo.cached, self.solo_prefix(CHECKPOINT), shared=True)
        extra = perf_counter() - start
        reply = self.solo.generate(
            request.ids,
            request.cap,
            self.sampling,
            stream,
            on_prefill=lambda: notify(request.on_prefill),
        )
        if self.histories.dynamic:
            reply.prefill_s += extra
            reply.prompt_tokens = len(request.ids) - cached
            if interrupted:
                self.histories.resize(self.solo_prefix(64), reset=True)
        if interrupted or (handoff and not reply.stopped):
            # Only the batch owns this continuation after handoff.
            self.solo.cached = []
        if callback_error is not None:
            request.future.set_exception(callback_error)
            return True
        if not handoff or reply.stopped:
            request.future.set_result(reply)
            return True
        request.cached = len(request.ids) - reply.prompt_tokens
        request.tokens = reply.tokens
        request.start = perf_counter() - reply.decode_s
        request.prefill_s = reply.prefill_s
        request.mapped = 0
        self._handoff(request)
        if self.histories.dynamic:
            self.histories.resize(self.solo_prefix(64), reset=True)
        return request.future.done()

    def _handoff(self, request: _Request) -> None:
        """Advance slot zero once before admitting the waiting prompt."""
        batch = self.batch
        offset = 0
        if self.solo_prefix is not None:
            # Transfer only the committed prefix before the emitted anchor, never the
            # speculative suffix left in the drained solo graph's buffers.
            offset = len(request.ids) + len(request.tokens) - 1
            transfer(self.solo_prefix(offset), batch.session_tensors(0, offset), self.histories)
            if batch.decode_handoff:
                batch.tokens[0] = request.tokens[-1]
                batch.positions[0] = offset
                self._tick(batch, [request] + [None] * (len(batch.slots) - 1))
                return
        self._prefill(batch, 0, request, offset=offset)
        if request.future.done():
            self._park(batch, 0, request)

    def _prefill(
        self,
        batch: DecodeBatch,
        index: int,
        request: _Request,
        slots: list[_Request | None] | None = None,
        *,
        offset: int | None = None,
    ) -> None:
        start = perf_counter()
        ids = request.ids + request.tokens if request.tokens else request.ids
        chunk = min(batch.prefill_chunk or ADMISSION_CHUNK, ADMISSION_CHUNK)
        prefix = partial(batch.session_tensors, index)
        if offset is None:
            offset = request.cached = len(self.histories.resume(ids, prefix))
        self._grow(request, prefix, len(ids))
        while True:
            interleave = slots is not None and any(
                other for other in slots if other is not request
            )
            end = min(offset + chunk, len(ids)) if interleave else len(ids)
            if self.histories.dynamic and offset < CHECKPOINT < len(ids):
                end = min(end, CHECKPOINT)
            if end == len(ids):
                break
            batch.prefill(index, ids[offset:end], offset)
            offset = end
            if self.histories.dynamic and end == CHECKPOINT:
                self.histories.park(ids[:end], prefix(end), shared=True)
            if not interleave:
                continue
            # The shared replay must not reset this row to position zero. Feed the
            # next anchor at the chunk boundary and overwrite its uncommitted rows
            # when the next prompt chunk resumes from the same position.
            batch.tokens[index] = ids[end]
            batch.positions[index] = end
            self._tick(batch, slots, paused=index)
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

    def _park(self, batch: DecodeBatch, index: int, request: _Request) -> None:
        if request.reusable:
            ids = (request.ids + request.tokens)[: request.reusable]
            self.histories.park(ids, batch.session_tensors(index, request.reusable))

        if self.histories.dynamic:
            # A wider target-only graph may have stopped using the pair's draft.
            owner = self.batch if index < len(self.batch.slots) else batch
            self.histories.resize(owner.session_tensors(index, 64), reset=True)

    def _tick(
        self, batch: DecodeBatch, slots: list[_Request | None], paused: int | None = None
    ) -> None:
        # Replay also writes idle histories. Never let an unused row run off its cache.
        for index, request in enumerate(slots):
            if request is None:
                batch.positions[index] = 0
            elif self.histories.dynamic and index != paused:
                self._grow(
                    request,
                    partial(batch.session_tensors, index),
                    len(request.ids) + len(request.tokens),
                )
        batch.advance()
        for index, tokens in enumerate(batch.readout()):
            request = slots[index]
            if request is None or index == paused:
                continue
            for token in tokens:
                if not request.emit(token, self.stops):
                    self._park(batch, index, request)
                    slots[index] = None
                    break

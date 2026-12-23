"""Continuous batching for a fixed-width decode graph, with optional speculative solo turns."""

import traceback
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from itertools import islice
from threading import Condition, Event, Thread
from time import perf_counter

import torch

from mega_decode.megakernel import chat
from mega_decode.megakernel.batch import DecodeBatch
from mega_decode.megakernel.history import Histories, Prefix, RequestCache
from mega_decode.megakernel.sampling import Sampling

# What a prompt suffix needs on the GPU before its prefill, such as images to encode.
type Encoders = Callable[[list[int]], Iterable[Callable[[], object]]]


def encode_all(
    encoders: Iterable[Callable[[], object]], allocate: Callable[[Callable[[], object]], object]
) -> Iterator[str | None]:
    """Run each encoder through ``allocate``, which can free memory and retry. Yield None before
    each one, so that the caller can stop or let other streams decode, and end with the message of
    the first failure. The exception stays here: its frames can own a half-loaded tower."""
    for encode in encoders:
        yield None
        try:
            allocate(encode)
        except Exception as error:  # noqa: BLE001 -- it must not reach the shared worker
            traceback.print_exception(error)
            if isinstance(error, torch.OutOfMemoryError):
                failure = "not enough free GPU memory to encode an image"
            else:
                failure = f"could not encode an image: {error}"
        else:
            continue
        yield failure
        return


@dataclass
class _Request:
    """A live slot with no output tokens still needs its prompt prefilled."""

    ids: list[int]
    cap: int
    on_token: Callable[[list[int], float], bool | None]
    on_prefill: Callable[[], bool | None] | None
    disconnected: Event | None
    cache: RequestCache
    future: Future[chat.Reply] = field(default_factory=Future)
    tokens: list[int] = field(default_factory=list)
    prefill_s: float = 0.0
    start: float = 0.0
    cached: int = 0
    reusable: int = 0
    renders: tuple[object, ...] = ()
    encoders: Encoders | None = None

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

    def park(self) -> None:
        if self.reusable:
            self.cache.save((self.ids + self.tokens)[: self.reusable])
        self.cache.reset()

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
# Bound the wait for a sibling already rendering, never for a future arrival.
RENDER_GRACE_S = 0.008
# Whole 2 MiB pages for both 128- and 256-wide BF16 heads.
CHECKPOINT = 8192
# Heuristic: avoid a history transfer and anchor refeed for a short tail.
SOLO_TAIL = 12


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
        reserve: int = 0,
    ):
        """``reserve``: GPU bytes that saved histories must leave for later allocations."""
        if batch is None and solo is None:
            raise ValueError("expected a batch or a solo chat")
        self.solo, self.stops, self.sampling = solo, stops, sampling
        self.batch, self.solo_prefix = batch, solo_prefix
        device = solo.model.device if solo is not None else batch.tokens.device
        self.histories = Histories(device, reserve)
        self._pending: deque[_Request] = deque()
        self._ready = Condition()
        self._rendering: dict[object, None] = {}
        self._closed = False
        self._worker = Thread(target=self._run, name="batch-decode")
        self._worker.start()

    @property
    def closed(self) -> bool:
        with self._ready:
            return self._closed

    @contextmanager
    def rendering(self) -> Iterator[None]:
        """Track complete HTTP bodies until submission or rejection."""
        ticket = object()
        with self._ready:
            self._rendering[ticket] = None
        try:
            yield
        finally:
            with self._ready:
                del self._rendering[ticket]
                self._ready.notify()

    def submit(
        self,
        ids: list[int],
        cap: int,
        on_token: Callable[[list[int], float], bool | None],
        *,
        on_prefill: Callable[[], bool | None] | None = None,
        disconnected: Event | None = None,
        encoders: Encoders | None = None,
    ) -> Future[chat.Reply]:
        """Enqueue without waiting, so prompt rendering and admission stay in FIFO order.
        ``encoders`` run on the GPU thread, for the part of the prompt no history holds."""
        if not ids or cap <= 0:
            raise ValueError("expected a nonempty prompt and positive token limit")
        cache = RequestCache(self.histories, self.solo_prefix)
        request = _Request(ids, cap, on_token, on_prefill, disconnected, cache, encoders=encoders)
        with self._ready:
            if self._closed:
                raise RuntimeError("scheduler is closed")
            # Cancellation is cooperative through the stream callbacks, not Future.cancel().
            request.future.set_running_or_notify_cancel()
            # The current HTTP render is still in the cohort. Later arrivals cannot
            # replace a peer that fails validation or disconnects before submission.
            request.renders = tuple(islice(self._rendering, AUTO_WIDTH))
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
                            head = request = None  # don't hold a finished request while waiting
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
                        widening = admit and candidate is not batch
                        if widening:
                            slots.extend([None] * (len(candidate.tokens) - len(slots)))
                        if admit and None in slots:
                            free = [i for i, slot in enumerate(slots) if slot is None]
                            incoming = 0 if solo else self.histories.preferred_slot(head.ids, free)
                            slots[incoming] = self._pending.popleft()
                    if widening:
                        # Releasing unused draft pages may synchronize the GPU. Don't hold
                        # up submissions while rebinding the old graph's live rows.
                        for i in range(len(batch.tokens)):
                            slots[i].cache.bind(candidate, i)
                        batch = candidate
                    if not solo and self.solo_prefix is not None:
                        live = [i for i, slot in enumerate(slots) if slot is not None]
                        # Returning to solo prefills the anchor alone. A decode-only
                        # handoff must keep using the verifier for that row.
                        if (
                            incoming is None
                            and len(live) == 1
                            and batch.output is not None
                            and not batch.decode_handoff
                        ):
                            i = live[0]
                            request = slots[i]
                            if request.cap - len(request.tokens) >= SOLO_TAIL:
                                self._to_solo(request)
                                slots = [request]
                                solo = True
                        if not solo:
                            batch, incoming = self._shrink(batch, slots, live, incoming)
                    if solo:
                        if self._solo(slots[0]):
                            slots[0] = None
                        batch = self.batch
                        if batch is not None:
                            slots = [slots[0]] + [None] * (len(batch.tokens) - 1)
                            if slots[0] is not None:
                                self._admit(batch, 0, slots)
                        # Let the waiting peer join before replaying the batch again.
                        continue
                    if incoming is not None:
                        self._admit(batch, incoming, slots)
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

    def _to_solo(self, request: _Request) -> None:
        # The sampled anchor hasn't been fed. Refeed it once in Chat.generate.
        ids = request.ids + request.tokens[:-1]
        request.cache.bind(None, None, len(ids))
        self.solo.cached = ids

    def _shrink(
        self,
        batch: DecodeBatch,
        slots: list[_Request | None],
        live: list[int],
        incoming: int | None,
    ) -> tuple[DecodeBatch, int | None]:
        smaller = self.batch
        while smaller is not batch:
            # Target-only promotion loses the draft history. Don't resurrect it.
            if (
                len(smaller.slots) >= len(live)
                and (smaller.output is None or batch.output is not None)
                and all(self._fits(smaller, slots[i]) for i in live)
            ):
                break
            smaller = smaller.wider
        if smaller is batch:
            return batch, incoming
        width = len(smaller.slots)
        for i in live:
            request = slots[i]
            if i < width:
                request.cache.bind(smaller, i)
                continue
            dest = slots.index(None)
            if i == incoming:
                # Count the new prompt when choosing width, but it has no live KV yet.
                slots[dest], slots[i] = request, None
                incoming = dest
                continue
            used = len(request.ids) + len(request.tokens) - 1
            request.cache.bind(smaller, dest, used)
            smaller.tokens[dest].copy_(batch.tokens[i])
            smaller.positions[dest].copy_(batch.positions[i])
            slots[dest], slots[i] = request, None
        del slots[width:]
        return smaller, incoming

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

    def _waiting_prompts(self) -> list[list[int]]:
        # Snapshot just the next wave; compare long prefixes outside the queue lock.
        with self._ready:
            return [
                r.ids
                for r in islice(self._pending, AUTO_WIDTH)
                if r.disconnected is None or not r.disconnected.is_set()
            ]

    def _shared_yield(self, ids: list[int], cached: int, chunk: int) -> int:
        """Last existing yield shared by the group, leaving each prompt a suffix."""
        shared = 0
        restored = ids[:cached]
        for peer in self._waiting_prompts():
            if peer[:cached] != restored:
                continue
            end = min(len(ids), len(peer)) - 1
            pos = cached
            while pos + chunk <= end and ids[pos : pos + chunk] == peer[pos : pos + chunk]:
                pos += chunk
            if pos > cached and (not shared or pos < shared):
                shared = pos
        return shared

    def _checkpoint(self, ids: list[int], cached: int, *, solo: bool = False) -> int:
        # Don't introduce new prefill boundaries for rounding-sensitive verifiers.
        flexible = self.batch is not None and not self.batch.decode_handoff
        if flexible and len(ids) > cached + ADMISSION_CHUNK:
            waiting = self._waiting_prompts()
            fork = self.histories.branch_point(ids, cached + ADMISSION_CHUNK, waiting)
            if fork:
                return fork
        if cached:
            return 0
        if self.histories.dynamic and len(ids) > CHECKPOINT:
            return CHECKPOINT
        # A batch already yields between chunks. Don't split an unseen solo prompt.
        return ADMISSION_CHUNK if flexible and not solo else 0

    def _start_in_batch(self, request: _Request) -> bool:
        if self.batch is None or self.batch.decode_handoff or not self._fits(self.batch, request):
            return False
        with self._ready:
            if len(request.renders) > 1 and len(request.ids) > ADMISSION_CHUNK:
                # The first pair may share a longer prefix than the whole wave.
                self._ready.wait_for(
                    lambda: (
                        len(self._pending) >= len(request.renders) - 1
                        or self._rendering.keys().isdisjoint(request.renders)
                        or self._closed
                    ),
                    timeout=RENDER_GRACE_S,
                )
            head = self._next()
            return head is not None and self._fits(self.batch, head)

    def _encode(
        self, request: _Request, start: int, between: Callable[[], None] | None = None
    ) -> bool:
        """Encode what the prompt needs from ``start`` on, calling ``between`` before each
        piece. False if that ended the request: a failure must not reach the shared worker."""
        if request.encoders is None:
            return True
        encoders = request.encoders(request.ids[start:])
        for failure in encode_all(encoders, self.histories.allocate):
            if failure is not None:
                request.future.set_result(chat.Reply([], 0, 0.0, 0.0, False, failure))
                return False
            if request.finish_if_disconnected():
                return False
            if between is not None:
                between()
        return not request.finish_if_disconnected()  # it may have left during the last one

    def _solo(self, request: _Request) -> bool:
        """Return False to yield to the batch at a committed token boundary."""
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

        previous = request.tokens
        prompt = request.ids + previous if previous else request.ids
        combined = previous.copy()

        def stream(tokens, elapsed):
            nonlocal handoff
            if previous:
                combined.extend(tokens[len(combined) - len(previous) :])
                tokens = combined
                elapsed = perf_counter() - request.start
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
            if not handoff and not reserve:
                request.cache.reserve(0, len(request.ids) + len(tokens))
            return not handoff

        if self.solo_prefix is not None and not previous:
            self.solo.cached = self.histories.resume(
                request.ids, request.cache.views, self.solo.cached
            )
            # Parking the previous turn can let a whole wave arrive. Don't generate
            # a solo anchor just to transfer it and prefill it again in slot zero.
            if not self.solo.cached:
                paired = self._start_in_batch(request)
                if request.finish_if_disconnected():
                    return True
                if paired:
                    return False
        start = perf_counter()
        cached = len(self.solo.cached) if self.solo_prefix else 0
        if not previous and not self._encode(request, cached):
            return True
        reserve = request.cache.reserve_prompt(len(prompt))
        fork = (
            self._checkpoint(prompt, cached, solo=True) if self.solo_prefix and not previous else 0
        )
        if fork:
            self.solo.prefill(prompt[:fork], **reserve)
            request.cache.save(self.solo.cached, shared=True)
        extra = perf_counter() - start
        reply = self.solo.generate(
            prompt,
            request.cap - len(previous),
            self.sampling,
            stream,
            on_prefill=None if previous else lambda: notify(request.on_prefill),
            **reserve,
        )
        if self.solo_prefix:
            reply.prefill_s += extra
            reply.prompt_tokens = len(request.ids) - cached
            if interrupted:
                request.cache.reset()
        if previous:
            reply.tokens = previous + reply.tokens
            reply.decode_s = perf_counter() - request.start
            reply.prefill_s = request.prefill_s
            reply.prompt_tokens = len(request.ids) - request.cached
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
        return False

    def _admit(self, batch: DecodeBatch, index: int, slots: list[_Request | None]) -> None:
        """Start a prompt or continue a solo turn before admitting the next request."""
        request = slots[index]
        start = perf_counter()
        committed = 0
        if request.tokens and self.solo_prefix is not None:
            # Transfer only the prefix before the emitted anchor, never the
            # speculative suffix left in the drained solo graph's buffers.
            committed = len(request.ids) + len(request.tokens) - 1
        request.cache.bind(batch, index, committed)
        if committed and batch.decode_handoff:
            batch.tokens[index] = request.tokens[-1]
            batch.positions[index] = committed
            self._tick(batch, slots)
            return
        first = self._prefill(batch, index, slots, committed)
        if first is not None:
            if not request.tokens:
                request.prefill_s = perf_counter() - start
            if request.emit(first, self.stops):
                return
        request.park()
        slots[index] = None

    def _prefill(
        self, batch: DecodeBatch, index: int, slots: list[_Request | None], offset: int
    ) -> int | None:
        """Return the sampled token, or None on disconnect between prompt chunks."""
        request = slots[index]
        chunk = min(batch.prefill_chunk or ADMISSION_CHUNK, ADMISSION_CHUNK)
        fork = shared_yield = 0
        if request.tokens:
            ids = request.ids + request.tokens
        else:
            ids = request.ids
            offset = request.cached = len(self.histories.resume(ids, request.cache.views))
            fork = self._checkpoint(ids, offset)
            if batch.decode_handoff and len(ids) > offset + chunk:
                # Never split a rounding-sensitive prefill for a sibling. A paged
                # checkpoint still applies even if the other streams finish early.
                shared_yield = self._shared_yield(ids, offset, chunk)

        def yield_tick() -> None:
            if any(other for other in slots if other is not request):
                # The replay also writes this slot, at the first row that prefill overwrites.
                request.cache.reserve(offset, offset + 1)
                batch.tokens[index] = max(ids[offset], 0)
                batch.positions[index] = offset
                self._tick(batch, slots, paused=index)

        if not request.tokens and not self._encode(request, offset, yield_tick):
            return None
        reserve = request.cache.reserve_prompt(len(ids))
        while True:
            interleave = any(other for other in slots if other is not request)
            # When siblings finish, return to the model's native prefill boundaries.
            end = len(ids)
            if interleave:
                end = min(end, offset + chunk)
            if offset < fork < len(ids):
                end = min(end, fork)
            if end == len(ids):
                break
            batch.prefill(index, ids[offset:end], offset, **reserve)
            offset = end
            if end == fork or end == shared_yield:
                request.cache.save(ids[:end], shared=True)
            if not interleave:
                continue
            # The shared replay must not reset this row to position zero. Feed the
            # next anchor at the chunk boundary and overwrite its uncommitted rows
            # when the next prompt chunk resumes from the same position.
            # Image rows have negative IDs, which are no vocabulary token.
            batch.tokens[index] = max(ids[end], 0)
            batch.positions[index] = end
            self._tick(batch, slots, paused=index)
            if request.finish_if_disconnected():
                return None
        logits = batch.prefill(index, ids[offset:], offset, **reserve)
        token = chat.sample(logits, self.sampling)
        batch.tokens[index].copy_(token[0])
        batch.positions[index] = len(ids)
        return int(token.item())

    def _tick(
        self, batch: DecodeBatch, slots: list[_Request | None], paused: int | None = None
    ) -> None:
        # Replay also writes idle histories. Never let an unused row run off its cache.
        for index, request in enumerate(slots):
            if request is None:
                batch.positions[index] = 0
            elif self.histories.dynamic and index != paused:
                # The emitted anchor is the next query, not part of the committed prefix.
                used = len(request.ids) + len(request.tokens)
                request.cache.reserve(used - 1, used)
        batch.advance()
        for index, tokens in enumerate(batch.readout()):
            request = slots[index]
            if request is None or index == paused:
                continue
            for token in tokens:
                if not request.emit(token, self.stops):
                    request.park()
                    slots[index] = None
                    break

"""Serve one megakernel chat over OpenAI's streaming ``/v1/chat/completions`` API.

A family renders OpenAI messages with its chat template and parses generated tokens into
OpenAI deltas. One ``Chat`` keeps the conversation's caches on the GPU; ``EchoedReply`` restores
the actual generated tokens when the client echoes back the message those deltas described.
"""

import json
import sys
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from queue import Empty, SimpleQueue
from threading import Event, Thread
from typing import BinaryIO

import torch
from jinja2 import TemplateError

from .chat import Chat, extends
from .paging import PageTable, current_pool
from .sampling import GREEDY, Sampling

KEEPALIVE_S = 15  # a prefill may outlast the client's HTTP body timeout
COMMENT = b": \n\n"  # SSE comment, not a model delta


def parse_json(text: str | None) -> dict:
    """A JSON object, or ``{"_unparsed": text}`` for anything else (the model sees it back)."""
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError:
        value = None
    return value if isinstance(value, dict) else {"_unparsed": text}


def template_messages(messages: list[dict]) -> list[dict]:
    """OpenAI messages as the chat templates read them: tool call arguments as objects."""
    rendered = []
    for message in messages:
        message = {**message, "role": message["role"].replace("developer", "system")}
        if calls := message.get("tool_calls"):
            message["tool_calls"] = [
                {
                    **c,
                    "function": {
                        **c["function"],
                        "arguments": parse_json(c["function"].get("arguments")),
                    },
                }
                for c in calls
            ]
        rendered.append(message)
    return rendered


@dataclass
class EchoedReply:
    """The same conversation through its last reply in the template's tokens and the model's."""

    rendered: list[int]
    generated: list[int]

    def matches(self, ids: list[int]) -> bool:
        return ids[: len(self.rendered)] == self.rendered

    def restore(self, ids: list[int]) -> list[int]:
        if not self.matches(ids):
            return ids  # the client changed the history
        return self.generated + ids[len(self.rendered) :]


@dataclass
class ParkedSession:
    cached: list[int]
    echo: EchoedReply | None
    tensors: list[tuple[torch.Tensor, torch.Tensor]]
    pages: PageTable

    @property
    def nbytes(self) -> int:
        return sum(saved.nbytes for _, saved in self.tensors) + sum(
            p.size for p in self.pages.values()
        )


class StreamingReply(ABC):
    """A family's reader of one generated reply, from token IDs to OpenAI deltas."""

    message: dict  # the assistant message described by the deltas so far

    @abstractmethod
    def deltas(self, tokens: list[int]) -> list[dict]:
        """Return new OpenAI deltas for the whole reply so far. Tokens are append-only:
        each call must preserve the previous token sequence as a prefix."""

    def finish(self) -> list[dict]:
        """Flush any text withheld because it could still start a delimiter."""
        return []


class Server(ABC):
    """One serial executor. The active conversation owns the live cache and last complete
    reply; parked conversations retain only the state needed to resume."""

    def __init__(self, chat: Chat, sampling: Sampling = GREEDY):
        self.chat, self.tokenizer = chat, chat.model.tokenizer
        self.sampling = sampling
        self.echo: EchoedReply | None = None
        self.pool = current_pool.get()
        self.parked: list[ParkedSession] = []  # most recently used first
        self.snapshot_budget: int | None = None
        self.fatal_error: str | None = None

    @abstractmethod
    def session_tensors(self, length: int) -> Iterator[torch.Tensor]:
        """Live views needed to prefill after the first length tokens, including draft state."""

    @torch.no_grad()
    def activate(self, ids: list[int], sessions: int | None) -> None:
        """Switch only between requests. Restore in place: captured graphs keep these addresses."""
        if sessions == 1:
            return
        index, best = self.select(ids)
        if index is None and best >= 0:
            return
        incoming = self.parked.pop(index) if index is not None else None
        outgoing = self.park(sessions, incoming)
        if self.pool:
            try:
                kept = self.pool.exchange(
                    outgoing.pages if outgoing else {}, incoming.pages if incoming else {}
                )
                if outgoing and outgoing.pages and not kept:
                    outgoing = ParkedSession([], self.echo, [], {}) if self.echo else None
            except RuntimeError:
                self.fatal_error = "CUDA KV page exchange failed; restart mega-decode."
                raise
        if outgoing:
            if sessions is None and not outgoing.cached:
                # Echo-only histories cost no GPU bytes. Keep just the latest for retries.
                self.parked = [s for s in self.parked if s.cached]
            self.parked.insert(0, outgoing)
        self.chat.cached, self.echo = [], None
        if incoming is not None:
            for live, snapshot in incoming.tensors:
                live.copy_(snapshot)
            self.chat.cached, self.echo = incoming.cached, incoming.echo

    def select(self, ids: list[int]) -> tuple[int | None, int]:
        """Return only the index and score so eviction releases storage before allocation."""
        best = self.match(ids, self.chat.cached, self.echo)
        index = None
        for i, session in enumerate(self.parked):
            score = self.match(ids, session.cached, session.echo)
            if score > best:
                index, best = i, score
        return index, best

    @staticmethod
    def match(ids: list[int], cached: list[int], echo: EchoedReply | None) -> int:
        if cached and extends(ids, cached):
            return len(cached)
        # A disconnect may leave a complete echo but no reusable device state.
        if not cached and echo and ids[: len(echo.generated)] == echo.generated:
            return 0
        return -1

    def park(self, sessions: int | None, incoming: ParkedSession | None) -> ParkedSession | None:
        cached = self.chat.cached
        if not cached and not self.echo:
            return None
        views = list(self.session_tensors(len(cached))) if cached else []
        pages = self.pool.prefix(len(cached)) if self.pool and cached else {}
        if self.pool:
            views = [x for x in views if x.data_ptr() not in self.pool.regions]
        if self.snapshot_budget is not None:
            available = self.snapshot_budget - (incoming.nbytes if incoming else 0)
            size = sum(t.nbytes for t in views) + sum(p.size for p in pages.values())
            if size > available:
                if not self.echo:
                    return None
                views = []
                pages = {}
            else:
                available -= sum(s.nbytes for s in self.parked)
                while available < size:
                    available += self.parked.pop().nbytes
        if sessions is not None and len(self.parked) == sessions - 1:
            # Don't evict a resumable history just to keep a rendered reply.
            if not (views or pages) and self.parked[-1].cached:
                return None
            self.parked.pop()
        try:
            tensors = [(x, x.clone()) for x in views]
        except torch.cuda.OutOfMemoryError:
            self.parked.clear()
            tensors = []
            pages = {}
        if tensors or pages:
            return ParkedSession(cached, self.echo, tensors, pages)
        if self.echo:
            return ParkedSession([], self.echo, [], {})
        return None

    @abstractmethod
    def render(self, body: dict, messages: list[dict], *, generation_prompt: bool) -> list[int]:
        """Render normalized messages, either ready to generate or ending with the last turn."""

    @abstractmethod
    def parser(self, body: dict) -> StreamingReply:
        """A new reply parser in the state left by this request's generation prompt."""

    def save_prompt(self) -> None:
        """A family may snapshot rolling state here, after prefill but before decode."""

    def rewind(self, ids: list[int], prefilled: int) -> None:
        """Recover a disconnected request. Without a snapshot, rebuild on the next prefill."""
        self.chat.cached = []

    def refeed_final_chunk(self, ids: list[int], prefilled: int, chunk: int) -> None:
        """Uncache the final piece of a prompt whose ``prefilled`` new tokens were fed in
        ``chunk``-token pieces counted from the cached prefix, so the next prefill refeeds it."""
        self.chat.cached = ids[: -((prefilled - 1) % chunk + 1)]

    def prompt_ids(self, body: dict) -> list[int]:
        ids = self.render(body, template_messages(body["messages"]), generation_prompt=True)
        if not self.parked:
            return self.echo.restore(ids) if self.echo else ids
        # An edited history may branch from a shorter conversation still in the cache.
        candidates = [self.echo, *(s.echo for s in self.parked)]
        echo = max(
            (e for e in candidates if e and e.matches(ids)),
            key=lambda e: len(e.rendered),
            default=None,
        )
        return echo.restore(ids) if echo else ids

    def remember(self, body: dict, ids: list[int], tokens: list[int], message: dict) -> None:
        messages = template_messages([*body["messages"], message])
        rendered = self.render(body, messages, generation_prompt=False)
        # Chat excludes the stop from its reply. Preserve the template's entire turn ending:
        # Inkling ends at the stop itself, Qwen follows it with a newline.
        for i in reversed(range(len(rendered))):
            if rendered[i] in self.chat.model.stops:
                self.echo = EchoedReply(rendered, ids + tokens + rendered[i:])
                return
            if self.tokenizer.decode([rendered[i]], skip_special_tokens=False).strip():
                break  # a stop before the reply text is not its turn ending
        # Without a turn ending we cannot restore this reply; render the next prompt as sent.
        print(
            "reply has no turn ending: the next turn prefills from its divergence", file=sys.stderr
        )
        self.echo = None


def write_events(output: BinaryIO, events: SimpleQueue[bytes | None], disconnected: Event) -> None:
    """One socket writer, independent of the GPU thread even during prefill."""
    try:
        while True:
            try:
                chunk = events.get(timeout=KEEPALIVE_S)
            except Empty:
                chunk = COMMENT
            if chunk is None:
                return
            output.write(chunk)
            output.flush()
    except OSError:
        disconnected.set()


def token_limit(body: dict) -> int | None:
    """The request's limit on reply tokens: ``max_completion_tokens``, else its older alias
    ``max_tokens``. Each must be a positive integer, null or absent."""
    limits = {key: body.get(key) for key in ("max_completion_tokens", "max_tokens")}
    for key, limit in limits.items():
        if limit is not None and (type(limit) is not int or limit < 1):  # True is an int
            raise ValueError(f"{key} must be a positive integer")
    return next((limit for limit in limits.values() if limit is not None), None)


def make_handler(server: Server, sessions: int | None = 1) -> type[BaseHTTPRequestHandler]:
    if sessions is not None and sessions < 1:
        raise ValueError("sessions must be positive")
    if sessions != 1 and server.chat.model.device.type == "cuda":
        # Leave half of post-warmup free memory for prefill and temporary allocations.
        free, _ = torch.cuda.mem_get_info(server.chat.model.device)
        server.snapshot_budget = free // 2

    class Handler(BaseHTTPRequestHandler):
        timeout = 60  # a stalled socket must not hold the only conversation indefinitely
        protocol_version = "HTTP/1.0"  # the stream ends when the connection closes

        def log_message(self, *_):
            pass

        def do_POST(self):
            if server.fatal_error:
                self.send_error(503, server.fatal_error)
                return
            try:
                length = self.headers.get("Content-Length")
                if length is None or not length.isascii() or not length.isdecimal():
                    raise ValueError("a nonnegative Content-Length is required")
                body = json.loads(self.rfile.read(int(length)))
                if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
                    raise TypeError("the request must be a JSON object with a messages array")
                for message in body["messages"]:
                    if not isinstance(message, dict):
                        raise TypeError("each message must be an object")
                    if not isinstance(message.get("role"), str):
                        raise TypeError("each message's role must be a string")
                limit = token_limit(body)
                ids = server.prompt_ids(body)
                room = server.chat.room(ids)
                cap = room if limit is None else min(limit, room)
                parser = server.parser(body)
            except (ValueError, TypeError, KeyError, OverflowError, TemplateError) as error:
                # User text belongs in the escaped response body, not the HTTP status line.
                self.send_error(400, explain=str(error))
                return
            if cap <= 0:
                self.send_error(
                    400, f"the conversation would pass max_len = {server.chat.model.max_len}"
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            events: SimpleQueue[bytes | None] = SimpleQueue()
            disconnected = Event()

            def send(choice: dict | None = None, **extra):
                event = {"object": "chat.completion.chunk", "choices": [choice] if choice else []}
                events.put(f"data: {json.dumps({**event, **extra})}\n\n".encode())

            def send_deltas(deltas: list[dict], count: int):
                # The running count lets Pi show decode speed (mega_decode/tok_s.ts).
                usage = {"prompt_tokens": len(ids), "completion_tokens": count}
                for delta in deltas:
                    send({"index": 0, "delta": delta}, usage=usage)

            def on_prefill() -> bool:
                server.save_prompt()
                return not disconnected.is_set()

            def on_token(out: list[int], _elapsed: float) -> bool:
                if disconnected.is_set():
                    return False
                deltas = parser.deltas(out)
                send_deltas(deltas, len(out))
                if not deltas:  # detect a closed connection mid tool call too
                    events.put(COMMENT)
                return True

            writer = Thread(target=write_events, args=(self.wfile, events, disconnected))
            writer.start()
            try:
                server.activate(ids, sessions)
                reply = server.chat.generate(
                    ids, cap, server.sampling, on_token, on_prefill=on_prefill
                )
                cached = len(ids) - reply.prompt_tokens
                send_deltas(parser.finish(), len(reply.tokens))
                message = parser.message
                finish = "tool_calls" if "tool_calls" in message else "stop"
                send(
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish if reply.stopped else "length",
                    }
                )
                usage = {"prompt_tokens": len(ids), "completion_tokens": len(reply.tokens)}
                send(usage={**usage, "prompt_tokens_details": {"cached_tokens": cached}})
                events.put(b"data: [DONE]\n\n")
            except torch.OutOfMemoryError:
                # A retry may need the memory held by inactive conversations.
                server.parked.clear()
                raise
            except RuntimeError as error:
                # Triton can report CUDA 715 as plain RuntimeError. The context cannot recover.
                if "CUDA" in str(error) and "an illegal instruction was encountered" in str(error):
                    server.fatal_error = "CUDA 715: illegal instruction; restart mega-decode."
                if server.fatal_error:
                    send(error={"message": server.fatal_error, "type": "server_error"})
                raise
            finally:
                events.put(None)
                writer.join()

            # Even the final write may fail. Keep the previous complete echo on disconnect.
            if disconnected.is_set():
                server.rewind(ids, reply.prompt_tokens)
            elif reply.stopped:
                server.remember(body, ids, reply.tokens, message)
            else:  # a cut reply may end inside a tool call the client will not run
                server.echo = None
            rate = (
                f" ({len(reply.tokens) / reply.decode_s:.0f} tok/s)" if reply.decode_s > 0 else ""
            )
            print(
                f"prompt {len(ids)} ({cached} cached, prefill {reply.prefill_s:.2f} s), "
                f"{len(reply.tokens)} tokens in {reply.decode_s:.2f} s{rate}",
                file=sys.stderr,
            )

    return Handler

"""Serve megakernel chat over OpenAI's streaming ``/v1/chat/completions`` API.

A family renders OpenAI messages with its chat template and parses generated tokens into
OpenAI deltas. One ``Chat`` keeps the conversation's caches on the GPU; ``EchoedReply`` restores
the actual generated tokens when the client echoes back the message those deltas described.
"""

import asyncio
import json
import math
import re
import sys
import traceback
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import AsyncIterator, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from threading import Event
from typing import Annotated

import torch
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from jinja2 import TemplateError
from starlette.requests import ClientDisconnect
from starlette.types import Message, Send
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from .chat import Chat, Reply, extends
from .paging import PageTable, current_pool
from .sampling import GREEDY, Sampling
from .scheduler import AUTO_WIDTH, Scheduler

IO_TIMEOUT_S = 60
KEEPALIVE_S = 15  # a prefill may outlast the client's HTTP body timeout
COMMENT = b": \n\n"  # SSE comment, not a model delta


def parse_json(text: str | None) -> dict:
    """A JSON object, or ``{"_unparsed": text}`` for anything else (the model sees it back)."""
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError:
        value = None
    return value if isinstance(value, dict) else {"_unparsed": text}


# Schema keywords that say which values a tool parameter accepts.
CONSTRAINTS = {"$ref", "type", "enum", "const", "anyOf", "oneOf", "allOf"}
JSON_TYPES = {
    type(None): {"null"},
    bool: {"boolean"},
    int: {"integer", "number"},
    float: {"number"},
    str: {"string"},
    list: {"array"},
    dict: {"object"},
}


def accepts(schema: object, value: object, root: dict, refs: tuple[str, ...] = ()) -> bool:
    """Whether a tool parameter's schema allows ``value``, as far as CONSTRAINTS tell. Local
    references resolve in ``root``, the tool's whole parameters schema."""
    if not isinstance(schema, dict):
        return True
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/") and ref not in refs:
        target = root
        for key in ref[2:].split("/"):
            key = key.replace("~1", "/").replace("~0", "~")
            target = target.get(key) if isinstance(target, dict) else None
        if not accepts(target, value, root, (*refs, ref)):
            return False
    names = schema.get("type")
    if isinstance(names, str):
        names = [names]
    if isinstance(names, list) and not any(name in names for name in JSON_TYPES[type(value)]):
        return False
    literals = [schema["const"]] if "const" in schema else schema.get("enum")
    if isinstance(literals, list) and not any(
        type(literal) is type(value) and literal == value for literal in literals
    ):
        return False
    for key, combine in (("anyOf", any), ("oneOf", any), ("allOf", all)):
        options = schema.get(key)
        if isinstance(options, list) and not combine(
            accepts(option, value, root, refs) for option in options
        ):
            return False
    return True


def finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("JSON has no NaN or infinity")
    return value


def typed(text: str, schema: object, root: dict) -> object:
    """The argument a model wrote as ``text``, where strings are bare and other values are JSON.
    Text that is JSON is that value if ``schema`` accepts it, and stays text if it accepts that."""
    try:
        value = json.loads(text, parse_float=finite, parse_constant=finite)
    except (ValueError, RecursionError):  # also integers past Python's digit limit
        return text
    if not isinstance(value, str) and accepts(schema, value, root):
        return value
    return text if accepts(schema, text, root) else value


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


def can_split_turns(tokenizer, boundary: str) -> bool:
    """The served byte BPEs isolate added tags before splitting ordinary text into words."""
    from transformers import TokenizersBackend

    if type(tokenizer) is not TokenizersBackend or tokenizer.split_special_tokens:
        return False
    backend = tokenizer.backend_tokenizer
    pre = backend.pre_tokenizer
    if (
        backend.normalizer is not None
        or backend.padding
        or backend.truncation
        or backend.encode_special_tokens
        or not isinstance(backend.model, models.BPE)
        or backend.model.dropout
        or not isinstance(pre, pre_tokenizers.Sequence)
        or not isinstance(
            backend.post_processor, (processors.ByteLevel, processors.TemplateProcessing)
        )
    ):
        return False
    match tuple(pre):
        case (pre_tokenizers.Split(), pre_tokenizers.ByteLevel(add_prefix_space=False)):
            pass
        case _:
            return False
    # No other added token may overlap a boundary, even in quoted or malformed markup.
    added = tokenizer.added_tokens_decoder
    token = backend.token_to_id(boundary)
    return (
        token in added
        and added[token].special
        and backend.encode(boundary, add_special_tokens=False).ids == [token]
        and all(
            not (tag.normalized or tag.single_word or tag.lstrip or tag.rstrip)
            and re.fullmatch(r"<[^<>]+>", tag.content)
            for tag in added.values()
        )
    )


# A noncharacter that hides caller text from a template's rewriting and from control tokens.
QUOTE = "\ufdd0"


def quote(value: object, tags: re.Pattern) -> object:
    """Mark each ``tags`` match after its first character, in every string and key of a JSON
    value, and double any mark already there. ``encode_quoted`` restores the exact text."""
    if isinstance(value, str):
        value = value.replace(QUOTE, 2 * QUOTE)
        return tags.sub(lambda tag: tag[0][0] + QUOTE + tag[0][1:], value)
    if isinstance(value, dict):
        return {quote(k, tags): quote(v, tags) for k, v in value.items()}
    if isinstance(value, list):
        return [quote(v, tags) for v in value]
    return value


@lru_cache(maxsize=4)
def literal_encoder(backend: Tokenizer) -> tuple[Tokenizer, re.Pattern, dict[str, int]]:
    """A copy of ``backend`` that reads control tokens as text, and those tokens' pattern and IDs."""
    literal = Tokenizer.from_str(backend.to_str())
    literal.encode_special_tokens = True
    ids = {token.content: i for i, token in backend.get_added_tokens_decoder().items()}
    longest_first = sorted(ids, key=len, reverse=True)
    return literal, re.compile("(" + "|".join(map(re.escape, longest_first)) + ")"), ids


def encode(backend: Tokenizer, text: str) -> list[int]:
    # No offsets, attention masks or token types are needed for decode.
    return backend.encode_batch_fast([text], add_special_tokens=False)[0].ids


def encode_quoted(backend: Tokenizer, text: str) -> list[int]:
    """Token IDs of a template rendered from quoted text, which never becomes a control token."""
    if QUOTE not in text:
        return encode(backend, text)
    literal, control, ids = literal_encoder(backend)
    out = []
    for part in filter(None, control.split(text)):  # quoted tags no longer match
        if part in ids:
            out.append(ids[part])
        else:
            out += encode(literal, re.sub(f"{QUOTE}({QUOTE}?)", r"\1", part))
    return out


class TokenPrefix:
    """One rendered prefix per server, independent of generated-token echo restoration."""

    def __init__(self, backend: Tokenizer, boundary: str, max_len: int, quoted: bool = False):
        self.backend, self.boundary, self.max_len = backend, boundary, max_len
        self.encode_text = encode_quoted if quoted else encode
        self.previous: tuple[str, list[int]] = ("", [])

    def encode(self, text: str) -> list[int]:
        # Concurrent renders can displace one another, but always read a matching text/IDs pair.
        prefix, ids = self.previous
        if not text.startswith(prefix):
            prefix, ids = "", []
        offset = len(prefix)
        last = text.rfind(self.boundary, offset)
        if last != -1:
            end = last + len(self.boundary)
            ids = ids + self.tokens(text[offset:end])
            offset = end
            if len(ids) <= self.max_len:
                self.previous = text[:end], ids
        return ids + self.tokens(text[offset:])

    def tokens(self, text: str) -> list[int]:
        return self.encode_text(self.backend, text) if text else []


def template_ids(
    tokenizer, messages: list[dict], prefix: TokenPrefix | None, *, quoted: bool = False, **kwargs
) -> list[int]:
    """The rendered conversation's token IDs. ``quoted``: the caller passed its text through
    ``quote``; ``prefix`` was then built with it too."""
    if prefix is None and not quoted:
        return tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, **kwargs)
    text = tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
    if prefix is None:
        return encode_quoted(tokenizer.backend_tokenizer, text)
    # Even appending a message can rewrite earlier turns. Match the rendered text, not messages.
    return prefix.encode(text)


def call_ids(messages: list[dict]) -> tuple[str, ...]:
    return tuple(
        call.get("id", "") for message in messages for call in message.get("tool_calls") or ()
    )


@dataclass
class EchoedReply:
    """The same conversation through its last reply in the template's tokens and the model's."""

    rendered: list[int]
    generated: list[int]
    call_ids: tuple[str, ...] = ()

    def matches(self, ids: list[int]) -> bool:
        return ids[: len(self.rendered)] == self.rendered

    def restore(self, ids: list[int]) -> list[int]:
        if not self.matches(ids):
            return ids  # the client changed the history
        return self.generated + ids[len(self.rendered) :]


def retain_echo(recent: deque[EchoedReply], reply: EchoedReply, token_budget: int) -> None:
    """Keep one entry per lineage without mistaking a late sibling for its ancestor."""
    # A continuation may already have displaced the shorter reply. Its prefix
    # still witnesses a different tokenization of the same visible conversation.
    if any(
        reply.call_ids == e.call_ids[: len(reply.call_ids)]
        and reply.matches(e.rendered)
        and e.generated[: len(reply.generated)] != reply.generated
        for e in recent
    ):
        reply.generated = reply.rendered
    for previous in recent:
        if previous.call_ids != reply.call_ids[: len(previous.call_ids)]:
            continue
        same = previous.rendered == reply.rendered and previous.call_ids == reply.call_ids
        if not same and not extends(reply.generated, previous.generated):
            continue
        recent.remove(previous)
        break
    recent.appendleft(reply)
    # Echo restoration is host-only. Bound it independently of device KV eviction.
    used = sum(len(e.generated) + len(e.rendered) for e in recent)
    while used > token_budget and len(recent) > 1:
        old = recent.pop()
        used -= len(old.generated) + len(old.rendered)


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

    turn_end = ""  # optional added token isolating adjacent messages
    quoted = False  # whether ``render`` quotes the caller's text

    def __init__(self, chat: Chat, sampling: Sampling = GREEDY):
        self.chat, self.tokenizer = chat, chat.model.tokenizer
        self.prefix = (
            TokenPrefix(
                self.tokenizer.backend_tokenizer, self.turn_end, chat.model.max_len, self.quoted
            )
            if self.turn_end and can_split_turns(self.tokenizer, self.turn_end)
            else None
        )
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

    def prompt_ids(self, body: dict, recent: deque[EchoedReply] | None = None) -> list[int]:
        messages = template_messages(body["messages"])
        ids = self.render(body, messages, generation_prompt=True)
        if recent is None:
            candidates = [self.echo, *(s.echo for s in self.parked)]
        else:
            # Templates can omit tool IDs even when two callers generated different
            # tokens for the same rendered call. Never guess between those histories.
            calls = call_ids(messages)
            candidates = [e for e in recent if e.call_ids == calls[: len(e.call_ids)]]
        matches = [e for e in candidates if e and e.matches(ids)]
        if not matches:
            return ids
        echo = max(matches, key=lambda e: len(e.rendered))
        if recent is not None and any(
            len(e.rendered) == len(echo.rendered) and e.generated != echo.generated
            for e in matches
        ):
            return ids
        return echo.restore(ids)

    def rendered_reply(
        self, body: dict, ids: list[int], tokens: list[int], message: dict
    ) -> EchoedReply | None:
        messages = template_messages([*body["messages"], message])
        rendered = self.render(body, messages, generation_prompt=False)
        # Chat excludes the stop from its reply. Preserve the template's entire turn ending:
        # Inkling ends at the stop itself, Qwen follows it with a newline.
        for i in reversed(range(len(rendered))):
            if rendered[i] in self.chat.model.stops:
                return EchoedReply(rendered, ids + tokens + rendered[i:], call_ids(messages))
            if self.tokenizer.decode([rendered[i]], skip_special_tokens=False).strip():
                break  # a stop before the reply text is not its turn ending
        print(
            "reply has no turn ending: the next turn prefills from its divergence", file=sys.stderr
        )
        return None


def token_limit(body: dict) -> int | None:
    """The request's limit on reply tokens: ``max_completion_tokens``, else its older alias
    ``max_tokens``. Each must be a positive integer, null or absent."""
    limits = {key: body.get(key) for key in ("max_completion_tokens", "max_tokens")}
    for key, limit in limits.items():
        if limit is not None and (type(limit) is not int or limit < 1):  # True is an int
            raise ValueError(f"{key} must be a positive integer")
    return next((limit for limit in limits.values() if limit is not None), None)


@dataclass
class Prompt:
    body: dict
    ids: list[int]
    cap: int
    parser: StreamingReply


def prepare(server: Server, payload: bytes, recent: deque[EchoedReply] | None) -> Prompt:
    """Run JSON, chat template and tokenization off the HTTP loop."""
    body = json.loads(payload)
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        raise TypeError("the request must be a JSON object with a messages array")
    for message in body["messages"]:
        if not isinstance(message, dict):
            raise TypeError("each message must be an object")
        if not isinstance(message.get("role"), str):
            raise TypeError("each message's role must be a string")
    limit = token_limit(body)
    ids = server.prompt_ids(body, recent)
    room = server.chat.room(ids)
    if room <= 0:
        raise ValueError(f"the conversation would pass max_len = {server.chat.model.max_len}")
    return Prompt(body, ids, room if limit is None else min(limit, room), server.parser(body))


def event(choice: dict | None = None, **extra) -> bytes:
    chunk = {"object": "chat.completion.chunk", "choices": [choice] if choice else [], **extra}
    return f"data: {json.dumps(chunk)}\n\n".encode()


class EventStream(StreamingResponse):
    """A client that stops reading must not hold the serial session indefinitely."""

    async def stream_response(self, send: Send) -> None:
        async def write(message: Message) -> None:
            async with asyncio.timeout(IO_TIMEOUT_S):
                await send(message)

        await super().stream_response(write)


class Turn:
    """One SSE stream. The decoder never waits for the client or the event loop."""

    def __init__(
        self, server: Server, prompt: Prompt, sessions: int | None, scheduler: Scheduler | None
    ):
        self.server = server
        self.prompt = prompt
        self.disconnected = Event()
        self.loop = asyncio.get_running_loop()
        self.events: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.delivered = False
        self.scheduler = scheduler
        if scheduler is None:
            self.pending = self.loop.run_in_executor(None, self.serial, sessions)
        else:
            work = scheduler.submit(
                self.prompt.ids,
                self.prompt.cap,
                self.on_token,
                on_prefill=lambda: not self.disconnected.is_set(),
                disconnected=self.disconnected,
            )
            self.pending = asyncio.wrap_future(work)
        self.pending.add_done_callback(self.completed)

    def deltas(self, deltas: list[dict], count: int) -> Iterator[bytes]:
        # The running count lets Pi show decode speed (mega_decode/tok_s.ts).
        usage = {"prompt_tokens": len(self.prompt.ids), "completion_tokens": count}
        for delta in deltas:
            yield event({"index": 0, "delta": delta}, usage=usage)

    def on_token(self, out: list[int], _elapsed: float) -> bool:
        if self.disconnected.is_set():
            return False
        deltas = self.prompt.parser.deltas(out)
        if not deltas:  # Keep probing the connection while buffering a tool call.
            self.loop.call_soon_threadsafe(self.events.put_nowait, COMMENT)
        for chunk in self.deltas(deltas, len(out)):
            self.loop.call_soon_threadsafe(self.events.put_nowait, chunk)
        return True

    def on_prefill(self) -> bool:
        self.server.save_prompt()
        return not self.disconnected.is_set()

    def serial(self, sessions: int | None) -> Reply:
        device = self.server.chat.model.device
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            self.server.activate(self.prompt.ids, sessions)
            return self.server.chat.generate(
                self.prompt.ids,
                self.prompt.cap,
                self.server.sampling,
                self.on_token,
                on_prefill=self.on_prefill,
            )

    def completed(self, pending: asyncio.Future[Reply]) -> None:
        self.events.put_nowait(None)
        error = pending.exception()
        if error is None:
            return
        if self.scheduler is not None and self.server.fatal_error:
            return  # the same worker failure completes every queued request
        # Triton can report CUDA 715 as plain RuntimeError. The context cannot recover.
        if "CUDA" in str(error) and "an illegal instruction was encountered" in str(error):
            self.server.fatal_error = "CUDA 715: illegal instruction; restart mega-decode."
        elif self.scheduler is not None and self.scheduler.closed:
            self.server.fatal_error = "Decode worker failed; restart mega-decode."
        if self.server.fatal_error:
            traceback.print_exception(error)

    async def stream(self, recent: deque[EchoedReply] | None) -> AsyncIterator[bytes]:
        while True:
            try:
                async with asyncio.timeout(KEEPALIVE_S):
                    chunk = await self.events.get()
            except TimeoutError:
                chunk = COMMENT
            if chunk is None:
                break
            yield chunk
        if self.pending.exception() is not None and self.server.fatal_error:
            yield event(error={"message": self.server.fatal_error, "type": "server_error"})
            return
        reply = self.pending.result()
        prompt = self.prompt
        cached = len(prompt.ids) - reply.prompt_tokens
        for chunk in self.deltas(prompt.parser.finish(), len(reply.tokens)):
            yield chunk
        message = prompt.parser.message
        finish = "tool_calls" if "tool_calls" in message else "stop"
        yield event(
            {"index": 0, "delta": {}, "finish_reason": finish if reply.stopped else "length"}
        )
        yield event(
            usage={
                "prompt_tokens": len(prompt.ids),
                "completion_tokens": len(reply.tokens),
                "prompt_tokens_details": {"cached_tokens": cached},
            }
        )
        echo = None
        if reply.stopped:
            echo = await asyncio.to_thread(
                self.server.rendered_reply, prompt.body, prompt.ids, reply.tokens, message
            )
            if recent is not None and echo is not None:
                # A follow-up can arrive as soon as the client sees DONE.
                batch = self.scheduler.batch
                width = max(AUTO_WIDTH, len(batch.tokens)) if batch is not None else AUTO_WIDTH
                retain_echo(recent, echo, 2 * width * self.server.chat.model.max_len)
        yield b"data: [DONE]\n\n"
        self.delivered = True
        if recent is None:
            self.server.echo = echo
        rate = f" ({len(reply.tokens) / reply.decode_s:.0f} tok/s)" if reply.decode_s > 0 else ""
        print(
            f"prompt {len(prompt.ids)} ({cached} cached, prefill {reply.prefill_s:.2f} s), "
            f"{len(reply.tokens)} tokens in {reply.decode_s:.2f} s{rate}",
            file=sys.stderr,
        )

    async def abandon(self) -> None:
        self.disconnected.set()
        if self.scheduler is None:
            # Keep exclusive ownership until even an in-flight prefill has drained.
            await asyncio.wait([self.pending])
            error = self.pending.exception()
            if isinstance(error, torch.OutOfMemoryError):
                self.server.parked.clear()
            elif error is None:
                self.server.rewind(self.prompt.ids, self.pending.result().prompt_tokens)


def make_app(
    server: Server, sessions: int | None = 1, *, scheduler: Scheduler | None = None
) -> FastAPI:
    if sessions is not None and sessions < 1:
        raise ValueError("sessions must be positive")
    if sessions != 1 and server.chat.model.device.type == "cuda":
        # Leave half of post-warmup free memory for prefill and temporary allocations.
        free, _ = torch.cuda.mem_get_info(server.chat.model.device)
        server.snapshot_budget = free // 2

    app = FastAPI(openapi_url=None)
    recent = deque() if scheduler is not None else None
    serial = asyncio.Lock()
    admission = asyncio.Lock()

    async def turn(request: Request) -> AsyncIterator[Turn]:
        if "content-length" not in request.headers:
            raise HTTPException(400, "Content-Length is required")
        try:
            async with asyncio.timeout(IO_TIMEOUT_S):
                payload = await request.body()
        except (TimeoutError, ClientDisconnect) as error:
            raise HTTPException(400, "incomplete request body") from error

        # Only the serial backend owns live cache state through the last SSE write.
        async with serial if scheduler is None else nullcontext():
            if server.fatal_error or (scheduler is not None and scheduler.closed):
                raise HTTPException(503, server.fatal_error or "Decode scheduler is closed")
            with scheduler.rendering() if scheduler is not None else nullcontext():
                loop = asyncio.get_running_loop()
                work = loop.run_in_executor(
                    None, prepare, server, payload, recent.copy() if recent is not None else None
                )
                # Start renders concurrently, then submit in complete-body order.
                async with admission:
                    try:
                        prompt = await work
                        if await request.is_disconnected():
                            raise HTTPException(400, "client disconnected before admission")
                        current = Turn(server, prompt, sessions, scheduler)
                    except (
                        ValueError,
                        TypeError,
                        KeyError,
                        OverflowError,
                        TemplateError,
                    ) as error:
                        raise HTTPException(400, str(error)) from error
                    except RuntimeError as error:
                        if scheduler is None or not scheduler.closed:
                            raise
                        raise HTTPException(503, "Decode scheduler is closed") from error
            try:
                yield current
            finally:
                if not current.delivered:
                    await current.abandon()

    @app.post("/v1/chat/completions")
    async def completions(current: Annotated[Turn, Depends(turn)]) -> StreamingResponse:
        return EventStream(current.stream(recent), headers={"Content-Type": "text/event-stream"})

    return app

"""Stream a scripted reply over HTTP and feed the client's message back as a tool-loop turn."""

import asyncio
import json
import time
import weakref
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.client import HTTPConnection, RemoteDisconnected
from socket import SHUT_WR, create_server
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import uvicorn
from starlette.requests import ClientDisconnect

from mega_decode.glimmer import ref as glimmer_ref
from mega_decode.glimmer.serve import GlimmerServer
from mega_decode.inkling.serve import Server as InklingServer
from mega_decode.megakernel.chat import Chat, Reply, Sampling, SpecBackend
from mega_decode.megakernel.messages import StreamingReply, template_messages, typed
from mega_decode.megakernel.scheduler import Scheduler
from mega_decode.megakernel.serve import EchoedReply, make_app, retain_echo
from mega_decode.qwen4.serve import Qwen4Server


def streamed_message(parser: StreamingReply, tokens: list[int], stride: int) -> dict:
    """Check that a client receiving whole tool calls sees the message the server will echo."""
    prefix, deltas = [], []
    for start in range(0, len(tokens), stride):
        prefix.extend(tokens[start : start + stride])
        deltas.extend(parser.deltas(prefix))
    deltas.extend(parser.finish())
    message = parser.message
    assert all(d.keys() <= {"reasoning_content", "content", "tool_calls"} for d in deltas)
    for field in ("reasoning_content", "content"):
        assert "".join(d.get(field, "") for d in deltas) == (message.get(field) or "")
    calls = [c for d in deltas for c in d.get("tool_calls", [])]
    assert calls == [{"index": i, **c} for i, c in enumerate(message.get("tool_calls", []))]
    assert all(c["type"] == "function" and c["id"] for c in calls)
    assert len({c["id"] for c in calls}) == len(calls)
    return message


class TinyTokenizer:
    """Prompt bytes (``!\n`` closes a turn); tokens 256+ decode as pieces of a tool call."""

    pieces = (
        "checking",
        "</think>",
        "<tool_call>",
        (
            "<function=lookup>\n<parameter=city>\nParis\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n</function>"
        ),
        "</tool_call>",
        "<think>",
    )

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(chr(t) if t < 256 else self.pieces[t - 256] for t in ids)

    def convert_tokens_to_ids(self, spelling):
        return self.pieces.index(spelling) + 256 if spelling in self.pieces else None

    def apply_chat_template(self, messages, *, tools, reasoning_effort, tokenize, **_):
        text = f"{tools[0]['function']['name']}:{reasoning_effort}\n"
        for message in messages:
            content = message["content"]
            if calls := message.get("tool_calls"):
                fn = calls[0]["function"]
                content = f"{fn['name']}({fn['arguments']['city']})"
            text += f"{message['role']}:{content}!\n"
        return list(text.encode()) if tokenize else text


class FakeModel:
    backend = None  # ScriptedChat supplies the reply without a GPU backend.
    device = torch.device("cpu")
    max_len, thinking, stops = 1024, False, {ord("!")}

    def __init__(self):
        self.tokenizer = TinyTokenizer()
        self.prefills = []
        self.policies = []

    def prefill(self, ids, start):
        self.prefills.append((start, ids))


class ScriptedChat(Chat):
    """Real prompt capacity and prefix prefill; scripted tokens instead of GPU steps, ``step`` of
    them a decode callback."""

    def __init__(self, reply=(256, 257, 258)):
        self.model, self.cached = FakeModel(), []
        self.tokens = list(reply)
        self.step = 1

    def generate(self, ids, cap, sampling, on_token, *, on_prefill=None):
        self.model.policies.append(sampling)
        _, prefilled = self.prefill(ids)
        if on_prefill is not None and on_prefill() is False:
            return Reply([], prefilled, 0.1, 0.0, False)
        tokens = self.tokens[:cap]
        for i in [*range(self.step, len(tokens), self.step), len(tokens)] if tokens else []:
            assert on_token(tokens[:i], 0.01 * i) is not False
        self.cached += tokens
        return Reply(tokens, prefilled, 0.1, 0.01 * len(tokens), len(tokens) == len(self.tokens))


@contextmanager
def listening(server, sessions=1, *, scheduler=None):
    app = make_app(server, sessions, scheduler=scheduler)
    httpd = uvicorn.Server(uvicorn.Config(app, ws="none", log_level="warning", log_config=None))
    with create_server(("127.0.0.1", 0)) as listener:
        thread = Thread(target=httpd.run, kwargs={"sockets": [listener]})
        thread.start()
        try:
            yield listener.getsockname()[1]
        finally:
            httpd.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()


async def asgi_post(app, write, *, disconnected=False, **options):
    """Drive one ASGI POST, including failures while writing the final event."""
    body = json.dumps({"messages": [], "stream": True, **options}).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "method": "POST",
        "path": "/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"content-length", str(len(body)).encode())],
    }

    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body}
        if not disconnected:
            await asyncio.Future()
        return {"type": "http.disconnect"}

    async def send(message):
        if disconnected:
            return
        if message["type"] == "http.response.start":
            assert message["status"] == 200
        elif message["body"]:
            await write(message["body"])

    try:
        await app(scope, receive, send)
    except ClientDisconnect:
        pass


def post(app, write, **options):
    async def send(chunk):
        write(chunk)

    asyncio.run(asgi_post(app, send, **options))


def disconnect_on_done(chunk: bytes) -> None:
    if chunk == b"data: [DONE]\n\n":
        raise BrokenPipeError


def test_disconnect_after_body_does_not_start_prefill():
    chat = ScriptedChat()
    post(make_app(Qwen4Server(chat)), None, disconnected=True, tools=[LOOKUP])
    assert not chat.model.prefills


def test_qwen_disconnect_rebuilds_state_and_keeps_last_complete_echo():
    chat = ScriptedChat([ord("x")])
    server = Qwen4Server(chat)
    server.echo = previous = EchoedReply([0], [1])
    body = {"messages": [{"role": "user", "content": "Ready?"}], "tools": [LOOKUP]}
    ids = server.prompt_ids(body)
    chat.cached = ids[:-1]

    post(make_app(server), disconnect_on_done, **body)
    assert chat.model.prefills == [(len(ids) - 1, ids[-1:])]
    assert server.echo is previous
    chat.prefill(ids + [42])
    assert chat.model.prefills[-1] == (0, ids + [42])


@pytest.mark.parametrize("call", [False, True], ids=["text", "buffered-call"])
def test_disconnect_mid_reply_stops_decoding(call):
    class UntilRefused(ScriptedChat):
        refused = False

        def generate(self, ids, cap, sampling, on_token, *, on_prefill=None):
            self.prefill(ids)
            deadline = time.monotonic() + 2
            for i in range(1, len(self.tokens) + 1):
                if on_token(self.tokens[:i], 0.0) is False:
                    self.refused = True
                    return Reply(self.tokens[: i - 1], len(ids), 0.1, 0.0, False)
                if time.monotonic() > deadline:
                    break
                time.sleep(0.001)  # let the writer see the closed socket
            return Reply(self.tokens, len(ids), 0.1, 0.0, True)

    # An open call streams no deltas until it closes; the socket must still be written.
    opening = TinyTokenizer().convert_tokens_to_ids("<tool_call>")
    chat = UntilRefused([opening] * call + list(b"x" * 4096))

    def close_on_first_write(chunk):
        raise BrokenPipeError

    post(make_app(Qwen4Server(chat)), close_on_first_write, tools=[LOOKUP])
    assert chat.refused  # the GPU stops decoding for a client that is gone


@pytest.fixture
def endpoint():
    chat = ScriptedChat(range(256, 261))
    chat.model.thinking = True
    with listening(Qwen4Server(chat, sampling=Sampling(0.7, 7, 0.85))) as port:
        yield port, chat.model


@contextmanager
def automatic(server):
    chat = server.chat
    with (
        closing(Scheduler(None, chat.model.stops, server.sampling, solo=chat)) as scheduler,
        listening(server, scheduler=scheduler) as port,
    ):
        yield port


def tool_turn(port, messages):
    chunks = stream(port, messages)
    call = chunks[-3]["choices"][0]["delta"]["tool_calls"][0]
    return [
        *messages,
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "France"},
    ]


@pytest.mark.parametrize("case", ["same template", "other agent", "missing ending"])
def test_automatic_preserves_echo_across_other_histories(case):
    chat = ScriptedChat(range(256, 261))
    chat.model.thinking = True
    server = Qwen4Server(chat)
    ask = [{"role": "user", "content": "Where?"}]
    with automatic(server) as port:
        first = tool_turn(port, ask)
        prefix = chat.cached.copy()
        if case == "same template":
            # The template drops call IDs and reasoning. The client retains the IDs.
            chat.tokens.insert(0, 256)
            other = tool_turn(port, ask)
            assert first[-1]["tool_call_id"] != other[-1]["tool_call_id"]
        elif case == "other agent":
            other = [{"role": "user", "content": "Other agent"}]
            for _ in range(5):
                other = tool_turn(port, other)
        else:
            chat.model.stops = {999}
            tool_turn(port, [{"role": "user", "content": "No ending"}])
            chat.model.stops = {ord("!")}
        stream(port, first, max_tokens=1)
        assert chat.model.prefills[-1] == (0, prefix + list(b"!\ntool:France!\n"))


@pytest.mark.parametrize("advance_first", [False, True])
def test_automatic_rerenders_ambiguous_replies_without_tool_ids(advance_first):
    chat = ScriptedChat([256, 257, *b"Paris"])
    chat.model.thinking = True
    server = Qwen4Server(chat)
    ask = [{"role": "user", "content": "Where?"}]
    with automatic(server) as port:
        stream(port, ask)
        if advance_first:
            stream(
                port,
                [
                    *ask,
                    {"role": "assistant", "content": "Paris"},
                    {"role": "user", "content": "Earlier"},
                ],
            )
        chat.tokens.insert(0, 256)
        stream(port, ask)
        # Finish more than one branch. Eviction of one half of a collision
        # must not turn the remaining ambiguous history into a valid hit.
        for text in ("One", "Two", "Three", "Four"):
            follow = [
                *ask,
                {"role": "assistant", "content": "Paris"},
                {"role": "user", "content": text},
            ]
            stream(port, follow)
            start, ids = chat.model.prefills[-1]
            assert start == 0 and bytes(ids).endswith(f"assistant:Paris!\nuser:{text}!\n".encode())


def test_automatic_admits_a_slow_prompt_before_a_later_short_one(monkeypatch):
    from mega_decode.megakernel import serve

    chat = ScriptedChat([ord("a")])
    server = Qwen4Server(chat)
    entered = {name: Event() for name in ("long", "bad", "second", "third")}
    prepare = serve.prepare

    def render(server, payload, recent):
        name = json.loads(payload)["messages"][0]["content"]
        entered[name].set()
        if name == "long":
            # A later render can finish before this one, but must not start decode.
            assert entered["third"].wait(5)
        return prepare(server, payload, recent)

    def send(name):
        with request(
            port,
            [{"role": "user", "content": name}],
            **({"max_tokens": 0} if name == "bad" else {}),
        ) as response:
            response.read()
            return response.status

    monkeypatch.setattr(serve, "prepare", render)
    with automatic(server) as port, ThreadPoolExecutor(4) as clients:
        first = clients.submit(send, "long")
        assert entered["long"].wait(5)
        queued = []
        for name in ["bad", "second", "third"]:
            queued.append(clients.submit(send, name))
            assert entered[name].wait(5)
        assert [call.result(timeout=5) for call in [first, *queued]] == [200, 400, 200, 200]
    assert [bytes(ids).split(b"user:")[1] for _, ids in chat.model.prefills] == [
        b"long!\n",
        b"second!\n",
        b"third!\n",
    ]


def test_scheduled_disconnect_during_prefill_does_not_promote_retry(monkeypatch):
    chat = ScriptedChat([ord("a")])
    server = Qwen4Server(chat)
    entered = Event()
    prefill = chat.model.prefill
    submit = Scheduler.submit

    def capture(self, *args, disconnected, **kwargs):
        nonlocal closed
        if closed is None:
            closed = disconnected
        return submit(self, *args, disconnected=disconnected, **kwargs)

    def wait_for_disconnect(ids, start):
        prefill(ids, start)
        entered.set()
        assert closed.wait(5)

    closed = None
    monkeypatch.setattr(Scheduler, "submit", capture)
    monkeypatch.setattr(chat.model, "prefill", wait_for_disconnect)
    with (
        closing(Scheduler(None, chat.model.stops, server.sampling, solo=chat)) as scheduler,
        listening(server, scheduler=scheduler) as port,
    ):
        with request(port, []) as response:
            assert response.status == 200
            assert entered.wait(5)
            response.close()  # abandon before the first generated token
        retry = stream(port, [])
        assert retry[-2]["choices"][0]["finish_reason"] == "stop"
        assert retry[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 0


def test_incomplete_body_does_not_start_prefill():
    chat = ScriptedChat()
    body = json.dumps({"messages": [], "tools": [LOOKUP]}).encode()
    with (
        automatic(Qwen4Server(chat)) as port,
        closing(HTTPConnection("127.0.0.1", port, timeout=5)) as client,
    ):
        client.request(
            "POST", "/v1/chat/completions", body, {"Content-Length": str(len(body) + 1)}
        )
        client.sock.shutdown(SHUT_WR)
        # Uvicorn closes the transport on an incomplete HTTP message.
        with pytest.raises(RemoteDisconnected):
            client.getresponse()
    assert not chat.model.prefills


def test_stalled_writer_releases_serial_session(monkeypatch):
    from mega_decode.megakernel import serve

    monkeypatch.setattr(serve, "IO_TIMEOUT_S", 0.05)
    chat = ScriptedChat([ord("x")])
    app = make_app(Qwen4Server(chat))

    async def stall(chunk):
        await asyncio.Future()  # the client stays connected but stops reading

    async def run():
        await asgi_post(app, stall, tools=[LOOKUP])
        assert chat.model.prefills and not chat.cached
        chunks = []

        async def receive(chunk):
            chunks.append(chunk)

        await asgi_post(app, receive, tools=[LOOKUP])
        assert chunks[-1] == b"data: [DONE]\n\n"

    asyncio.run(asyncio.wait_for(run(), timeout=3))


def test_completed_stream_survives_a_later_worker_failure():
    chat = ScriptedChat([ord("x")])
    server = Qwen4Server(chat)
    chunks, failed = [], []

    async def fail(chunk):
        failed.append(json.loads(chunk.removeprefix(b"data: ")))

    async def write(chunk):
        if not chunks:  # pause delivery until the next turn has failed
            chat.generate = Mock(side_effect=ValueError("compute failed"))
            await asgi_post(app, fail, tools=[LOOKUP])
        chunks.append(chunk)

    with closing(Scheduler(None, chat.model.stops, server.sampling, solo=chat)) as scheduler:
        app = make_app(server, scheduler=scheduler)
        asyncio.run(asyncio.wait_for(asgi_post(app, write, tools=[LOOKUP]), timeout=3))
    assert failed[0]["error"]["type"] == "server_error"
    assert chunks[-1] == b"data: [DONE]\n\n"


def test_failed_scheduler_ends_stream_and_refuses_later_requests(capsys):
    chat = ScriptedChat()
    chat.generate = Mock(side_effect=ValueError("compute failed"))
    with automatic(Qwen4Server(chat)) as port:
        with request(port, []) as response:
            assert response.status == 200
            event = json.loads(response.read().removeprefix(b"data: "))
            assert event["error"]["type"] == "server_error"
        with request(port, []) as retry:
            assert retry.status == 503
    chat.generate.assert_called_once()
    assert capsys.readouterr().err.count("ValueError: compute failed") == 1


# Only the tool's schema tells the parser that the model's 3 is a number, not text.
LOOKUP = {
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        },
    },
}


@contextmanager
def request(port, messages, **options):
    # No "stream": the endpoint always streams.
    body = {
        "model": "fake",
        "messages": messages,
        "tools": [LOOKUP],
        **options,
    }
    with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as connection:
        connection.request("POST", "/v1/chat/completions", json.dumps(body))
        yield connection.getresponse()


@pytest.mark.parametrize("phase", ["activate", "generate"])
def test_cuda_illegal_instruction_ends_stream_and_blocks_gpu_retries(phase):
    chat = ScriptedChat()
    server = Qwen4Server(chat)
    if phase == "activate":
        message = "CUDA error: an illegal instruction was encountered"
        server.activate = Mock(side_effect=RuntimeError(message))
    else:
        message = "Triton Error [CUDA]: an illegal instruction was encountered"
        chat.generate = Mock(side_effect=RuntimeError(message))
    with listening(server) as port:
        with request(port, []) as response:
            assert response.status == 200
            event = json.loads(response.read().removeprefix(b"data: "))
            assert "715" in event["error"]["message"]
            assert "restart" in event["error"]["message"]
        with request(port, []) as retry:
            assert retry.status == 503
            assert b"715" in retry.read()
    (server.activate if phase == "activate" else chat.generate).assert_called_once()


def test_prefill_oom_frees_parked_storage_for_retry(monkeypatch):
    chat = ScriptedChat()
    server = Qwen4Server(chat)
    live = torch.zeros(1)
    monkeypatch.setattr(server, "session_tensors", lambda length: [live])
    handler = make_app(server, sessions=None)
    chat.cached = [999]

    def prefill(ids, start):
        if server.parked:
            raise torch.OutOfMemoryError("no room for prefill")

    chat.model.prefill = prefill
    chunks = []
    with pytest.raises(torch.OutOfMemoryError):
        post(handler, chunks.append, tools=[LOOKUP])
    post(handler, chunks.append, tools=[LOOKUP])
    assert chunks[-1] == b"data: [DONE]\n\n"


def test_other_runtime_errors_do_not_disable_generation():
    chat = ScriptedChat()
    handler = make_app(Qwen4Server(chat))
    chat.model.prefill = Mock(side_effect=[RuntimeError("CUDA out of memory"), None])
    chunks = []
    with pytest.raises(RuntimeError, match="out of memory"):
        post(handler, chunks.append, tools=[LOOKUP])
    post(handler, chunks.append, tools=[LOOKUP])
    assert chunks[-1] == b"data: [DONE]\n\n"


def stream(port, messages, **options):
    """The chunks of a streamed reply, checked as OpenAI clients read them: each event one data
    line ended by a blank line, each chunk a ``chat.completion.chunk`` whose one choice has index
    0, the running usage counting the whole prompt and every token so far, and a closing
    choiceless usage chunk before ``[DONE]``."""
    with request(port, messages, **options) as response:
        assert response.status == 200 and response.headers["Content-Type"] == "text/event-stream"
        *events, end = response.read().decode().split("\n\n")
    assert end == ""
    data = [event.removeprefix("data: ") for event in events if not event.startswith(":")]
    assert data.pop() == "[DONE]" and not any("\n" in d for d in data)
    chunks = [json.loads(d) for d in data]
    assert {c["object"] for c in chunks} == {"chat.completion.chunk"}
    *deltas, usage = chunks
    assert usage["choices"] == [] and all(
        [choice["index"] for choice in c["choices"]] == [0] for c in deltas
    )
    counts = [c["usage"] for c in deltas if "usage" in c] + [usage["usage"]]
    assert {count["prompt_tokens"] for count in counts} == {usage["usage"]["prompt_tokens"]}
    completions = [count["completion_tokens"] for count in counts]
    assert completions == sorted(completions)
    return chunks


@pytest.mark.parametrize("edited", [False, True], ids=["echo", "edited-history"])
def test_streamed_tool_call_and_next_prefill(endpoint, edited):
    port, model = endpoint
    messages = [{"role": "developer", "content": "Guide"}, {"role": "user", "content": "Where?"}]
    chunks = stream(port, messages, temperature=0.25, top_k=1, top_p=0.1)
    assert model.policies == [Sampling(0.7, 7, 0.85)]  # startup policy is authoritative
    deltas = [c["choices"][0]["delta"] for c in chunks[:-2]]
    assert deltas[0] == {"reasoning_content": "checking"}
    [call] = deltas[1]["tool_calls"]
    assert call["index"] == 0
    assert call["type"] == "function" and call["id"] and call["function"]["name"] == "lookup"
    args = call["function"]["arguments"]
    assert json.loads(args) == {"city": "Paris", "days": 3}
    assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"
    assert [c["usage"]["completion_tokens"] for c in chunks[:-2]] == [1, 5]
    prompt = b"lookup:high\nsystem:Guide!\nuser:Where?!\n"
    assert chunks[-1]["usage"] == {
        "prompt_tokens": len(prompt),
        "completion_tokens": 5,
        "prompt_tokens_details": {"cached_tokens": 0},
    }

    messages += [
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": deltas[0]["reasoning_content"],
            "tool_calls": [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": '{"city":"Lille"}' if edited else args,
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": call["id"], "content": "France"},
    ]
    chunks = stream(port, messages, max_completion_tokens=1)
    assert chunks[-2]["choices"][0]["finish_reason"] == "length"
    start, prefilled = model.prefills[-1]
    if edited:  # Never replace a client's edit by the previous, actually generated reply.
        assert (
            start == 0 and bytes(prefilled) == prompt + b"assistant:lookup(Lille)!\ntool:France!\n"
        )
    else:  # Keep the generated (not re-rendered) tokens, then prefill the entire turn ending.
        assert start == len(prompt) + 5 and bytes(prefilled) == b"!\ntool:France!\n"
    assert chunks[-1]["usage"]["prompt_tokens_details"] == {"cached_tokens": start}


@pytest.mark.parametrize("stop", [999, ord("?")], ids=["no-stop", "stop-in-earlier-turn"])
def test_rendered_reply_without_stop_finishes_and_rerenders_the_next_turn(stop):
    chat = ScriptedChat(list(b"Hi"))
    chat.model.stops = {stop}  # not the token at the end of the assistant's rendered turn
    messages = [{"role": "user", "content": "Ready?"}]
    with listening(Qwen4Server(chat)) as port:
        chunks = stream(port, messages)
        assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
        messages += [{"role": "assistant", "content": "Hi"}, {"role": "user", "content": "Go"}]
        chunks = stream(port, messages)
    assert chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 0


@pytest.mark.parametrize(
    ("limits", "room"),
    [
        ({"max_tokens": 2}, None),
        ({"max_completion_tokens": 2}, None),
        ({"max_completion_tokens": 2, "max_tokens": 4}, None),
        ({"max_completion_tokens": None, "max_tokens": 2}, None),
        ({"max_tokens": 4}, 2),
    ],
    ids=["max_tokens", "max_completion_tokens", "both", "null", "past-the-context"],
)
def test_a_requested_token_limit_cuts_the_reply(limits, room):
    """The cut is the request's limit, max_completion_tokens first unless null, or the context's
    room."""
    chat = ScriptedChat(list(b"Hello"))
    server = Qwen4Server(chat)
    messages = [{"role": "user", "content": "Hi"}]
    if room is not None:
        chat.model.max_len -= chat.room(
            server.prompt_ids({"messages": messages, "tools": [LOOKUP]})
        )
        chat.model.max_len += room
    with listening(server) as port:
        chunks = stream(port, messages, **limits)
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks[:-2]) == "He"
    assert chunks[-2]["choices"][0]["finish_reason"] == "length"
    assert chunks[-1]["usage"]["completion_tokens"] == 2


@pytest.mark.parametrize(
    "limits",
    [
        {"max_tokens": 0},
        {"max_completion_tokens": 0, "max_tokens": 2},
        {"max_tokens": -1},
        {"max_tokens": True},
        {"max_tokens": 1.5},
        {"max_completion_tokens": 2, "max_tokens": "2"},
    ],
    ids=["zero", "zero-over-the-alias", "negative", "true", "fraction", "invalid-alias"],
)
def test_a_token_limit_that_is_not_a_positive_integer_gets_400_before_streaming(endpoint, limits):
    port, model = endpoint
    with request(port, [{"role": "user", "content": "Hi"}], **limits) as response:
        assert response.status == 400 and "positive integer" in response.read().decode()
    assert not model.prefills


@pytest.mark.parametrize(
    "parameters",
    [["city"], [], "object", {"properties": ["city"]}],
    ids=["array", "empty-array", "string", "array-properties"],
)
def test_a_tool_whose_parameters_are_not_an_object_gets_400_before_streaming(endpoint, parameters):
    port, model = endpoint
    tool = {"type": "function", "function": {"name": "lookup", "parameters": parameters}}
    with request(port, [{"role": "user", "content": "Hi"}], tools=[tool]) as response:
        assert response.status == 400 and "must be objects" in response.read().decode()
    assert not model.prefills


def test_a_parameter_schema_that_is_not_an_object_leaves_its_value_text(endpoint):
    """JSON Schema's ``true`` accepts any value; neither it nor a malformed schema has a type."""
    port, _ = endpoint
    parameters = {"properties": {"city": True, "days": "integer"}}
    tool = {"type": "function", "function": {"name": "lookup", "parameters": parameters}}
    chunks = stream(port, [{"role": "user", "content": "Hi"}], tools=[tool])
    deltas = [c["choices"][0]["delta"] for c in chunks[:-2]]
    [call] = [call for d in deltas for call in d.get("tool_calls", [])]
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris", "days": "3"}


class ReasoningTokenizer(TinyTokenizer):
    """Renders an assistant message's reasoning_content back before its content."""

    def apply_chat_template(self, messages, **options):
        messages = [
            {**m, "content": f"{m['reasoning_content']}</think>{m['content']}"}
            if m.get("reasoning_content")
            else m
            for m in messages
        ]
        return super().apply_chat_template(messages, **options)


def test_echoed_reasoning_content_reuses_the_generated_reply():
    reply = [256, 257, *b"Paris"]  # checking</think>Paris
    chat = ScriptedChat(reply)
    chat.model.tokenizer, chat.model.thinking = ReasoningTokenizer(), True
    messages = [{"role": "user", "content": "Where?"}]
    with listening(Qwen4Server(chat)) as port:
        chunks = stream(port, messages)
        deltas = [c["choices"][0]["delta"] for c in chunks[:-2]]
        assert "".join(d.get("reasoning_content", "") for d in deltas) == "checking"
        assert "".join(d.get("content", "") for d in deltas) == "Paris"
        prompt = chunks[-1]["usage"]["prompt_tokens"]
        messages += [
            {"role": "assistant", "content": "Paris", "reasoning_content": "checking"},
            {"role": "user", "content": "Sure?"},
        ]
        chunks = stream(port, messages)
    cached = chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached == prompt + len(reply)


@pytest.mark.parametrize("sessions", [1, 2, None])
def test_interleaved_histories_restore_echo_and_cache_in_place(sessions):
    reply = [256, 257, *b"Paris"]
    chat = ScriptedChat(reply)
    chat.model.tokenizer, chat.model.thinking = ReasoningTokenizer(), True
    live = torch.zeros(1024, dtype=torch.long)
    ring = torch.zeros(1, dtype=torch.long)

    class StatefulServer(Qwen4Server):
        def session_tensors(self, length):
            yield live[:length]
            yield ring

    def prefill(ids, start):
        if start:
            assert live[:start].tolist() == expected[:start]
            assert ring.item() == sum(expected[:start])
        live[start : start + len(ids) + len(reply)] = torch.tensor(ids + reply)
        ring[0] = live[: start + len(ids) + len(reply)].sum()

    chat.model.prefill = prefill
    histories = {name: [{"role": "user", "content": name}] for name in "ABC"}
    previous = {}
    with listening(StatefulServer(chat), sessions) as port:
        # With two slots, B is evicted before A. An invalid request between turns must not evict either.
        for name, hit in [
            ("A", False),
            ("B", False),
            ("A", True),
            ("C", False),
            ("A", True),
            ("B", sessions is None),
        ]:
            messages = histories[name]
            expected = previous.get(name, [])
            chunks = stream(port, messages)
            cached = chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert cached == (len(expected) if hit and sessions != 1 else 0)
            previous[name] = chat.cached.copy()
            messages.extend(
                [
                    {"role": "assistant", "content": "Paris", "reasoning_content": "checking"},
                    {"role": "user", "content": "Sure?"},
                ]
            )
            with request(port, [{"role": "user", "content": "x" * 1024}]) as response:
                assert response.status == 400


def test_scheduled_echo_budget_counts_both_tokenizations():
    recent = deque()
    for i in range(12):
        retain_echo(recent, EchoedReply([i], [i, i]), token_budget=36)
    assert len(recent) == 12
    retain_echo(recent, EchoedReply([77] * 10, [88] * 12), token_budget=36)
    assert [e.rendered[0] for e in recent] == [77, 11, 10, 9, 8]


def test_auto_sessions_bound_echo_only_histories():
    server = Qwen4Server(ScriptedChat())
    for token in range(5):
        server.echo = EchoedReply([token], [token])
        server.activate([token + 1], None)
    assert len(server.parked) == 1
    server.activate([4], None)
    assert server.echo == EchoedReply([4], [4])


def test_disconnected_history_keeps_echo_without_a_snapshot():
    chat = ScriptedChat([ord("x")])
    server = Qwen4Server(chat)
    body = {"messages": [{"role": "user", "content": "Retry?"}], "tools": [LOOKUP]}
    ids = server.prompt_ids(body)
    previous = EchoedReply(ids[:-2], [17])
    server.echo = previous
    handler = make_app(server, sessions=2)

    # Qwen drops all device state on each disconnect, even before an unrelated request.
    for prompt in (body, {**body, "messages": []}, body, body):
        post(handler, disconnect_on_done, **prompt)
    assert chat.model.prefills[-2:] == [(0, [17] + ids[-2:])] * 2
    assert server.echo is previous


def test_session_budget_includes_incoming_snapshot_and_preserves_longest_prefix():
    chat = ScriptedChat()
    live = torch.zeros(8, dtype=torch.uint8)

    class PrefixServer(Qwen4Server):
        def session_tensors(self, length):
            yield live[:length]

    server = PrefixServer(chat)
    server.snapshot_budget = 4
    chat.cached = [1, 2, 3]
    live.fill_(7)
    server.activate([1, 2], 2)
    chat.cached = [1, 2]
    live.fill_(8)
    # Restoring the three-byte prefix leaves no room to retain the shorter branch.
    server.activate([1, 2, 3, 4], 2)
    assert chat.cached == [1, 2, 3]
    assert live.tolist() == [7, 7, 7, 8, 8, 8, 8, 8]
    server.activate([1, 2, 5], 2)
    assert not chat.cached


def test_session_eviction_releases_storage_only_for_an_admitted_replacement(monkeypatch):
    chat = ScriptedChat()
    live = torch.zeros(6, dtype=torch.uint8)
    server = Qwen4Server(chat)
    server.snapshot_budget = 3
    monkeypatch.setattr(server, "session_tensors", lambda length: [live[:length]])
    clone = torch.Tensor.clone
    saved = []

    def track_clone(tensor):
        assert not saved or saved[-1]() is None
        result = clone(tensor)
        saved.append(weakref.ref(result))
        return result

    monkeypatch.setattr(torch.Tensor, "clone", track_clone)
    chat.cached = [1, 2, 3]
    server.activate([4], 2)
    chat.cached = [4] * 5
    server.echo = EchoedReply(chat.cached, chat.cached)
    server.activate([5], 2)
    assert saved[0]() is not None  # An oversized history must not evict a usable one.
    chat.cached = [5, 6]
    server.activate([7], 2)
    assert len(saved) == 2


@pytest.mark.parametrize("family", [InklingServer, Qwen4Server, GlimmerServer])
def test_family_session_restores_both_caches_after_ring_wrap(family):
    chat = ScriptedChat()
    length = 35
    # Fill the rows a continuation reads, then let the second request overwrite all storage.
    rows = []

    def buffer(*shape):
        return torch.zeros(shape, dtype=torch.int32)

    def kv():
        if family is GlimmerServer:
            k, v = torch.zeros((2, 2, 48, 3, 4), dtype=torch.bfloat16)
            cache = glimmer_ref.Cache(k, v)
        else:
            cache = SimpleNamespace(k=buffer(2, 3, 48, 4), v=buffer(2, 3, 48, 4))
        for x in (cache.k, cache.v):
            rows.append(x[:, :length] if family is GlimmerServer else x[:, :, :length])
        return cache

    target, draft = kv(), kv()
    chat.model.cache = target
    if family is Qwen4Server:
        for cache in (target, draft):
            cache.max_len = 48
            cache.index_k, cache.index_groups = buffer(2, 48, 4), buffer(2, 12, 4)
            rows.extend([cache.index_k[:, :length], cache.index_groups[:, :8]])
        target.tokens = buffer(48)
        target.mrope = buffer(5)
        target.conv, target.ple_conv = buffer(2, 32, 4), buffer(2, 32, 4)
        target.state = buffer(2, 16, 4)
        context = SimpleNamespace(cache=draft, features=buffer(32, 4))
        chat.model.backend = SimpleNamespace(cache=target, prefill_context=context)
        rows.extend(
            [
                target.tokens[:length],
                target.mrope,
                target.conv,
                target.ple_conv,
                target.state[:, 2],
                context.features[2],
            ]
        )
    elif family is InklingServer:
        for name in ("conv_k", "conv_v", "conv_attn", "conv_mlp"):
            ring = buffer(2, 32, 4)
            setattr(target, name, ring)
            rows.append(ring)
        chat.model.backend = Mock(spec=SpecBackend, drafter=SimpleNamespace(cache=draft))
    else:
        chat.model.drafter = SimpleNamespace(cache=draft)
    server = family(chat, Sampling(0))
    for i, row in enumerate(rows, 1):
        row.fill_(i)
    chat.cached = list(range(length))
    server.activate([99], 2)
    for row in rows:
        row.zero_()
    chat.cached = [99]
    server.activate(list(range(length + 1)), 2)
    assert chat.cached == list(range(length))
    for i, row in enumerate(rows, 1):
        assert (row == i).all()


def test_echoed_reasoning_and_call_arguments_reach_the_template():
    """An echoed reply's reasoning reaches the model, and its calls' arguments as objects: any
    that aren't a JSON object as written."""
    written = ['{"a": 1}', ' {"a": 1}', "{}", "oops", "[1]"]
    calls = [
        {"id": "c", "type": "function", "function": {"name": "f", "arguments": a}} for a in written
    ]
    echoed = {
        "role": "assistant",
        "content": None,
        "reasoning_content": "why",
        "tool_calls": calls,
    }
    (message,) = template_messages([echoed])
    assert message["reasoning_content"] == "why"
    assert [c["function"]["arguments"] for c in message["tool_calls"]] == [
        {"a": 1},
        {"a": 1},
        {},
        {"_unparsed": "oops"},
        {"_unparsed": "[1]"},
    ]


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (None, "Content-Length"),
        ("{", "Expecting property"),
        ("{}", "messages"),
        ('{"messages": [null]}', "message must be an object"),
        ('{"messages": [{"role": 1, "content": "x"}]}', "role must be a string"),
    ],
    ids=["missing-length", "invalid-json", "missing-messages", "non-object", "non-string-role"],
)
def test_malformed_request_gets_400_before_streaming(endpoint, body, error):
    port, model = endpoint
    with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as connection:
        # HTTPConnection.request would synthesize Content-Length even for an empty POST.
        connection.putrequest("POST", "/v1/chat/completions")
        if body is not None:
            connection.putheader("Content-Length", len(body))
        connection.endheaders(body.encode() if body is not None else None)
        with connection.getresponse() as response:
            assert response.status == 400 and error in response.read().decode()
    assert not model.prefills


def test_full_context_is_rejected_before_streaming(endpoint):
    port, model = endpoint
    with request(port, [{"role": "user", "content": "x" * model.max_len}]) as response:
        assert response.status == 400 and b"max_len" in response.read()
        assert not model.prefills


def test_a_context_without_room_for_a_token_is_rejected_before_streaming():
    chat = ScriptedChat()
    server = Qwen4Server(chat)
    messages = [{"role": "user", "content": "Hi"}]
    chat.model.max_len -= chat.room(server.prompt_ids({"messages": messages, "tools": [LOOKUP]}))
    with listening(server) as port, request(port, messages) as response:
        assert response.status == 400 and b"max_len" in response.read()
    assert not chat.model.prefills


def test_qwen_literal_tag_prefix_at_end_of_stream():
    chat = ScriptedChat()
    tags = ("<think>", "</think>", "<tool_call>", "</tool_call>")  # Qwen4's control tokens
    chat.model.tokenizer.pieces = ("The sign", " is ", "<", *tags)
    replies = []
    with listening(Qwen4Server(chat)) as port:  # each request streams its whole reply
        for step in (1, len(chat.tokens)):  # a token a callback, then all in one
            chat.step = step
            replies.append(stream(port, [{"role": "user", "content": "Which sign?"}]))
    for chunks in replies:
        assert "".join(c["choices"][0]["delta"]["content"] for c in chunks[:-2]) == "The sign is <"
        assert chunks[-2]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize(
    ("schema", "text", "value"),
    [
        ({"type": "string"}, "90210", "90210"),
        ({"type": ["string", "null"]}, "90210", "90210"),
        ({"type": ["string", "null"]}, "null", None),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, '{"a": 1}', '{"a": 1}'),
        ({"enum": ["1", "2"]}, "1", "1"),
        ({"$ref": "#/$defs/Zip"}, "90210", "90210"),
        ({"allOf": [{"$ref": "#/$defs/Zip"}], "default": "1"}, "90210", "90210"),
        ({"type": ["string", "integer"]}, "90210", 90210),
        ({"type": ["string", "number"]}, "3", 3),
        ({"type": ["string", "integer"]}, "true", "true"),
        ({"type": "integer"}, "10", 10),
        ({"type": "integer"}, "ten", "ten"),
        ({"anyOf": [{"type": "string"}, {"type": "array"}]}, "[1]", [1]),
        ({"$ref": "#/$defs/Loop"}, "1", 1),
        ({"type": "string"}, "9" * 5000, "9" * 5000),
        ({"type": ["string", "integer"]}, "9" * 5000, "9" * 5000),
        ({"type": ["string", "array"]}, "[" * 200_000, "[" * 200_000),
        ({"type": ["string", "number"]}, "NaN", "NaN"),
        ({"type": ["string", "number"]}, "1e400", "1e400"),
        ({"type": ["string", "number"], "enum": ["1", "2"]}, "1", "1"),
        ({"type": "string", "$ref": "#/$defs/Digits"}, "90210", "90210"),
        ({"enum": ["90210", 0]}, "90210", "90210"),
        ({"enum": ["90210", 0]}, "0", 0),
        ({"anyOf": [{"const": "90210"}, {"const": 0}]}, "90210", "90210"),
        ({"enum": ["a", 1]}, "true", True),
        ({"type": "string"}, '"quoted"', '"quoted"'),
        ({}, "10", 10),
        ({"allOf": [{"type": "number"}, {"type": "integer"}]}, "3", 3),
    ],
)
def test_argument_types_follow_the_tool_schema(schema, text, value):
    digits = {"pattern": "[0-9]+"}
    root = {
        "$defs": {"Zip": {"type": "string"}, "Digits": digits, "Loop": {"$ref": "#/$defs/Loop"}}
    }
    parsed = typed(text, schema, root)
    assert parsed == value and type(parsed) is type(value)


@pytest.mark.parametrize("server", [Qwen4Server, InklingServer])
@pytest.mark.parametrize(
    "kind, key",
    [
        ("image_url", "image_url"),
        ("input_image", "image_url"),
        ("image", "image"),
        ("video_url", "video_url"),
        ("input_audio", "input_audio"),
        ("text", "image_url"),
        ("image", "url"),
    ],
)
def test_a_family_without_images_refuses_them(server, kind, key):
    """A template can turn an image into a bare placeholder, which would get a made-up answer."""
    chat = ScriptedChat()
    rings = ("conv_k", "conv_v", "conv_attn", "conv_mlp")
    chat.model.cache = SimpleNamespace(**dict.fromkeys(rings, torch.empty(0)))
    part = {"type": kind, "text": "hi", key: {"url": "data:image/png;base64,aGk="}}
    with (
        listening(server(chat, sampling=Sampling())) as port,
        request(port, [{"role": "user", "content": [part]}]) as response,
    ):
        assert response.status == 400 and b"text only" in response.read()
    assert not chat.model.prefills


def test_an_unused_image_key_is_still_text(endpoint):
    port, model = endpoint
    part = {"type": "text", "text": "hi", "image_url": None}
    with request(port, [{"role": "user", "content": [part]}]) as response:
        assert response.status == 200
        response.read()
    assert model.prefills


def test_an_oversized_body_is_refused_unread(endpoint, monkeypatch):
    monkeypatch.setattr("mega_decode.megakernel.serve.MAX_BODY", 1 << 20)
    port, model = endpoint
    with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as connection:
        connection.putrequest("POST", "/v1/chat/completions")
        connection.putheader("Content-Length", (1 << 20) + 1)
        connection.endheaders()
        with connection.getresponse() as response:
            assert response.status == 413 and b"exceeds 1 MiB" in response.read()
    assert not model.prefills

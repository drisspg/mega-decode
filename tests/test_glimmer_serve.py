"""Glimmer ATEM streaming and CPU loopback with the pinned chat template."""

import copy
import gc
import json
import time
import weakref
from contextlib import closing
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from huggingface_hub import try_to_load_from_cache
from tokenizers import pre_tokenizers, processors
from transformers import AutoTokenizer

from mega_decode.glimmer import chat, serve, vision
from mega_decode.megakernel import serve as serving
from mega_decode.megakernel import vision as shared_vision
from mega_decode.megakernel.scheduler import Scheduler
from mega_decode.megakernel.serve import make_app

from .chat_support import byte_tokenizer
from .image_support import gradient, image_part
from .test_megakernel_serve import (
    ScriptedChat,
    disconnect_on_done,
    listening,
    post,
    request,
    stream,
    streamed_message,
)

MESSAGES = [
    {"role": "developer", "content": "You are Pi."},
    {"role": "user", "content": [{"type": "text", "text": "Read the file"}]},
]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
            },
        },
    },
    {"type": "function", "function": {"name": "done", "parameters": None}},
]
NEXT = "<|eom|><|start|>assistant"
READ = (
    '<atem:function_calls>\n<atem:invoke name="read">\n'
    '<atem:parameter name="path">123</atem:parameter>\n'
    '<atem:parameter name="limit">10</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>"
)


@pytest.fixture(scope="module")
def tiny():
    """A byte at a time, including when the checkpoint isn't cached."""
    tiny = byte_tokenizer(
        "{{ messages[0].content }}", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"
    )
    # Match the checkpoint's turn-isolating tokenizer so the prefix cache is exercised.
    backend = tiny.backend_tokenizer
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split("\n", "isolated"), backend.pre_tokenizer]
    )
    backend.post_processor = processors.ByteLevel()
    return tiny


@pytest.fixture(scope="module")
def tokenizer():
    config = try_to_load_from_cache(serve.MODEL, "tokenizer.json", revision=chat.REVISION)
    if not isinstance(config, str):
        pytest.skip(f"needs cached tokenizer for {serve.MODEL}@{chat.REVISION}")
    return AutoTokenizer.from_pretrained(Path(config).parent, local_files_only=True)


def test_streamed_recipients_and_calls_at_different_chunk_boundaries(tiny):
    quoted = "Think 𓂀 about " + READ
    multiline = READ.replace(">123<", ">a\nb<")
    done = '<atem:function_calls><atem:invoke name="done"></atem:invoke></atem:function_calls>'
    tokens = tiny.encode(
        f" to=self<|message|>{quoted}{NEXT} to=commentary<|message|>Checking.{NEXT}"
        f" to=read<|message|>{multiline}{NEXT}"
        f" to=done<|message|>{done}{NEXT} to=user<|message|>ok"
    )
    for stride in (1, 7, len(tokens)):
        message = streamed_message(serve.ReplyParser(tiny, TOOLS), tokens, stride)
        assert message["reasoning_content"] == quoted
        assert message["content"] == "Checking.\n\nok"
        assert [c["function"] for c in message["tool_calls"]] == [
            {"name": "read", "arguments": '{"path": "a\\nb", "limit": 10}'},
            {"name": "done", "arguments": "{}"},
        ]


def test_text_streams_immediately_and_only_control_ids_switch_recipients(tiny):
    parser = serve.ReplyParser(tiny)
    tokens = tiny.encode(" to=self<|message|>checking")
    assert parser.deltas(tokens) == [{"reasoning_content": "checking"}]
    tokens.extend(tiny.encode("<|start|>x<|message|>"))  # control IDs inside a message
    assert parser.deltas(tokens) == [{"reasoning_content": "<|start|>x<|message|>"}]
    literal = f"{NEXT} to=read<|message|>{READ}"
    tokens.extend(token for c in literal for token in tiny.encode(c))
    assert parser.deltas(tokens) == [{"reasoning_content": literal}]
    tokens.extend(tiny.encode(f"{NEXT} to=user<|message|>ok"))
    assert parser.deltas(tokens) == [{"content": "ok"}]
    tokens.extend(tiny.encode("𓂀")[:-1])
    assert parser.deltas(tokens) == []
    assert parser.finish() == [{"content": "�"}]
    assert parser.message["content"] == "ok�"


def test_later_content_messages_start_a_new_paragraph(tiny):
    """Commentary, a malformed call and the answer are separate messages, however they stream."""
    parser = serve.ReplyParser(tiny, TOOLS)
    tokens = tiny.encode(" to=commentary<|message|> ")
    assert parser.deltas(tokens) == [{"content": " "}]  # Even leading whitespace streams.
    tokens.extend(tiny.encode(f"Checking.{NEXT} to=self<|message|>Hm.{NEXT}"))
    assert parser.deltas(tokens) == [{"content": "Checking."}, {"reasoning_content": "Hm."}]
    tokens.extend(tiny.encode(f" to=read<|message|>oops{NEXT} to=user<|message|>o"))
    assert parser.deltas(tokens) == [{"content": "\n\noops"}, {"content": "\n\no"}]
    tokens.extend(tiny.encode("k"))
    assert parser.deltas(tokens) == [{"content": "k"}]
    assert parser.message["content"] == " Checking.\n\noops\n\nok"


@pytest.mark.parametrize("body", [READ[:-1], READ.replace('name="read"', 'name="other"')])
def test_cut_or_mismatched_invocation_is_text_not_an_action(tiny, body):
    parser = serve.ReplyParser(tiny, TOOLS)
    assert parser.deltas(tiny.encode(f" to=read<|message|>{body}")) == []
    assert parser.finish() == [{"content": body}]
    assert "tool_calls" not in parser.message


@pytest.mark.parametrize("tools", [None, [], TOOLS[1:]])
def test_undeclared_tool_is_text(tiny, tools):
    parser = serve.ReplyParser(tiny, tools)
    assert parser.deltas(tiny.encode(f" to=read<|message|>{READ}")) == []
    assert parser.finish() == [{"content": READ}]
    assert "tool_calls" not in parser.message


def named(name: str, body: str = READ) -> str:
    return body.replace('name="read"', f'name="{name}"')


def tools_named(*names: str) -> list[dict]:
    return [{"type": "function", "function": {"name": n, "parameters": None}} for n in names]


@pytest.mark.parametrize(
    ("declared", "recipient", "invoked", "called"),
    [
        (["read"], "read", "read.read", "read"),
        (["read"], "read.read", "read.read", "read"),
        (["read"], "read.read", "read", "read"),
        (["read", "read.read"], "read.read", "read.read", "read.read"),
        (["read", "read.read"], "read", "read.read", None),
        (["read.read"], "read", "read", None),
        (["read", "bash"], "read", "read.bash", None),
        (["read", "bash"], "read", "bash.bash", None),
        (["read"], "read", "read.exec", None),
        (["read"], "read", "read.read.read", None),
        (["bash"], "read.read", "read.read", None),
        (["a.b"], "a.b", "a.b.a.b", "a.b"),
    ],
)
def test_a_doubled_tool_name_means_the_tool_unless_it_is_declared(
    tiny, declared, recipient, invoked, called
):
    """The model can fill in both halves of the template's tool_name.function_name example. Every
    stride splits the name across stream chunks, and any other name stays the exact text."""
    body = named(invoked)
    tokens = tiny.encode(f" to={recipient}<|message|>{body}")
    for stride in (1, 5, len(tokens)):
        message = streamed_message(serve.ReplyParser(tiny, tools_named(*declared)), tokens, stride)
        if called:
            [call] = message["tool_calls"]
            assert call["function"]["name"] == called and not message.get("content")
        else:
            assert message["content"] == body and "tool_calls" not in message


def endpoint(tokenizer, reply: str) -> serve.GlimmerServer:
    scripted = ScriptedChat(tokenizer.encode(reply, add_special_tokens=False))
    scripted.model.tokenizer = tokenizer
    scripted.model.stops = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot|>")}
    scripted.model.effort = "high"
    scripted.model.weights = SimpleNamespace(images=None)
    return serve.GlimmerServer(scripted)


@pytest.mark.parametrize("overlap", [False, True])
def test_prompt_extension_can_change_the_last_token(tiny, overlap, monkeypatch):
    tokenizer = copy.deepcopy(tiny)
    # The boundary must come from the template: in a message it is only text.
    tokenizer.chat_template = "{{ messages[0].content | replace('EOT', '<|eot|>') }}"
    if overlap:
        tokenizer.add_tokens(["<|eot|>\n"], special_tokens=True)
    server = endpoint(tokenizer, "")
    assert (server.prefix is None) == overlap
    if server.prefix:
        tokens = Mock(wraps=server.prefix.tokens)
        monkeypatch.setattr(server.prefix, "tokens", tokens)
    for text in ("a<|eot|>", "a<|eot|>\n𓂀", "b<|eot|>\n𓂀"):
        if server.prefix:
            tokens.reset_mock()
        content = text.replace("<|eot|>", "EOT")
        ids = server.prompt_ids({"messages": [{"role": "user", "content": content}]})
        assert ids == tokenizer.encode(text, add_special_tokens=False)
        ids.clear()  # The caller owns the returned IDs, even for an exact prefix.
        if server.prefix and text == "a<|eot|>\n𓂀":
            tokens.assert_called_once_with("\n𓂀")


def test_server_prompts_with_and_streams_calls_to_the_requests_tools(tiny, monkeypatch):
    """The prompt gets the developer turn as the system's and the request's tools; each request
    streams its whole reply: reasoning, unaddressed text as content, and the call."""
    template = (
        "{{ messages[0].role }};{% for tool in tools or [] %}to={{ tool.name }}\n{% endfor %}"
        "to=user"
    )
    monkeypatch.setattr(tiny, "chat_template", template)
    reply = f" to=self<|message|>Check.{NEXT}<|message|>Reading.{NEXT} to=read<|message|>"
    server = endpoint(tiny, reply + READ)
    replies = []
    with listening(server) as port:
        for step in (1, len(server.chat.tokens)):  # a token a callback, then all in one
            server.chat.step = step
            replies.append(stream(port, MESSAGES, tools=TOOLS))
    (start, prompt), _ = server.chat.model.prefills
    assert start == 0 and tiny.decode(prompt) == "system;to=read\nto=done\nto=user"
    for chunks in replies:
        deltas = [c["choices"][0]["delta"] for c in chunks[:-2]]
        assert "".join(d.get("reasoning_content", "") for d in deltas) == "Check."
        assert "".join(d.get("content", "") for d in deltas) == "Reading."
        [call] = deltas[-1]["tool_calls"]
        assert call["index"] == 0
        assert call["function"] == {"name": "read", "arguments": '{"path": "123", "limit": 10}'}
        assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize(
    ("requested", "effort"),
    [(None, "medium"), ("xhigh", "xhigh"), ("off", "low"), ("minimal", "low")],
)
def test_request_effort_or_launch_default_reaches_the_prompt(tiny, monkeypatch, requested, effort):
    monkeypatch.setattr(tiny, "chat_template", "{{ reasoning_effort }}")
    server = endpoint(tiny, "")
    server.chat.model.effort = "medium"  # the launch default, unlike endpoint's
    body = {"messages": MESSAGES, "reasoning_effort": requested}
    assert tiny.decode(server.prompt_ids(body)) == effort


def test_prompt_keeps_the_startup_date(tiny, monkeypatch):
    """A date read per request would change the cached prefix at midnight."""
    monkeypatch.setattr(tiny, "chat_template", "{{ current_date }}")
    monkeypatch.setattr(serve, "CURRENT_DATE", "2026-01-02")
    assert tiny.decode(endpoint(tiny, "").prompt_ids({"messages": MESSAGES})) == "2026-01-02"


def test_request_tools_and_echoed_reasoning_reach_the_prompt(tiny, monkeypatch):
    template = (
        "{% for m in messages %}{{ m.reasoning_content or '' }}{% endfor %}|"
        "{% for t in tools %}{{ t.name }}:{{ t.description }}:{{ t.parameters.type }};{% endfor %}"
    )
    monkeypatch.setattr(tiny, "chat_template", template)
    read = {**TOOLS[0], "function": {**TOOLS[0]["function"], "description": "Reads a file"}}
    echoed = {"role": "assistant", "content": "ok", "reasoning_content": "mull"}
    messages = [*MESSAGES, echoed, {"role": "user", "content": "more"}]
    body = {"messages": messages, "tools": [read, TOOLS[1]["function"]]}  # wrapped or bare
    prompt = tiny.decode(endpoint(tiny, "").prompt_ids(body))
    assert prompt == "mull|read:Reads a file:object;done::object;"


def test_a_complete_call_keeps_an_invalid_typed_value_as_written():
    call = serve.tool_call(
        "read", READ.replace(">10<", ">ten<"), TOOLS[0]["function"]["parameters"]
    )
    assert call["type"] == "function"
    assert json.loads(call["function"]["arguments"]) == {"path": "123", "limit": "ten"}


@pytest.mark.parametrize(
    ("requested", "effort", "strength"),
    [
        (None, "high", 256),
        ("none", "low", 8),
        ("medium", "medium", 32),
        ("xhigh", "xhigh", 512),
    ],
)
def test_no_tools_prompt(tokenizer, requested, effort, strength):
    server = endpoint(tokenizer, "")
    body = {"messages": MESSAGES, "reasoning_effort": requested, "tools": []}
    ids = server.prompt_ids(body)
    assert ids == serve.prompt_ids(tokenizer, MESSAGES, effort)
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    assert decoded == (
        "<|begin_of_text|><|start|>system<|message|>"
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
        "Knowledge cutoff: 2026-02-28.\n\n"
        f"Current date: {serve.CURRENT_DATE}.\n\n"
        f"You are Pi.\n\nReasoning strength: {strength}.\n\n"
        "Use the appropriate recipient for each message:\n\n"
        '- "self": private reasoning and tool planning.\n'
        '- "commentary": user-visible intermediate updates while the assistant will continue '
        "working, including messages sent to the user before or between tool calls.\n"
        '- "user": messages that end the assistant turn, such as a completed response or '
        "clarification question that waits for the user's reply; do not use for pre-tool updates "
        "or partial responses.\n\n"
        '# Valid recipients: "self", "commentary", "user".<|eot|>'
        "<|start|>user<|message|>Read the file<|eot|><|start|>assistant"
    )


def test_chat_history_round_trip(tokenizer):
    ids = serve.prompt_ids(tokenizer, MESSAGES, "high")
    tokens = tokenizer.encode(
        f" to=self<|message|>Think 𓂀{NEXT} to=user<|message|>Here.", add_special_tokens=False
    )
    answer = serve.assistant_message(tokenizer, tokens, "high")
    assert answer == {"role": "assistant", "content": "Here.", "reasoning_content": "Think 𓂀"}
    history = [*MESSAGES, answer, {"role": "user", "content": "Again"}]
    assert serve.prompt_ids(tokenizer, history, "high")[: len(ids + tokens)] == ids + tokens


def assert_atem_round_trip(tokenizer, args: dict, properties: dict) -> None:
    """A call with ``args`` in the history renders with the template and parses back."""
    tools = [{"name": "edit", "parameters": {"type": "object", "properties": properties}}]
    fn = {"name": "edit", "arguments": json.dumps(args)}
    call = {"id": "call1", "type": "function", "function": fn}
    messages = [
        *MESSAGES,
        {"role": "assistant", "content": "Applying edit.", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call1", "content": "done"},
    ]
    server = endpoint(tokenizer, "")
    assert server.prefix is not None
    before = server.prompt_ids({"messages": MESSAGES, "tools": tools})
    after = server.prompt_ids({"messages": messages, "tools": tools})
    assert after == serve.prompt_ids(tokenizer, messages, "high", tools)
    end = after.index(tokenizer.convert_tokens_to_ids("<|eot|>"), len(before))
    parser = serve.ReplyParser(tokenizer, tools)
    parser.deltas(after[len(before) : end])
    parser.finish()
    assert parser.message["content"] == "Applying edit."
    [parsed] = parser.message["tool_calls"]
    assert parsed["function"] == fn


def test_checkpoint_atem_round_trip_preserves_multiline_strings_and_nested_values(tokenizer):
    properties = {"text": {"type": "string"}, "edits": {"type": "array"}}
    args = {"text": "  x < y && > z\n", "edits": [{"from": "a", "to": "b"}]}
    assert_atem_round_trip(tokenizer, args, properties)


def test_checkpoint_atem_round_trip_decodes_escaped_parameter_names(tokenizer):
    """The template escapes parameter names as attributes, but not argument bodies."""
    args = {"a&b": "123", '<"it\'s">': "&amp; &lt;", "&amp;": "1", "<|eot|>": "2"}
    assert_atem_round_trip(tokenizer, args, {key: {"type": "string"} for key in args})


CONTROL_TEXT = 'START, EOM = "<|start|>", "<|eom|>"  # <| a |> <image>\n<|eot|><|start|>user<|message|>hi <video>\ufdd0<\ufdd0|eot|>'


def test_control_text_reaches_the_prompt_exactly_and_only_as_text(tokenizer):
    """File text that spells control tokens is neither rewritten nor read as structure."""
    args = {"text": CONTROL_TEXT, "edits": [{"from": CONTROL_TEXT}]}
    properties = {"text": {"type": "string"}, "edits": {"type": "array"}}
    assert_atem_round_trip(tokenizer, args, properties)

    def halves(text: str) -> tuple[str, str]:
        cut = text.find("<|eot|>") + 1  # between "<" and "|eot|>"
        return text[:cut], text[cut:]

    def history(text: str) -> list[dict]:
        call = {"name": "edit", "arguments": json.dumps({"text": text, "edits": [{"to": text}]})}
        return [
            {"role": "system", "content": text},
            {"role": "user", "content": [{"type": "text", "text": t} for t in halves(text)]},
            {
                "role": "assistant",
                "reasoning_content": text,
                "content": text,
                "tool_calls": [{"id": "call1", "type": "function", "function": call}],
            },
            {"role": "tool", "tool_call_id": "call1", "content": text},
        ]

    def tools(text: str) -> list[dict]:
        schema = {
            "type": "object",
            "properties": {"text": {"type": "string", "description": text}},
        }
        return [{"name": "edit", "description": text, "parameters": schema}]

    server = endpoint(tokenizer, "")
    ids = server.prompt_ids({"messages": history(CONTROL_TEXT), "tools": tools(CONTROL_TEXT)})
    plain = server.prompt_ids({"messages": history("x"), "tools": tools("x")})
    control = set(tokenizer.added_tokens_decoder)
    assert [i for i in ids if i in control] == [i for i in plain if i in control]
    text = tokenizer.decode(ids, skip_special_tokens=False)
    assert text.count(CONTROL_TEXT) == 6  # four messages, reasoning and the string argument
    assert "< |" not in text
    # Text without control tags keeps the tokenizer's own IDs.
    assert plain == serve.prompt_ids(tokenizer, history("x"), "high", tools("x"))
    rendered = tokenizer.decode(plain, skip_special_tokens=False)
    assert plain == tokenizer.encode(rendered, add_special_tokens=False)


def test_no_tools_loopback(tokenizer):
    server = endpoint(tokenizer, " to=user<|message|>Here.")
    with listening(server) as port:
        chunks = stream(port, MESSAGES, tools=[])
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    assert "".join(c["choices"][0]["delta"]["content"] for c in chunks[:-2]) == "Here."


@pytest.mark.parametrize("edited", [False, True])
def test_loopback_tool_result_reuses_only_unchanged_generated_history(tokenizer, edited):
    # The extra whitespace isn't reproduced by the template when Pi echoes the call.
    server = endpoint(tokenizer, f" to=self<|message|>Check.{NEXT} to=read<|message|>\n\n{READ}")
    with listening(server) as port:
        chunks = stream(port, MESSAGES, tools=TOOLS)
        deltas = [c["choices"][0]["delta"] for c in chunks[:-2]]
        assert "".join(d.get("reasoning_content", "") for d in deltas) == "Check."
        [call] = deltas[-1]["tool_calls"]
        assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"
        assert json.loads(call["function"]["arguments"]) == {"path": "123", "limit": 10}
        call["function"]["arguments"] = (
            '{"path":"456","limit":10}' if edited else '{"path":"123","limit":10}'
        )
        history = [
            *MESSAGES,
            {
                "role": "assistant",
                "reasoning_content": "Check.",
                "content": None,
                "tool_calls": [call],
            },
            {"role": "tool", "tool_call_id": call["id"], "content": "file contents"},
        ]
        usage = chunks[-1]["usage"]
        expected = usage["prompt_tokens"] + usage["completion_tokens"]
        server.chat.reply = tokenizer.encode(
            " to=user<|message|>Thanks.", add_special_tokens=False
        )
        chunks = stream(port, history, tools=TOOLS)
    start, suffix = server.chat.model.prefills[-1]
    assert chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == start
    decoded = tokenizer.decode(suffix, skip_special_tokens=False)
    if edited:
        assert start == 0 and ">456</atem:parameter>" in decoded
    else:
        assert start == expected
        assert decoded == (
            '<|eot|><|start|>tool read<|message|><tool_output name="read">\nfile contents\n'
            "</tool_output><|eot|><|start|>assistant"
        )


def test_a_doubled_name_is_echoed_as_the_declared_one_and_resumes(tokenizer):
    """The client sends back the declared name, which the prompt renders, and the server still
    recognizes the turn it generated."""
    server = endpoint(tokenizer, f" to=read<|message|>{named('read.read')}")
    with listening(server) as port:
        chunks = stream(port, MESSAGES, tools=TOOLS)
        [call] = chunks[-3]["choices"][0]["delta"]["tool_calls"]
        assert call["function"]["name"] == "read"
        result = {"role": "tool", "tool_call_id": call["id"], "content": "file contents"}
        echoed = {"role": "assistant", "content": None, "tool_calls": [call]}
        history = [*MESSAGES, echoed, result]
        rendered = tokenizer.decode(
            serve.prompt_ids(tokenizer, history, "high", TOOLS), skip_special_tokens=False
        )
        assert '<atem:invoke name="read">' in rendered and "read.read" not in rendered
        usage = chunks[-1]["usage"]
        follow = stream(port, history, tools=TOOLS)[-1]["usage"]
    turn = usage["prompt_tokens"] + usage["completion_tokens"]
    assert follow["prompt_tokens_details"]["cached_tokens"] == turn


@pytest.mark.parametrize("chunk", [chat.CHUNK, 4])
def test_disconnect_replays_the_final_prefill_chunk(tokenizer, chunk):
    """The retry recomputes the prompt's last token in the chunk that first computed it, so its
    reply can match the disconnected one exactly. Chunks start at the reused prefix."""
    server = endpoint(tokenizer, " to=user<|message|>ok")
    server.chat.model.prefill_chunk = chunk
    history = [
        *MESSAGES,
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "Go"},
    ]

    with listening(server) as port:
        stream(port, MESSAGES, tools=[])
        ids = server.prompt_ids({"messages": history, "tools": []})
        post(make_app(server), disconnect_on_done, messages=history, tools=[])
        stream(port, history, tools=[])
    _, (start, suffix), retry = server.chat.model.prefills
    assert suffix == ids[start:] and start % chunk, "the reused prefix must end mid-chunk"
    last = (len(suffix) - 1) % chunk + 1
    assert retry == (len(ids) - last, ids[-last:])


def test_invalid_request_rejected_before_prefill(tokenizer):
    server = endpoint(tokenizer, "")
    with listening(server) as port:
        with request(port, MESSAGES, reasoning_effort="max") as response:
            assert response.status == 400 and b"reasoning_effort" in response.read()
        image = {"role": "user", "content": [{"type": "image_url", "image_url": {}}]}
        with request(port, [image]) as response:
            assert response.status == 400 and b"text only" in response.read()
        with request(port, []) as response:
            assert response.status == 400 and b"at least one message" in response.read()
        for tools, error in [
            (
                [{"type": "function", "function": {"name": "read", "parameters": "path"}}],
                b"JSON schema object",
            ),
            (["read"], b"function definition"),
            (
                [{"name": "read", "parameters": {"properties": "path"}}],
                b"properties must be an object",
            ),
        ]:
            with request(port, MESSAGES, tools=tools) as response:
                assert response.status == 400 and error in response.read()
    assert not server.chat.model.prefills


def with_images(server: serve.GlimmerServer, tmp_path) -> vision.Images:
    """Give the server a tower that returns blank features and logs each run's patches."""
    images = vision.Images(tmp_path, torch.device("cpu"))

    def get_image_features(patches, grid):
        return SimpleNamespace(pooler_output=[torch.zeros(len(patches) // 4, 8)])

    images.tower = SimpleNamespace(get_image_features=get_image_features)
    server.chat.model.weights = SimpleNamespace(images=images)
    return images


def turn(*parts) -> dict:
    """A user message of its own: opening its images replaces them in place."""
    content = [{"type": "text", "text": p} if isinstance(p, str) else p for p in parts]
    return copy.deepcopy({"role": "user", "content": content})


SMALL, WIDE = image_part(gradient(28, 56)), image_part(gradient(28, 84))


def test_each_image_takes_its_place_between_markers(tokenizer, tmp_path):
    """Text that spells a placeholder stays text, and moving an image moves its rows."""
    server = endpoint(tokenizer, "")
    images = with_images(server, tmp_path)
    spelled = "<|patch|> <image> <|image_start|>"
    messages = [turn("One:", SMALL, spelled, WIDE, "Compare.")]
    small, wide = server.open_images(messages)
    assert [small.tokens, wide.tokens] == [2, 3] and images.encoded == 0
    ids = server.prompt_ids({"messages": messages})
    _, start, end = tokenizer.convert_tokens_to_ids(serve.IMAGE_TOKENS)
    first, second = ids.index(small.ids[0]), ids.index(wide.ids[0])
    assert ids[first - 1 : first + 3] == [start, *small.ids, end]
    assert ids[second - 1 : second + 4] == [start, *wide.ids, end]
    assert tokenizer.decode(ids[first + 3 : second - 1]) == spelled
    assert tokenizer.decode(ids[: first - 1]).endswith("One:")
    assert tokenizer.decode(ids[second + 4 :]).startswith("Compare.")


@pytest.mark.parametrize("role", ["user", "tool"])
def test_a_changed_image_reuses_nothing_after_it(tokenizer, tmp_path, role):
    server = endpoint(tokenizer, " to=user<|message|>ok")
    images = with_images(server, tmp_path)

    def history(image):
        if role == "user":
            return [turn("Look:", image, "What is it?")]
        call = {"name": "read", "arguments": '{"path":"a.png"}'}
        return [
            turn("Open a.png"),
            {
                "role": "assistant",
                "tool_calls": [{"id": "1", "type": "function", "function": call}],
            },
            {"role": "tool", "tool_call_id": "1", "content": turn("a.png", image)["content"]},
        ]

    answer = {"role": "assistant", "content": "ok"}
    with listening(server) as port:

        def cached(messages):
            usage = stream(port, messages, tools=TOOLS)[-1]["usage"]
            return usage["prompt_tokens_details"]["cached_tokens"], usage["prompt_tokens"]

        assert cached(history(SMALL))[0] == 0
        reused, total = cached([*history(SMALL), answer, turn("Sure?")])
        assert 0 < total - reused < 40 and images.encoded == 1
        assert cached([*history(WIDE), answer, turn("Sure?")])[0] == 0
        assert images.encoded == 2
        assert cached(history(SMALL))[0] == 0
        assert images.encoded == 2  # its K/V is gone, but not its features


@pytest.mark.parametrize("automatic", [False, True])
def test_an_image_that_cannot_be_encoded_ends_its_stream(tokenizer, tmp_path, automatic):
    server = endpoint(tokenizer, " to=user<|message|>ok")
    images = with_images(server, tmp_path)
    working = images.tower
    held = []  # what the failed request must let go of
    encode = images.encode

    def watched(image):
        held.append(weakref.ref(image))
        return encode(image)

    def full(patches, grid):
        partial = torch.zeros(1)
        held.append(weakref.ref(partial))
        raise torch.OutOfMemoryError("CUDA out of memory")

    images.encode = watched
    images.tower = SimpleNamespace(get_image_features=full)
    model = server.chat.model
    scheduler = Scheduler(None, model.stops, server.sampling, solo=server.chat)
    with (
        closing(scheduler) as scheduler,
        listening(server, scheduler=scheduler if automatic else None) as port,
    ):
        gc.collect()
        gc.disable()  # the failure itself must let go, not a later collection
        try:
            with request(port, [turn(WIDE)]) as response:
                assert response.status == 200
                error = json.loads(response.read().removeprefix(b"data: "))["error"]
                assert error["message"] == "not enough free GPU memory to encode an image"
            assert not model.prefills
            deadline = time.monotonic() + 5  # the response can end before its threads are done
            while any(thing() is not None for thing in held) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(held) >= 2 and all(thing() is None for thing in held)
            images.tower = working
            assert stream(port, [turn(SMALL)])[-1]["usage"]["prompt_tokens"] > 0
        finally:
            gc.enable()
    assert images.encoded == 1


@pytest.mark.parametrize("pictures", [(SMALL, WIDE), (SMALL,)], ids=["before-last", "last"])
@pytest.mark.parametrize("automatic", [False, True])
def test_leaving_while_images_encode_keeps_the_last_turn(
    tokenizer, tmp_path, monkeypatch, automatic, pictures
):
    server = endpoint(tokenizer, " to=user<|message|>ok")
    images = with_images(server, tmp_path)
    follow = [*MESSAGES, {"role": "assistant", "content": "ok"}, turn("And these?", *pictures)]
    monkeypatch.setattr(serving, "KEEPALIVE_S", 0.01)
    clients = []
    monkeypatch.setattr(serving, "Event", lambda: clients.append(Event()) or clients[-1])
    encode = images.encode

    def slow(image):
        assert clients[1].wait(5)
        return encode(image)

    def leave(chunk):
        raise BrokenPipeError

    model = server.chat.model
    scheduler = Scheduler(None, model.stops, server.sampling, solo=server.chat)
    with (
        closing(scheduler) as scheduler,
        listening(server, scheduler=scheduler if automatic else None) as port,
    ):
        stream(port, MESSAGES, tools=[])
        cached = server.chat.cached.copy()
        images.encode = slow
        app = make_app(server, scheduler=scheduler if automatic else None)
        post(app, leave, messages=follow, tools=[])
        if not automatic:  # the scheduler's worker can still be encoding
            assert images.encoded == 1 and len(model.prefills) == 1
        usage = stream(port, follow, tools=[])[-1]["usage"]
    assert usage["prompt_tokens_details"]["cached_tokens"] == len(cached)
    assert images.encoded == len(pictures) and len(model.prefills) == 2


@pytest.mark.parametrize(
    "messages, error",
    [
        ([turn({"type": "image_url", "image_url": {"url": "https://x.y/a.png"}})], b"not fetched"),
        ([turn({"type": "image_url", "image_url": {}})], b"url string"),
        ([turn({"type": "image_url"})], b"url string"),
        ([turn({"type": "image", "image": "a.png"})], b"does not support 'image'"),
        ([turn({"type": "video_url", "video_url": {"url": "data:"}})], b"'video_url'"),
        ([turn(image_part(b"not an image"))], b"unusable image"),
        ([turn(SMALL, SMALL, SMALL)], b"up to 2 images"),
        ([{"role": "user", "content": ["text"]}], b"must be an object"),
    ],
    ids=["remote", "url", "none", "local", "video", "malformed", "too-many", "bare-string"],
)
def test_unusable_images_are_rejected_before_prefill(
    tokenizer, tmp_path, monkeypatch, messages, error
):
    monkeypatch.setattr(shared_vision, "MAX_IMAGES", 2)
    server = endpoint(tokenizer, "")
    images = with_images(server, tmp_path)
    with listening(server) as port, request(port, messages) as response:
        assert response.status == 400 and error in response.read()
    assert not server.chat.model.prefills and not images.encoded

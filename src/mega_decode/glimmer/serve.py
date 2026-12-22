"""Muse Glimmer's text chat template and streamed ATEM replies.

The prompt ends at ``<|start|>assistant``. Each message continues with
`` to=RECIPIENT<|message|>BODY``. The model can address itself, ``commentary``, a tool or the user;
``<|eom|>`` separates messages within a reply, whereas ``<|eot|>`` stops generation.
"""

import json
import re
import uuid
from collections.abc import Iterator
from datetime import date
from io import StringIO
from typing import TYPE_CHECKING

import torch
from tokenizers.decoders import DecodeStream

from mega_decode.megakernel import serve

if TYPE_CHECKING:
    from . import ref

MODEL = "meta-models/Muse-Glimmer-1.5-30B"
EFFORTS = ("low", "medium", "high", "xhigh")
# Fixed at startup: a date that changed at midnight would rewrite the system turn and so
# invalidate every session's cached prefix.
CURRENT_DATE = date.today().isoformat()
START, MESSAGE, EOM = "<|start|>", "<|message|>", "<|eom|>"
TEXT_FIELDS = {"self": "reasoning_content", "commentary": "content", "user": "content"}


# What the template's esc rewrites, as in "< |", to keep caller text from forming control tokens.
# Quoting keeps the text exact instead, so the model can copy it into an edit.
REWRITTEN = re.compile(r"<\||<image>|<video>")


def functions(tools: list[dict] | None) -> list[dict]:
    """Fill the fields Glimmer's template serializes even for a parameterless function."""
    result = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            raise TypeError("each tool must be a function definition")
        fn = {"description": "", **tool.get("function", tool)}
        if fn.get("parameters") is None:
            fn["parameters"] = {"type": "object"}
        if not isinstance(fn["parameters"], dict):
            raise TypeError("function parameters must be a JSON schema object")
        result.append(fn)
    return result


def joined(message: dict) -> dict:
    """Join text parts first: a control tag could span two of them."""
    content = message.get("content")
    if not isinstance(content, list):
        return message
    return {**message, "content": "".join(part.get("text", "") for part in content)}


def render(
    tokenizer,
    messages: list[dict],
    effort: str,
    tools: list[dict] | None,
    generation_prompt: bool,
    prefix: serve.TokenPrefix | None = None,
) -> list[int]:
    if effort in ("off", "none", "minimal"):
        effort = "low"  # Glimmer has no non-reasoning mode.
    if effort not in EFFORTS:
        raise ValueError(f"Glimmer reasoning_effort must be one of {', '.join(EFFORTS)}")
    if not messages:
        raise ValueError("Glimmer needs at least one message")
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(part["type"] != "text" for part in content):
            raise ValueError("Glimmer supports text messages only")
    return serve.template_ids(
        tokenizer,
        serve.quote([joined(message) for message in messages], REWRITTEN),
        prefix,
        quoted=True,
        tools=serve.quote(functions(tools), REWRITTEN) or None,
        reasoning_effort=effort,
        current_date=CURRENT_DATE,
        add_generation_prompt=generation_prompt,
    )


def prompt_ids(
    tokenizer, messages: list[dict], effort: str, tools: list[dict] | None = None
) -> list[int]:
    return render(tokenizer, serve.template_messages(messages), effort, tools, True)


# ATEM deliberately isn't XML: the template writes string values unescaped and verbatim.
INVOKE = re.compile(r'\s*<atem:function_calls>\s*<atem:invoke name="([^"]+)">')
PARAMETER = re.compile(r'\s*<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', re.DOTALL)
END = re.compile(r"\s*</atem:invoke>\s*</atem:function_calls>\s*")
# What the template's esc_attr writes for each character in a function or parameter name.
ATTRIBUTE_ESCAPES = {"&amp;": "&", "&quot;": '"', "&#39;": "'", "&lt;": "<", "&gt;": ">"}
ATTRIBUTE_ESCAPE = re.compile("|".join(ATTRIBUTE_ESCAPES))


def attribute(value: str) -> str:
    """A name as the template's esc_attr received it, in one pass: ``&amp;lt;`` is ``&lt;``."""
    return ATTRIBUTE_ESCAPE.sub(lambda escape: ATTRIBUTE_ESCAPES[escape[0]], value)


def tool_call(recipient: str, body: str, parameters: dict) -> dict | None:
    """Accept only a complete invocation addressed to the named tool, which declares its
    ``parameters`` schema."""
    schemas = parameters.get("properties", {})
    invoke = INVOKE.match(body)
    if not invoke or attribute(invoke[1]) != recipient:
        return None
    pos = invoke.end()
    arguments = {}
    while parameter := PARAMETER.match(body, pos):
        key, value = parameter.groups()
        key = attribute(key)
        # The template writes strings bare. Invalid arguments stay as written.
        arguments[key] = serve.typed(value, schemas.get(key), parameters)
        pos = parameter.end()
    if not END.fullmatch(body, pos):
        return None
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {"name": recipient, "arguments": json.dumps(arguments)},
    }


class ReplyParser(serve.StreamingReply):
    """Stream text by recipient, buffering just the current header or ATEM invocation.

    Only control token IDs switch channels. A quoted call in reasoning or a truncated
    invocation must never become a tool action.
    """

    def __init__(self, tokenizer, tools: list[dict] | None = None):
        self.tokenizer = tokenizer.backend_tokenizer
        self.decoder = DecodeStream()
        self.tags = {tokenizer.convert_tokens_to_ids(tag): tag for tag in (START, MESSAGE, EOM)}
        self.eom = tokenizer.convert_tokens_to_ids(EOM)
        self.parameters = {}
        for fn in functions(tools):
            properties = fn["parameters"].get("properties", {})
            if not isinstance(properties, dict):
                raise TypeError("function parameter properties must be an object")
            self.parameters[fn["name"]] = fn["parameters"]
        self.consumed = 0
        self.recipient: str | None = None  # None while reading the header
        self.buffer = StringIO()
        self.content_separator = ""  # divides this message's content from an earlier one's
        self.text = {field: StringIO() for field in TEXT_FIELDS.values()}
        self.calls: list[dict] = []

    @property
    def message(self) -> dict:
        message = {"role": "assistant", "content": None}
        message.update(
            (field, text.getvalue()) for field, text in self.text.items() if text.tell()
        )
        if self.calls:
            message["tool_calls"] = self.calls.copy()
        return message

    def deltas(self, tokens: list[int]) -> list[dict]:
        new = tokens[self.consumed :]
        self.consumed = len(tokens)
        return self.parse(new)

    def finish(self) -> list[dict]:
        # Chat removes the stop. Close the final message and flush incomplete UTF-8.
        return self.parse([self.eom])

    def parse(self, tokens: list[int]) -> list[dict]:
        deltas = []
        start = 0
        for i, token in enumerate(tokens):
            tag = self.tags.get(token)
            # Inside a message only EOM has meaning, even in unescaped ATEM arguments.
            if self.recipient is not None and tag != EOM:
                tag = None
            if not tag and i + 1 < len(tokens):
                continue
            chunk = self.decoder.step(self.tokenizer, tokens[start : i + 1]) or ""
            start = i + 1
            if delta := self.consume(chunk.removesuffix(tag or ""), tag):
                deltas.append(delta)
        return deltas

    def consume(self, text: str, tag: str | None) -> dict | None:
        recipient = self.recipient
        if tag == EOM:
            self.recipient = None
        field = TEXT_FIELDS.get(recipient)
        if field is None:
            self.buffer.write(text)
            if not tag:
                return None
            text = self.buffer.getvalue()
            self.buffer = StringIO()
            if tag == MESSAGE:
                header = text.strip().removeprefix("assistant ")
                self.recipient = header.removeprefix("to=") if header.startswith("to=") else "user"
                self.content_separator = "\n\n" if self.text["content"].tell() else ""
                return None
            if recipient in self.parameters and (
                call := tool_call(recipient, text, self.parameters[recipient])
            ):
                self.calls.append(call)
                return {"tool_calls": [{"index": len(self.calls) - 1, **call}]}
            field = "content"  # A malformed or incomplete call is text, not an action.
        if not text:
            return None
        if field == "content":
            text, self.content_separator = self.content_separator + text, ""
        self.text[field].write(text)
        return {field: text}


def assistant_message(tokenizer, ids: list[int], effort: str) -> dict:
    """All reasoning strengths use the same recipient headers."""
    parser = ReplyParser(tokenizer)
    parser.deltas(ids)
    parser.finish()
    return parser.message


def session_views(
    cache: "ref.Cache", draft: "ref.Cache | None", length: int
) -> Iterator[torch.Tensor]:
    """Every plane of the target and then of the draft cache: a hybrid target has more than
    a K and a V tensor."""
    yield from cache.session_views(length)
    if draft is not None:
        yield from draft.session_views(length)


class GlimmerServer(serve.Server):
    turn_end = "<|eot|>"
    quoted = True

    def session_tensors(self, length: int) -> Iterator[torch.Tensor]:
        model = self.chat.model
        draft = model.drafter.cache if model.drafter is not None else None
        return session_views(model.cache, draft, length)

    def render(self, body: dict, messages: list[dict], *, generation_prompt: bool) -> list[int]:
        effort = body.get("reasoning_effort") or self.chat.model.effort
        return render(
            self.tokenizer, messages, effort, body.get("tools"), generation_prompt, self.prefix
        )

    def parser(self, body: dict) -> ReplyParser:
        return ReplyParser(self.tokenizer, body.get("tools"))

    def rewind(self, ids: list[int], prefilled: int) -> None:
        """Both caches are position-indexed and keep the prompt. Refeed its final prefill chunk:
        the same chunk recomputes the prompt logits bit for bit, whereas one token alone takes
        other matrix and attention kernels, whose rounding can change the reply."""
        self.refeed_final_chunk(ids, prefilled, self.chat.model.prefill_chunk)

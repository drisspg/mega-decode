"""Qwen4-35B-A3B behind a minimal OpenAI-compatible ``/v1/chat/completions`` endpoint, so a
coding agent such as Pi can drive the megakernel decode. A demo for one user.

    mega-decode --model qwen4 pi
    mega-decode --model qwen4 serve

A request extending a cached conversation prefills only the new tokens, such as a tool result
(``megakernel.serve``). Prompts come from the checkpoint's chat template
(``tokenizer-compat/chat_template.jinja``), replies are read as its ``response_template``
(``tokenizer_config.json``) describes them::

    reasoning</think>content<tool_call>
    <function=NAME>
    <parameter=KEY>
    VALUE
    </parameter>
    </function>
    </tool_call>

The prompt opens ``<think>`` (and closes it when thinking is off); calls repeat. Thinking streams
as ``reasoning_content``, text as ``content``, and each call past the thinking as one
``tool_calls`` entry once it is whole.

The template tokenizes message text as it tokenizes its own tags, so a message quoting
``<tool_call>`` or ``<|im_end|>`` reaches the model as those control tokens (the checkpoint's
tiktoken encoder would keep them text).
"""

import json
import re
import uuid
from collections.abc import Iterator
from io import StringIO
from typing import TYPE_CHECKING

import torch

from mega_decode.megakernel import serve

if TYPE_CHECKING:
    from mega_decode.qwen4 import mtp, ref

MODEL = "Qwen/Qwen4-35B-A3B"
# OpenAI's reasoning efforts that the template (off, low, high, xhigh) does not name.
EFFORTS = {"none": "off", "minimal": "low", "medium": "high"}

# Only these four tags are control tokens. Inside a call the function and parameter markup
# is ordinary text; a value ends at the first line that is </parameter>.
THINK, END_THINK, CALL, END_CALL = "<think>", "</think>", "<tool_call>", "</tool_call>"
FUNCTION = re.compile(r"\s*<function=([^\n]*?)>")
PARAMETER = re.compile(r"\s*<parameter=([^\n]*?)>\r?\n((?s:.*?))\r?\n</parameter>")
END_FUNCTION = re.compile(r"\s*</function>\s*")


def is_text(schema: object) -> bool:
    """Whether a parameter's value is the text the model wrote: the template writes strings
    bare and other values as JSON, so only the tool's schema tells ``"10"`` from ``10``.
    Parameters the schema gives no type stay text."""
    return not isinstance(schema, dict) or schema.get("type", "string") == "string"


def parameter_schemas(function: dict) -> dict:
    """A declared function's parameter schemas by name. ``parameters`` and its ``properties`` must
    each be an object, null or absent: anything else raises ``TypeError``, which the server
    answers with 400 before generating."""
    parameters = function.get("parameters")
    schemas = parameters.get("properties") if isinstance(parameters, dict) else parameters
    if schemas is None:
        return {}
    if not isinstance(schemas, dict):
        raise TypeError(f"tool {function['name']!r}: parameters and properties must be objects")
    return schemas


def typed(text: str) -> object:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text  # the tool's validation reports it to the model


class ReplyTextDecoder:
    """Decode Qwen's byte-level reply without ever streaming a transient U+FFFD."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.tail: list[int] = []
        self.skip = 0  # characters in the retained tokens before the incomplete character
        self.replacements = 0  # withheld, definite U+FFFDs preceding the provisional one

    def append(self, ids: list[int], *, final: bool = False) -> str:
        """Decode new IDs only. Flush a trailing run of U+FFFD at a delimiter or reply end."""
        if not ids and not (final and self.tail):
            return ""
        tokens = self.tail + ids if self.tail else ids
        text = self.tokenizer.decode(tokens, skip_special_tokens=False)[self.skip :]
        self.tail, self.skip = [], 0
        withheld = 0
        if not final and text.endswith("\ufffd"):
            # Only the last replacement can change: an incomplete UTF-8 scalar has at most
            # three bytes (thus at most three byte-level tokens). Earlier U+FFFDs are literal.
            self.tail = tokens[-3:]
            self.skip = len(self.tokenizer.decode(self.tail, skip_special_tokens=False)) - 1
            visible = text.rstrip("\ufffd")
            withheld = len(text) - len(visible) - 1
            if not visible:
                self.replacements += withheld
                return ""
            text = visible
        delta = "\ufffd" * self.replacements + text
        self.replacements = withheld
        return delta


class ReplyParser(serve.StreamingReply):
    """Only control tokens delimit reasoning and calls. A call waits for its closing token;
    ``finish`` sends an incomplete call as text, so it is never run."""

    def __init__(self, tokenizer, thinking: bool, tools: list[dict]):
        self.decoder = ReplyTextDecoder(tokenizer)
        self.tags = {
            tokenizer.convert_tokens_to_ids(t): t for t in (THINK, END_THINK, CALL, END_CALL)
        }
        unknown = getattr(tokenizer, "unk_token_id", None)
        if len(self.tags) != 4 or not all(isinstance(i, int) and i != unknown for i in self.tags):
            raise ValueError("the tokenizer needs one control token for each reply tag")
        self.part = "reasoning_content" if thinking else "content"
        functions = [tool.get("function", tool) for tool in tools]
        self.parameters = {f["name"]: parameter_schemas(f) for f in functions}
        self.consumed = 0
        self.parts = {"reasoning_content": StringIO(), "content": StringIO()}
        self.started: set[str] = set()
        self.calls: list[dict] = []
        self.call_body: StringIO | None = None

    @property
    def message(self) -> dict:
        message: dict = {"role": "assistant", "content": None}
        message.update((key, self.parts[key].getvalue()) for key in self.started)
        if self.calls:
            message["tool_calls"] = self.calls.copy()
        return message

    def deltas(self, tokens: list[int]) -> list[dict]:
        new = tokens[self.consumed :]
        self.consumed = len(tokens)
        return self.parse(new, final=False)

    def finish(self) -> list[dict]:
        return self.parse([], final=True)

    def spans(self, tokens: list[int], final: bool) -> Iterator[tuple[str, str | None]]:
        """New text spans paired with the control token (if any) that follows each."""
        start = 0
        for i, token in enumerate(tokens):
            if tag := self.tags.get(token):
                yield self.decoder.append(tokens[start:i], final=True), tag
                start = i + 1
        yield self.decoder.append(tokens[start:], final=final), None

    def parse(self, tokens: list[int], final: bool) -> list[dict]:
        texts = {key: [] for key in self.parts}
        calls = []
        for text, tag in self.spans(tokens, final):
            if self.call_body is not None:
                self.call_body.write(text)
                if tag == END_CALL and (call := self.call(self.call_body.getvalue())):
                    calls.append(call)
                    self.call_body = None
                elif tag:  # a tag quoted in a parameter value
                    self.call_body.write(tag)
                continue
            texts[self.part].append(text)
            if tag == THINK:
                self.part = "reasoning_content"
            elif tag == END_THINK:
                self.part = "content"
            elif tag == CALL and self.part == "content":
                self.call_body = StringIO()
            elif tag:  # e.g. a call quoted in the reasoning
                texts[self.part].append(tag)
        if final and self.call_body is not None:
            texts[self.part].extend((CALL, self.call_body.getvalue()))
            self.call_body = None
        deltas = [
            delta for key, chunks in texts.items() if (delta := self.text_delta(key, chunks))
        ]
        for name, arguments in calls:
            call = {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            deltas.append({"tool_calls": [{"index": len(self.calls), **call}]})
            self.calls.append(call)
        return deltas

    def text_delta(self, key: str, chunks: list[str]) -> dict | None:
        """Leading whitespace waits for a part's first text. After that, stream all whitespace."""
        text = "".join(chunks)
        if not text:
            return None
        self.parts[key].write(text)
        if key not in self.started:
            if text.isspace():
                return None
            self.started.add(key)
            text = self.parts[key].getvalue()
        return {key: text}

    def call(self, text: str) -> tuple[str, dict] | None:
        """Read the body between call tokens, with arguments in the types the tool declares."""
        function = FUNCTION.match(text)
        if function is None:
            return None
        schemas = self.parameters.get(function[1], {})
        arguments, pos = {}, function.end()
        while parameter := PARAMETER.match(text, pos):
            key, value = parameter.groups()
            arguments[key] = value if is_text(schemas.get(key)) else typed(value)
            pos = parameter.end()
        return (function[1], arguments) if END_FUNCTION.fullmatch(text, pos) else None


def session_views(
    cache: "ref.Qwen4Cache", context: "mtp.MTPDrafter | None", length: int
) -> Iterator[torch.Tensor]:
    """Resume at a committed prefix tip, never inside a prefill chunk. Target views come first."""

    def attention(cache: "ref.Qwen4Cache") -> Iterator[torch.Tensor]:
        group = cache.max_len // cache.index_groups.shape[1]
        yield cache.k[:, :, :length]
        yield cache.v[:, :, :length]
        yield cache.index_k[:, :length]
        yield cache.index_groups[:, : (length + group - 1) // group]

    yield cache.tokens[:length]
    yield cache.conv
    yield cache.ple_conv
    # Continuation reads only the predecessor; the other ring slots support rewind.
    yield cache.state[:, (length - 1) % cache.state.shape[1]]
    yield from attention(cache)
    if context is not None:
        yield context.features[(length - 1) % context.features.shape[0]]
        yield from attention(context.cache)


class Qwen4Server(serve.Server):
    turn_end = "<|im_end|>"

    def session_tensors(self, length: int) -> Iterator[torch.Tensor]:
        backend = self.chat.model.backend
        return session_views(backend.cache, backend.prefill_context, length)

    def effort(self, body: dict) -> str:
        """The template's reasoning effort for a request; one naming none gets the server's
        ``--thinking`` setting."""
        default = "high" if self.chat.model.thinking else "off"
        effort = body.get("reasoning_effort") or default
        return EFFORTS.get(effort, effort)

    def render(self, body: dict, messages: list[dict], *, generation_prompt: bool) -> list[int]:
        return serve.template_ids(
            self.tokenizer,
            messages,
            self.prefix,
            tools=body.get("tools") or None,
            add_generation_prompt=generation_prompt,
            reasoning_effort=self.effort(body),
        )

    def parser(self, body: dict) -> ReplyParser:
        return ReplyParser(self.tokenizer, self.effort(body) != "off", body.get("tools") or [])

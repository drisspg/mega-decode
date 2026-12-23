"""Muse Glimmer's chat template for text and images, and streamed ATEM replies.

The prompt ends at ``<|start|>assistant``. Each message continues with
`` to=RECIPIENT<|message|>BODY``. The model can address itself, ``commentary``, a tool or the user;
``<|eom|>`` separates messages within a reply, whereas ``<|eot|>`` stops generation.
"""

import re
from collections.abc import Callable, Iterator
from datetime import date
from functools import partial
from io import StringIO
from typing import TYPE_CHECKING

import torch
from tokenizers.decoders import DecodeStream

from mega_decode.megakernel import serve
from mega_decode.megakernel.messages import (
    IncrementalReply,
    TokenPrefix,
    content_parts,
    function_call,
    quote,
    template_ids,
    template_messages,
    typed,
)

from .vision import MAX_IMAGES, RESERVE, Image

if TYPE_CHECKING:
    from . import ref

MODEL = "meta-models/Muse-Glimmer-1.5-30B"
EFFORTS = ("low", "medium", "high", "xhigh")
# Fixed at startup: a date that changed at midnight would rewrite the system turn and so
# invalidate every session's cached prefix.
CURRENT_DATE = date.today().isoformat()
START, MESSAGE, EOM = "<|start|>", "<|message|>", "<|eom|>"
IMAGE_TOKENS = ["<|patch|>", "<|image_start|>", "<|image_end|>"]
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
    """Join adjacent text parts first: a control tag could span two of them."""
    content = message.get("content")
    if not isinstance(content, list):
        return message
    parts = [{"type": "text", "text": ""}]
    for part in content:
        if part["type"] == "image":
            parts += {"type": "image"}, {"type": "text", "text": ""}
        else:
            parts[-1]["text"] += part.get("text", "")
    return {**message, "content": parts if len(parts) > 1 else parts[0]["text"]}


def image_parts(messages: list[dict]) -> list[Image]:
    """The images ``GlimmerServer.open_images`` put in the messages, in prompt order. Raise
    ValueError for any other part that is not text."""
    images = []
    for part in content_parts(messages):
        if part["type"] == "image" and isinstance(part.get("image"), Image):
            images.append(part["image"])
        elif part["type"] != "text":
            raise ValueError(f"Glimmer does not support {part['type']!r} content parts")
    return images


def insert_images(tokenizer, ids: list[int], images: list[Image]) -> list[int]:
    """Replace each placeholder, one per image, by the image's own rows between its markers.
    Quoted text cannot hold a placeholder."""
    placeholder, start, end = tokenizer.convert_tokens_to_ids(IMAGE_TOKENS)
    if ids.count(placeholder) != len(images):
        raise ValueError("the chat template did not place every image")
    rest = iter(images)
    out = []
    for token in ids:
        if token == placeholder:
            out += start, *next(rest).ids, end
        else:
            out.append(token)
    return out


def render(
    tokenizer,
    messages: list[dict],
    effort: str,
    tools: list[dict] | None,
    generation_prompt: bool,
    prefix: TokenPrefix | None = None,
) -> list[int]:
    if effort in ("off", "none", "minimal"):
        effort = "low"  # Glimmer has no non-reasoning mode.
    if effort not in EFFORTS:
        raise ValueError(f"Glimmer reasoning_effort must be one of {', '.join(EFFORTS)}")
    if not messages:
        raise ValueError("Glimmer needs at least one message")
    images = image_parts(messages)
    ids = template_ids(
        tokenizer,
        quote([joined(message) for message in messages], REWRITTEN),
        prefix,
        quoted=True,
        tools=quote(functions(tools), REWRITTEN) or None,
        reasoning_effort=effort,
        current_date=CURRENT_DATE,
        add_generation_prompt=generation_prompt,
    )
    return insert_images(tokenizer, ids, images) if images else ids


def prompt_ids(
    tokenizer, messages: list[dict], effort: str, tools: list[dict] | None = None
) -> list[int]:
    return render(tokenizer, template_messages(messages), effort, tools, True)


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


def tool_call(
    recipient: str, body: str, parameters: dict, aliases: dict[str, str] | None = None
) -> dict | None:
    """Accept only a complete invocation addressed to the named tool, which declares its
    ``parameters`` schema. ``aliases`` maps other spellings to tool names."""
    schemas = parameters.get("properties", {})
    invoke = INVOKE.match(body)
    if not invoke:
        return None
    name = attribute(invoke[1])
    if (aliases or {}).get(name, name) != recipient:
        return None
    pos = invoke.end()
    arguments = {}
    while parameter := PARAMETER.match(body, pos):
        key, value = parameter.groups()
        key = attribute(key)
        # The template writes strings bare. Invalid arguments stay as written.
        arguments[key] = typed(value, schemas.get(key), parameters)
        pos = parameter.end()
    if not END.fullmatch(body, pos):
        return None
    return function_call(recipient, arguments)


class ReplyParser(IncrementalReply):
    """Stream text by recipient, buffering just the current header or ATEM invocation.

    Only control token IDs switch channels. A quoted call in reasoning or a truncated
    invocation must never become a tool action.
    """

    def __init__(self, tokenizer, tools: list[dict] | None = None):
        super().__init__()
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
        # The template documents calls as ``tool_name.function_name``, and before a conversation's
        # first call Glimmer often fills in both halves of a plain name: ``bash.bash``.
        doubled = {f"{name}.{name}": name for name in self.parameters}
        self.aliases = {k: v for k, v in doubled.items() if k not in self.parameters}
        self.recipient: str | None = None  # None while reading the header
        self.buffer = StringIO()
        self.content_separator = ""  # divides this message's content from an earlier one's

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
                name = header.removeprefix("to=") if header.startswith("to=") else "user"
                self.recipient = self.aliases.get(name, name)
                self.content_separator = "\n\n" if "content" in self.started else ""
                return None
            if recipient in self.parameters and (
                call := tool_call(recipient, text, self.parameters[recipient], self.aliases)
            ):
                return self.call_delta(call)
            field = "content"  # A malformed or incomplete call is text, not an action.
        if field == "content" and text:
            text, self.content_separator = self.content_separator + text, ""
        return self.text_delta(field, text)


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

    @property
    def reserve(self) -> int:
        images = self.chat.model.weights.images
        return RESERVE if images is not None and images.tower is None else 0

    def open_images(self, messages: list[dict]) -> list[Image]:
        found = [part for part in content_parts(messages) if part.get("type") == "image_url"]
        if not found:
            return []
        images = self.chat.model.weights.images
        if images is None:
            raise ValueError("this checkpoint has no usable vision tower: send text messages only")
        if len(found) > MAX_IMAGES:
            raise ValueError(f"a request can hold up to {MAX_IMAGES} images, not {len(found)}")
        opened = []
        for part in found:
            source = part.get("image_url")
            image = images.open(source.get("url") if isinstance(source, dict) else source)
            opened.append(image)
            part.clear()  # releases the encoded text
            part.update(type="image", image=image)
        return opened

    def encoders(self, ids: list[int]) -> list[Callable[[], object]]:
        images = self.chat.model.weights.images
        return [partial(images.encode, image) for image in images.missing(ids)]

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

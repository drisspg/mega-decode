"""Convert OpenAI messages to chat-template tokens and generated tokens back to deltas.

Families supply the template options, control tags and reply grammar. The conversions here
need neither an HTTP connection nor a running decoder.
"""

import json
import math
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterator
from functools import lru_cache
from io import StringIO

from tokenizers import Tokenizer, models, pre_tokenizers, processors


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


def content_parts(messages: list[dict]) -> Iterator[dict]:
    """Every part of the messages whose content is a list, in prompt order."""
    for message in messages:
        content = message.get("content")
        for part in content if isinstance(content, list) else ():
            if not isinstance(part, dict):
                raise TypeError("each content part must be an object")
            yield part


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


def function_call(name: str, arguments: dict | None = None) -> dict:
    """An OpenAI call. Leave its arguments empty if they will stream in later deltas."""
    text = "" if arguments is None else json.dumps(arguments)
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {"name": name, "arguments": text},
    }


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


class IncrementalReply(StreamingReply):
    """A parser that consumes only new tokens and emits tool calls whole.

    Keep the assistant message in sync with the deltas the client receives, including
    any leading whitespace withheld until a field has nonblank text.
    """

    def __init__(self):
        self.consumed = 0
        self.parts = {"reasoning_content": StringIO(), "content": StringIO()}
        self.started: set[str] = set()
        self.calls: list[dict] = []

    @property
    def message(self) -> dict:
        message = {"role": "assistant", "content": None}
        message.update((key, self.parts[key].getvalue()) for key in self.started)
        if self.calls:
            message["tool_calls"] = self.calls.copy()
        return message

    def deltas(self, tokens: list[int]) -> list[dict]:
        new = tokens[self.consumed :]
        self.consumed = len(tokens)
        return self.parse(new)

    @abstractmethod
    def parse(self, tokens: list[int]) -> list[dict]:
        """Parse just the newly generated tokens."""

    def text_delta(self, field: str, text: str, *, defer_blank: bool = False) -> dict | None:
        if not text:
            return None
        self.parts[field].write(text)
        if field not in self.started:
            if defer_blank and text.isspace():
                return None
            self.started.add(field)
            text = self.parts[field].getvalue()
        return {field: text}

    def call_delta(self, call: dict) -> dict:
        self.calls.append(call)
        return {"tool_calls": [{"index": len(self.calls) - 1, **call}]}

"""Inkling rendering, streamed tool calls, and prompt recovery for the OpenAI-compatible server.

    mega-decode --model inkling serve
    mega-decode --model inkling pi

The family recognizes Inkling reply parts and checkpoints just the rolling convolution state;
shared serving code owns the HTTP stream, echoed replies, and cancellation.
"""

import json
import re
import uuid
from collections.abc import Iterator

import torch

from mega_decode.inkling import ref
from mega_decode.inkling.chat import PART, parse_effort
from mega_decode.inkling.dspark import DSparkCache
from mega_decode.megakernel import serve
from mega_decode.megakernel.chat import Chat, Sampling, SpecBackend

# The opening of a tool call body in the chat template's form.
CALL_PREFIX = re.compile(r'\{"name":\s*"([^"]*)",\s*"args":\s*')


class ReplyParser(serve.StreamingReply):
    """OpenAI deltas of a growing reply decoded with its special tokens."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.decoded = ""  # the reply so far, with its special tokens
        self.sent: dict[int, int] = {}  # text part index -> characters sent
        self.calls: dict[int, tuple[int, dict]] = {}  # tool part index -> (position, call)
        self.message = {"role": "assistant", "content": None}

    def deltas(self, tokens: list[int]) -> list[dict]:
        self.decoded = self.tokenizer.decode(tokens, skip_special_tokens=False)
        return self.part_deltas(final=False)

    def finish(self) -> list[dict]:
        """Send the U+FFFD that ``deltas`` withheld from the end of a text or reasoning part,
        where no later token can complete its character."""
        return self.part_deltas(final=True)

    def part_deltas(self, *, final: bool) -> list[dict]:
        deltas = []
        for index, match in enumerate(PART.finditer(self.decoded)):
            name, kind, body, closed = match[1] or "", match[2], match[3], bool(match[4])
            text = kind in ("thinking", "text")
            # A multi-byte character split across tokens decodes as U+FFFD until complete.
            body = body if closed or (final and text) else body.rstrip("\ufffd")
            if text:
                new = body[self.sent.get(index, 0) :]
                if new:
                    self.sent[index] = len(body)
                    key = "content" if kind == "text" else "reasoning_content"
                    self.message[key] = (self.message.get(key) or "") + new
                    deltas.append({key: new})
            elif kind == "invoke_tool_json" and (
                delta := self.tool_delta(index, name, body, closed)
            ):
                deltas.append({"tool_calls": [delta]})
        return deltas

    def tool_delta(self, index: int, name: str, body: str, closed: bool) -> dict | None:
        """The call's next arguments, streamed as the model writes them: the body is the
        template's ``{"name":NAME,"args":ARGS}``, so ARGS streams minus the last character,
        which may be the closing brace. A closed body in another form is sent whole."""
        prefix = CALL_PREFIX.match(body)
        parsed = {} if prefix else serve.parse_json(body)
        if index not in self.calls:
            if prefix is None and not closed:
                return None  # the name is still being written
            calls = self.message.setdefault("tool_calls", [])
            function = {
                "name": (prefix[1] if prefix else parsed.get("name")) or name.strip(),
                "arguments": "",
            }
            call = {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": function,
            }
            calls.append(call)
            self.calls[index] = (len(calls) - 1, call)
            delta = {"index": len(calls) - 1, **call, "function": dict(function)}
        else:
            position, call = self.calls[index]
            delta = {"index": position, "function": {}}
        if prefix:
            args = body[prefix.end() :].rstrip()[:-1]  # without the call's closing brace
        else:
            args = parsed["args"] if isinstance(parsed.get("args"), dict) else {"_unparsed": body}
            args = json.dumps(args)
        sent = call["function"]["arguments"]
        call["function"]["arguments"] = args
        delta["function"]["arguments"] = args[len(sent) :]
        return delta if delta["function"]["arguments"] or "id" in delta else None


def convolution_rings(cache: ref.InklingCache) -> tuple[torch.Tensor, ...]:
    return cache.conv_k, cache.conv_v, cache.conv_attn, cache.conv_mlp


def session_views(
    cache: ref.InklingCache, draft: DSparkCache | None, length: int
) -> Iterator[torch.Tensor]:
    """Resume only where the rings still hold the preceding conv_kernel - 1 rows.

    InklingChatModel checks that even a drained replay preserves them at the anchor.
    The next prefill replaces DSpark's last-row f_rnn before the next proposal.
    """
    yield cache.k[:, :, :length]
    yield cache.v[:, :, :length]
    yield from convolution_rings(cache)
    if draft is not None:
        yield draft.k[:, :, :length]
        yield draft.v[:, :, :length]


class Server(serve.Server):
    turn_end = "<|end_message|>"

    def __init__(self, chat: Chat, sampling: Sampling):
        super().__init__(chat, sampling)
        self.rings = convolution_rings(chat.model.cache)
        self.saved = tuple(ring.new_empty(ring.shape) for ring in self.rings)

    def session_tensors(self, length: int) -> Iterator[torch.Tensor]:
        model = self.chat.model
        draft = model.backend.drafter.cache if isinstance(model.backend, SpecBackend) else None
        return session_views(model.cache, draft, length)

    def save_prompt(self) -> None:
        """Only the convolution rings wrap; target and draft K/V are position-indexed."""
        for saved, ring in zip(self.saved, self.rings):
            saved.copy_(ring)

    def rewind(self, ids: list[int], prefilled: int) -> None:
        """Restore the captured rings in place, keeping the previous completed echo.

        Refeed the final block of the *new* prompt tokens for its logits and the drafter's
        last-row state. Including padding, this undoes at most one verify block.
        """
        for ring, saved in zip(self.rings, self.saved):
            ring.copy_(saved)
        self.refeed_final_chunk(ids, prefilled, self.chat.tokens_per_step())

    def render(self, body: dict, messages: list[dict], *, generation_prompt: bool) -> list[int]:
        effort = body.get("reasoning_effort")
        return serve.template_ids(
            self.tokenizer,
            messages,
            self.prefix,
            reasoning_effort=self.chat.model.effort if effort is None else parse_effort(effort),
            tools=body.get("tools") or None,
            add_generation_prompt=generation_prompt,
        )

    def parser(self, body: dict) -> ReplyParser:
        return ReplyParser(self.tokenizer)

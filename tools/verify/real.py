"""A scripted conversation with a real checkpoint's server on one reserved GPU, kept as evidence.

The tiny-model tests fake the checkpoint, tokenizer and chat template; this session runs the
public ``mega-decode serve`` for Inkling, Qwen4 or Muse Glimmer 1.5 (``glimmer`` for BF16,
``glimmer-nvfp4`` for Meta's ModelOpt NVFP4 checkpoint, ``glimmer-nvfp4-kv`` for it with its
full-attention KV cache in NVFP4) at temperature 0 and checks:

- fresh: a long prompt (the integers 1 to 600) on an empty cache stops with an answer.
- resumed: that reply sent back unchanged, plus a question, reuses every cached token.
- tool_call: a request offering a tool gets one well-formed call to it.
- tool_result: that call and its result sent back reuse the turn and get the tool's
  temperature in Celsius and nothing else (``reports_celsius``).
- edited: a history with an edited reply, sent before and after the tool turns, gets the same
  answer both times, each prefilled from the start (0 cached tokens).
- retry: after the client hangs up as the response starts, the same prompt gets exactly the
  fresh reply.

A Glimmer checkpoint then answers about images:

- image: the amount drawn in a picture is read back from an empty cache.
- image_resumed: that reply sent back with its image, plus a question, reuses every cached token.
- image_changed: that history with another picture reuses nothing.
- image_other: the first question about the other picture gets its amount.

Each check needs whole replies: a finish reason and final token usage before the first ``[DONE]``.
The server and the checks run from a fresh copy of the tree recorded at launch, the checks in
their own interpreter, whose exit status is the verdict: nonzero unless it made checks and every
one passed. verify's own process only launches the server and the conversation and records their
exit statuses, so the checkout's later edits cannot change the verdict. The evidence, in
``agent_space/evidence/<time>-<unique>-<model>-<commit>/``: ``summary.json`` (launch tree,
checks so far, exit statuses and verdict), ``transcript.jsonl`` (requests and events) and
``server.log``. The conversation adds each check to ``summary.json`` as it makes it, so even a
killed verify keeps them, under a verdict that stays failed until the run ends normally.
"""

import base64
import http.client
import io
import json
import os
import re
import secrets
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, BinaryIO, Literal

import typer
from PIL import Image, ImageDraw, ImageFont

from .gpu import ROOT, Reserve, gate_environment, on_one_gpu, owned, process_group

NUMBERS = ", ".join(map(str, range(1, 601)))
FIRST = (
    f"The integers from 1 to 600: {NUMBERS}. In one sentence, what is the sum of the first five?"
)
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
CELSIUS = 21
MARKDOWN = r"[*_`]*"  # emphasis or code markers
# The Celsius sign, and the ring above that stands in for a degree sign, as the grammar spells
# them. Nothing else is folded, so no superscript or full-width digit can become part of 21.
DEGREE_FORMS = str.maketrans({"\u2103": "°C", "\u02da": "°"})
# The whole of an answer with only that temperature: an optional framing, the number, an
# optional Celsius unit and an optional period, Markdown's markers around it or any of its parts.
CELSIUS_ANSWER = re.compile(
    rf"{MARKDOWN}(?:(?:it is|it['’]s|the temperature is|temperature:){MARKDOWN}\s*{MARKDOWN})?"
    rf"{CELSIUS}{MARKDOWN}(?:\s*{MARKDOWN}"
    rf"(?:°\s*(?:c|celsius)|°|c|celsius|degrees(?:\s+(?:c|celsius))?){MARKDOWN})?\.?{MARKDOWN}",
    re.IGNORECASE,
)
LISTENING = re.compile(rb"Listening on http://127\.0\.0\.1:(\d+)/")
# Each --model choice's mega-decode startup options.
RealModel = Literal[
    "qwen4", "qwen4-dflash2", "inkling", "glimmer", "glimmer-nvfp4", "glimmer-nvfp4-kv"
]
MODELS: dict[RealModel, list[str]] = {
    # Name MTP, which Pi's automatic batching drafts with: the solo default is DFlash-2.
    "qwen4": ["--model", "qwen4", "--backend", "megakernel-spec"],
    "qwen4-dflash2": ["--model", "qwen4", "--backend", "dflash2"],
    "inkling": ["--model", "inkling"],
    # At high effort and temperature 0, Glimmer 1.5 copies FIRST's 600 integers into its
    # reasoning and runs out of tokens. At low effort it answers in about 150.
    "glimmer": ["--model", "glimmer", "--reasoning-effort", "low"],
    "glimmer-nvfp4": ["--model", "glimmer", "--precision", "nvfp4", "--reasoning-effort", "low"],
    "glimmer-nvfp4-kv": [
        *("--model", "glimmer", "--precision", "nvfp4", "--kv-cache", "nvfp4"),
        *("--reasoning-effort", "low"),
    ],
}


AMOUNTS = ("$4,817.35", "$2,960.48")


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def ask_about(amount: str) -> dict:
    """A user message with a picture of an order's total."""
    image = Image.new("RGB", (900, 400), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 900, 80), fill=(32, 60, 120))
    draw.text((30, 20), "Order summary", fill="white", font=ImageFont.load_default(36))
    draw.text((60, 200), f"Total: {amount}", fill="black", font=ImageFont.load_default(48))
    data = io.BytesIO()
    image.save(data, "PNG")
    url = f"data:image/png;base64,{base64.b64encode(data.getvalue()).decode()}"
    text = "What is the total in this picture? Reply with only the amount."
    parts = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": text}]
    return {"role": "user", "content": parts}


def read_stream(response: BinaryIO) -> tuple[list[dict], bool]:
    """Decode blank-line-delimited SSE data events up to the first ``[DONE]``, discarding an
    unfinished one at EOF."""
    events, data = [], []
    with io.TextIOWrapper(response, encoding="utf-8", errors="replace") as lines:
        for line in lines:
            if line != "\n":
                field, _, value = line.removesuffix("\n").partition(":")
                if field == "data":
                    data.append(value.removeprefix(" "))
            elif data:
                payload = "\n".join(data)
                if payload == "[DONE]":
                    return events, True
                events.append(json.loads(payload))
                data = []
    return events, False


def merged_calls(deltas: list[dict]) -> list[dict]:
    """The streamed tool calls: each delta extends the call at its index."""
    calls: dict[int, dict] = {}
    for delta in deltas:
        for part in delta.get("tool_calls", []):
            if (index := part.get("index")) is None:
                raise ValueError(f"tool-call delta without an index: {part!r}")
            function = part.get("function", {})
            identity = {key: part[key] for key in ("id", "type") if key in part}
            name = {"name": function["name"]} if "name" in function else {}
            call = calls.setdefault(index, {**identity, "function": {**name, "arguments": ""}})
            call["function"]["arguments"] += function.get("arguments", "")
    return [calls[index] for index in sorted(calls)]


@dataclass
class Reply:
    content: str
    reasoning: str
    tool_calls: list[dict]
    finish: str | None
    usage: dict
    done: bool
    status: int

    @classmethod
    def of(cls, events: list[dict], done: bool, status: int = 200) -> "Reply":
        choices = []
        usage = {}
        for i, event in enumerate(events):
            match event:
                # Content deltas carry running counts: only the last, choices-empty chunk is usage.
                case {"choices": []} if i == len(events) - 1:
                    usage = event.get("usage") or {}
                case {"choices": [{"index": 0} as choice]}:
                    if choices and choices[-1].get("finish_reason") is not None:
                        raise ValueError(f"choice continued after its finish reason: {event!r}")
                    choices.append(choice)
                case _:
                    raise ValueError(f"expected one choice at index 0: {event!r}")
        deltas = [choice.get("delta", {}) for choice in choices]
        return cls(
            content="".join(delta.get("content") or "" for delta in deltas),
            reasoning="".join(delta.get("reasoning_content") or "" for delta in deltas),
            tool_calls=merged_calls(deltas),
            finish=choices[-1].get("finish_reason") if choices else None,
            usage=usage,
            done=done,
            status=status,
        )

    @property
    def complete(self) -> bool:
        """Whether the stream finished, closed and counted its tokens. The server feeds at
        least the prompt's last token, so fewer than all of them are cached, and counts every
        reply token but the stop token, so only a reply without output counts none."""
        prompt = self.usage.get("prompt_tokens")
        completion = self.usage.get("completion_tokens")
        return (
            self.status == 200
            and self.done
            and bool(self.finish)
            and type(prompt) is int
            and type(completion) is int
            and completion >= (1 if self.content or self.reasoning or self.tool_calls else 0)
            and type(self.cached) is int
            and 0 <= self.cached < prompt
        )

    @property
    def stopped(self) -> bool:
        return self.complete and self.finish == "stop"

    @property
    def answered(self) -> bool:
        return self.stopped and bool(self.content.strip())

    @property
    def cached(self) -> int | None:
        return self.usage.get("prompt_tokens_details", {}).get("cached_tokens")

    @property
    def turn(self) -> int | None:
        """Tokens of the prompt and the reply: what the next request can reuse."""
        if self.complete:
            return self.usage["prompt_tokens"] + self.usage["completion_tokens"]
        return None

    def reuses(self, previous: "Reply") -> bool:
        """The appended request reused exactly the preceding turn."""
        return self.answered and self.cached == previous.turn

    @property
    def message(self) -> dict:
        """The reply as a client sends it back: reasoning included, or the turn has changed."""
        message = {"role": "assistant", "content": self.content}
        if self.reasoning:
            message["reasoning_content"] = self.reasoning
        if self.tool_calls:
            message["tool_calls"] = self.tool_calls
        return message


def reports_celsius(text: str) -> bool:
    """Whether ``text`` is the tool's temperature, 21, in Celsius and nothing else.

    With the Celsius sign spelled °C and a ring above read as °, the whole reply is one answer:
    an optional "It is", "It's", "The temperature is" or "Temperature:", then 21, then an
    optional °C, ° C, °, C, Celsius, degrees, degrees C or degrees Celsius, with optional space
    around the °, then an optional period. Markdown's emphasis and code markers may wrap the
    answer or any of its parts, but nothing else. So "21", "**21**°C", "It's 21 degrees." and
    "21 ° C" pass. Any other text fails: markers inside the number ("2*1 °C"), another digit
    form ("2¹ °C"), a sign or another number, a unit before the number or in parentheses
    ("Temperature (°F): 21.", "21 (Fahrenheit)") or more words ("21°C below zero"), and by
    design "It is 21 in Paris.", "21° in Paris.", "21 degrees right now." and "21 deg C" too:
    the prompt asks for only the temperature, and a closed grammar cannot grow into a list of
    wrong units.
    """
    text = text.translate(DEGREE_FORMS).strip()
    return CELSIUS_ANSWER.fullmatch(text) is not None


def weather_call(reply: Reply) -> dict | None:
    """The reply's only call, if a client could execute it: get_weather with a Paris city."""
    match reply.tool_calls:
        case [
            {
                "id": str(call_id),
                "type": "function",
                "function": {"name": "get_weather", "arguments": str(arguments)},
            } as call
        ] if call_id:
            try:
                city = json.loads(arguments).get("city")
            except (json.JSONDecodeError, AttributeError):
                return None
            return call if isinstance(city, str) and "Paris" in city else None
    return None


def write_whole(path: Path, text: str) -> None:
    """Replace ``path`` in one step, so neither a reader nor a kill sees it half written."""
    pending = path.with_name(f"{path.name}.tmp")
    pending.write_text(text)
    pending.replace(path)


class Session:
    def __init__(self, port: int, transcript: Path, summary: Path):
        self.port, self.transcript, self.summary_path = port, transcript.open("w"), summary
        self.summary = json.loads(summary.read_text()) | {"checks": []}
        self.checks: list[dict] = self.summary["checks"]

    def post(self, name: str, messages: list[dict], hang_up: bool = False, **extra) -> Reply:
        body = {
            "messages": messages,
            "max_tokens": 1024,
            "stream": True,
            "stream_options": {"include_usage": True},
            **extra,
        }
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=900)
        record = {"name": name, "request": body}
        start = time.monotonic()
        try:
            with closing(connection):
                connection.request("POST", "/v1/chat/completions", json.dumps(body))
                with connection.getresponse() as response:
                    record["status"] = response.status
                    if hang_up:  # headers precede prefill; don't wait for a body
                        events, done = [], False
                    elif response.status != 200:
                        record["body"] = response.read().decode(errors="replace")
                        events, done = [], False
                    else:
                        events, done = read_stream(response)
            record.update(events=events, done=done)
            return Reply.of(events, done, response.status)
        except ValueError as error:
            record["error"] = str(error)
            raise
        finally:
            record["seconds"] = time.monotonic() - start
            self.transcript.write(json.dumps(record) + "\n")
            self.transcript.flush()

    def check(self, name: str, passed: bool, detail: str) -> None:
        self.checks.append({"name": name, "passed": passed, "detail": detail})
        write_whole(self.summary_path, json.dumps(self.summary, indent=2) + "\n")
        typer.echo(f"{'ok' if passed else 'FAILED'} {name}: {detail}")


def converse(session: Session) -> None:
    fresh = session.post("fresh", [user(FIRST)])
    session.check(
        "fresh",
        fresh.answered and fresh.cached == 0,
        f"finish {fresh.finish}, {fresh.cached} cached, {fresh.content!r}",
    )
    history = [user(FIRST), fresh.message]
    resumed = session.post("resumed", [*history, user("And the sum of the last five?")])
    session.check(
        "resumed",
        fresh.stopped and resumed.reuses(fresh),
        f"{resumed.cached} of {resumed.usage.get('prompt_tokens')} prompt tokens cached; "
        f"previous turn {fresh.turn}, {resumed.content!r}",
    )
    edited = [user(FIRST), {"role": "assistant", "content": "I would rather not say."}]
    edited.append(user("Please answer."))
    after_resumed = session.post("edited", edited)
    ask = [
        user(
            "What is the weather in Paris right now? Use the get_weather tool, then reply with "
            "only the temperature in Celsius."
        )
    ]
    call = session.post("tool_call", ask, tools=[WEATHER])
    made = weather_call(call)
    called = call.complete and call.finish == "tool_calls" and made is not None
    session.check(
        "tool_call",
        called,
        f"finish {call.finish}, calls {[c.get('function') for c in call.tool_calls]}",
    )
    if made is None:
        session.check("tool_result", False, "no well-formed call to answer")
    else:
        result = {
            "role": "tool",
            "tool_call_id": made["id"],
            "content": json.dumps({"celsius": CELSIUS}),
        }
        answer = session.post("tool_result", [*ask, call.message, result], tools=[WEATHER])
        session.check(
            "tool_result",
            called and answer.reuses(call) and reports_celsius(answer.content),
            f"{answer.cached} of {answer.usage.get('prompt_tokens')} prompt tokens cached; "
            f"call turn {call.turn}, {answer.content!r}",
        )
    after_tools = session.post("edited_again", edited)
    same = after_resumed.content == after_tools.content
    session.check(
        "edited",
        # Neither request extends the conversation the server holds: both prefill from the start.
        after_resumed.answered
        and after_tools.answered
        and after_resumed.cached == after_tools.cached == 0
        and same,
        f"finishes {after_resumed.finish}/{after_tools.finish}; "
        f"{after_resumed.cached}/{after_tools.cached} cached; "
        f"same answer: {same}, {after_resumed.content!r}",
    )
    hung = session.post("disconnect", [user(FIRST)], hang_up=True)
    retry = session.post("retry", [user(FIRST)])
    same = retry.message == fresh.message
    session.check(
        "retry",
        hung.status == 200 and fresh.stopped and retry.stopped and same,
        f"hung up after status {hung.status}; finishes {fresh.finish}/{retry.finish}, "
        f"{retry.cached} cached, same message: {same}",
    )


def converse_about_images(session: Session) -> None:
    first, second = map(ask_about, AMOUNTS)
    seen = session.post("image", [first])
    session.check(
        "image",
        seen.answered and seen.cached == 0 and AMOUNTS[0] in seen.content,
        f"{seen.cached} cached; drawn {AMOUNTS[0]}, {seen.content!r}",
    )
    follow = [first, seen.message, user("What color is the band across the top? One word.")]
    resumed = session.post("image_resumed", follow)
    session.check(
        "image_resumed",
        seen.stopped and resumed.reuses(seen) and "blue" in resumed.content.lower(),
        f"{resumed.cached} of {resumed.usage.get('prompt_tokens')} prompt tokens cached; "
        f"previous turn {seen.turn}, {resumed.content!r}",
    )
    changed = session.post("image_changed", [second, *follow[1:]])
    session.check(
        "image_changed",
        changed.answered and changed.cached == 0,
        f"{changed.cached} cached, {changed.content!r}",
    )
    other = session.post("image_other", [second])
    session.check(
        "image_other",
        other.answered and AMOUNTS[1] in other.content and AMOUNTS[0] not in other.content,
        f"{other.cached} cached; drawn {AMOUNTS[1]}, {other.content!r}",
    )


def listening_port(server: subprocess.Popen, log: Path) -> int | None:
    """The port the server reports once it has loaded the checkpoint and bound its socket, or
    None if it exits first."""
    while server.poll() is None:
        if match := LISTENING.search(log.read_bytes()):
            return int(match[1])
        time.sleep(1)
    tail = "\n".join(log.read_text(errors="replace").splitlines()[-30:])
    typer.echo(f"The server exited ({server.returncode}) before listening:\n{tail}", err=True)
    return None


def listening(port: int) -> bool:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=5).close()
    except OSError:
        return False
    return True


def git_output(
    root: Path, *args: str, index: Path | None = None, input: bytes | None = None
) -> bytes:
    """git's output for the checkout at ``root``, with ``index`` in place of its index if given.

    A gate's environment holds none of the variables a hook that runs verify can export to point
    git at another repository, so real records and serves this checkout's files. git reads every
    object as stored, ignoring replace refs, so a recorded tree names the same bytes wherever it
    is read.
    """
    env = gate_environment(root)
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    command = ["git", "--no-replace-objects", "-C", str(root), *args]
    return subprocess.check_output(command, input=input, env=env)


def git_or_raise(root: Path, *args: str, index: Path | None = None) -> str:
    return git_output(root, *args, index=index).decode().strip()


def source_tree(root: Path, head: str) -> str:
    """The git tree of the checkout's files as they are, including unignored changes. Its
    scratch index lives in the repository's git directory, whatever TMPDIR is: in the worktree,
    git add would record the index itself."""
    output = git_output(root, "rev-parse", "--absolute-git-dir")
    git_directory = os.fsdecode(output.removesuffix(b"\n"))
    with owned(tempfile.TemporaryDirectory, dir=git_directory, prefix="verify-real-") as scratch:
        index = Path(scratch) / "index"
        git_or_raise(root, "read-tree", head, index=index)
        git_or_raise(root, "add", "--all", index=index)
        return git_or_raise(root, "write-tree", index=index)


def materialize(root: Path, tree: str, destination: Path) -> None:
    """Write the files of ``tree`` to ``destination`` as git stores them: fresh files, not the
    mutable checkout or its ignored bytecode. git archive would apply export-ignore and
    export-subst, from the tree's attributes or from inherited git configuration, and a checkout
    its filters, so the same tree could serve other files. Each path is kept byte for byte, and
    one that would resolve outside ``destination`` is refused before anything is written."""
    entries = []
    for record in git_output(root, "ls-tree", "-r", "-z", tree).split(b"\0"):
        if record:  # "<mode> <type> <object>\t<path>", the path any bytes but NUL
            metadata, _, path = record.partition(b"\t")
            entries.append((*metadata.decode().split(), os.fsdecode(path)))
    if links := [path for mode, _, _, path in entries if mode == "120000"]:
        raise ValueError(f"tree {tree} holds symbolic links, which could lead outside it: {links}")
    blobs = [(mode, blob, path) for mode, kind, blob, path in entries if kind == "blob"]
    inside = destination.resolve()
    if escaping := [p for _, _, p in blobs if inside not in (inside / p).resolve().parents]:
        raise ValueError(f"tree {tree} holds paths that lead outside {destination}: {escaping}")
    batch = "".join(f"{blob}\n" for _, blob, _ in blobs).encode()
    contents = io.BytesIO(git_output(root, "cat-file", "--batch", input=batch))
    for mode, _, path in blobs:
        size = int(contents.readline().split()[2])  # "<blob> blob <size>", then the content
        file = destination / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(contents.read(size))
        contents.read(1)  # the newline after it
        if mode == "100755":
            file.chmod(0o755)


# Where the server's and the checks' modules load from, one origin a line; fails on one not found.
ORIGINS = """\
import importlib.util, sys
for name in sys.argv[1:]:
    print(importlib.util.find_spec(name).origin)
"""


def check_entry_modules(snapshot: Path, env: dict[str, str]) -> None:
    """Refuse to launch unless the server's and the checks' modules load from ``snapshot``, in
    the environment they run in: one the tree lacks would load from an editable install."""
    modules = ("mega_decode.cli", "tools.verify.real")
    command = [sys.executable, "-c", ORIGINS, *modules]
    found = subprocess.run(
        command, cwd=snapshot, env=env, capture_output=True, text=True, check=False
    )
    if found.returncode:
        raise ValueError(f"the tree in {snapshot} cannot load {modules}:\n{found.stderr}")
    for module, origin in zip(modules, found.stdout.splitlines(), strict=True):
        if not Path(origin).resolve().is_relative_to(snapshot.resolve()):
            raise ValueError(f"{module} would load from {origin}, not the tree in {snapshot}")


@contextmanager
def recording(root: Path, model: str, command: list[str]) -> Iterator[tuple[Path, str, dict]]:
    """Record the launch identity before serving, then the summary's exit statuses and verdict
    as the body sets them, even if it stops early. Exit 1 unless the body sets ``passed``, which
    it takes from the conversation's exit status: this process judges nothing itself."""
    head = git_or_raise(root, "rev-parse", "HEAD")
    tree = source_tree(root, head)
    committed = git_or_raise(root, "rev-parse", f"{head}^{{tree}}")
    commit = head[:12] + ("" if tree == committed else "-dirty")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    evidences = root / "agent_space" / "evidence"
    evidences.mkdir(parents=True, exist_ok=True)
    # Runs of one tree that start in the same second, queued or in parallel, need their own.
    evidence = evidences / f"{stamp}-{secrets.token_hex(4)}-{model}-{commit}"
    evidence.mkdir()
    typer.echo(f"$ {shlex.join(command)}\nevidence: {evidence}", err=True)
    summary = {
        "model": model,
        "commit": commit,
        "head": head,
        "tree": tree,
        "server": command,
        "checks": [],
        # The statuses verify's teardown reaped, 128+N if its signal N ended the process; None
        # if it never started or verify was killed.
        "server_exit": None,
        "conversation_exit": None,
        "passed": False,
    }

    def save() -> None:
        write_whole(evidence / "summary.json", json.dumps(summary, indent=2) + "\n")

    save()  # SIGKILL cannot run the finalizer: preserve the launch identity before serving.
    try:
        yield evidence, tree, summary
    finally:
        save()
    typer.echo(f"evidence: {evidence}")
    if not summary["passed"]:
        raise typer.Exit(1)


def real(
    model: Annotated[
        RealModel,
        typer.Option(
            help="Muse Glimmer 1.5: glimmer for BF16, glimmer-nvfp4 for Meta NVFP4, "
            "glimmer-nvfp4-kv for that with an NVFP4 KV cache."
        ),
    ] = "qwen4",
    reserve: Reserve = True,
    minutes: Annotated[int, typer.Option(help="Kill the server after this long.")] = 45,
) -> None:
    """Script a conversation with the real checkpoint's server; keep the evidence.

    Exit 0 if the conversation exits 0, having made checks that all passed; otherwise exit 1, or
    128+N on signal N. summary.json records the conversation's and the server's exit statuses as
    teardown reaped them, or null for a process that never started or a killed verify.
    """
    serve = [str(Path(sys.executable).with_name("mega-decode")), *MODELS[model]]
    serve += ["--temperature", "0", "serve", "--port", "0"]
    command = on_one_gpu(serve, minutes, reserve)
    with (
        recording(ROOT, model, command) as (evidence, tree, summary),
        owned(tempfile.TemporaryDirectory, prefix="mega-real-") as scratch,
    ):
        snapshot = Path(scratch) / "tree"
        materialize(ROOT, tree, snapshot)
        # No bytecode exists for the snapshot's fresh path, and none is written for it.
        env = gate_environment(snapshot, PYTHONDONTWRITEBYTECODE="1")
        check_entry_modules(snapshot, env)
        log, record = evidence / "server.log", evidence / "summary.json"
        server = conversation = None
        try:
            with (
                log.open("w") as output,
                process_group(
                    command, cwd=snapshot, env=env, stdout=output, stderr=subprocess.STDOUT
                ) as server,
            ):
                if (port := listening_port(server, log)) is not None:
                    client = [sys.executable, "-m", "tools.verify.real", str(port)]
                    client += [str(evidence / "transcript.jsonl"), str(record)]
                    with process_group(client, cwd=snapshot, env=env) as conversation:
                        conversation.wait()
                    if not listening(port):  # going down: let gpu-run and timeout report how
                        with suppress(subprocess.TimeoutExpired):
                            server.wait(10)
        finally:
            # Teardown's statuses, not a poll before it: the deadline can end a listening server.
            summary["server_exit"] = None if server is None else server.returncode
            summary["conversation_exit"] = (
                None if conversation is None else conversation.returncode
            )
            summary["checks"] = json.loads(record.read_text())["checks"]
            if summary["server_exit"] == 124:
                typer.echo(f"The server passed {minutes} minutes and was killed.", err=True)
        exited = summary["conversation_exit"]
        summary["passed"] = exited == 0
        if exited:
            typer.echo(f"The conversation exited ({exited}).", err=True)


def talk(port: int, transcript: Path, summary: Path) -> None:
    """Hold the conversation with the server at ``port``, adding each check to ``summary`` as it
    is made; exit 1 unless it made checks and every one passed. `real` runs this from the
    recorded tree and publishes its exit status as the verdict."""
    session = Session(port, transcript, summary)
    with closing(session.transcript):
        converse(session)
        if session.summary.get("model", "").startswith("glimmer"):
            converse_about_images(session)
    if not (session.checks and all(check["passed"] for check in session.checks)):
        raise typer.Exit(1)


if __name__ == "__main__":
    typer.run(talk)

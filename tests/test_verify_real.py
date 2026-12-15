"""What the real-checkpoint session accepts as evidence, with no model or GPU."""

import copy
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest
import typer

from tests.bytecode import seed_stale_bytecode
from tools.verify import real
from tools.verify.gpu import ROOT
from tools.verify.real import Reply, Session, converse, read_stream, reports_celsius, weather_call

FINISH = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
USAGE = {
    "choices": [],
    "usage": {
        "prompt_tokens": 9,
        "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": 0},
    },
}
KEEPALIVE = b": \n\n"  # the server's SSE comment while it prefills
TEXT = {"choices": [{"index": 0, "delta": {"content": "15"}}]}
CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}


def stream(*events: dict, done: bool = True) -> bytes:
    data = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    return data + (b"data: [DONE]\n\n" if done else b"")


def reply(*events: dict, done: bool = True, status: int = 200) -> Reply:
    return Reply.of(*read_stream(io.BytesIO(stream(*events, done=done))), status)


def calls(*parts: dict) -> Reply:
    deltas = ({"choices": [{"index": 0, "delta": {"tool_calls": [part]}}]} for part in parts)
    return reply(*deltas, FINISH, USAGE)


def test_a_reply_is_complete_only_with_its_finish_reason_usage_and_done():
    """A stream cut short must fail its check, not pass on matching text."""
    assert reply(TEXT, FINISH, USAGE).complete
    assert not reply(TEXT, FINISH, USAGE, done=False).complete
    assert not reply(TEXT, USAGE).complete
    assert not reply(TEXT, FINISH).complete
    assert not reply(TEXT, FINISH, USAGE, status=500).complete


def test_deltas_after_the_first_done_cannot_complete_a_reply():
    early_done = stream() + stream(TEXT, FINISH, USAGE, done=False)
    assert not Reply.of(*read_stream(io.BytesIO(early_done))).complete


def test_running_counts_cannot_replace_the_missing_final_usage_chunk():
    assert not reply({**TEXT, "usage": USAGE["usage"]}, FINISH).complete


def test_a_call_streamed_in_pieces_merges_into_one():
    """Inkling streams a call's arguments over several deltas, each naming the call's index."""
    head = {**CALL, "index": 0, "function": {"name": "get_weather", "arguments": '{"city"'}}
    tail = {"index": 0, "function": {"arguments": ': "Paris"}'}}
    assert weather_call(calls(head, tail)) == CALL


@pytest.mark.parametrize(
    "parts",
    [
        [{**CALL, "function": {"name": "unoffered", "arguments": '{"city": "Paris"}'}}],
        [{**CALL, "function": {"name": "get_weather", "arguments": "Paris }"}}],
        [{**CALL, "function": {"name": "get_weather", "arguments": '["Paris"]'}}],
        [{**CALL, "id": ""}],
        [CALL, {**CALL, "index": 1}],
    ],
    ids=["unoffered", "unparsable", "not-an-object", "no-id", "two-calls"],
)
def test_only_one_well_formed_call_to_the_offered_tool_counts(parts):
    """The session answers the call by its id; a client could not execute these."""
    assert weather_call(calls(*({"index": 0, **part} for part in parts))) is None


@pytest.mark.parametrize(
    ("text", "accepted"),
    [
        ("21", True),
        ("21°C", True),
        ("21 °C", True),
        ("21 degrees Celsius", True),
        ("21 ° C", True),
        ("21C", True),
        ("21\u2103", True),
        ("21\u02daC", True),
        ("21 celsius", True),
        ("21 degrees", True),
        ("21 degrees C", True),
        ("21°", True),
        ("21° Celsius", True),
        ("It is 21.", True),
        ("It's 21 degrees.", True),
        ("It’s 21°C.", True),
        ("The temperature is 21 °C.", True),
        ("Temperature: 21", True),
        ("**21**°C", True),
        ("`21 °C`", True),
        ("**It's 21 °C.**", True),
        ("2*1 °C", False),
        ("2**1°C", False),
        ("2\u00b9 °C", False),
        ("\uff12\uff11°C", False),
        (".21°C", False),
        ("17 Celsius", False),
        ("121 Celsius", False),
        ("21°C, up from 17°C yesterday", False),
        ("21°C, or 70°F", False),
        ("-21 Celsius", False),
        ("\u221221°C", False),
        ("\u2212 21°C", False),
        ("\u201321°C", False),
        ("minus 21°C", False),
        ("21 Fahrenheit", False),
        ("21°F", False),
        ("21 K", False),
        ("21F", False),
        ("21K", False),
        ("21Fahrenheit", False),
        ("21\u2109", False),
        ("21\u212a", False),
        ("21 Kelvin", False),
        ("21 kelvin", False),
        ("21 kelvins", False),
        ("21f", False),
        ("21k", False),
        ("21 fahrenheit", False),
        ("21 degF", False),
        ("21%", False),
        ("Wind: 21 km/h", False),
        ("21 mph", False),
        ("21 degrees Fahrenheit", False),
        ("21 degrees F", False),
        ("21 and sunny", False),
        ("Right now in Paris, it’s 21°C.", False),
        ("The current weather in Paris is **21°C**.", False),
        ("The temperature of Paris is 21°C.", False),
        ("Paris - 21°C", False),
        ("Paris \u2013 21°C", False),
        ("21°C and sunny/clear", False),
        ("Temperature (°F): 21.", False),
        ("**21** °F", False),
        ("21 (Fahrenheit)", False),
        ("**21**°F", False),
        ("**21** degrees Fahrenheit", False),
        ("21 (°F)", False),
        ("21, in Fahrenheit", False),
        ("21 degrees, Fahrenheit", False),
        ("It is 21. That is in Fahrenheit.", False),
        ("21°C below zero", False),
        ("negative 21", False),
        ("In Fahrenheit, it is 21.", False),
        ("The temperature in Kelvin is 21.", False),
        ("21 degrees (Fahrenheit)", False),
        ("21, Fahrenheit", False),
        ("21-F", False),
        ("$21", False),
        ("21 c/s", False),
        ("It is 21 in Paris.", False),
        ("21° in Paris.", False),
        ("21 degrees right now.", False),
        ("21 deg C", False),
    ],
)
def test_the_tool_result_is_answered_only_with_its_celsius_temperature(text, accepted):
    """The tool reports 21 Celsius: another number or sign, or anything but Celsius after the
    number, is a wrong answer."""
    assert reports_celsius(text) == accepted


def answer(content="15", reasoning="sum", tool_calls=(), finish="stop", prompt=9, cached=0):
    delta = {"content": content, "reasoning_content": reasoning, "tool_calls": list(tool_calls)}
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": 2,
        "prompt_tokens_details": {"cached_tokens": cached},
    }
    return stream(
        {"choices": [{"index": 0, "delta": delta}]},
        {"choices": [{"index": 0, "finish_reason": finish}]},
        {"choices": [], "usage": usage},
    )


TURNS = {
    "fresh": {},
    "resumed": {"prompt": 18, "cached": 11},
    "edited": {},
    "tool_call": {"prompt": 5, "finish": "tool_calls", "tool_calls": [{**CALL, "index": 0}]},
    "tool_result": {"content": "21 Celsius", "prompt": 17, "cached": 7},
    "edited_again": {},
    "disconnect": {},
    "retry": {},
}


def scripted(turns: dict[str, dict]) -> Callable[[dict], tuple[int, bytes | None]]:
    """A server that answers each request with the next turn's reply."""
    names = iter(name for name in turns if name != "tool_result")

    def respond(request: dict) -> tuple[int, bytes | None]:
        # The client answers only a well-formed tool call; the later turns still run either way.
        name = "tool_result" if request["messages"][-1]["role"] == "tool" else next(names)
        turn = dict(turns[name])
        status = turn.pop("status", 200)
        return status, None if name == "disconnect" else answer(**turn)

    return respond


@pytest.mark.parametrize(
    ("turn", "changes", "failed"),
    [
        pytest.param("fresh", {}, set(), id="valid-streams-with-requested-usage"),
        pytest.param("fresh", {"cached": 1}, {"fresh"}, id="first-prompt-already-cached"),
        pytest.param(
            "tool_call",
            {
                "tool_calls": [
                    {
                        **CALL,
                        "index": 0,
                        "function": {**CALL["function"], "arguments": '{"city":"London"}'},
                    }
                ]
            },
            {"tool_call", "tool_result"},
            id="wrong-city",
        ),
        pytest.param(
            "tool_call",
            {"finish": "stop"},
            {"tool_call", "tool_result"},
            id="call-without-tool-finish",
        ),
        pytest.param(
            "tool_result", {"content": "17 Celsius"}, {"tool_result"}, id="result-not-in-answer"
        ),
        pytest.param("resumed", {"status": 400}, {"resumed"}, id="resumed-rejected"),
        pytest.param("disconnect", {"status": 503}, {"retry"}, id="disconnected-before-success"),
        pytest.param(
            "edited_again", {"finish": "length"}, {"edited"}, id="edited-again-cut-short"
        ),
        pytest.param("retry", {"finish": "length"}, {"retry"}, id="retry-cut-short"),
        pytest.param(
            "fresh", {"finish": "length"}, {"fresh", "resumed", "retry"}, id="fresh-cut-short"
        ),
        pytest.param("retry", {"reasoning": "corrupted"}, {"retry"}, id="retry-changed-reasoning"),
        pytest.param(
            "retry", {"tool_calls": [{**CALL, "index": 0}]}, {"retry"}, id="retry-added-call"
        ),
        pytest.param("resumed", {"cached": 18}, {"resumed"}, id="new-question-claimed-cached"),
        pytest.param("resumed", {"prompt": 1}, {"resumed"}, id="cached-exceeds-entire-prompt"),
        pytest.param("tool_result", {"prompt": 7}, {"tool_result"}, id="no-new-result-tokens"),
        pytest.param("resumed", {"content": " "}, {"resumed"}, id="missing-resumed-answer"),
        pytest.param("edited edited_again", {"content": ""}, {"edited"}, id="two-empty-answers"),
        pytest.param(
            "tool_result", {"cached": 17}, {"tool_result"}, id="new-tool-result-claimed-cached"
        ),
        pytest.param("resumed", {"cached": 0}, {"resumed"}, id="resumed-reused-nothing"),
        pytest.param(
            "tool_call", {"cached": 5}, {"tool_call", "tool_result"}, id="call-claimed-cached"
        ),
        pytest.param("edited", {"content": "16"}, {"edited"}, id="edited-answers-differ"),
        pytest.param("edited", {"finish": "length"}, {"edited"}, id="edited-cut-short"),
        pytest.param("edited", {"cached": 4}, {"edited"}, id="first-edit-reused-a-prefix"),
        pytest.param("edited_again", {"cached": 4}, {"edited"}, id="second-edit-reused-a-prefix"),
        pytest.param("fresh", {"content": ""}, {"fresh", "retry"}, id="empty-fresh-answer"),
    ],
)
def test_conversation_requires_stopped_comparisons_exact_retry_and_exact_reuse(
    turn, changes, failed, tmp_path
):
    turns = copy.deepcopy(TURNS)
    for name in turn.split():
        turns[name].update(changes)
    with replay(scripted(turns), tmp_path) as (session, requests, _):
        converse(session)
    assert len(session.checks) == 6
    assert {check["name"] for check in session.checks if not check["passed"]} == failed
    assert all(
        body.get("stream") is True and body.get("stream_options", {}).get("include_usage") is True
        for body in requests
    )


def test_the_session_sends_the_histories_its_comparisons_claim(tmp_path):
    """A comparison checks the server only if the session sends what it names: the resumed
    turn echoes the fresh reply and asks something new, the tool result answers the echoed call
    by its id, both edits send one edited history, and the retry repeats the fresh request
    after the client hung up on it at the headers, while the server was still prefilling."""
    with replay(scripted(TURNS), tmp_path) as (session, requests, hung_up):
        converse(session)
    assert hung_up == [True]
    sent = dict(zip(TURNS, (request["messages"] for request in requests), strict=True))
    [first] = sent["fresh"]
    echoed = {"role": "assistant", "content": "15", "reasoning_content": "sum"}
    [*resumed, question] = sent["resumed"]
    assert resumed == [first, echoed]
    assert question["role"] == "user" and question != first
    [ask] = sent["tool_call"]
    [*called, result] = sent["tool_result"]
    assert called == [ask, {**echoed, "tool_calls": [CALL]}]
    assert result["role"] == "tool" and result["tool_call_id"] == CALL["id"]
    edited = sent["edited"]
    assert sent["edited_again"] == edited
    assert [message["role"] for message in edited] == ["user", "assistant", "user"]
    assert edited[0] == first and edited[1] != echoed
    assert sent["retry"] == sent["disconnect"] == [first]


@contextmanager
def replay(
    respond: Callable[[dict], tuple[int, bytes | None]], tmp_path: Path
) -> Iterator[tuple[Session, list[dict], list[bool]]]:
    """A loopback server answering each request with ``respond``'s status and body. A body of
    None is a reply still prefilling: the server holds it open after the headers and records
    whether the client hung up within five seconds."""
    requests, hung_up = [], []

    class Replay(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            code, response = respond(request)
            self.send_response(code)
            self.end_headers()
            if response is not None:
                self.wfile.write(response)
                return
            self.connection.settimeout(5)
            try:
                hung_up.append(self.rfile.read(1) == b"")
            except TimeoutError:
                hung_up.append(False)

    with HTTPServer(("127.0.0.1", 0), Replay) as httpd:
        thread = Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        summary = tmp_path / "summary.json"
        summary.write_text("{}")
        session = Session(httpd.server_port, tmp_path / "transcript.jsonl", summary)
        try:
            yield session, requests, hung_up
        finally:
            session.transcript.close()
            httpd.shutdown()
            thread.join()


def stopped(wire: bytes, tmp_path: Path) -> bool:
    with replay(lambda _: (200, wire), tmp_path) as (session, _, _):
        try:
            return session.post("wire", []).stopped
        except ValueError:  # malformed stream
            return False


@pytest.mark.parametrize(
    ("wire", "accepted"),
    [
        pytest.param(answer().replace(b"\n\n", b"\n"), False, id="missing-event-separators"),
        pytest.param(b"data:[DONE]\n\n" + answer(), False, id="early-done-no-space"),
        pytest.param(answer().removesuffix(b"\n"), False, id="unterminated-done"),
        pytest.param(answer().replace(b"data: {", KEEPALIVE + b"data: {"), True, id="keepalives"),
    ],
)
def test_only_complete_sse_events_before_first_done_count(wire, accepted, tmp_path):
    assert stopped(wire, tmp_path) == accepted


def test_only_choice_zero_can_finish_the_reply(tmp_path):
    unindexed = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
    assert not stopped(stream(TEXT, unindexed, USAGE), tmp_path)


def test_a_cut_short_choice_cannot_finish_a_second_time(tmp_path):
    cut = {"choices": [{"index": 0, "finish_reason": "length"}]}
    assert not stopped(stream(TEXT, cut, FINISH, USAGE), tmp_path)


@pytest.mark.parametrize("indexed", [True, False])
def test_a_tool_call_delta_needs_its_index(indexed, tmp_path):
    """Clients merge a streamed call's pieces by index."""
    part = {**CALL, "index": 0} if indexed else CALL
    delta = {"choices": [{"index": 0, "delta": {"tool_calls": [part]}}]}
    assert stopped(stream(delta, FINISH, USAGE), tmp_path) == indexed


@pytest.mark.parametrize("count", ["prompt_tokens", "completion_tokens", "prompt_tokens_details"])
def test_every_token_count_is_reported(count, tmp_path):
    counts = {"choices": [], "usage": {k: v for k, v in USAGE["usage"].items() if k != count}}
    assert not stopped(stream(FINISH, counts), tmp_path)


OUTPUTS = {
    "content": TEXT,
    "reasoning": {"choices": [{"index": 0, "delta": {"reasoning_content": "sum"}}]},
    "tool-call": {"choices": [{"index": 0, "delta": {"tool_calls": [{**CALL, "index": 0}]}}]},
}


@pytest.mark.parametrize("output", OUTPUTS)
def test_only_a_reply_without_output_counts_no_tokens(output, tmp_path):
    """The server counts every reply token but the stop token, so output it did not count
    means its usage report is wrong."""
    uncounted = {"choices": [], "usage": USAGE["usage"] | {"completion_tokens": 0}}
    assert stopped(stream(FINISH, uncounted), tmp_path)
    assert not stopped(stream(OUTPUTS[output], FINISH, uncounted), tmp_path)


def git(root: Path, *args: str, input: str | None = None) -> str:
    command = ["git", "-C", str(root), *args]
    return subprocess.check_output(command, input=input, text=True).strip()


def commit(root: Path, message: str) -> None:
    git(root, "add", "--all")
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    git(root, *identity, "commit", "--allow-empty", "--no-gpg-sign", "-qm", message)


@pytest.mark.parametrize(
    ("made", "code"),
    [([], 1), ([True, False], 1), ([True, True], 0)],
    ids=["no-checks", "one-failed", "all-passed"],
)
def test_the_conversation_exits_zero_only_if_it_made_checks_and_all_passed(
    made, code, tmp_path, monkeypatch
):
    """real publishes this exit status as the verdict, so a conversation that stops before
    its first check, or makes a failing one, must not exit 0."""

    def checking(session: Session) -> None:
        for i, passed in enumerate(made):
            session.check(f"check {i}", passed, "")

    monkeypatch.setattr(real, "converse", checking)
    summary = tmp_path / "summary.json"
    summary.write_text("{}")
    exited = 0
    try:
        real.talk(0, tmp_path / "transcript.jsonl", summary)
    except typer.Exit as error:
        exited = error.exit_code
    assert exited == code


def test_recordings_of_one_tree_started_together_keep_separate_evidence(tmp_path):
    """Queued or parallel runs of one tree can start in the same second: of three started
    within a second, two share it. Each directory follows the umask, as the rest of the
    evidence does."""
    git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("agent_space/\n")
    commit(tmp_path, "ignore evidence")
    with ExitStack() as runs:
        runs.callback(os.umask, os.umask(0o027))
        recorded = [
            runs.enter_context(real.recording(tmp_path, "inkling", ["server"])) for _ in range(3)
        ]
        for _, _, summary in recorded:
            summary["passed"] = True
    evidence = {path for path, _, _ in recorded}
    assert len(evidence) == 3
    label = "-inkling-" + git(tmp_path, "rev-parse", "HEAD")[:12]
    for path in evidence:
        assert path.name.endswith(label) and path.stat().st_mode & 0o777 == 0o750
        assert json.loads((path / "summary.json").read_text())["passed"]


@pytest.mark.parametrize(
    "selection",
    [("GIT_WORK_TREE",), ("GIT_DIR",), ("GIT_DIR", "GIT_INDEX_FILE")],
    ids=["work-tree", "repository", "hook"],
)
def test_real_records_and_serves_this_checkout_whatever_git_the_environment_selects(
    tmp_path, monkeypatch, selection
):
    """git reads GIT_DIR, GIT_WORK_TREE and GIT_INDEX_FILE ahead of -C, and a git hook that runs
    verify exports GIT_DIR and GIT_INDEX_FILE: real would record another checkout's head, or
    serve its files under this checkout's name, with no sign of the local edit."""
    checkout, other = tmp_path / "checkout", tmp_path / "other"
    (checkout / "src/mega_decode").mkdir(parents=True)
    (checkout / "src/mega_decode/__init__.py").touch()
    (checkout / "src/mega_decode/cli.py").write_text("PORT = 'bound'\n")
    (checkout / ".gitignore").write_text("agent_space/\n")
    git(checkout, "init", "-q")
    commit(checkout, "initial")
    git(tmp_path, "clone", "-q", str(checkout), str(other))
    (other / "src/mega_decode/cli.py").write_text("PORT = 'other'\n")
    commit(other, "the other checkout's own")
    head = git(checkout, "rev-parse", "HEAD")
    (checkout / "src/mega_decode/cli.py").write_text("PORT = 'requested'\n")  # a local edit
    selected = {
        "GIT_WORK_TREE": other,
        "GIT_DIR": other / ".git",
        "GIT_INDEX_FILE": other / ".git/index",
    }
    for name in selection:
        monkeypatch.setenv(name, str(selected[name]))
    with real.recording(checkout, "inkling", ["server"]) as (_, tree, summary):
        summary["passed"] = True
        real.materialize(checkout, tree, tmp_path / "snapshot")
    assert (summary["head"], summary["commit"]) == (head, f"{head[:12]}-dirty")
    assert (tmp_path / "snapshot/src/mega_decode/cli.py").read_text() == "PORT = 'requested'\n"


@pytest.mark.parametrize("attributes", ["repository", "inherited-configuration"])
def test_real_serves_the_recorded_trees_files_whatever_its_export_attributes(
    tmp_path, monkeypatch, attributes
):
    """git archive applies export-ignore and export-subst, from the tree's attributes or from a
    configuration the environment selects, so one tree hash could serve without the checker, or
    with a module rewritten."""
    checkout = tmp_path / "checkout"
    (checkout / "src/mega_decode").mkdir(parents=True)
    (checkout / "src/mega_decode/__init__.py").touch()
    (checkout / "src/mega_decode/cli.py").write_text("COMMIT = '$Format:%H$'\n")
    (checkout / "tools/verify").mkdir(parents=True)
    (checkout / "tools/verify/real.py").write_text("CHECKS = 6\n")
    rules = "tools export-ignore\nsrc/mega_decode/cli.py export-subst\n"
    if attributes == "repository":
        (checkout / ".gitattributes").write_text(rules)
    else:
        (tmp_path / "attributes").write_text(rules)
        (tmp_path / "gitconfig").write_text(
            f"[core]\nattributesFile = {tmp_path / 'attributes'}\n"
        )
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    git(checkout, "init", "-q")
    commit(checkout, "initial")
    tree = git(checkout, "rev-parse", "HEAD^{tree}")
    real.materialize(checkout, tree, tmp_path / "snapshot")
    files = git(checkout, "ls-tree", "-r", "--name-only", tree).splitlines()
    snapshot = tmp_path / "snapshot"
    assert (
        sorted(str(f.relative_to(snapshot)) for f in snapshot.rglob("*") if f.is_file()) == files
    )
    for name in files:
        assert (snapshot / name).read_bytes() == (checkout / name).read_bytes(), name


def test_real_serves_every_path_of_the_recorded_tree_as_named(tmp_path):
    """A tree's paths may hold any byte but NUL: leading spaces, tabs, bytes that are not UTF-8.
    Splitting a listing at whitespace would serve " notes.txt" as notes.txt, or lose it."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    names = [" notes.txt", "notes.txt", "tab\tname.txt", os.fsdecode(b"caf\xe9.txt")]
    for number, name in enumerate(names):
        (checkout / name).write_text(f"file {number}\n")
    git(checkout, "init", "-q")
    commit(checkout, "initial")
    snapshot = tmp_path / "snapshot"
    real.materialize(checkout, git(checkout, "rev-parse", "HEAD^{tree}"), snapshot)
    assert sorted(os.listdir(snapshot)) == sorted(names)
    for name in names:
        assert (snapshot / name).read_bytes() == (checkout / name).read_bytes(), name


def test_real_refuses_a_tree_whose_paths_lead_outside_its_snapshot(tmp_path):
    """git mktree accepts an entry named "..", which would write beside the snapshot."""
    git(tmp_path, "init", "-q")
    blob = git(tmp_path, "hash-object", "-w", "--stdin", input="escaped\n")
    inner = git(tmp_path, "mktree", input=f"100644 blob {blob}\tescaped\n")
    tree = git(tmp_path, "mktree", input=f"040000 tree {inner}\t..\n")
    snapshot = tmp_path / "out/snapshot"
    with pytest.raises(ValueError, match="outside"):
        real.materialize(tmp_path, tree, snapshot)
    assert not (tmp_path / "out/escaped").exists()


def test_real_serves_the_stored_bytes_of_the_recorded_tree_despite_a_replace_ref(tmp_path):
    """git replace makes git read another object for a blob or tree: the snapshot would hold
    other bytes under the recorded tree and blob IDs, which no module check could see."""
    git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("agent_space/\n")
    (tmp_path / "notes.txt").write_text("normal\n")
    commit(tmp_path, "initial")
    stored = git(tmp_path, "rev-parse", "HEAD:notes.txt")
    other = git(tmp_path, "hash-object", "-w", "--stdin", input="second version\n")
    git(tmp_path, "replace", stored, other)
    with real.recording(tmp_path, "inkling", ["server"]) as (_, tree, summary):
        summary["passed"] = True
        real.materialize(tmp_path, tree, tmp_path / "snapshot")
    assert tree == git(tmp_path, "rev-parse", "HEAD^{tree}")
    assert (tmp_path / "snapshot/notes.txt").read_text() == "normal\n"


@pytest.mark.parametrize(
    "name", ["metadata ", os.fsdecode(b"meta\xffdata")], ids=["trailing-space", "undecodable"]
)
def test_real_records_the_checkouts_tree_whatever_its_git_directory_is_named(tmp_path, name):
    """The scratch index goes in the git directory, whose name may end in a space or not decode."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    git(checkout, "init", "-q", f"--separate-git-dir={tmp_path / name}")
    (checkout / ".gitignore").write_text("agent_space/\n")
    commit(checkout, "initial")
    with real.recording(checkout, "inkling", ["server"]) as (_, tree, summary):
        summary["passed"] = True
    assert tree == git(checkout, "rev-parse", "HEAD^{tree}")


def test_real_records_the_checkouts_tree_with_scratch_in_the_checkout(tmp_path, monkeypatch):
    """With TMPDIR inside the checkout and not ignored, a scratch index there would be recorded
    in the very tree it records, marking a clean checkout dirty."""
    checkout = tmp_path / "checkout"
    (checkout / "tmp").mkdir(parents=True)
    (checkout / ".gitignore").write_text("agent_space/\n")
    git(checkout, "init", "-q")
    commit(checkout, "initial")
    monkeypatch.setattr(tempfile, "tempdir", str(checkout / "tmp"))
    with real.recording(checkout, "inkling", ["server"]) as (_, tree, summary):
        summary["passed"] = True
    assert tree == git(checkout, "rev-parse", "HEAD^{tree}")
    assert not summary["commit"].endswith("-dirty")
    assert list((checkout / "tmp").iterdir()) == []


@pytest.mark.parametrize(
    ("removed", "module"),
    [("src/mega_decode/__init__.py", "mega_decode.cli"), ("tools/verify/real.py", "tools.verify")],
    ids=["server", "checks"],
)
def test_real_refuses_a_tree_whose_modules_would_load_from_elsewhere(
    tmp_path, monkeypatch, removed, module
):
    """Without the package's __init__.py, the server would import the editable install's
    mega_decode; without the checker, the checks would come from wherever the path finds them:
    neither is the recorded tree."""
    fake_checkout(tmp_path, GOOD)
    git(tmp_path, "rm", "-q", removed)
    commit(tmp_path, f"remove {removed}")
    monkeypatch.setattr(real, "ROOT", tmp_path)

    def launch(command, **popen):
        raise AssertionError(f"launched {command}")

    monkeypatch.setattr(real, "process_group", launch)
    with pytest.raises(ValueError, match=module):
        real.real("inkling", reserve=False, minutes=1)
    assert summary_of(tmp_path)["server_exit"] is None


# Records each child's environment, keyed by its command line, as the child starts.
ENVIRONMENTS = """\
import json, os, sys

with open({path!r}, "a") as record:
    record.write(json.dumps([sys.orig_argv, dict(os.environ)]) + "\\n")
"""


def test_real_runs_its_server_and_checks_with_what_they_need_and_no_other_code(tmp_path):
    """Inherited, git's repository variables, uv's selection or Python's path, here the launch
    checkout's, would let the server or the checks run other code than the recorded tree's; the
    cache, token, proxy and lock directories must still reach them."""
    environments = tmp_path / "environments.jsonl"
    source = fake_checkout(tmp_path, GOOD)
    (source.parent.parent / "sitecustomize.py").write_text(
        ENVIRONMENTS.format(path=str(environments))
    )
    commit(tmp_path, "record environments")
    needed = {
        "HF_HOME": "/caches/huggingface",
        "HF_TOKEN": "hf_token",
        "XDG_RUNTIME_DIR": "/run/user/1000",
        "https_proxy": "http://proxy:8080",
    }
    selecting = {
        "GIT_DIR": "/elsewhere/.git",
        "GIT_INDEX_FILE": "/elsewhere/.git/index",
        "UV_PROJECT_ENVIRONMENT": "/elsewhere/.venv",
        "PYTHONSAFEPATH": "1",  # the checkout on PYTHONPATH finds verify itself
        "PYTHONPATH": os.pathsep.join(map(str, (tmp_path / "src", tmp_path))),
    }
    run = run_real(tmp_path, **needed, **selecting)
    assert run.returncode == 0, run.stderr
    children = {}
    for argv, env in map(json.loads, environments.read_text().splitlines()):
        role = "server" if "serve" in argv else "checks" if "tools.verify.real" in argv else None
        if role:
            children[role] = env
    assert children.keys() == {"server", "checks"}
    for env in children.values():
        assert env.items() >= needed.items()
        assert not env.keys() & selecting.keys() - {"PYTHONPATH"}
        [snapshot] = {Path(path).parent for path in env["PYTHONPATH"].split(os.pathsep)[:1]}
        assert env["PYTHONPATH"].split(os.pathsep) == [str(snapshot / "src"), str(snapshot)]


# A real console-script subprocess, with a loopback server replaying TURNS in place of the
# checkpoint.
SERVER = """\
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from .response import REPLIES

turns = iter(name for name in REPLIES if name != "tool_result")

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        name = "tool_result" if request["messages"][-1]["role"] == "tool" else next(turns)
        self.send_response(200)
        self.end_headers()
        if name != "disconnect":  # the client hangs up at the headers
            self.wfile.write(REPLIES[name])

def app():
    with HTTPServer(("127.0.0.1", 0), Handler) as httpd:
        print(f"Listening on http://127.0.0.1:{httpd.server_port}/", flush=True)
        httpd.serve_forever()
"""


def replies(result: str) -> str:
    """The fake server's replies, answering the tool result with ``result``."""
    turns = copy.deepcopy(TURNS)
    turns["tool_result"]["content"] = result
    bodies = {name: answer(**turn) for name, turn in turns.items()}
    return f"REPLIES = {bodies!r}\n"


GOOD, BAD = replies("21 Celsius"), replies("17 Celsius")
STALE_CHECK = ("fullmatch(text) is not None", "fullmatch(text) is     None")


def stopping_at_edited(stop: str) -> str:
    """The fake server's replies, running the statement ``stop`` in place of its third reply,
    once the fresh and resumed checks are made."""
    stopping = f"""
import os, pathlib, time

class Stopping(dict):
    def __getitem__(self, name):
        if name == "edited":
            {stop}
        return super().__getitem__(name)

REPLIES = Stopping(REPLIES)
"""
    return GOOD + stopping


REAL = [sys.executable, "-m", "tools.verify", "real", "--model", "inkling"]


def run_real(root: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    """Run real as a user would, from the checkout at ``root``, on CPU."""
    inherited = {k: v for k, v in os.environ.items() if k != "PYTHONPYCACHEPREFIX"}
    return subprocess.run(
        [*REAL, *(args or ["--no-reserve"])],
        check=False,
        cwd=root,
        env=inherited | {"CUDA_VISIBLE_DEVICES": ""} | env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def fake_checkout(root: Path, response: str | None) -> Path:
    """Commit verify's sources and the fake server, which replies with ``response``
    (None: left untracked); returns the reply module's path."""
    shutil.copytree(ROOT / "tools", root / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    package = root / "src/mega_decode"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "cli.py").write_text(SERVER)
    (root / ".gitignore").write_text("agent_space/\n__pycache__/\n")
    git(root, "init", "-q")
    if response is not None:
        (package / "response.py").write_text(response)
    commit(root, "initial")
    return package / "response.py"


def summary_of(root: Path) -> dict:
    (record,) = (root / "agent_space/evidence").glob("*/summary.json")
    return json.loads(record.read_text())


def made(summary: dict) -> list[tuple[str, bool]]:
    return [(check["name"], check["passed"]) for check in summary["checks"]]


def failures(root: Path) -> tuple[dict, set[str]]:
    summary = summary_of(root)
    assert len(summary["checks"]) == 6, summary["checks"]
    return summary, {check["name"] for check in summary["checks"] if not check["passed"]}


@pytest.mark.parametrize(
    "change",
    [
        "edited-while-serving",
        "commit-what-ran",
        "moving-head",
        "verifier-edited-safe-path",
    ],
)
def test_server_replies_from_the_tree_named_in_its_summary(tmp_path, monkeypatch, change):
    source = fake_checkout(
        tmp_path, {"edited-while-serving": GOOD, "commit-what-ran": None}.get(change, BAD)
    )
    head = git(tmp_path, "rev-parse", "HEAD")
    monkeypatch.setattr(real, "ROOT", tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "src"))
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    verifier = tmp_path / "tools/verify/real.py"
    if change == "commit-what-ran":
        source.write_text(GOOD)  # an untracked module at launch
    elif change == "verifier-edited-safe-path":
        # Python leaves the working directory off the path; the checkout's tools are on it.
        monkeypatch.setenv("PYTHONSAFEPATH", "1")
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (tmp_path / "src", tmp_path))))
    elif change == "moving-head":
        original = real.git_or_raise

        def advance_after_head(root, *args, **kwargs):
            result = original(root, *args, **kwargs)
            if args == ("rev-parse", "HEAD"):
                source.write_text(GOOD)
                commit(tmp_path, "next head")
            return result

        monkeypatch.setattr(real, "git_or_raise", advance_after_head)

    listening_port = real.listening_port

    def edit_once_listening(server, log) -> int:
        port = listening_port(server, log)
        (record,) = (tmp_path / "agent_space/evidence").glob("*/summary.json")
        launched = json.loads(record.read_text())
        assert launched["tree"] and not launched["passed"]  # already recorded if the verifier dies
        if change == "commit-what-ran":
            commit(tmp_path, "what ran")
        if change in {"commit-what-ran", "edited-while-serving"}:
            source.write_text(BAD)  # checkout edits don't change what serves
        elif change == "verifier-edited-safe-path":
            verifier.write_text(verifier.read_text().replace(*STALE_CHECK))  # nor what judges
        return port

    monkeypatch.setattr(real, "listening_port", edit_once_listening)
    code = 0
    try:
        real.real("inkling", reserve=False, minutes=1)
    except typer.Exit as error:
        code = error.exit_code
    summary, failed = failures(tmp_path)
    assert summary["tree"] == git(tmp_path, "rev-parse", "HEAD^{tree}")
    assert summary["head"] == head
    label = head[:12] + ("-dirty" if change in {"commit-what-ran", "moving-head"} else "")
    assert summary["commit"] == label
    assert next((tmp_path / "agent_space/evidence").iterdir()).name.endswith(f"-inkling-{label}")
    judged = {"tool_result"} if change == "verifier-edited-safe-path" else set()
    assert failed == judged, summary["checks"]
    assert summary["passed"] == (code == 0) == (not failed)


@pytest.mark.parametrize(
    "stale",
    [
        STALE_CHECK,
        ('all(check["passed"]', 'any(check["passed"]'),
        ("exited == 0", "exited != 0"),
    ],
    ids=["stale-check", "stale-verdict", "stale-published-verdict"],
)
@pytest.mark.parametrize("result", ["17 Celsius", "21 Celsius"])
def test_the_recorded_trees_checks_decide_the_verdict(tmp_path, result, stale):
    """The checkout's bytecode for verify's own module is stale: the conversation accepts a
    tool result of 17 where the committed source requires 21 or passes a run with any check
    passed rather than all, or verify's own process publishes a failed conversation as a pass.
    The verdict must follow the source in each case."""
    fake_checkout(tmp_path, replies(result))
    verifier = tmp_path / "tools/verify/real.py"
    source = verifier.read_text()
    assert source.count(stale[0]) == 1
    seed_stale_bytecode(verifier, source.replace(*stale))
    run = run_real(tmp_path)
    summary, failed = failures(tmp_path)
    assert failed == ({"tool_result"} if result == "17 Celsius" else set()), summary["checks"]
    assert run.returncode == (1 if failed else 0), run.stderr
    assert summary["passed"] == (not failed)


def slow_gpu_run(root: Path) -> str:
    """A PATH whose gpu-run stands in for the real one, reserving nothing, and like it takes a
    while to exit after its command."""
    wrapper = root / "agent_space/bin/gpu-run"  # ignored, so outside the recorded tree
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text('#!/bin/bash\nshift 4\n"$@"\ncode=$?\nsleep 1.5\nexit $code\n')
    wrapper.chmod(0o755)
    return f"{wrapper.parent}{os.pathsep}{os.environ['PATH']}"


EXPIRED = "The server passed 45 minutes and was killed."
BEFORE_EDITED = [("fresh", True), ("resumed", True)]


@pytest.mark.parametrize(
    ("response", "checks", "exits", "reserved"),
    [
        pytest.param(
            stopping_at_edited(f"return {stream({'error': {'message': 'failed'}}, done=False)!r}"),
            BEFORE_EDITED,
            (128 + signal.SIGTERM, 1),
            False,
            id="rejected-stream",
        ),
        pytest.param(
            stopping_at_edited("os._exit(124)"), BEFORE_EDITED, (124, 1), False, id="timed-out"
        ),
        pytest.param(
            stopping_at_edited("os._exit(124)"),
            BEFORE_EDITED,
            (124, 1),
            True,
            id="timed-out-under-slow-gpu-run",
        ),
        pytest.param("import os\nos._exit(124)\n", [], (124, None), False, id="timed-out-loading"),
    ],
)
def test_a_conversation_that_stops_early_fails_with_the_checks_it_made(
    tmp_path, response, checks, exits, reserved
):
    """A server whose stream the conversation rejects, or that the timeout kills (status 124)
    mid-conversation or while it still loads, fails the run. The summary keeps the checks made
    before it and both exit statuses, the server's as teardown reaped it, and real says when
    the server ran out of time, even when the reservation wrapping the server takes a while to
    exit after it."""
    fake_checkout(tmp_path, response)
    if reserved:
        run = run_real(tmp_path, "--reserve", PATH=slow_gpu_run(tmp_path))
    else:
        run = run_real(tmp_path)
    summary = summary_of(tmp_path)
    assert run.returncode == 1 and not summary["passed"], run.stderr
    assert made(summary) == checks
    assert (summary["server_exit"], summary["conversation_exit"]) == exits
    assert (EXPIRED in run.stderr) == (exits[0] == 124)


# The server forks before its last reply and exits 124, as the timeout reports a kill. The
# reply goes out only once the timeout process (the group leader) has exited, so verify sees
# the expiry when the conversation ends.
EXPIRING_AFTER_LAST_REPLY = (
    GOOD
    + """
import os, time

class Expiring(dict):
    def __getitem__(self, name):
        if name == "retry":
            if os.fork():
                os._exit(124)
            with open(f"/proc/{os.getpgid(0)}/stat") as leader:
                while leader.read().rpartition(") ")[2][0] != "Z":
                    time.sleep(0.01)
                    leader.seek(0)
        return super().__getitem__(name)

REPLIES = Expiring(REPLIES)
"""
)
# The server still listens after the last reply, and the deadline passes as verify ends it.
EXPIRING_IN_TEARDOWN = (
    GOOD
    + """
import os, signal

signal.signal(signal.SIGTERM, lambda *_: os._exit(124))
"""
)


@pytest.mark.parametrize(
    "response",
    [EXPIRING_AFTER_LAST_REPLY, EXPIRING_IN_TEARDOWN],
    ids=["after-last-reply", "in-teardown"],
)
def test_a_server_that_expires_after_the_last_reply_keeps_the_verdict_and_says_so(
    tmp_path, response
):
    """Every check got a whole reply before the server ran out of time, so the run passes; the
    expiry is still reported."""
    fake_checkout(tmp_path, response)
    run = run_real(tmp_path)
    summary, failed = failures(tmp_path)
    assert run.returncode == 0 and summary["passed"] and not failed, run.stderr
    assert (summary["server_exit"], summary["conversation_exit"]) == (124, 0)
    assert EXPIRED in run.stderr


def test_the_summary_publishes_the_conversations_own_exit_status(tmp_path):
    """The conversation's exit status is the verdict, whatever its checks say: one that exits 2
    after six passing checks fails the run, and the summary records the 2."""
    fake_checkout(tmp_path, GOOD)
    verifier = tmp_path / "tools/verify/real.py"
    source = verifier.read_text()
    assert source.count("converse(session)\n") == 1
    verifier.write_text(
        source.replace("converse(session)\n", "converse(session)\n    raise SystemExit(2)\n")
    )
    commit(tmp_path, "the conversation exits 2")
    run = run_real(tmp_path)
    summary, failed = failures(tmp_path)
    assert not failed and not summary["passed"]
    assert summary["conversation_exit"] == 2 and run.returncode == 1, run.stderr
    assert "The conversation exited (2)." in run.stderr


def test_a_run_writes_no_bytecode_for_its_scratch_tree(tmp_path):
    """Under an inherited PYTHONPYCACHEPREFIX, bytecode compiled for the scratch archive would
    outlive it there, for a later archive at that path to reuse."""
    fake_checkout(tmp_path, GOOD)
    prefix = tmp_path / "pycache"
    run = run_real(tmp_path, PYTHONPYCACHEPREFIX=str(prefix))
    assert run.returncode == 0, run.stderr
    assert not list(prefix.rglob("mega-real-*"))


def tagged(tag: str) -> dict[int, str]:
    """The command lines of live processes whose environment carries ``tag``."""
    found = {}
    for proc in Path("/proc").iterdir():
        try:
            if f"MEGA_REAL_TEST={tag}".encode() in (proc / "environ").read_bytes().split(b"\0"):
                found[int(proc.name)] = (proc / "cmdline").read_text(errors="replace")
        except (OSError, ValueError):  # not a process, gone, or another user's
            pass
    return found


@pytest.mark.parametrize(
    ("sent", "code", "exits"),
    [
        (signal.SIGTERM, 128 + signal.SIGTERM, (128 + signal.SIGTERM,) * 2),
        (signal.SIGINT, 128 + signal.SIGINT, (128 + signal.SIGINT,) * 2),
        (signal.SIGKILL, -signal.SIGKILL, (None, None)),
    ],
    ids=["SIGTERM", "SIGINT", "SIGKILL"],
)
def test_a_signal_mid_reply_ends_the_server_and_the_conversation(tmp_path, sent, code, exits):
    """Cancelling real while the server is still replying, or killing it outright, leaves
    neither of them running, and keeps the checks already made in a failed summary. A
    cancelled real records the statuses its children ended with; a killed one cannot."""
    asked = tmp_path / "asked"
    fake_checkout(
        tmp_path, stopping_at_edited(f"pathlib.Path({str(asked)!r}).touch(); time.sleep(600)")
    )
    tag = str(tmp_path)
    scratch = tmp_path / "tmp"  # a killed real leaves its scratch directory
    scratch.mkdir()
    env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "MEGA_REAL_TEST": tag, "TMPDIR": str(scratch)}
    with subprocess.Popen(
        [*REAL, "--no-reserve"], cwd=tmp_path, env=env, stdout=subprocess.DEVNULL
    ) as run:
        deadline = time.monotonic() + 120
        while not asked.exists():
            assert run.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        assert any("tools.verify.real" in cmdline for cmdline in tagged(tag).values())
        run.send_signal(sent)
        assert run.wait(timeout=120) == code
    deadline = time.monotonic() + 30  # after a SIGKILL, the watchdogs end the groups
    while tagged(tag):
        assert time.monotonic() < deadline, tagged(tag)
        time.sleep(0.05)
    summary = summary_of(tmp_path)
    assert made(summary) == BEFORE_EDITED and not summary["passed"]
    assert (summary["server_exit"], summary["conversation_exit"]) == exits

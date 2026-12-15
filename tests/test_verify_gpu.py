"""Ownership of verify's subprocess trees. All workloads here are CPU-only."""

import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from tools.verify.cli import app
from tools.verify.gpu import on_one_gpu, owned, process_group

ROOT = Path(__file__).resolve().parents[1]
WORKER = """\
import os, signal, subprocess, sys
if sys.argv[1] == 'teardown':
    def acknowledge(sig, frame):
        print(sig, flush=True)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, acknowledge)
subprocess.Popen(['sleep', '300'])
print(os.getpid(), os.getpgrp(), flush=True)
while True:
    signal.pause()
"""


def verify_probe(mode: str, tmp: str) -> None:
    @app.command()
    def probe() -> None:
        with tempfile.TemporaryDirectory(dir=tmp):
            if mode in ("acquisition", "removal"):

                class Scratch:
                    """Made by its constructor, as TemporaryDirectory is."""

                    def __init__(self) -> None:
                        self.path = Path(tmp) / "scratch"
                        self.path.mkdir()
                        if mode == "acquisition":
                            os.kill(os.getpid(), signal.SIGTERM)  # arrives once it exists

                    def __enter__(self) -> Path:
                        return self.path

                    def __exit__(self, *_) -> None:
                        if mode == "removal":
                            os.kill(os.getpid(), signal.SIGTERM)  # arrives as removal starts
                        shutil.rmtree(self.path)

                with owned(Scratch):
                    return
            if mode == "between":
                with process_group(["true"]) as worker:
                    assert worker.wait() == 0
                print(os.getpid(), os.getpgrp(), flush=True)
                signal.pause()
                return

            def before_exec() -> None:
                print(os.getpid(), os.getpgrp(), flush=True)
                os.read(0, 1)  # keep the caller inside Popen until the test signals it

            with process_group(
                [sys.executable, "-c", WORKER, mode],
                preexec_fn=before_exec if mode == "launch" else None,
            ) as worker:
                if mode == "teardown":
                    sys.stdin.buffer.read(1)
                else:
                    worker.wait()

    app(["probe"])


def event(caller: subprocess.Popen) -> bytes:
    assert select.select([caller.stdout], [], [], 10)[0], "no acknowledgement from the probe"
    return caller.stdout.readline().strip()


def group_exists(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def wait_empty(group: int) -> bool:
    deadline = time.monotonic() + 3
    while group_exists(group) and time.monotonic() < deadline:
        time.sleep(0.02)
    return not group_exists(group)


@contextmanager
def running_probe(tmp: Path, mode: str) -> Iterator[tuple[subprocess.Popen, int]]:
    # The caller is supervised too: a killed pytest worker must not orphan it.
    with process_group(
        [sys.executable, __file__, mode, str(tmp)],
        env=os.environ | {"PYTHONPATH": str(ROOT)},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    ) as caller:
        groups = []
        try:
            pid, group = map(int, event(caller).split())
            for member, expected in ((caller.pid, caller.pid), (pid, group)):
                actual = subprocess.check_output(["ps", "-o", "pgid=", "-p", str(member)])
                assert int(actual) == expected != os.getpgrp()
                groups.append(expected)
            yield caller, group
        finally:
            # Also clean up on the buggy implementation, which deliberately leaves a tree alive.
            if caller.poll() is None:
                caller.kill()
            caller.wait(timeout=5)
            for group in set(groups) - {caller.pid}:  # process_group ends the caller's own
                if group_exists(group):
                    os.killpg(group, signal.SIGKILL)
                    assert wait_empty(group)


def test_a_run_ends_the_processes_its_command_leaves_behind():
    """A timeout stops only pytest itself; its xdist workers must not keep holding the GPU."""
    with process_group(["bash", "-c", "sleep 600 & echo $!"], stdout=subprocess.PIPE) as run:
        straggler = int(run.stdout.readline())
        run.stdout.close()
        assert run.wait() == 0
        os.kill(straggler, 0)  # outlives the command, as xdist workers outlive a killed pytest
    with pytest.raises(ProcessLookupError):
        os.kill(straggler, 0)


def test_a_reserved_run_ends_what_its_command_leaves_behind(tmp_path, monkeypatch):
    """Without --foreground, timeout moves itself and the tests into a group of their own, which
    ending the reserved command's group would miss: xdist workers would keep the GPU."""
    gpu_run = tmp_path / "gpu-run"
    gpu_run.write_text('#!/bin/bash\nshift 4\n"$@"\n')  # holds a reservation around its command
    gpu_run.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    command = on_one_gpu(["bash", "-c", "sleep 60 & echo $!"], 1, reserve=True)
    with process_group(command, stdout=subprocess.PIPE) as run:
        straggler = int(run.stdout.readline())
        run.stdout.close()
        assert run.wait() == 0
    with pytest.raises(ProcessLookupError):
        os.kill(straggler, 0)


@pytest.mark.parametrize(
    ("first", "second"),
    [(None, signal.SIGTERM), (signal.SIGTERM, signal.SIGINT), (signal.SIGINT, signal.SIGTERM)],
    ids=["ordinary", "term-then-int", "int-then-term"],
)
def test_a_signal_during_acknowledged_teardown_escalates_and_reaps(tmp_path, first, second):
    with running_probe(tmp_path, "teardown") as (caller, group):
        if first is None:
            caller.stdin.write(b"x")  # ordinary end of the with block
        else:
            caller.send_signal(first)
        assert int(event(caller)) == (first or signal.SIGTERM)
        caller.send_signal(second)
        code = caller.wait(timeout=5)
        assert not group_exists(group)
        assert code == 128 + (first or second)


@pytest.mark.parametrize(
    ("mode", "death"),
    [
        ("death", signal.SIGHUP),
        ("death", signal.SIGKILL),
        ("teardown", signal.SIGKILL),
        ("launch", signal.SIGKILL),
    ],
    ids=["hangup", "harness-kill", "kill-during-teardown", "kill-during-launch"],
)
def test_caller_group_death_releases_the_workload_group(tmp_path, mode, death):
    with running_probe(tmp_path, mode) as (caller, group):
        if mode == "teardown":
            caller.stdin.write(b"x")
            assert int(event(caller)) == signal.SIGTERM
        os.killpg(caller.pid, death)
        code = caller.wait(timeout=5)
        if mode == "launch":
            caller.stdin.write(b"x")  # let the just-forked child reach exec after its caller died
        assert wait_empty(group), "orphaned workload group"
        assert code == 128 + death


def test_a_signal_after_a_group_ends_still_stops_the_command(tmp_path):
    """process_group defers signals while it starts and ends a group; once a group has ended, a
    signal must stop the command again."""
    with running_probe(tmp_path, "between") as (caller, _):
        caller.terminate()
        code = caller.wait(timeout=5)
        assert not list(tmp_path.iterdir())
        assert code == 143


@pytest.mark.parametrize("stage", ["acquisition", "removal"])
def test_a_signal_while_scratch_is_made_or_removed_lets_that_finish(tmp_path, stage):
    """A cancelled verify command must not leave its scratch directory behind, even one its
    constructor had just made when the signal arrived."""
    with process_group(
        [sys.executable, __file__, stage, str(tmp_path)],
        env=os.environ | {"PYTHONPATH": str(ROOT)},
    ) as probe:
        assert probe.wait(timeout=10) == 143
    assert not list(tmp_path.iterdir())


def test_cancel_inside_popen_reaps_the_child_that_has_not_execed(tmp_path):
    with running_probe(tmp_path, "launch") as (caller, group):
        caller.terminate()
        caller.stdin.write(b"x")
        assert caller.wait(timeout=5) == 143
        assert not group_exists(group)


@pytest.mark.parametrize(
    ("exit_command", "code"), [("exit 75", 75), ("exit 124", 124), ("kill -TERM $$", 143)]
)
def test_workload_leads_the_group_and_keeps_its_stdio_environment_and_status(
    tmp_path, monkeypatch, exit_command, code
):
    (tmp_path / "sitecustomize.py").write_text("raise SystemExit('unexpected PYTHONPATH')")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    command = ["sh", "-c", f'cat; echo "$PWD $VALUE" >&2; {exit_command}']
    with process_group(
        command,
        cwd=tmp_path,
        env=os.environ | {"VALUE": "test"},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as run:
        assert run.communicate("a request", timeout=5) == (
            "a request",
            f"{tmp_path} test\n",
        )
        assert run.returncode == run.wait() == code


if __name__ == "__main__":
    verify_probe(*sys.argv[1:])

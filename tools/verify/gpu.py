"""Owned process groups and scratch directories for verify's subprocesses, the environment of
every child a gate starts, and GPU commands that gpu-run reserves for their lifetime, under a
process timeout."""

import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Annotated

import typer

from .repository import repository_variables

# The checkout verify checks: the one it belongs to (tools/verify/__main__.py).
ROOT = Path(__file__).resolve().parents[2]
Reserve = Annotated[
    bool, typer.Option(help="Reserve the GPU with gpu-run, which a shared machine needs.")
]


def on_one_gpu(command: list[str], minutes: int, reserve: bool) -> list[str]:
    """``command`` under a timeout, inside a gpu-run reservation unless ``reserve`` is off.

    The timeout starts once the GPU is reserved and stops only ``command`` itself: run the result
    with `process_group`, which ends what ``command`` leaves behind. ``--foreground`` keeps
    ``command`` in that group. The result names the gpu-run found on PATH by its absolute path,
    so a caller can check what reserves before it runs, from any directory.

    Inside a reservation, gpu-run auto reuses every GPU the outer one holds, so a reservation of
    more than one is refused: the command gets one GPU.
    """
    if minutes < 1:  # GNU timeout reads 0 as no deadline
        raise typer.BadParameter("must be at least 1", param_hint="--minutes")
    command = ["timeout", "--foreground", "--kill-after=30s", f"{minutes}m", *command]
    if not reserve:
        return command
    if (gpu_run := shutil.which("gpu-run")) is None:
        raise typer.BadParameter(
            "gpu-run is not on PATH; pass --no-reserve to use the visible GPUs unreserved",
            param_hint="--reserve",
        )
    if "," in (outer := os.environ.get("GPU_RUN_GPU_INDEX", "")):
        raise typer.BadParameter(
            f"this runs inside a reservation of GPUs {outer}, all of which gpu-run auto would "
            "reuse; run outside it, or pass --no-reserve with one of them visible",
            param_hint="GPU_RUN_GPU_INDEX",
        )
    return [os.path.abspath(gpu_run), "--timeout", "3600", "auto", "--", *command]


def remove_bytecode(root: Path) -> None:
    """Remove the bytecode of every module in the checkout ``root``, wherever Python looks for
    it, in the tree or under PYTHONPYCACHEPREFIX: Python reuses a compiled module whose source
    kept its size and modification second, as a scripted edit or a time-preserving copy can leave
    it, and a test may import any of them, an example's included. A gate calls this as it launches
    its tests; verify compiles its own modules from source.

    Only the checkout's own modules lose theirs. A virtual environment in the checkout holds the
    installed packages', .git no module's, and another repository its own: a directory holding a
    .git, or a bare repository's, holding HEAD, objects and refs. All are skipped, in the tree and
    in the prefix's mirror of the checkout, the only part of a prefix walked, even of one inside
    the checkout. A directory below either is skipped as a repository when it or its source in the
    checkout is one, or when cleanup cannot look inside it.

    Python caches each source at that source's own path under the prefix, so a prefix that is the
    checkout puts every other source's bytecode in it, one that holds the checkout can put another
    source's there, and a mirror reached through a symbolic link is somewhere else: all are
    refused before anything is removed. No walk follows a symbolic link.
    """
    caches = [root]
    prefix = None
    if variable := os.environ.get("PYTHONPYCACHEPREFIX"):
        prefix = Path(variable).resolve()
        if root.is_relative_to(prefix):
            raise typer.BadParameter(
                f"{prefix} is or holds the checkout; choose a prefix that does not",
                param_hint="PYTHONPYCACHEPREFIX",
            )
        mirror = prefix / root.relative_to(root.anchor)
        if mirror.resolve() != mirror:
            raise typer.BadParameter(
                f"its mirror of the checkout, {mirror}, leads through a symbolic link to "
                f"{mirror.resolve()}",
                param_hint="PYTHONPYCACHEPREFIX",
            )
        caches.append(mirror)
    for cache in caches:
        for directory, subdirectories, files in cache.walk():
            source = root / directory.relative_to(cache)
            subdirectories[:] = [
                d
                for d in subdirectories
                if directory / d != prefix
                and d != ".git"
                and not (is_repository(directory / d) or is_repository(source / d))
                and not (source / d / "pyvenv.cfg").exists()
            ]
            for name in files:
                if name.endswith(".pyc"):
                    (directory / name).unlink(missing_ok=True)


def is_repository(directory: Path) -> bool:
    """Whether ``directory`` holds a .git or is a bare repository; one cleanup cannot look inside
    counts, so nothing in it is removed."""
    try:
        return (directory / ".git").exists() or all(
            (directory / name).exists() for name in ("HEAD", "objects", "refs")
        )
    except PermissionError:
        return True


# uv's variables that choose the project, its directory or its environment.
UV_PROJECT_SELECTION = ("UV_PROJECT", "UV_WORKING_DIR", "UV_PROJECT_ENVIRONMENT")
# Python's variables that put other code on the path or move the standard library.
PYTHON_PATHS = ("PYTHONPATH", "PYTHONHOME", "PYTHONSAFEPATH", "PYTHONUSERBASE", "PYTHONPLATLIBDIR")


def gate_environment(root: Path, **overrides: str) -> dict[str, str]:
    """The environment of every child a gate starts: verify's own, less the families of variables
    below, with ``overrides``.

    Dropped: git's repository variables (repository.py), uv's project, directory and environment
    variables, Python's path variables, pytest's PYTEST_ variables and PYTHONOPTIMIZE, which could
    narrow a run, or strip the asserts of a test's subprocess, without changing its status, and
    ruff's RUFF_ variables, which could send its findings elsewhere. Everything else passes, as the
    tests, downloads and gpu-run need: HOME, PATH, TMPDIR, the Hugging Face cache and token,
    proxies, XDG_RUNTIME_DIR. So do other tools' settings, some of which select other code, such as
    Inductor's TORCH_CUSTOM_PYTHONPATH and Triton's TRITON_KERNEL_OVERRIDE. PYTHONPATH is
    ``root/src`` and ``root``, then any PYTHONPATH in ``overrides``, ahead of another checkout's
    editable install, and tests/conftest.py fails a run whose mega_decode or examples still comes
    from elsewhere.
    """
    dropped = repository_variables() | {*UV_PROJECT_SELECTION, *PYTHON_PATHS, "PYTHONOPTIMIZE"}
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in dropped and not k.startswith(("PYTEST_", "RUFF_"))
    }
    env |= overrides
    paths = (str(root / "src"), str(root), env.get("PYTHONPATH"))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
    return env


@dataclass
class Cancellation:
    """Unwind on the first signal, but never interrupt acquisition or release of a group, or of
    a scratch directory that ``owned`` holds."""

    signum: int = 0
    count: int = 0
    interruptible: bool = True

    def __call__(self, signum: int, frame: FrameType | None) -> None:
        self.count += 1
        if not self.signum:
            self.signum = signum
            self.check()

    def check(self) -> None:
        if self.signum and self.interruptible:
            raise SystemExit(128 + self.signum)

    @contextmanager
    def delivery(self, *, interruptible: bool) -> Iterator[None]:
        previous = self.interruptible
        try:
            self.interruptible = interruptible
            self.check()
            yield
        finally:
            self.interruptible = previous
            self.check()


@contextmanager
def command_signals() -> Iterator[None]:
    cancel = Cancellation()
    with ExitStack() as stack:
        for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            stack.callback(signal.signal, sig, signal.signal(sig, cancel))
        yield


def cancellation() -> Cancellation:
    """The handler command_signals installed, or an inert one outside a verify command."""
    handler = signal.getsignal(signal.SIGTERM)
    return handler if isinstance(handler, Cancellation) else Cancellation()


@contextmanager
def owned[**P, T](
    factory: Callable[P, AbstractContextManager[T]], *args: P.args, **kwargs: P.kwargs
) -> Iterator[T]:
    """Create, enter and exit ``factory(*args, **kwargs)`` whole, as a constructor such as
    TemporaryDirectory's already acquires: a signal unwinds only the body between them."""
    cancel = cancellation()
    with (
        cancel.delivery(interruptible=False),
        factory(*args, **kwargs) as value,
        cancel.delivery(interruptible=True),
    ):
        yield value


# Exec in place only after the watchdog joins the group. If verify dies before arming it,
# the gate closes without a byte and the workload never starts. bash -p ignores BASH_ENV.
LAUNCH = 'gate=$1; shift; IFS= read -r -N 1 -u "$gate" || exit 125; exec {gate}<&-; exec -- "$@"'

# Its stdin has exactly one writer, in verify. Even a SIGKILL of verify's group closes it.
WATCHDOG = """\
import os, signal
for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, signal.SIG_IGN)
os.write(1, b'!')
os.close(1)
os.read(0, 1)
os.killpg(0, signal.SIGKILL)
"""


class GroupLeader(subprocess.Popen):
    """A Popen whose wait, poll and communicate all report shell exit status (128+N)."""

    @property
    def returncode(self) -> int | None:
        return self._status

    @returncode.setter
    def returncode(self, code: int | None) -> None:
        self._status = 128 - code if code is not None and code < 0 else code


def has_stragglers(group: int, watchdog: int) -> bool:
    """The watchdog pins its Linux process group until the last workload process is gone."""
    for name in os.listdir("/proc"):
        if name.isdecimal() and (pid := int(name)) != watchdog:
            try:
                if os.getpgid(pid) == group:
                    return True
            except ProcessLookupError:
                pass
    return False


def end_group(process: subprocess.Popen, watchdog: subprocess.Popen, cancel: Cancellation) -> None:
    group = process.pid
    initial = min(1, cancel.count)  # a second signal, or any signal in teardown, skips the grace
    try:
        os.killpg(group, cancel.signum or signal.SIGTERM)
        deadline = time.monotonic() + 60
        while cancel.count == initial and time.monotonic() < deadline:
            if process.poll() is not None and not has_stragglers(group, watchdog.pid):
                break
            time.sleep(0.05)
    finally:
        # A fork racing the /proc snapshot is still in the pinned group and receives this KILL.
        os.killpg(group, signal.SIGKILL)
        process.wait()
        watchdog.wait()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    raise RuntimeError(f"process group {group} is still present after SIGKILL")


@contextmanager
def process_group(command: list[str], **popen) -> Iterator[subprocess.Popen]:
    """Run the unmodified command in an owned group that cannot outlive its supervisor."""
    cancel = cancellation()
    with cancel.delivery(interruptible=False), ExitStack() as children:
        reader, writer = os.pipe()
        with os.fdopen(reader, "rb"), os.fdopen(writer, "wb") as gate:
            process = GroupLeader(
                ["/bin/bash", "-p", "-c", LAUNCH, "verify", str(reader), *command],
                pass_fds=(reader,),
                process_group=0,
                **popen,
            )
            process.args = command
            children.callback(process.wait)
            watchdog = children.enter_context(
                subprocess.Popen(
                    [sys.executable, "-IS", "-c", WATCHDOG],
                    process_group=process.pid,
                    stdin=subprocess.PIPE,
                    stdout=gate,
                )
            )
        try:
            with cancel.delivery(interruptible=True):
                yield process
        finally:
            end_group(process, watchdog, cancel)

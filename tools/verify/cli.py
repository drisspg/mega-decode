"""Verify a change locally: there is no hosted CI, so these commands are the CI.

Run from the repository root, for example: uv run --locked python -m tools.verify host
"""

import os
import shlex
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated

import typer

from .features import FEATURES
from .gpu import (
    ROOT,
    Reserve,
    command_signals,
    gate_environment,
    on_one_gpu,
    process_group,
    remove_bytecode,
)
from .ptx import ptx
from .real import real
from .reservations import NO_LOCKS, NO_RESERVATIONS, RESERVATION

app = typer.Typer(no_args_is_help=True, add_completion=False, rich_markup_mode=None, help=__doc__)


@app.callback()
def supervise(ctx: typer.Context) -> None:
    ctx.with_resource(command_signals())


def run_steps(steps: list[tuple[str, list[str]]], env: dict[str, str]) -> None:
    """Run every step in ``env``, even after a failure, then summarize; exit 1 if any failed."""
    results = []
    for name, command in steps:
        typer.echo(f"== {name}: {shlex.join(command)}", err=True)
        start = time.monotonic()
        try:
            code = subprocess.run(command, check=False, cwd=ROOT, env=env).returncode
        except FileNotFoundError:
            code = 127
        results.append((name, code, time.monotonic() - start))
    for name, code, seconds in results:
        typer.echo(f"{name}: {'ok' if code == 0 else f'FAILED (exit {code})'} in {seconds:.1f} s")
    if any(code for _, code, _ in results):
        raise typer.Exit(1)


def pytest_command(*options: str, tests: Iterable[str] = ()) -> list[str]:
    """pytest configured by the checkout's pyproject.toml alone, with the gate's options in
    place of any addopts and ``tests`` after ``--``: an untracked pytest.ini, an addopts line or a
    test argument such as --collect-only could otherwise change what a gate runs without
    changing its status. It starts with NO_RESERVATIONS first on PATH, as tests/__init__.py
    would put it only once pytest imports it: a plugin or module imported earlier could keep the
    gpu-run it finds. GPU_RUN_LOCK_DIR=NO_LOCKS fails the real gpu-run that a test finds anyway,
    through an absolute path or a login shell's PATH, once the command drops RESERVATION. device
    runs this command inside the reservation that the real gpu-run takes."""
    config = str(ROOT / "pyproject.toml")
    path = os.pathsep.join((str(NO_RESERVATIONS), os.environ["PATH"]))
    pytest = [sys.executable, "-m", "pytest", "-c", config, "-o", "addopts=", *options]
    unset = [f"--unset={name}" for name in RESERVATION]
    # tests/__init__.py applies the same values, but only once pytest has started and loaded plugins.
    return ["env", *unset, f"PATH={path}", f"GPU_RUN_LOCK_DIR={NO_LOCKS}", *pytest, "--", *tests]


TransformersSrc = Annotated[
    Path | None,
    typer.Option(
        envvar="MEGA_DECODE_TRANSFORMERS_SRC",
        help="The src directory of a Transformers checkout at cff9901b, for the Qwen4 "
        "Hugging Face parity tests.",
    ),
]
Workers = Annotated[int, typer.Option(help="pytest-xdist worker processes.")]


def parity_path(transformers_src: Path | None) -> dict[str, str]:
    """PYTHONPATH with ``transformers_src``, if given."""
    if transformers_src is None:
        return {}
    package = transformers_src / "transformers"
    # Without the package's __init__.py, Python would import the installed Transformers.
    if not ((package / "__init__.py").is_file() and (package / "models/qwen4_moe").is_dir()):
        raise typer.BadParameter(
            f"{transformers_src} has no transformers package with models/qwen4_moe",
            param_hint="--transformers-src",
        )
    return {"PYTHONPATH": str(transformers_src.resolve())}


# uv checks the lockfile of the workspace a project belongs to: in a parent uv workspace, the
# parent's, however stale the checkout's own. Run with bash -p, which ignores BASH_ENV: a function
# defined there could replace uv.
LOCKFILE = """\
workspace=$(uv workspace dir --project "$1") || exit
[ "$workspace" -ef "$1" ] || { echo "uv's workspace root is $workspace, not $1" >&2; exit 1; }
exec uv lock --check --project "$1"
"""


@app.command()
def host(workers: Workers = 6, transformers_src: TransformersSrc = None) -> None:
    """The lockfile, lint, formatting and every CPU test, with GPUs hidden. A skip fails unless
    `pytest --help` lists it under --fail-on-skip for host, or for host-parity given
    --transformers-src. Its tests need each family's tokenizer files in the Hugging Face cache
    and, of Glimmer 1.5, the NVFP4 config and QAT spec and both targets' safetensors indexes
    and embedding shards (docs/development.md). Where offline-compile tests time out because
    CuTeDSL's GPU probe is slow, set CUTE_DSL_ARCH=sm_100a first. Run before each commit."""
    python = sys.executable
    env = gate_environment(ROOT, CUDA_VISIBLE_DEVICES="", **parity_path(transformers_src))
    policy = "host" if transformers_src is None else "host-parity"
    # A CPU test hung for two minutes fails with its stacks, not after pyproject's fifteen.
    options = ("-n", str(workers), "-q", "-o", "faulthandler_timeout=120")
    remove_bytecode(ROOT)
    # Ruff's cache trusts a file whose size and modification time a scripted edit kept. Ruff skips
    # files, even tracked ones, that .git/info/exclude or the global core.excludesFile matches.
    run_steps(
        [
            ("lockfile", ["/bin/bash", "-p", "-c", LOCKFILE, "lockfile", str(ROOT)]),
            ("ruff check", [python, "-m", "ruff", "check", "--no-cache"]),
            ("ruff format", [python, "-m", "ruff", "format", "--check", "--no-cache"]),
            ("cpu tests", pytest_command(*options, f"--fail-on-skip={policy}", "--check-rows")),
        ],
        env,
    )


@app.command()
def device(
    tests: Annotated[
        list[str] | None, typer.Argument(help="pytest paths or node IDs (default: every test).")
    ] = None,
    transformers_src: TransformersSrc = None,
    reserve: Reserve = True,
    workers: Workers = 6,
    minutes: Annotated[int, typer.Option(help="Kill the test run after this long.")] = 60,
    dry_run: Annotated[
        bool,
        typer.Option(
            help="Print the command instead of running it. Run alone, it skips verify's "
            "removal of stale bytecode and cleanup of the run's process group."
        ),
    ] = False,
) -> None:
    """Run tests on one reserved SM100 GPU. A skip fails unless `pytest --help` lists it under
    --fail-on-skip for device. A full run needs --transformers-src and, in the Hugging Face
    cache, each family's tokenizer files and what host needs of Glimmer 1.5; on a B200-class
    GPU also Glimmer's NVFP4 assistant, in ~/.cache/huggingface/hub (docs/development.md). On
    SM103 (GB300) the tests that need SM100 exactly are errors, so a full run exits 1; the
    guide lists what else such a run may report."""
    options = ("-n", str(workers), "-q", "--fail-on-skip=device")
    pytest = pytest_command(*options, *([] if tests else ["--check-rows"]), tests=tests or ())
    command = on_one_gpu(pytest, minutes, reserve)
    env = gate_environment(ROOT, **parity_path(transformers_src))
    if dry_run:
        unset = [f"--unset={name}" for name in sorted(os.environ.keys() - env.keys())]
        assigned = [
            f"{name}={value}" for name, value in env.items() if os.environ.get(name) != value
        ]
        typer.echo(shlex.join(["env", *unset, *assigned, *command]))
        return
    remove_bytecode(ROOT)
    with process_group(command, cwd=ROOT, env=env) as run:
        code = run.wait()
    if code == 75:
        typer.echo("Every GPU stayed reserved for an hour (gpu-run exit 75).", err=True)
    elif code == 124:
        typer.echo(f"The test run passed {minutes} minutes and was killed.", err=True)
    raise typer.Exit(code)


@app.command()
def feature(
    query: Annotated[
        str | None, typer.Argument(help="Part of a feature's name (default: list them all).")
    ] = None,
) -> None:
    """Run the tests that exercise a user-visible feature, with GPUs hidden: a quick check, not
    proof."""
    matches = {name: tests for name, tests in FEATURES.items() if (query or "") in name}
    if not matches:
        raise typer.BadParameter(f"no feature matches {query!r}", param_hint="QUERY")
    if query is None:
        typer.echo("\n".join(f"{name}: {' '.join(tests)}" for name, tests in matches.items()))
        return
    typer.echo("\n".join(matches), err=True)
    tests = sorted({test for tests in matches.values() for test in tests})
    pytest = pytest_command("-q", "--fail-on-skip=feature", tests=tests)
    env = gate_environment(ROOT, CUDA_VISIBLE_DEVICES="")
    remove_bytecode(ROOT)
    raise typer.Exit(subprocess.run(pytest, check=False, cwd=ROOT, env=env).returncode)


app.command()(ptx)
app.command()(real)

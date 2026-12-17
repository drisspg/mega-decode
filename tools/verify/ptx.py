"""Compare uncached compiler output, not the installed JIT cache or the local GPU."""

import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal, get_args

import typer

from .gpu import ROOT, gate_environment, owned, process_group, remove_bytecode
from .real import git_or_raise, materialize, source_tree, write_whole

Family = Literal["inkling", "qwen4", "glimmer"]
Arch = Literal["sm_100a", "sm_103a", "sm_121a"]
Manifest = dict[str, str]


def diff(before: Manifest, after: Manifest) -> dict[str, list[str]]:
    result = {kind: [] for kind in ("identical", "changed", "added", "removed")}
    for name in sorted(before.keys() | after.keys()):
        if name not in before:
            kind = "added"
        elif name not in after:
            kind = "removed"
        elif before[name] != after[name]:
            kind = "changed"
        else:
            kind = "identical"
        result[kind].append(name)
    return result


def compile_manifest(
    snapshot: Path,
    families: tuple[str, ...],
    architectures: tuple[str, ...],
    workers: int,
    triton: bool,
) -> Manifest:
    hashes = {}
    for arch in architectures:
        with owned(tempfile.TemporaryDirectory, prefix="mega-ptx-") as scratch:
            results = Path(scratch) / "hashes.json"
            env = gate_environment(snapshot)
            for key in list(env):
                if key.startswith(("CUTE_DSL_", "TRITON_")):
                    del env[key]
            env.update(
                TMPDIR=scratch,
                OMP_NUM_THREADS="1",
                PYTHONDONTWRITEBYTECODE="1",
                CUTE_DSL_ARCH=arch,
                CUTE_DSL_NO_CACHE="1",
                CUTE_DSL_CACHE_DIR=str(Path(scratch) / "cute"),
                TRITON_CACHE_DIR=str(Path(scratch) / "triton"),
                TRITON_DISABLE_LINE_INFO="1",
                TRITON_ALWAYS_COMPILE="1",
                TRITON_DEFAULT_FP_FUSION="1",  # the pinned Triton 3.9 default
            )
            command = [
                sys.executable,
                "-m",
                "tools.verify.ptx_worker",
                str(results),
                str(workers),
                "all" if triton else "cute",
                *families,
            ]
            with process_group(command, cwd=ROOT, env=env) as run:
                if code := run.wait():
                    raise typer.Exit(code)
            hashes.update(json.loads(results.read_text()))
    return hashes


def ptx(
    output: Annotated[Path, typer.Argument(help="Write the manifest here (JSON).")],
    compare: Annotated[
        Path | None,
        typer.Option(
            exists=True, dir_okay=False, help="Baseline manifest. Exit 1 on any difference."
        ),
    ] = None,
    revision: Annotated[
        str | None,
        typer.Option(help="Compile this git revision's src instead of the working tree."),
    ] = None,
    family: Annotated[Family | None, typer.Option(help="Only this family (default: all).")] = None,
    arch: Annotated[
        Arch | None, typer.Option(help="Only this architecture (default: sm_100a and sm_121a).")
    ] = None,
    workers: Annotated[int, typer.Option(min=1, help="Parallel CPU compiler processes.")] = 16,
    triton: Annotated[
        bool, typer.Option(help="Include handwritten Triton launches alongside CuTeDSL.")
    ] = True,
) -> None:
    """Compile the decode matrix offline and hash raw PTX. No GPU or checkpoints needed.

    Production CuTeDSL builds only (checked=False); checked builds embed source locations.
    Run once with --revision REV, then again with --compare pointing at the first output.
    Use the same compiler environment and filters for both runs.
    """
    if compare and output.resolve() == compare.resolve():
        raise typer.BadParameter("choose an output different from --compare")
    before = None
    if compare:
        try:
            before = json.loads(compare.read_text())
        except json.JSONDecodeError as exc:
            raise typer.BadParameter(str(exc), param_hint="--compare") from exc
        if not isinstance(before, dict) or not all(isinstance(v, str) for v in before.values()):
            raise typer.BadParameter("expected an identity-to-hash object", param_hint="--compare")
    start = time.monotonic()
    remove_bytecode(ROOT)
    if revision is not None:
        tree = git_or_raise(
            ROOT, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{tree}}"
        )
    else:
        tree = source_tree(ROOT, git_or_raise(ROOT, "rev-parse", "HEAD"))
    typer.echo(f"Compiling tree {tree}")
    with owned(tempfile.TemporaryDirectory, prefix="mega-ptx-source-") as scratch:
        snapshot = Path(scratch)
        materialize(ROOT, tree, snapshot)
        hashes = compile_manifest(
            snapshot,
            (family,) if family else get_args(Family),
            (arch,) if arch else ("sm_100a", "sm_121a"),
            workers,
            triton,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_whole(output, json.dumps(hashes, sort_keys=True, indent=2) + "\n")
    for group, count in sorted(Counter(name.rsplit("/", 1)[0] for name in hashes).items()):
        typer.echo(f"{group}: {count}")
    typer.echo(f"{len(hashes)} kernels in {time.monotonic() - start:.1f} s: {output}")
    if before is not None:
        changes = diff(before, hashes)
        for kind, names in changes.items():
            typer.echo(f"{kind}: {len(names)}")
            if names and kind != "identical":
                typer.echo("\n".join(names))
        if before != hashes:
            raise typer.Exit(1)

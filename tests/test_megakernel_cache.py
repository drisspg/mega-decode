"""A real Warpdrive compile key tracks device helpers, not unrelated model entry points."""

import shutil
import subprocess
import sys
from pathlib import Path

import mega_decode


def test_transitive_model_edit_changes_compile_key(tmp_path: Path):
    package = tmp_path / "mega_decode"
    shutil.copytree(
        Path(mega_decode.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__")
    )

    def namespaces() -> list[str]:
        # Fingerprints are memoized per process; inspect a fresh launch, without compiling.
        return subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "from mega_decode.qwen4.visit_kernel import compile_visit; "
                    "from mega_decode.inkling.visit_kernel import compile_visit_kernel; "
                    "print(compile_visit.cache_namespace(), compile_visit_kernel.cache_namespace())"
                ),
            ],
            cwd=tmp_path,
            text=True,
            timeout=90,
        ).split()

    before = namespaces()
    for unrelated in (package / "cli.py", package / "qwen4/bench.py"):
        with unrelated.open("a") as source:
            source.write("\n# Unrelated presentation change.\n")
    assert namespaces() == before
    # Only Inkling's native prefetch compiler consumes these object-format rules.
    with (package / "megakernel/_prefetch_cubin.py").open("a") as patcher:
        patcher.write("\n# New revision of the native export format.\n")
    qwen, inkling = namespaces()
    assert qwen == before[0] and inkling != before[1]
    # visit_kernel -> qwen4.common -> megakernel.gemv
    with (package / "megakernel/gemv.py").open("a") as helper:
        helper.write("\n# New revision of the transitive device code.\n")
    assert namespaces()[0] != qwen

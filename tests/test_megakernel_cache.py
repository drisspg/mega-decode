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

    def namespace() -> str:
        # Fingerprints are memoized per process; inspect a fresh launch, without compiling.
        return subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "from mega_decode.qwen4.visit_kernel import compile_visit; "
                    "print(compile_visit.cache_namespace())"
                ),
            ],
            cwd=tmp_path,
            text=True,
            timeout=90,
        ).strip()

    before = namespace()
    for unrelated in (package / "cli.py", package / "qwen4/bench.py"):
        with unrelated.open("a") as source:
            source.write("\n# Unrelated presentation change.\n")
    assert namespace() == before
    # visit_kernel -> qwen4.common -> megakernel.gemv
    with (package / "megakernel/gemv.py").open("a") as helper:
        helper.write("\n# New revision of the transitive device code.\n")
    assert namespace() != before

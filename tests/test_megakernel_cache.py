"""Persistent cache identity after editing a helper imported outside attn_gym."""

import shutil
import subprocess
import sys
from pathlib import Path

from mega_decode.megakernel import cache


def test_transitive_model_edit_changes_compile_key(tmp_path: Path):
    # Shadow just enough of the installed package to exercise its real cache decorator
    # without mutating the checkout or compiling a kernel.
    package = tmp_path / "mega_decode"
    shared = package / "megakernel"
    shared.mkdir(parents=True)
    (package / "__init__.py").touch()
    (shared / "__init__.py").touch()
    shutil.copyfile(cache.__file__, shared / "cache.py")
    model = package / "qwen4"
    model.mkdir()
    (model / "__init__.py").touch()
    (model / "kernel.py").write_text(
        "from ..megakernel.cache import jit_cache\n"
        "from .middle import helper\n\n"
        "@jit_cache\ndef build():\n    return helper()\n"
    )
    (model / "middle.py").write_text("from ..megakernel.leaf import helper\n")
    leaf = shared / "leaf.py"

    def namespace() -> str:
        # Warpdrive memoizes fingerprints for the life of the interpreter. A fresh launch
        # must not find the first launch's object file after only leaf.py changes.
        return subprocess.check_output(
            [
                sys.executable,
                "-c",
                "from mega_decode.qwen4.kernel import build; print(build.cache_namespace())",
            ],
            cwd=tmp_path,
            text=True,
            timeout=90,
        ).strip()

    leaf.write_text("def helper(): return 1\n")
    before = namespace()
    (package / "cli.py").write_text("# Unrelated user interface edit\n")
    assert namespace() == before
    leaf.write_text("def helper(): return 2\n")
    assert namespace() != before

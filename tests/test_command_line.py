"""Every script answers --help and a mistyped option before it imports PyTorch."""

import os
import subprocess
import sys
from pathlib import Path
from typing import get_args

import pytest

from mega_decode.options import Qwen4Backend
from mega_decode.qwen4 import chat

ROOT = Path(__file__).parents[1]
SCRIPTS = [
    path.relative_to(ROOT)
    for folder in ("examples", "src")
    for path in sorted((ROOT / folder).rglob("*.py"))
    if '\nif __name__ == "__main__":' in path.read_text()
]


@pytest.fixture(scope="module")
def without_torch(tmp_path_factory) -> dict[str, str]:
    """An environment whose torch stops the process that imports it."""
    folder = tmp_path_factory.mktemp("without_torch")
    (folder / "torch.py").write_text(
        'raise SystemExit("imported torch before parsing: see mega_decode.command_line")\n'
    )
    return {**os.environ, "PYTHONPATH": os.pathsep.join((str(folder), str(ROOT / "src")))}


@pytest.mark.parametrize("script", SCRIPTS, ids=str)
def test_script_parses_before_importing_torch(script, without_torch):
    if script.parts[0] == "src":
        command = ["-m", ".".join(script.with_suffix("").parts[1:])]
    else:
        command = [str(script)]

    def run(option: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, *command, option],
            cwd=ROOT,
            env=without_torch,
            capture_output=True,
            text=True,
            check=False,
        )

    for option in ("--help", "-h"):
        shown = run(option)
        assert shown.returncode == 0, shown.stderr
        assert "--help" in shown.stdout
    mistyped = run("--bogus")
    assert mistyped.returncode == 2, mistyped.stderr
    assert not mistyped.stdout and "error: " in mistyped.stderr.splitlines()[-1].lower()


def test_developer_cli_offers_every_qwen4_backend():
    assert get_args(Qwen4Backend) == tuple(chat.BACKENDS)

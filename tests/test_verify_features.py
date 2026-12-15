"""The feature map stays runnable, and a test it lists may not skip."""

import os
import posixpath
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from tests.conftest import fail_skip
from tests.skips import GB10_ONLY, NEEDS_CUDA
from tools.verify import features
from tools.verify.cli import app, pytest_command
from tools.verify.gpu import gate_environment

ROOT = Path(__file__).parents[1]
SKIPPING = f"import pytest\n\n\ndef pytest_runtest_setup(item):\n    pytest.skip({NEEDS_CUDA!r})\n"
# Marks every test xfail, run or not as RUN says, and fails every test that runs.
QUARANTINE = """import pytest

RUN = {run}


def pytest_collection_modifyitems(items):
    for item in items:
        item.add_marker(pytest.mark.xfail(run=RUN, strict=True, reason="quarantined"))


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    raise AssertionError("broken")
"""
LISTED = features.FEATURES["serve --port"][0]
UNLISTED = "tests/test_verify_features.py::test_every_row_names_tests_by_their_node_ids"


def pytest_run(
    *options: str, tests: Iterable[str] = (), path: str = ""
) -> subprocess.CompletedProcess:
    """Run pytest as a gate does, with GPUs hidden and ``path`` on PYTHONPATH."""
    paths = os.pathsep.join(filter(None, (path, os.environ.get("PYTHONPATH"))))
    return subprocess.run(
        pytest_command("-p", "no:cacheprovider", "-q", *options, tests=tests),
        cwd=ROOT,
        env=gate_environment(ROOT, CUDA_VISIBLE_DEVICES="", PYTHONPATH=paths),
        capture_output=True,
        text=True,
        check=False,
    )


def test_every_row_names_tests_by_their_node_ids():
    """A row naming a module or class would run tests no one chose for its feature; an entry
    spelled unlike pytest's node IDs, such as ./tests/..., would escape the skip rule; and an
    empty row or entry would hand pytest no tests, so it would run the whole suite. host itself
    fails a row naming a test it would not run."""
    assert [name for name, tests in features.FEATURES.items() if not tests] == []
    listed = sorted({test for tests in features.FEATURES.values() for test in tests})
    assert [test for test in listed if "::" not in test] == []
    paths = (test.partition("::")[0] for test in listed)
    assert [path for path in paths if posixpath.normpath(path) != path] == []


# Replaces the rows with one, naming a test in checks/ or elsewhere.
ROWS = """from tools.verify.features import FEATURES

FEATURES.clear()
FEATURES["a feature"] = ({listed!r},)
"""
# Holds the tests named NAME out of the run, or out of only xdist's workers.
HOLD_OUT = """import pytest


def pytest_collection_modifyitems(config, items):
    if not {only_workers} or hasattr(config, "workerinput"):
        held = [item for item in items if item.name == {name!r}]
        config.hook.pytest_deselected(items=held)
        items[:] = [item for item in items if item not in held]
"""
ROW_TESTS = """import pytest


def test_listed():
    pass


@pytest.mark.parametrize("kind", ["free", "requested"])
def test_binds(kind):
    pass
"""


@pytest.mark.parametrize(
    ("listed", "held_out", "only_workers", "testpaths"),
    [
        ("checks/test_rows.py::test_listed", "test_listed", True, True),
        ("checks/row_checks.py::test_listed", None, False, True),
        ("checks/test_rows.py::test_binds", "test_binds[free]", False, True),
        ("checks/test_rows.py::test_renamed", None, False, False),
    ],
    ids=[
        "held-out-of-the-workers",
        "file-it-does-not-collect",
        "one-parameter-held-out",
        "renamed-under-default-discovery",
    ],
)
def test_a_gate_that_runs_every_test_fails_a_row_naming_a_test_it_would_not_run(
    listed, held_out, only_workers, testpaths, tmp_path
):
    """A row naming a test host never runs whole, whether a collection hook holds it or one of
    its parameters out, even only in xdist's workers, its file is named unlike test_*.py, or it
    was renamed, whatever pytest's discovery, would pass host while `feature`, which names the
    test, fails or tests less than host checks. host itself passes only if its rows' tests all
    run."""
    config = 'testpaths = ["checks"]\n' if testpaths else ""
    (tmp_path / "pyproject.toml").write_text(f"[tool.pytest.ini_options]\n{config}")
    (tmp_path / "checks").mkdir()
    (tmp_path / "checks/test_rows.py").write_text(ROW_TESTS)
    (tmp_path / listed.partition("::")[0]).write_text(ROW_TESTS)
    (tmp_path / "rows.py").write_text(ROWS.format(listed=listed))
    options = ["-p", "rows", "-p", "tests.conftest", "-p", "no:cacheprovider", "-q"]
    if held_out:
        hold_out = HOLD_OUT.format(name=held_out, only_workers=only_workers)
        (tmp_path / "conftest.py").write_text(hold_out)
        options += ["-n", "2"]
    paths = os.pathsep.join((str(tmp_path), str(ROOT)))  # the plugin, and the tests package
    result = subprocess.run(
        [sys.executable, "-m", "pytest", *options, "--fail-on-skip=host", "--check-rows"],
        cwd=tmp_path,
        env=gate_environment(ROOT, CUDA_VISIBLE_DEVICES="", PYTHONPATH=paths),
        capture_output=True,
        text=True,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == pytest.ExitCode.USAGE_ERROR and listed in output, output


@pytest.mark.parametrize(
    ("args", "every_test"),
    [
        (["host"], True),
        (["device", "--no-reserve"], True),
        (["device", "--no-reserve", LISTED], False),
        (["feature", "serve --port"], False),
    ],
    ids=["host", "device", "device-tests", "feature"],
)
def test_the_gates_that_run_every_test_check_the_rows(args, every_test, tmp_path, monkeypatch):
    """host and a full device run ask for the rows' check themselves, or a row naming a test
    they would not run passes; a run of named tests runs only those."""
    monkeypatch.setattr("tools.verify.cli.ROOT", tmp_path)
    monkeypatch.delenv("MEGA_DECODE_TRANSFORMERS_SRC", raising=False)
    launched = []

    def run(command: list[str], **popen) -> subprocess.CompletedProcess:
        launched.append(command)
        return subprocess.CompletedProcess(command, 0)

    @contextmanager
    def group(command: list[str], **popen) -> Iterator[SimpleNamespace]:
        yield SimpleNamespace(wait=lambda: run(command).returncode)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("tools.verify.cli.process_group", group)
    assert CliRunner().invoke(app, args).exit_code == 0
    [pytest_run] = [command for command in launched if "pytest" in command]
    assert ("--check-rows" in pytest_run[: pytest_run.index("--")]) == every_test


@pytest.mark.parametrize(
    ("command", "reason", "nodeid", "outcome"),
    [
        pytest.param("host", NEEDS_CUDA, LISTED, "failed", id="host"),
        pytest.param(
            "host",
            NEEDS_CUDA,
            "tests/test_app.py::test_local_profiles[files1-megakernel]",
            "failed",
            id="parameter",
        ),
        pytest.param("host", NEEDS_CUDA, "tests/test_app.py", "failed", id="module-skip"),
        pytest.param("device", GB10_ONLY, LISTED, "failed", id="device"),
        pytest.param("host-parity", NEEDS_CUDA, LISTED, "failed", id="host-parity"),
        pytest.param("host", NEEDS_CUDA, UNLISTED, "skipped", id="unlisted"),
        pytest.param("device", GB10_ONLY, "tests/test_verify.py", "skipped", id="unlisted-module"),
    ],
)
def test_a_listed_test_fails_a_skip_its_gate_lets_others_take(command, reason, nodeid, outcome):
    """Every gate lets some tests skip, but not one a feature row lists, whether the row names
    it or its parameter, and whether it skips running or its module skips at import: wherever
    the row runs, its feature would go untested."""
    path = nodeid.partition("::")[0]
    longrepr = (path, 1, f"Skipped: {reason}")
    if "::" in nodeid:
        report = pytest.TestReport(nodeid, (path, 0, nodeid), {}, "skipped", longrepr, "setup")
    else:
        report = pytest.CollectReport(nodeid, "skipped", longrepr, [])
    config = SimpleNamespace(getoption=lambda name: command)
    assert fail_skip(report, config).outcome == outcome


@pytest.mark.parametrize(("nodeid", "outcome"), [(LISTED, "failed"), (UNLISTED, "skipped")])
def test_a_listed_test_that_fails_as_expected_fails(nodeid, outcome):
    """A listed test marked xfail that ran and failed leaves its feature as untested as a skip;
    an unlisted one stays an expected failure."""
    path = nodeid.partition("::")[0]
    longrepr = (path, 1, "AssertionError")
    report = pytest.TestReport(nodeid, (path, 0, nodeid), {}, "skipped", longrepr, "call")
    report.wasxfail = "quarantined"
    config = SimpleNamespace(getoption=lambda name: "host")  # any gate's command
    assert fail_skip(report, config).outcome == outcome


@pytest.mark.parametrize(("run", "failure"), [(False, "error"), (True, "failed")])
def test_a_gate_fails_a_listed_test_that_xfails(run, failure, tmp_path):
    """Quarantining a listed test with xfail, whether it fails or does not run, would otherwise
    pass its row with no test of its feature; an unlisted test keeps its expected failure."""
    (tmp_path / "quarantine.py").write_text(QUARANTINE.format(run=run))
    options = ("-p", "quarantine", "-n", "2", "--fail-on-skip=feature")
    result = pytest_run(*options, tests=[LISTED, UNLISTED], path=str(tmp_path))
    summary = result.stdout.splitlines()[-1]
    outcomes = {kind.removesuffix("s"): int(n) for n, kind in re.findall(r"(\d+) (\w+)", summary)}
    # one failure for each of LISTED's parameters: an error if the test did not run
    assert outcomes.keys() == {failure, "xfailed"} and outcomes["xfailed"] == 1, summary
    assert result.returncode == 1, summary


def test_the_gate_applies_the_skip_rule_across_xdist_workers(tmp_path):
    """host lets a test skip for want of a GPU, but under xdist still fails the skip of each
    parameter of a listed test."""
    (tmp_path / "skip_every_test.py").write_text(SKIPPING)
    options = ("-p", "skip_every_test", "-n", "2", "--fail-on-skip=host")
    result = pytest_run(*options, tests=[LISTED, UNLISTED], path=str(tmp_path))
    summary = result.stdout.splitlines()[-1]
    outcomes = {kind.removesuffix("s"): int(n) for n, kind in re.findall(r"(\d+) (\w+)", summary)}
    # a skip at setup that fails is an error, one for each of LISTED's parameters
    assert outcomes.keys() == {"error", "skipped"} and outcomes["skipped"] == 1, summary
    assert outcomes["error"] > 1, summary

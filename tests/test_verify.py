"""The local CI's own rules: what a gate runs and that skips fail."""

import ast
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import typer
from typer.testing import CliRunner

from tests.bytecode import seed_stale_bytecode
from tools.verify.cli import app, process_group, pytest_command
from tools.verify.gpu import gate_environment, on_one_gpu, remove_bytecode
from tools.verify.reservations import NO_LOCKS

ROOT = Path(__file__).parents[1]
# A direct pytest run over the given tests, configured by pyproject.toml's addopts too; prints the
# plugins its options request with -p, as pytest parses them, and the file of each repository
# plugin it registered once it collected the tests.
DIRECT_RUN = """
import sys

import pytest


class Registered:
    def pytest_collection_finish(self, session):
        from tests.test_verify import in_repository, plugin_file

        for name in session.config.getoption("plugins"):
            print("requested", name)
        for plugin in session.config.pluginmanager.get_plugins():
            if (file := plugin_file(plugin)) and in_repository(file):
                print("plugin", file)


options = ["--collect-only", "-q", "-p", "no:cacheprovider", *sys.argv[1:]]
sys.exit(pytest.main(options, plugins=[Registered()]))
"""


def test_pytest_loads_no_repository_plugin_but_the_tests_conftests(request):
    """tests/__init__.py hides the real gpu-run before any other repository code runs. That holds
    while pytest's only plugins from this repository are the tests' conftests, which it imports
    as part of the tests package; another could load first: one named by -p, in pyproject.toml's
    addopts too, or by pytest_plugins (even through a star import), a conftest.py outside tests/,
    or an entry point of this repository's distribution, whether it registers a module, a class
    or an instance. This run registered every conftest as it collected every test; a direct run
    applies the addopts the gates override, whose -p requests pytest's own parser reads, even one
    bundled with another short option; pyproject.toml shows an entry point the environment has
    not installed."""
    root = ROOT.resolve()
    manager = request.config.pluginmanager
    this_run = {f for f in map(plugin_file, manager.get_plugins()) if f and in_repository(f)}
    paths = os.pathsep.join(filter(None, (str(root), os.environ.get("PYTHONPATH"))))
    env = gate_environment(root, CUDA_VISIBLE_DEVICES="", PYTHONPATH=paths)
    command = [sys.executable, "-c", DIRECT_RUN, "tests/test_docs.py"]
    direct = subprocess.run(
        command, cwd=root, env=env, capture_output=True, text=True, check=False
    )
    assert direct.returncode == 0, direct.stdout + direct.stderr
    printed = [line.partition(" ")[::2] for line in direct.stdout.splitlines()]
    direct_run = {Path(value) for kind, value in printed if kind == "plugin"}
    requested = [value for kind, value in printed if kind == "requested"]
    assert [name for name in requested if (f := module_file(name)) and in_repository(f)] == []
    for ours in (this_run, direct_run):
        conftests = {
            f for f in ours if f.name == "conftest.py" and f.is_relative_to(root / "tests")
        }
        assert root / "tests/conftest.py" in conftests and ours == conftests
    project = tomllib.loads((root / "pyproject.toml").read_text())
    distribution = canonical(project["project"]["name"])
    installed = manager.list_plugin_distributions()
    assert distribution not in {canonical(d.name) for _, d in installed}
    assert "pytest11" not in project["project"].get("entry-points", {})


def plugin_file(plugin: object) -> Path | None:
    """The file of the module that defines a plugin: a module, or a class or instance."""
    module = plugin if isinstance(plugin, ModuleType) else sys.modules.get(plugin.__module__)
    file = getattr(module, "__file__", None)
    return Path(file).resolve() if isinstance(file, str) else None


def module_file(name: str) -> Path | None:
    """The file the module ``name`` would load from, if it exists."""
    try:
        spec = importlib.util.find_spec(name)
    except ModuleNotFoundError:
        return None
    return Path(spec.origin).resolve() if spec and spec.origin else None


def in_repository(path: Path) -> bool:
    root = ROOT.resolve()
    return path.is_relative_to(root) and ".venv" not in path.relative_to(root).parts


def canonical(distribution: str) -> str:
    """A distribution's name as Python packaging compares it."""
    return re.sub(r"[-_.]+", "-", distribution).lower()


# What gpu-run would find of the process (FOUND), as each module that importing tests.conftest
# runs starts to run: a JSON line of the module's file and FOUND.
IMPORT_AUDIT = """
import json, os, shutil, sys

def audit(event, args):
    if event == "exec" and hasattr(args[0], "co_filename"):
        print(json.dumps([args[0].co_filename, *FOUND]))

sys.addaudithook(audit)
import tests.conftest
"""
# The gpu-run a process finds, its lock directory and the reservation it would reuse, as an
# expression whose value is a list.
FOUND = (
    "[shutil.which('gpu-run'), *map(os.environ.get, "
    "('GPU_RUN_LOCK_DIR', 'GPU_RUN_GPU_UUID', 'GPU_RUN_GPU_INDEX'))]"
)
# An index no GPU has, for the reservations tests make up.
NO_GPU = "4096"
# The reservation of an outer gpu-run, which a test's gpu-run auto would reuse, and the lock
# directory it names: made up, so that even the real gpu-run, reached by a broken guard, could
# neither reuse a GPU nor lock one.
OUTER = {
    "GPU_RUN_GPU_UUID": "GPU-00000000-outer",
    "GPU_RUN_GPU_INDEX": NO_GPU,
    "GPU_RUN_LOCK_DIR": "/dev/null/outer-locks",
}


def test_the_tests_package_hides_gpu_run_before_running_repository_code(tmp_path):
    """pytest imports the tests package before tests/conftest.py, and any module either imports,
    such as tests/skips.py, could keep the gpu-run it finds; under a direct pytest run nothing
    else hides the real one. A test that finds it anyway, through an absolute path or a login
    shell's PATH, finds a lock directory gpu-run cannot make, and no outer reservation that
    gpu-run would reuse before making it."""
    inherited = tmp_path / "inherited"
    inherited.mkdir()
    (inherited / "gpu-run").write_text("#!/bin/sh\nexit 0\n")
    (inherited / "gpu-run").chmod(0o755)
    env = (
        os.environ
        | OUTER
        | {
            "PATH": f"{inherited}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))),
            "TMPDIR": str(tmp_path),
        }
    )
    command = [sys.executable, "-c", IMPORT_AUDIT.replace("FOUND", FOUND)]
    result = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    root = ROOT.resolve()
    found = {
        Path(file): tuple(seen) for file, *seen in map(json.loads, result.stdout.splitlines())
    }
    ours = {file: seen for file, seen in found.items() if in_repository(file)}
    # It hides gpu-run, with the values of a module that imports only the standard library.
    guards = ("tests/__init__.py", "tools/__init__.py")
    for guard in (*guards, "tools/verify/repository.py", "tools/verify/reservations.py"):
        assert ours.pop(root / guard), result.stdout
    modules = ("tests/conftest.py", "tests/skips.py", "src/mega_decode/__init__.py")
    assert {root / module for module in modules} <= ours.keys(), result.stdout
    [(gpu_run, lock_dir, *reservation)] = {*ours.values()}
    assert gpu_run == str(root / "tests/no-reservations/gpu-run")
    assert lock_dir == NO_LOCKS and not can_make(lock_dir, tmp_path)
    assert reservation == [None, None]


def can_make(directory: str, cwd: Path) -> bool:
    """Whether gpu-run's mkdir -p could make its lock directory, as it must before it reserves
    anything; a relative one lands in ``cwd``."""
    try:
        (cwd / directory).mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    return True


@pytest.mark.parametrize(
    "args", [["host"], ["feature", "serve --port"], ["device"]], ids=["host", "feature", "device"]
)
def test_a_gates_tests_start_with_the_failing_gpu_run_first_on_path(args, tmp_path, monkeypatch):
    """A plugin, or any module imported before tests/__init__.py, could keep the gpu-run it finds
    and reserve a GPU from a gate that hides GPUs or already holds one, and a test could still
    find the real one through an absolute path or a login shell's PATH, where only a lock
    directory gpu-run cannot make stops it, provided it inherits no reservation to reuse: not the
    one device's gpu-run exports, nor an outer one the gate started in. Python's startup records
    what the tests' interpreter finds, before any of pytest runs; device's reservation itself
    must still find the real gpu-run, its lock directory and the outer reservation. The test
    checks that device's reservation is the stand-in before it runs: this process keeps the
    outer reservation, made up as it is. The checkout's src, first on the tests' path, holds the
    probe."""
    found, reserved, bin, site = (tmp_path / name for name in ("found", "reserved", "bin", "src"))
    for directory in (bin, site):
        directory.mkdir()
    # Records what the reservation inherits, then exports a reservation as the real one does.
    reserve = (
        f'#!/bin/sh\necho "$GPU_RUN_LOCK_DIR $GPU_RUN_GPU_UUID" > "{reserved}"\nshift 4\n'
        f'export GPU_RUN_GPU_UUID=GPU-00000000-device GPU_RUN_GPU_INDEX={NO_GPU}\nexec "$@"\n'
    )
    (bin / "gpu-run").write_text(reserve)
    (bin / "gpu-run").chmod(0o755)
    (site / "sitecustomize.py").write_text(
        f"import json, os, pathlib, shutil\n"
        f"pathlib.Path({str(found)!r}).write_text(json.dumps({FOUND}))\nos._exit(0)\n"
    )
    monkeypatch.setenv("PATH", f"{bin}{os.pathsep}{os.environ['PATH']}")
    for name, value in OUTER.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("tools.verify.cli.ROOT", tmp_path)
    run = subprocess.run

    def tests_only(command: list[str], **popen) -> subprocess.CompletedProcess:
        if "pytest" in command:
            return run(command, **popen)
        return subprocess.CompletedProcess(command, 0)

    def reserved_by_the_stand_in(command: list[str], **popen) -> AbstractContextManager:
        assert command[0] == str(bin / "gpu-run"), f"device would reserve with {command}"
        return process_group(command, **popen)

    monkeypatch.setattr(subprocess, "run", tests_only)
    monkeypatch.setattr("tools.verify.cli.process_group", reserved_by_the_stand_in)
    result = CliRunner().invoke(app, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    gpu_run, lock_dir, *reservation = json.loads(found.read_text())
    assert gpu_run == str(ROOT.resolve() / "tests/no-reservations/gpu-run")
    assert lock_dir == NO_LOCKS and not can_make(lock_dir, tmp_path)
    assert reservation == [None, None]
    # Only device reserves, with the lock directory and reservation it inherits.
    expected = f"{OUTER['GPU_RUN_LOCK_DIR']} {OUTER['GPU_RUN_GPU_UUID']}\n"
    expected = expected if args[0] == "device" else None
    assert (reserved.read_text() if reserved.exists() else None) == expected


SKIPS = """
import pytest

from tests.skips import B200_ONLY, NEEDS_QWEN4_SOURCE, TWO_GPUS


def test_needs_cuda(requires_cuda):
    pass


def test_needs_a_tokenizer():
    pytest.skip("needs a cached tokenizer")


def test_needs_gb10():
    pytest.skip("requires GB10")


def test_needs_gb10_or_a_tokenizer():
    pytest.skip("requires GB10 or SM100 with the tokenizer")


def test_needs_a_b200():
    pytest.skip(B200_ONLY)


def test_needs_a_second_gpu():
    pytest.skip(TWO_GPUS)


def test_needs_the_parity_source():
    pytest.skip(NEEDS_QWEN4_SOURCE)


@pytest.mark.xfail(strict=True)
def test_known_bug():
    raise AssertionError
"""


def pytest_outcomes(tmp_path: Path, files: dict[str, str], *flags: str) -> dict[str, int]:
    """Run pytest with the repository's conftest on just these files; count each outcome."""
    for name, source in files.items():
        (tmp_path / name).write_text(source)
    command = [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-p", "no:cacheprovider"]
    # Run from tmp_path, so pytest collects only there and imports the conftest by path.
    paths = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
    tests = [name for name in files if name != "conftest.py"]
    result = subprocess.run(
        [*command, "-q", *tests, *flags],
        cwd=tmp_path,
        env=os.environ | {"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": paths},
        capture_output=True,
        text=True,
        check=False,
    )
    summary = result.stdout.splitlines()[-1]
    return {kind: int(n) for n, kind in re.findall(r"(\d+) (\w+)", summary)}


@pytest.mark.parametrize(
    ("flags", "outcomes"),
    [
        ((), {"skipped": 7, "xfailed": 1}),
        (("--fail-on-skip=device",), {"failed": 3, "error": 1, "skipped": 3, "xfailed": 1}),
        (("--fail-on-skip=host",), {"failed": 5, "skipped": 2, "xfailed": 1}),
        (("--fail-on-skip=host", "-n", "2"), {"failed": 5, "skipped": 2, "xfailed": 1}),
        (("--fail-on-skip=host-parity",), {"failed": 6, "skipped": 1, "xfailed": 1}),
        (("--fail-on-skip=feature",), {"failed": 6, "error": 1, "xfailed": 1}),
    ],
    ids=["no-flag", "device", "host", "host-xdist", "host-parity", "feature"],
)
def test_fail_on_skip_fails_all_but_the_commands_expected_skips(tmp_path, flags, outcomes):
    """A run must not pass by skipping, whether a gate fixture or a test body skips, and the
    gates run tests under xdist. device expects only the exact reasons of requires_gb10,
    requires_b200 and requires_two_gpus; host, which hides GPUs, only requires_cuda's and the
    parity tests', and only requires_cuda's once given the parity source, so a missing tokenizer
    fails; feature expects none."""
    assert pytest_outcomes(tmp_path, {"test_skips.py": SKIPS}, *flags) == outcomes


@pytest.mark.parametrize(
    ("flags", "outcomes"), [((), {"skipped": 1}), (("--fail-on-skip=device",), {"error": 1})]
)
def test_fail_on_skip_fails_a_module_that_skips_at_import(tmp_path, flags, outcomes):
    module = 'import pytest\n\npytest.importorskip("no_such_module")\n'
    assert pytest_outcomes(tmp_path, {"test_module_skip.py": module}, *flags) == outcomes


# pytest imports tests.conftest as it does from tests/: from a conftest's pytest_plugins, ahead of
# the conftests below and the test modules. A plugin listed first sets up its session fixture first,
# so that fixture tears down after every fixture tests.conftest defines.
TOP_CONFTEST = 'pytest_plugins = ["reserves_last", "tests.conftest"]\n'
RESERVES_LAST = """
import subprocess

import pytest


@pytest.fixture(scope="session", autouse=True)
def reserves_last():
    yield
    subprocess.run(["gpu-run", "session-teardown"], check=False)
"""
RESERVING_CONFTEST = """
import shutil

import pytest

GPU_RUN = shutil.which("gpu-run")


@pytest.fixture
def gpu_run():
    return GPU_RUN
"""
RESERVING = """
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

GPU_RUN = shutil.which("gpu-run")


@pytest.fixture(scope="module")
def reserves_tearing_down():
    yield
    subprocess.run(["gpu-run", "module-teardown"], check=False)


def test_reserves_through_the_path_found_at_import():
    subprocess.run([GPU_RUN, "found-at-import"], check=False)


def test_reserves_through_the_path_a_conftest_found_at_import(gpu_run):
    subprocess.run([gpu_run, "conftest-found-at-import"], check=False)


def test_reserves_and_reads_the_exit_status():
    status = subprocess.run(["gpu-run", "exit-status"], check=False).returncode
    Path(__file__).with_name("status").write_text(str(status))


def test_reserves_after_the_last_check(reserves_tearing_down):
    pass


def test_reserves_from_a_python_child_that_imports_the_tests():
    child = "import subprocess, tests.bytecode; subprocess.run(['gpu-run', 'child-imports-tests'])"
    subprocess.run([sys.executable, "-c", child], check=False)


def test_reserves_after_a_nested_pytest_run(tmp_path):
    (tmp_path / "test_nested.py").write_text("def test_passes():\\n    pass\\n")
    options = ["-q", "-p", "no:cacheprovider", "-p", "tests.conftest"]
    assert pytest.main([*options, str(tmp_path / "test_nested.py")]) == 0
    subprocess.run(["gpu-run", "after-a-nested-run"], check=False)
"""


def run_guarded(
    tmp_path: Path, files: Mapping[str, str], *options: str
) -> subprocess.CompletedProcess[str]:
    """pytest over ``files``, written to tmp_path/run, with TMPDIR tmp_path/tmp and first on PATH
    a gpu-run that leaves tmp_path/inherited/ran."""
    inherited, temp, run = tmp_path / "inherited", tmp_path / "tmp", tmp_path / "run"
    for directory in (inherited, temp):
        directory.mkdir()
    (inherited / "gpu-run").write_text(f"#!/bin/sh\ntouch '{inherited / 'ran'}'\n")
    (inherited / "gpu-run").chmod(0o755)
    for name, source in files.items():
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_text(source)
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": "",
        "PATH": f"{inherited}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))),
        "TMPDIR": str(temp),
    }
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *options]
    return subprocess.run(command, cwd=run, env=env, capture_output=True, text=True, check=False)


def test_no_test_reaches_the_gpu_run_on_path(tmp_path):
    """Loaded as pytest loads it, the tests package puts its failing gpu-run first on PATH before
    the conftests below it and the test modules import, and tests/conftest.py fails each test
    phase that ran it, though the test ignored the exit status, a Python child that imports the
    tests ran it, or it ran after a pytest run nested in the test's process. The last test's
    teardown runs every fixture's, even a session fixture's that ends after any fixture
    tests/conftest.py defines. Each xdist process removes its record of calls as it exits."""
    files = {
        "conftest.py": TOP_CONFTEST,
        "reserves_last.py": RESERVES_LAST,
        "reserving/conftest.py": RESERVING_CONFTEST,
        "reserving/test_reserving.py": RESERVING,
    }
    result = run_guarded(tmp_path, files, "-n", "2")
    output = result.stdout + result.stderr
    assert result.returncode == 1 and not (tmp_path / "inherited/ran").exists(), output
    calls = (
        "found-at-import",
        "conftest-found-at-import",
        "exit-status",
        "module-teardown",
        "session-teardown",
        "child-imports-tests",
        "after-a-nested-run",
    )
    assert [call for call in calls if f"gpu-run {call}" not in result.stdout] == [], output
    assert int((tmp_path / "run/reserving/status").read_text()) != 0
    assert list((tmp_path / "tmp").glob("no-reservations-*")) == []


EXPECTED_FAILURE = """
import subprocess

import pytest


@pytest.mark.xfail(raises=RuntimeError, strict=True)
def test_reserves_where_a_failure_is_expected():
    subprocess.run(["gpu-run", "expected-failure"], check=False)
    raise RuntimeError
"""


def test_a_test_that_ran_gpu_run_fails_though_it_was_expected_to(tmp_path):
    """pytest's exit status counts no expected failure, so the guard's failure must not be one."""
    plugins = TOP_CONFTEST.replace('"reserves_last", ', "")
    result = run_guarded(tmp_path, {"conftest.py": plugins, "test_x.py": EXPECTED_FAILURE})
    assert result.returncode == 1, result.stdout + result.stderr


# A test that commits in a fixture repository of its own.
FIXTURE_REPOSITORY = """
import subprocess


def test_commits_in_its_own_repository(tmp_path):
    git = ["git", "-C", str(tmp_path), "-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run([*git, "init", "-q"], check=True)
    (tmp_path / "file").write_text("fixture")
    subprocess.run([*git, "add", "--all"], check=True)
    subprocess.run([*git, "commit", "--no-gpg-sign", "-qm", "fixture"], check=True)
    for path in ("index", "hooks/pre-commit"):
        resolve = [*git, "rev-parse", "--path-format=absolute", "--git-path", path]
        assert subprocess.check_output(resolve, text=True).strip() == str(tmp_path / ".git" / path)
    assert subprocess.check_output([*git, "ls-files"], text=True) == "file\\n"
"""


@pytest.mark.parametrize(
    "selection",
    [
        ("GIT_INDEX_FILE",),
        ("GIT_DIR", "GIT_INDEX_FILE"),
        ("GIT_CONFIG_GLOBAL",),
        ("GIT_CONFIG_SYSTEM",),
    ],
    ids=["index", "repository", "global-configuration", "system-configuration"],
)
def test_a_test_run_by_a_git_hook_runs_git_in_its_own_repository(tmp_path, selection):
    """A hook that runs pytest directly exports git's repository variables, as git commit --only
    exports an absolute GIT_INDEX_FILE to its pre-commit hook: a test's git would list or write
    the hook's repository and index instead of its fixture's. The user's or the system's
    configuration could likewise name another repository's hooks with core.hooksPath."""
    hooked, run = tmp_path / "hooked", tmp_path / "run"
    for directory in (hooked, run):
        directory.mkdir()
    (hooked / "committed").write_text("the hook's")
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    for args in (
        ["init", "-q"],
        ["add", "--all"],
        [*identity, "commit", "--no-gpg-sign", "-qm", "x"],
    ):
        subprocess.run(["git", "-C", str(hooked), *args], check=True)
    index = (hooked / ".git/index").read_bytes()
    (run / "test_fixture.py").write_text(FIXTURE_REPOSITORY)
    # No hook exists there, so a fixture that resolved it would still run none.
    (tmp_path / "gitconfig").write_text(f"[core]\n\thooksPath = {hooked / '.git/hooks'}\n")
    selected = {
        "GIT_DIR": str(hooked / ".git"),
        "GIT_INDEX_FILE": str(hooked / ".git/index"),
        "GIT_CONFIG_GLOBAL": str(tmp_path / "gitconfig"),
        "GIT_CONFIG_SYSTEM": str(tmp_path / "gitconfig"),
    }
    paths = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
    command = [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-p", "no:cacheprovider"]
    result = subprocess.run(
        [*command, "-q", "test_fixture.py"],
        cwd=run,
        env=os.environ | {name: selected[name] for name in selection} | {"PYTHONPATH": paths},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (hooked / ".git/index").read_bytes() == index


def test_a_tests_git_runs_in_this_checkout_when_someone_else_owns_it():
    """Without the user's git configuration, git distrusts a checkout someone else owns even
    where the user trusted it, so test_docs could not list the Markdown files to check."""
    command = ["git", "ls-files", "--error-unmatch", "pyproject.toml"]
    env = os.environ | {"GIT_TEST_ASSUME_DIFFERENT_OWNER": "1"}
    result = subprocess.run(
        command, cwd=ROOT, env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


# What a gate's children need, as the tests, downloads and gpu-run do.
NEEDED = {
    "HOME": "/home/someone",
    "HF_HOME": "/caches/huggingface",
    "HF_HUB_CACHE": "/caches/huggingface/hub",
    "HF_TOKEN": "hf_token",
    "TMPDIR": "/scratch",
    "XDG_RUNTIME_DIR": "/run/user/1000",
    "https_proxy": "http://proxy:8080",
}
# What would point a gate's children at other code: git's, uv's and Python's selections.
SELECTING = {
    "GIT_DIR": "/elsewhere/.git",
    "GIT_WORK_TREE": "/elsewhere",
    "GIT_INDEX_FILE": "/elsewhere/.git/index",
    "UV_PROJECT": "/elsewhere",
    "UV_WORKING_DIR": "/elsewhere",
    "UV_PROJECT_ENVIRONMENT": "/elsewhere/.venv",
    "PYTHONHOME": "/elsewhere/python",
    "PYTHONSAFEPATH": "1",
    "PYTHONUSERBASE": "/elsewhere/user",
    "PYTHONPATH": "/elsewhere/src",
}


@pytest.mark.parametrize(
    ("args", "children"),
    [(["host"], 4), (["device", "--no-reserve"], 1), (["feature", "serve --port"], 1)],
    ids=["host", "device", "feature"],
)
def test_every_child_a_gate_starts_inherits_what_it_needs_and_no_other_code(
    args, children, tmp_path, monkeypatch
):
    """Inherited, git's repository variables, uv's project selection or Python's path would make
    the lockfile check, ruff or the tests check another checkout; the cache, token, proxy,
    scratch and lock directories must still reach them."""
    for name, value in (NEEDED | SELECTING).items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("MEGA_DECODE_TRANSFORMERS_SRC", raising=False)
    monkeypatch.setattr("tools.verify.cli.ROOT", tmp_path)
    launched = []

    def run(command: list[str], **popen) -> subprocess.CompletedProcess:
        launched.append(popen["env"])
        return subprocess.CompletedProcess(command, 0)

    @contextmanager
    def group(command: list[str], **popen) -> Iterator[SimpleNamespace]:
        yield SimpleNamespace(wait=lambda: run(command, **popen).returncode)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("tools.verify.cli.process_group", group)
    assert CliRunner().invoke(app, args).exit_code == 0
    assert len(launched) == children
    for env in launched:
        assert env.items() >= NEEDED.items()
        assert not env.keys() & SELECTING.keys() - {"PYTHONPATH"}
        assert env["PYTHONPATH"].split(os.pathsep) == [str(tmp_path / "src"), str(tmp_path)]


def test_verify_refuses_a_uv_run_that_may_have_moved_it(tmp_path):
    """uv run reads UV_WORKING_DIR and UV_PROJECT before Python starts, and can start another
    checkout's verify in that checkout, where verify and its working directory agree."""
    for name in ("UV_WORKING_DIR", "UV_PROJECT"):
        env = os.environ | {name: str(tmp_path)}
        command = [sys.executable, "-m", "tools.verify", "--help"]
        result = subprocess.run(
            command, cwd=ROOT, env=env, capture_output=True, text=True, check=False
        )
        assert result.returncode == 2 and name in result.stderr, result.stderr


@pytest.mark.parametrize("top", ["src", "tests", "tools", "examples"])
@pytest.mark.parametrize("cache", ["in-tree", "prefix"])
def test_removed_bytecode_runs_a_same_size_edit_that_kept_its_modification_time(
    tmp_path, monkeypatch, cache, top
):
    """Python trusts bytecode whose source kept its size and modification second, as a
    scripted edit or a time-preserving copy can leave it, in the tree or under an inherited
    PYTHONPYCACHEPREFIX; a gate's tests must run the source of any module they import, an
    example's too."""
    module = tmp_path / top / "edited.py"
    module.parent.mkdir()
    module.write_text("VALUE = 1\n")
    times = module.stat()
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    if cache == "prefix":
        monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(tmp_path / "pycache"))
    monkeypatch.setenv("PYTHONPATH", str(module.parent))
    show = [sys.executable, "-c", "import edited; print(edited.VALUE)"]

    def value(env: Mapping[str, str]) -> str:
        return subprocess.run(show, env=env, capture_output=True, text=True, check=True).stdout

    assert value(os.environ) == "1\n"
    module.write_text("VALUE = 2\n")
    os.utime(module, ns=(times.st_atime_ns, times.st_mtime_ns))
    assert value(os.environ) == "1\n"  # the stale bytecode still looks current
    remove_bytecode(tmp_path)
    assert value(os.environ) == "2\n"


@pytest.mark.parametrize("cache", ["in-tree", "prefix", "prefix-in-checkout"])
def test_removing_bytecode_spares_a_virtual_environment_git_and_a_nested_repository(
    tmp_path, monkeypatch, cache
):
    """The checkout's virtual environment holds the installed packages' bytecode, which no edit
    to the checkout makes stale, .git holds no module, and a repository nested in the checkout,
    such as an experiment or a bare repository in agent_space, is another checkout, wherever they
    are cached: in the tree, or under a prefix, even one inside the checkout. So is a repository
    in the walked tree that the checkout lacks, such as one in a prefix's mirror."""
    checkout = tmp_path / "checkout"
    prefix = {"prefix": tmp_path / "prefix", "prefix-in-checkout": checkout / ".cache/pycache"}
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    if cache in prefix:
        monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(prefix[cache]))
    (checkout / ".venv").mkdir(parents=True)
    (checkout / ".venv/pyvenv.cfg").touch()
    (checkout / "agent_space/experiment/.git").mkdir(parents=True)
    for name in ("HEAD", "objects", "refs"):
        (checkout / "agent_space/bare.git" / name).mkdir(parents=True)
    walked = prefix[cache] / checkout.relative_to(checkout.anchor) if cache in prefix else checkout
    (walked / "agent_space/walked/.git").mkdir(parents=True)

    def bytecode(source: Path) -> Path:
        name = f"{source.stem}.{sys.implementation.cache_tag}.pyc"
        if cache in prefix:
            return prefix[cache] / source.parent.relative_to(source.anchor) / name
        return source.parent / "__pycache__" / name

    sources = (
        "examples/replay.py",
        ".venv/lib/python3.12/site-packages/torch/__init__.py",
        ".git/hooks/sentinel.py",
        "agent_space/experiment/module.py",
        "agent_space/experiment/.git/hooks/sentinel.py",
        "agent_space/bare.git/hooks/sentinel.py",
    )
    compiled = [bytecode(checkout / source) for source in sources]
    compiled.append(walked / f"agent_space/walked/module.{sys.implementation.cache_tag}.pyc")
    for path in compiled:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    remove_bytecode(checkout)
    assert [path.exists() for path in compiled] == [False, True, True, True, True, True, True]


def test_removing_bytecode_skips_a_directory_it_cannot_look_inside(tmp_path, monkeypatch):
    """A directory in the prefix's mirror that cleanup cannot look inside, such as one with mode
    000, holds nothing it can tell is the checkout's: the gate must still clean the rest and run."""
    checkout, prefix = tmp_path / "checkout", tmp_path / "prefix"
    checkout.mkdir()
    monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(prefix))
    mirror = prefix / checkout.relative_to(checkout.anchor)
    stale = mirror / f"src/module.{sys.implementation.cache_tag}.pyc"
    stale.parent.mkdir(parents=True)
    stale.touch()
    closed = mirror / "closed"
    closed.mkdir()
    closed.chmod(0)
    try:
        remove_bytecode(checkout)
    finally:
        closed.chmod(0o700)
    assert not stale.exists()


@pytest.mark.parametrize("prefix", ["checkout", "holds-the-checkout", "symlinked-mirror"])
def test_removing_bytecode_refuses_a_prefix_that_reaches_other_bytecode(
    tmp_path, monkeypatch, prefix
):
    """Python caches each source's bytecode at that source's path under the prefix. With the
    checkout as the prefix, the standard library's and the virtual environment's land among
    the checkout's; with a prefix that holds the checkout, so does that of a source whose path
    is the checkout's within the prefix; a symbolic link at the prefix's mirror of the checkout
    leads to another library's. Cleanup must refuse, saying why, rather than remove any of
    them."""
    checkout = tmp_path / "checkout"
    (checkout / ".venv").mkdir(parents=True)
    (checkout / ".venv/pyvenv.cfg").touch()
    name = f"module.{sys.implementation.cache_tag}.pyc"
    if prefix == "checkout":
        mirror = checkout / checkout.relative_to(checkout.anchor)
        others = [checkout / "usr/lib/python3.12" / name, mirror / ".venv/lib" / name]
        reason = "is or holds the checkout"
        monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(checkout))
    elif prefix == "holds-the-checkout":
        others = [checkout / name]  # the bytecode of /checkout/module.py
        reason = "is or holds the checkout"
        monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(tmp_path))
    else:
        mirror = tmp_path / "prefix" / checkout.relative_to(checkout.anchor)
        mirror.parent.mkdir(parents=True)
        mirror.symlink_to(tmp_path / "library", target_is_directory=True)
        others = [tmp_path / "library" / name]
        reason = "symbolic link"
        monkeypatch.setenv("PYTHONPYCACHEPREFIX", str(tmp_path / "prefix"))
    for path in others:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    with pytest.raises(typer.BadParameter, match=reason):
        remove_bytecode(checkout)
    assert [path for path in others if not path.exists()] == []


def stale_module(source: str) -> str:
    return 'raise SystemExit("stale bytecode")\n'.ljust(len(source.encode()) - 1, "#") + "\n"


def stale_launcher(source: str) -> str:
    return source.replace('".cli"', '".gpu"')


@pytest.mark.parametrize(
    ("module", "stale"), [("gpu.py", stale_module), ("__main__.py", stale_launcher)]
)
def test_verify_answers_from_its_sources_despite_their_stale_bytecode(
    tmp_path, monkeypatch, module, stale
):
    """verify's own modules must also run the source they show, or a stale gate or verdict
    would decide; so must its launcher, which Python runs from bytecode before any statement of
    it, though a stale launcher can only keep its first statement."""
    shutil.copytree(
        ROOT / "tools", tmp_path / "tools", ignore=shutil.ignore_patterns("__pycache__")
    )
    source = tmp_path / "tools/verify" / module
    seed_stale_bytecode(source, stale(source.read_text()))
    monkeypatch.delenv("PYTHONPYCACHEPREFIX", raising=False)
    monkeypatch.delenv("PYTHONSAFEPATH", raising=False)
    command = [sys.executable, "-m", "tools.verify", "device", "--no-reserve", "--dry-run"]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode == 0 and "--fail-on-skip=device" in result.stdout, result.stderr


def test_the_packages_around_the_launcher_run_no_code():
    """Python runs the packages around verify's launcher before the launcher can start a Python
    that reads no bytecode, and runs them from bytecode that a same-size edit leaves looking
    current: a statement in one could run as an earlier version wrote it."""
    for init in (ROOT / "tools/__init__.py", ROOT / "tools/verify/__init__.py"):
        if init.exists():
            module = ast.parse(init.read_text())
            code = module.body[ast.get_docstring(module) is not None :]
            assert code == [], f"{init} runs {ast.unparse(code[0])}"


def test_verify_runs_this_checkout_ahead_of_another_tools_package(tmp_path):
    """Python prefers a regular tools package anywhere on the path to a namespace package, so
    another checkout's or a wheel's tools would otherwise answer."""
    other = tmp_path / "tools" / "verify"
    other.mkdir(parents=True)
    for package in (other.parent, other):
        (package / "__init__.py").touch()
    (other / "__main__.py").write_text('raise SystemExit("another verifier")\n')
    env = {k: v for k, v in os.environ.items() if k != "PYTHONSAFEPATH"}
    env["PYTHONPATH"] = str(tmp_path)
    command = [sys.executable, "-m", "tools.verify", "--help"]
    result = subprocess.run(
        command, cwd=ROOT, env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_verify_refuses_another_checkouts_verify(tmp_path):
    """With the working directory off the path (PYTHONSAFEPATH), -m finds the verify of another
    checkout on PYTHONPATH, which would check that checkout instead."""
    shutil.copytree(
        ROOT / "tools", tmp_path / "tools", ignore=shutil.ignore_patterns("__pycache__")
    )
    env = os.environ | {"PYTHONSAFEPATH": "1", "PYTHONPATH": str(ROOT)}
    command = [sys.executable, "-m", "tools.verify", "--help"]
    result = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 2 and str(ROOT.resolve()) in result.stderr, result.stderr


# The packages a test imports from the checkout: its sources, and the examples a test imports.
PACKAGES = {"mega_decode": "src/mega_decode", "examples": "examples"}


@pytest.mark.parametrize("package", PACKAGES)
def test_a_gate_imports_the_checkouts_package_before_another_on_the_path(
    package, tmp_path, monkeypatch
):
    """An inherited PYTHONPATH, or a venv installed from another checkout, would otherwise test
    that checkout's sources or examples."""
    for checkout in ("checkout", "other"):
        (tmp_path / checkout / PACKAGES[package]).mkdir(parents=True)
        (tmp_path / checkout / PACKAGES[package] / "__init__.py").touch()
    other = tmp_path / "other" / PACKAGES[package]
    monkeypatch.setenv("PYTHONPATH", str(other.parent))
    show = [sys.executable, "-c", f"import {package}; print({package}.__file__)"]
    env = gate_environment(tmp_path / "checkout")
    run = subprocess.run(show, cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    assert Path(run.stdout.strip()).is_relative_to(tmp_path / "checkout")


@pytest.mark.parametrize("package", PACKAGES)
def test_tests_refuse_another_checkouts_package(package, tmp_path):
    """Python imports a regular package found anywhere on the path ahead of a namespace package,
    and the first regular one it finds: from PYTHONPATH or an editable install, another
    checkout's package would be what every test exercises."""
    other = tmp_path / "other" / package
    other.mkdir(parents=True)
    (other / "__init__.py").touch()
    (tmp_path / "test_any.py").write_text("def test_any():\n    pass\n")
    command = [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-p", "no:cacheprovider"]
    paths = (str(other.parent), str(ROOT / "src"), str(ROOT))
    env = os.environ | {"PYTHONPATH": os.pathsep.join(paths)}
    result = subprocess.run(
        [*command, "-q", "test_any.py"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and str(other) in result.stdout + result.stderr


def test_device_refuses_a_deadline_that_timeout_reads_as_none():
    """GNU timeout reads 0 minutes as no deadline, so a hung run would keep its GPU."""
    result = CliRunner().invoke(app, ["device", "--minutes", "0", "--no-reserve", "--dry-run"])
    assert result.exit_code == 2 and "--minutes" in result.output


def test_a_reservation_runs_the_gpu_run_found_on_path_from_any_directory(tmp_path, monkeypatch):
    """A caller can run the reserved command from another directory than verify's, where a
    relative PATH entry found gpu-run."""
    (tmp_path / "bin").mkdir()
    gpu_run = tmp_path / "bin/gpu-run"
    gpu_run.write_text(f"#!/bin/sh\ntouch '{tmp_path / 'reserved'}'\nshift 4\nexec \"$@\"\n")
    gpu_run.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", f"bin{os.pathsep}{os.environ['PATH']}")
    command = on_one_gpu(["true"], 1, reserve=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    with process_group(command, cwd=elsewhere) as run:
        assert run.wait() == 0
    assert (tmp_path / "reserved").exists()


def test_a_reservation_inside_one_of_several_gpus_is_refused(tmp_path, monkeypatch):
    """Inside a reservation, gpu-run auto reuses every GPU the outer one holds, so device's
    tests would run on all of them rather than on one."""
    gpu_run = tmp_path / "gpu-run"
    gpu_run.write_text(f"#!/bin/sh\ntouch '{tmp_path / 'reserved'}'\n")
    gpu_run.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("GPU_RUN_GPU_UUID", "GPU-00000000-first,GPU-00000000-second")
    monkeypatch.setenv("GPU_RUN_GPU_INDEX", "4096,4097")
    monkeypatch.setattr("tools.verify.cli.ROOT", tmp_path)
    result = CliRunner().invoke(app, ["device"])
    assert result.exit_code == 2 and "GPU_RUN_GPU_INDEX" in result.output, result.output
    assert not (tmp_path / "reserved").exists()


def test_device_dry_run_prints_the_environment_its_tests_run_in(tmp_path, monkeypatch):
    """A printed command without the checkout's src first, keeping PYTEST_ADDOPTS or passing a
    test that pytest reads as an option would not run what device runs; printing it changes
    nothing in the checkout."""
    compiled = tmp_path / "src" / "__pycache__" / "kept.cpython-312.pyc"
    compiled.parent.mkdir(parents=True)
    compiled.touch()
    monkeypatch.setattr("tools.verify.cli.ROOT", tmp_path)
    monkeypatch.setenv("PYTEST_ADDOPTS", "--collect-only")
    monkeypatch.delenv("MEGA_DECODE_TRANSFORMERS_SRC", raising=False)
    tests = ["tests/test_app.py", "--collect-only"]
    result = CliRunner().invoke(app, ["device", "--no-reserve", "--dry-run", "--", *tests])
    assert result.exit_code == 0, result.output
    words = shlex.split(result.stdout)
    assert words[0] == "env" and "--unset=PYTEST_ADDOPTS" in words
    assert words[words.index("--", words.index("pytest")) + 1 :] == tests
    assert f"PYTHONPATH={tmp_path / 'src'}" in {word.split(os.pathsep)[0] for word in words}
    assert compiled.exists()


def test_a_transformers_source_without_its_package_is_refused(tmp_path, monkeypatch):
    """Without transformers/__init__.py Python imports the installed Transformers, which lacks
    qwen4_moe, so the parity tests the source was meant to enable would skip."""
    (tmp_path / "transformers/models/qwen4_moe").mkdir(parents=True)
    monkeypatch.delenv("MEGA_DECODE_TRANSFORMERS_SRC", raising=False)
    monkeypatch.setattr("tools.verify.cli.ROOT", tmp_path)

    def launch(command, **popen):
        raise AssertionError(f"a refused source launched {command}")

    monkeypatch.setattr("tools.verify.cli.process_group", launch)
    for command in (["host"], ["device", "--no-reserve", "--dry-run"]):
        result = CliRunner().invoke(app, [*command, "--transformers-src", str(tmp_path)])
        assert result.exit_code == 2 and "--transformers-src" in result.output, result.output


@pytest.mark.parametrize(
    ("args", "overrides", "parity"),
    [
        pytest.param(["host"], {"CUDA_VISIBLE_DEVICES": ""}, False, id="host"),
        pytest.param(["host"], {"CUDA_VISIBLE_DEVICES": ""}, True, id="host-parity"),
        pytest.param(["device", "--no-reserve"], {}, False, id="device"),
        pytest.param(["device", "--no-reserve"], {}, True, id="device-parity"),
        pytest.param(
            ["feature", "serve --port"], {"CUDA_VISIBLE_DEVICES": ""}, False, id="feature"
        ),
    ],
)
def test_a_gate_runs_its_tests_from_the_sources_under_its_skip_policy(
    args, overrides, parity, tmp_path, monkeypatch
):
    """Launching without the gate's skip policy, configuration or environment would let it pass
    on skipped tests, stale bytecode, another checkout's sources, an untracked pytest.ini,
    PYTEST_ADDOPTS=--collect-only or PYTHONOPTIMIZE's stripped asserts, and host would skip the
    Hugging Face parity tests that a Transformers source enables."""
    policy = "host-parity" if args[0] == "host" and parity else args[0]
    source = tmp_path / "transformers"
    (source / "transformers/models/qwen4_moe").mkdir(parents=True)
    (source / "transformers/__init__.py").touch()
    monkeypatch.delenv("MEGA_DECODE_TRANSFORMERS_SRC", raising=False)
    if parity:
        monkeypatch.setenv("MEGA_DECODE_TRANSFORMERS_SRC", str(source))
    stale = tmp_path / "src" / "__pycache__" / "edited.cpython-312.pyc"
    stale.parent.mkdir(parents=True)
    stale.touch()
    monkeypatch.setattr("tools.verify.cli.ROOT", tmp_path)
    monkeypatch.setenv("PYTEST_ADDOPTS", "--collect-only")
    monkeypatch.setenv("PYTEST_PLUGINS", "unwanted")
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    launched = []

    def run(command: list[str], **popen) -> subprocess.CompletedProcess:
        launched.append((command, popen["env"], stale.exists()))
        return subprocess.CompletedProcess(command, 0)

    @contextmanager
    def group(command: list[str], **popen) -> Iterator[SimpleNamespace]:
        yield SimpleNamespace(wait=lambda: run(command, **popen).returncode)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr("tools.verify.cli.process_group", group)
    assert CliRunner().invoke(app, args).exit_code == 0
    [(command, env, existed)] = [launch for launch in launched if "pytest" in launch[0]]
    assert f"--fail-on-skip={policy}" in command and not existed
    assert command[command.index("-c") + 1] == str(tmp_path / "pyproject.toml")
    assert env.items() >= overrides.items()
    assert not env.keys() & {"PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONOPTIMIZE"}
    paths = [str(tmp_path / "src"), str(tmp_path), *([str(source)] if parity else [])]
    assert env["PYTHONPATH"].split(os.pathsep)[: len(paths)] == paths


def test_only_the_gate_chooses_its_pytest_options(tmp_path, monkeypatch):
    """An untracked pytest.ini, an addopts line or a test argument that is an option would
    otherwise let a failing test go unrun."""
    monkeypatch.setattr("tools.verify.cli.ROOT", tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\naddopts = "--collect-only"\n'
    )
    (tmp_path / "pytest.ini").write_text("[pytest]\ntestpaths = test_passes.py\n")
    (tmp_path / "test_passes.py").write_text("def test_passes():\n    pass\n")
    (tmp_path / "test_fails.py").write_text("def test_fails():\n    assert False\n")
    for tests in ([], ["test_fails.py", "--collect-only"]):
        command = pytest_command("-p", "no:cacheprovider", tests=tests)
        result = subprocess.run(command, cwd=tmp_path, capture_output=True, check=False)
        assert result.returncode != 0, tests


def test_host_lints_a_same_size_edit_that_kept_its_modification_time(tmp_path, monkeypatch):
    """Ruff's cache trusts a file's size and modification time, which a scripted edit can keep."""
    (tmp_path / "ruff.toml").touch()  # Ruff's defaults, not a user configuration
    module = tmp_path / "module.py"
    module.write_text("VALUE = 1\n")
    run = subprocess.run

    def lint_only(command: list[str], **popen) -> subprocess.CompletedProcess:
        if "ruff" in command:
            return run(command, **popen)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", lint_only)
    monkeypatch.setattr("tools.verify.cli.ROOT", tmp_path)
    assert CliRunner().invoke(app, ["host"]).exit_code == 0
    kept = module.stat()
    module.write_text("VALUE=xyz\n")
    os.utime(module, ns=(kept.st_atime_ns, kept.st_mtime_ns))
    output = CliRunner().invoke(app, ["host"]).output
    assert "ruff check: FAILED" in output and "ruff format: FAILED" in output, output


def test_host_prints_ruffs_findings_wherever_its_variables_send_them(tmp_path, monkeypatch, capfd):
    """Ruff reads RUFF_ variables such as RUFF_OUTPUT_FILE, which would write its findings to a
    file instead of the gate's output."""
    (tmp_path / "ruff.toml").touch()
    (tmp_path / "module.py").write_text("import os\n")
    report = tmp_path / "report.txt"
    monkeypatch.setenv("RUFF_OUTPUT_FILE", str(report))
    run = subprocess.run

    def ruff_check_only(command: list[str], **popen) -> subprocess.CompletedProcess:
        if "ruff check" in shlex.join(command):
            return run(command, **popen)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", ruff_check_only)
    monkeypatch.setattr("tools.verify.cli.ROOT", tmp_path)
    assert "ruff check: FAILED" in CliRunner().invoke(app, ["host"]).output
    assert "F401" in capfd.readouterr().out
    assert not report.exists()


@pytest.mark.parametrize("selection", ["UV_PROJECT", "UV_WORKING_DIR", "parent-workspace"])
def test_host_checks_its_own_checkouts_lockfile(selection, tmp_path, monkeypatch):
    """uv checks the lockfile of the project UV_PROJECT or UV_WORKING_DIR names, or of the parent
    uv workspace a checkout is a member of, which could be current when this one's is stale."""
    checkout, other = tmp_path / "checkout", tmp_path / "other"
    monkeypatch.setenv("UV_OFFLINE", "1")
    for project in (checkout, other):
        project.mkdir()
        (project / "pyproject.toml").write_text(
            '[project]\nname = "project"\nversion = "0"\nrequires-python = ">=3.12"\n'
        )
        subprocess.run(["uv", "lock", "-q", "--project", str(project)], check=True)
    (checkout / "pyproject.toml").write_text(
        (checkout / "pyproject.toml").read_text().replace('"0"', '"1"')
    )
    if selection == "parent-workspace":
        (tmp_path / "pyproject.toml").write_text('[tool.uv.workspace]\nmembers = ["checkout"]\n')
        subprocess.run(["uv", "lock", "-q", "--project", str(tmp_path)], check=True)
    else:
        monkeypatch.setenv(selection, str(other))
    run = subprocess.run

    def lock_only(command: list[str], **popen) -> subprocess.CompletedProcess:
        if "uv lock" in shlex.join(command):
            return run(command, **popen)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", lock_only)
    monkeypatch.setattr("tools.verify.cli.ROOT", checkout)
    output = CliRunner().invoke(app, ["host"]).output
    assert "lockfile: FAILED" in output, output


@pytest.mark.parametrize("failure", ["exit", "missing"])
@pytest.mark.parametrize(
    "step", ["uv lock --check", "ruff check", "ruff format --check", "-m pytest"]
)
def test_host_fails_on_any_failed_step_after_running_them_all(
    step, failure, tmp_path, monkeypatch
):
    """Dropping a step, stopping at a failure or exiting 0 after one would each let a commit
    through unchecked."""
    monkeypatch.setattr("tools.verify.cli.ROOT", tmp_path)
    ran = []

    def run(command: list[str], **popen) -> subprocess.CompletedProcess:
        text = shlex.join(command)
        ran.append(text)
        if step not in text:
            return subprocess.CompletedProcess(command, 0)
        if failure == "missing":
            raise FileNotFoundError(command[0])
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", run)
    result = CliRunner().invoke(app, ["host"])
    assert result.exit_code == 1, result.output
    assert len(ran) == 4 and sum(step in text for text in ran) == 1
    assert f"FAILED (exit {127 if failure == 'missing' else 1})" in result.output

"""Fixtures for tiny-model, oracle and kernel tests."""

import gc
import os
import sys
import tempfile
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import pytest
import torch

import examples
import mega_decode
from tools.verify.features import FEATURES, listed, names

from .skips import B200_ONLY, EXPECTED_SKIPS, GB10_ONLY, NEEDS_CUDA, TWO_GPUS

# Tests must exercise this checkout. Python imports the first regular package it finds on the
# path, ahead of any namespace package: another checkout's, from PYTHONPATH or an editable
# install, if it comes first or this one lacks its __init__.py.
ROOT = Path(__file__).resolve().parents[1]
for package, init in (
    (mega_decode, "src/mega_decode/__init__.py"),
    (examples, "examples/__init__.py"),
):
    if Path(package.__file__ or "").resolve() != ROOT / init:
        raise ImportError(
            f"tests import {package.__name__} from {package.__file__}, not {ROOT / init}"
        )

# Keep Hugging Face's reference models eager: Hub kernels would replace the layers the parity
# tests compare against, and Transformers cff9901b loads no model without the kernels package.
os.environ["USE_HUB_KERNELS"] = "0"

# The file that records the calls to the failing gpu-run tests/__init__.py puts first on PATH, and
# the one the process named before this pytest run.
CALLS = pytest.StashKey[Path]()
ENCLOSING_CALLS = pytest.StashKey[str | None]()
# The node IDs collected, before any hook selected among them.
COLLECTED = pytest.StashKey[list[str]]()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--fail-on-skip",
        choices=sorted(EXPECTED_SKIPS),
        help="Report every skip as a failure except those this verify command expects: on "
        "SM100 (device), requires_gb10's, requires_b200's and requires_two_gpus'; with GPUs "
        "hidden (host), requires_cuda's and the Hugging Face parity tests', or only "
        "requires_cuda's given the parity tests' source (host-parity); none (feature), nor of "
        "a test a feature row lists, which also fails if it xfails, run or not.",
    )
    parser.addoption(
        "--check-rows",
        action="store_true",
        help="Fail unless the run runs every test a feature row lists, each of its parameters: "
        "verify's gates that run every test pass it (host, and device without TESTS).",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Each pytest process, xdist's workers included, names its own file of calls, which only a
    call creates, so a test phase that made one fails. Its other descendants inherit the name,
    the Python ones that import tests too, so their calls count against the test that started
    them."""
    calls = Path(tempfile.gettempdir(), f"no-reservations-{os.getpid()}-{uuid.uuid4().hex}")
    config.stash[ENCLOSING_CALLS] = os.environ.get("GPU_RUN_CALLS")
    os.environ["GPU_RUN_CALLS"] = str(calls)
    config.stash[CALLS] = calls


def fail_skip(report: pytest.TestReport | pytest.CollectReport, config: pytest.Config):
    command = config.getoption("--fail-on-skip")
    if not (command and report.skipped):
        return report
    if hasattr(report, "wasxfail"):  # an expected failure, whether or not the test ran
        if listed(report.nodeid):
            report.outcome, report.longrepr = "failed", f"a listed test xfails: {report.wasxfail}"
            del report.wasxfail  # pytest's exit status counts no expected failure
    else:
        path, line, reason = report.longrepr
        expected = reason.removeprefix("Skipped: ") in EXPECTED_SKIPS[command]
        if not expected or listed(report.nodeid):
            report.outcome, report.longrepr = "failed", f"{path}:{line}: {reason}"
    return report


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    """Also fail a setup, call or teardown that ran gpu-run, though it ignored the exit status or
    was expected to fail. The last test's teardown finalizes every module and session fixture, in
    any conftest."""
    report = fail_skip((yield), item.config)
    calls = item.config.stash[CALLS]
    if calls.exists():
        report.outcome, report.longrepr = "failed", f"ran {calls.read_text()}"
        vars(report).pop("wasxfail", None)  # pytest's exit status counts no expected failure
        calls.unlink()
    return report


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector: pytest.Collector):
    return fail_skip((yield), collector.config)


@pytest.hookimpl(wrapper=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]):
    config.stash[COLLECTED] = [item.nodeid for item in items]
    return (yield)


def pytest_collection_finish(session: pytest.Session) -> None:
    """Under --check-rows, which a gate that runs every test passes, fail a run that would not
    run all of a test a feature row lists: one it does not collect, or any parameter of one that
    a selection or collection hook holds out, even only in xdist's workers, each of which checks
    the tests it holds."""
    config = session.config
    if not config.getoption("--check-rows"):
        return
    collected, run = config.stash[COLLECTED], {item.nodeid for item in session.items}
    listed_tests = {test for tests in FEATURES.values() for test in tests}
    uncollected = [t for t in listed_tests if not any(names(t, nodeid) for nodeid in collected)]
    held_out = [nodeid for nodeid in collected if listed(nodeid) and nodeid not in run]
    if uncollected or held_out:
        raise pytest.UsageError(
            f"this run would not run the listed tests {sorted(uncollected + held_out)}"
        )


def pytest_unconfigure(config: pytest.Config) -> None:
    """A pytest run nested in a test's process hands the enclosing run's file back, so calls the
    test makes after it still count against the test."""
    config.stash[CALLS].unlink(missing_ok=True)
    if (enclosing := config.stash[ENCLOSING_CALLS]) is None:
        os.environ.pop("GPU_RUN_CALLS", None)
    else:
        os.environ["GPU_RUN_CALLS"] = enclosing


# Check GPUs at setup, not collection: the HTTP, CLI and CPU oracles don't need one.
@pytest.fixture(scope="session")
def requires_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip(NEEDS_CUDA)


@pytest.fixture(scope="session")
def requires_qwen4_gpu(requires_cuda) -> None:
    from mega_decode.qwen4 import geometry

    if not geometry.runs_on(torch.device("cuda")):
        pytest.skip("Qwen4 kernels require SM100 or SM121")


@pytest.fixture(scope="session")
def requires_sm100(requires_cuda) -> None:
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires an SM100 GPU")


@pytest.fixture(scope="session")
def requires_gb10(requires_cuda) -> None:
    if torch.cuda.get_device_capability() != (12, 1):
        pytest.skip(GB10_ONLY)


@pytest.fixture(scope="session")
def requires_b200(requires_sm100) -> None:
    if torch.cuda.get_device_properties("cuda").multi_processor_count != 148:
        pytest.skip(B200_ONLY)


@pytest.fixture(scope="session")
def requires_two_gpus(requires_cuda) -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip(TWO_GPUS)


def native_expert_target() -> bool:
    from mega_decode.inkling.megakernel import supports_tcgen05

    major, minor = torch.cuda.get_device_capability()
    return supports_tcgen05(f"sm_{major}{minor}a")


@pytest.fixture(scope="session")
def requires_blackwell(requires_cuda) -> None:
    if not native_expert_target():
        pytest.skip("needs an Inkling tcgen05 target")


@pytest.fixture(scope="session")
def requires_sm100_or_sm121(requires_cuda) -> None:
    if torch.cuda.get_device_capability() != (12, 1) and not native_expert_target():
        pytest.skip("needs an Inkling tcgen05 target or SM121")


@pytest.fixture(scope="module")
def tiny_target(tmp_path_factory):
    """The tiny Inkling target's weights and a random prompt; needs transformers' Inkling2Loop."""
    from .inkling_tiny import PROMPT, VOCAB, tiny_models

    _, weights = tiny_models(tmp_path_factory.mktemp("tiny_inkling"))
    prompt = torch.randint(VOCAB, (PROMPT,), generator=torch.Generator().manual_seed(1))
    return weights, prompt.cuda()


@pytest.fixture(scope="module")
def tiny_drafter_dir(tmp_path_factory):
    """The checkpoint directory of the tiny Inkling target's random DSpark drafter."""
    from .inkling_tiny import PADDED_VOCAB, TINY_MTP, write_tiny_drafter

    path = tmp_path_factory.mktemp("tiny_dspark")
    write_tiny_drafter(path, TINY_MTP, PADDED_VOCAB)
    return path


@pytest.fixture
def seed_torch(requires_sm100) -> None:
    torch.manual_seed(0)


@pytest.fixture
def seed_cpu() -> None:
    torch.random.default_generator.manual_seed(0)


@pytest.fixture
def fp32_bf16_matmul_reductions() -> Iterator[None]:
    """Accumulate the bf16-input oracle in fp32, matching the kernels."""
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_bf16_reduced_precision_reduction
    split_k = matmul.allow_bf16_reduced_precision_reduction_split_k
    matmul.allow_bf16_reduced_precision_reduction = (False, split_k)
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = (previous, split_k)


@pytest.fixture
def release_cuda_memory(requires_cuda) -> Iterator[None]:
    """Return these large workspaces to the GPU shared by the xdist workers."""
    yield
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture
def record_compiles(monkeypatch: pytest.MonkeyPatch) -> Callable[..., set[tuple]]:
    """Compare the actual compile calls (including cache hits) with backend.kernels()."""

    def record(*modules: ModuleType) -> set[tuple]:
        calls = set()
        for module in set(modules):
            for name, fn in list(vars(module).items()):
                if callable(getattr(fn, "is_cached", None)):

                    def recorded(*args, fn=fn):
                        calls.add((fn, *args))
                        return fn(*args)

                    monkeypatch.setattr(module, name, recorded)
        return calls

    return record


@pytest.fixture
def triton_compiles(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """Count Qwen4 Triton specializations even if another test warmed their disk cache."""
    import triton
    from triton.runtime.jit import JITFunction

    for name, module in list(sys.modules.items()):
        if module is not None and name.startswith("mega_decode.qwen4."):
            for kernel in vars(module).values():
                if isinstance(kernel, JITFunction):
                    kernel.device_caches.clear()

    compiles: Counter[str] = Counter()
    previous = triton.knobs.runtime.jit_post_compile_hook

    def count(**kwargs) -> None:
        compiles[kwargs["fn"].name] += 1
        if previous is not None:
            previous(**kwargs)

    monkeypatch.setattr(triton.knobs.runtime, "jit_post_compile_hook", count)
    return compiles

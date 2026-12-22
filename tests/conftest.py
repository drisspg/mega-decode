"""Fixtures for tiny-model, oracle and kernel tests."""

import gc
import os
import re
import sys
import tempfile
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_map

import examples
import mega_decode
from tools.verify.features import FEATURES, listed, names

from .skips import B200_ONLY, EXPECTED_SKIPS, GB10_ONLY, NEEDS_CUDA, TWO_GPUS

CUDA_NAME = re.compile(r"cuda(:\d+)?")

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

# Import submodules only after checking which checkout supplied the package.
from mega_decode.megakernel.device import Hardware, _indexed_hardware, current_device, hardware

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


@pytest.fixture
def isolated_hardware():
    """Do not share cached properties between real and simulated GPUs at the same index."""
    _indexed_hardware.cache_clear()
    yield
    _indexed_hardware.cache_clear()


@pytest.fixture
def gpus(monkeypatch, isolated_hardware):
    """``gpus(capabilities, current)`` reports GPUs of the given compute capabilities by
    ordinal, ``current`` selected, without CUDA, in a process started without CUTE_DSL_ARCH:
    CuTeDSL's target and Warpdrive's process target are detected from them, and forgotten
    afterwards, as is a CUTE_DSL_ARCH the test sets."""
    from attn_gym.warpdrive.cache import target
    from cutlass.base_dsl import env_manager
    from cutlass.cutlass_dsl import CuTeDSL

    from mega_decode.qwen4.prefill import gdn_target

    def install(
        capabilities: dict[int, tuple[int, int]], current: int = 0, *, sms: int = 1
    ) -> None:
        _indexed_hardware.cache_clear()
        gdn_target.cache_clear()

        def capability(device=None):
            index = (
                device if device is None or isinstance(device, int) else torch.device(device).index
            )
            return capabilities[current if index is None else index]

        def properties(device):
            major, minor = capability(device)
            return SimpleNamespace(
                major=major,
                minor=minor,
                name="GPU",
                multi_processor_count=sms,
                shared_memory_per_block_optin=101376 if major == 12 else 232448,
            )

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: len(capabilities))
        monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
        monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
        monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
        monkeypatch.setattr(target, "_target", None)
        target._query_compile_target.cache_clear()
        monkeypatch.setenv("CUTE_DSL_ARCH", "")  # records the caller's for undo
        monkeypatch.delenv("CUTE_DSL_ARCH")
        monkeypatch.setattr(CuTeDSL._get_dsl().envar, "_arch", None)
        monkeypatch.setattr(
            env_manager,
            "get_compute_capability_major_minor",
            lambda device_id=0: capabilities[device_id],
        )

    yield install
    target._query_compile_target.cache_clear()
    gdn_target.cache_clear()


class CudaOnCpu(TorchFunctionMode):
    """Back each CUDA device a torch function is given, anywhere in its arguments, with CPU
    storage, so code that places tensors on a GPU runs without one. Records each device
    requested as given (an index-less "cuda" stays index-less) and the storages of the tensors
    made for one (``made_for_a_gpu`` tells them); pinning is a no-op, and ``Tensor.cuda``
    requests the device it names."""

    def __init__(self):
        super().__init__()
        self.requested: list[torch.device] = []
        self.made: set[int] = set()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.device:  # naming a device requests none
            return func(*args, **kwargs)
        if func is torch.Tensor.pin_memory:
            return args[0]
        if func is torch.Tensor.cuda:
            device = args[1] if len(args) > 1 else kwargs.get("device")
            ordinal = isinstance(device, int)
            self.requested.append(
                torch.device("cuda", device) if ordinal else torch.device(device or "cuda")
            )
            return args[0]
        requested = []

        def cpu(value):
            if (isinstance(value, torch.device) and value.type == "cuda") or (
                isinstance(value, str) and CUDA_NAME.fullmatch(value)
            ):
                requested.append(torch.device(value) if isinstance(value, str) else value)
                return torch.device("cpu")
            return value

        args, kwargs = tree_map(cpu, (args, kwargs))
        if kwargs.get("pin_memory"):
            kwargs = {**kwargs, "pin_memory": False}
        result = func(*args, **kwargs)
        self.requested += requested
        if requested and isinstance(result, torch.Tensor):
            self.made.add(result.untyped_storage().data_ptr())
        return result

    def made_for_a_gpu(self, tensor: torch.Tensor) -> bool:
        """Whether ``tensor`` or the tensor it views was made for a CUDA device."""
        return tensor.untyped_storage().data_ptr() in self.made


class CurrentGpu(TorchFunctionMode):
    """Resolve each index-less CUDA device argument to GPU ``ordinal``."""

    def __init__(self, ordinal: int):
        super().__init__()
        self.device = torch.device("cuda", ordinal)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.device:  # naming a device resolves none
            return func(*args, **(kwargs or {}))

        def resolve(value):
            if isinstance(value, (str, torch.device)) and str(value) == "cuda":
                return self.device
            return value

        args, kwargs = tree_map(resolve, (args, kwargs or {}))
        return func(*args, **kwargs)


@pytest.fixture
def cuda_on_cpu() -> Iterator[CudaOnCpu]:
    """A ``CudaOnCpu`` mode for the test, which also holds its record."""
    with CudaOnCpu() as mode:
        yield mode


@pytest.fixture
def fake_gpu(gpus):
    """``fake_gpu(capability)`` reports one current GPU of that compute capability, without
    CUDA."""
    return lambda capability: gpus({0: capability})


# Check GPUs at setup, not collection: the HTTP, CLI and CPU oracles don't need one.
@pytest.fixture(scope="session")
def requires_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip(NEEDS_CUDA)


@pytest.fixture(scope="session")
def requires_qwen4_gpu(requires_cuda) -> None:
    from mega_decode.qwen4 import geometry

    if not geometry.runs_on(current_device()):
        pytest.skip("Qwen4 kernels require SM100, SM103 or SM121")


@pytest.fixture(scope="session")
def gpu_hardware(requires_cuda) -> Hardware:
    return hardware(current_device())


@pytest.fixture(scope="session")
def requires_sm100(gpu_hardware) -> None:
    if gpu_hardware.capability != (10, 0):
        pytest.skip("requires an SM100 GPU")


@pytest.fixture(scope="session")
def requires_gb10(gpu_hardware) -> None:
    if not gpu_hardware.gb10:
        pytest.skip(GB10_ONLY)


@pytest.fixture(scope="session")
def requires_b200(gpu_hardware) -> None:
    if not gpu_hardware.b200_class:
        pytest.skip(B200_ONLY)


@pytest.fixture(scope="session")
def requires_two_gpus(requires_cuda) -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip(TWO_GPUS)


@pytest.fixture(scope="session")
def requires_blackwell(gpu_hardware) -> None:
    if not gpu_hardware.tcgen05:
        pytest.skip("requires datacenter Blackwell")


@pytest.fixture(scope="session")
def requires_sm100_or_sm121(gpu_hardware) -> Hardware:
    if not (gpu_hardware.tcgen05 or gpu_hardware.gb10):
        pytest.skip("requires datacenter Blackwell or GB10")
    return gpu_hardware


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
def seed_torch(requires_blackwell) -> None:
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
        if module is not None and name.startswith(
            ("mega_decode.qwen4.", "attn_gym.sparse.paged_decode.")
        ):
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

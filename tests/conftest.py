"""Fixtures for tiny-model, oracle and kernel tests."""

import gc
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from types import ModuleType

import pytest
import torch


@pytest.fixture(scope="session")
def requires_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


@pytest.fixture(scope="session")
def requires_sm100() -> None:
    # Check at setup, not collection: the HTTP, CLI and CPU oracles don't need a GPU.
    from mega_decode.qwen4.geometry import runs_on

    if not runs_on(torch.device("cuda")):
        pytest.skip("Qwen4 megakernel tests require an SM100 GPU")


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


@pytest.fixture(scope="module")
def isolated_model_compiles() -> Iterator[None]:
    """Exercises with multiple model geometries shouldn't exhaust another model's Dynamo cache."""
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.fixture
def release_cuda_memory(requires_sm100) -> Iterator[None]:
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

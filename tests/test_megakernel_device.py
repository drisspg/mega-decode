"""CUDA selection and compile budgets without a GPU, and graph capture on one."""

import gc
from types import SimpleNamespace

import pytest
import torch

from mega_decode.megakernel.device import (
    available_hardware,
    capture_graph,
    current_device,
    hardware,
    indexed,
)


def test_current_device_is_the_selected_gpu_with_its_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert current_device() == torch.device("cuda", 1)


def test_hardware_is_cached_by_gpu_not_by_current_device(gpus, monkeypatch):
    gpus({0: (10, 0), 1: (12, 1)}, current=0)
    selected = hardware("cuda:1")
    assert selected.capability == (12, 1)
    assert hardware("cuda:0").capability == (10, 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: pytest.fail(str(device))
    )
    assert hardware(torch.device("cuda", 1)) is selected


def test_indexless_standalone_stage_does_not_pin_the_first_gpu(gpus):
    capabilities = {0: (10, 0)}
    gpus(capabilities)
    assert hardware("cuda").tcgen05
    capabilities[0] = (12, 1)
    assert hardware("cuda").gb10


@pytest.mark.parametrize(
    "capability, sms, optin_kib, arch, budget_kib, features",
    [
        ((8, 0), 108, 163, "sm_80", 163, (False, False, False)),
        ((10, 0), 148, 227, "sm_100a", 227, (False, True, True)),
        ((10, 0), 152, 227, "sm_100a", 227, (False, True, True)),
        ((10, 0), 147, 227, "sm_100a", 227, (False, True, False)),
        ((10, 3), 152, 227, "sm_103a", 227, (False, True, True)),
        ((10, 3), 136, 227, "sm_103a", 227, (False, True, False)),
        ((12, 1), 24, 99, "sm_121a", 99, (True, False, False)),
        ((12, 1), 152, 99, "sm_121a", 99, (True, False, False)),
        ((10, 1), 152, 227, "sm_101a", 227, (False, False, False)),
        ((10, 7), 160, 327, "sm_107a", 227, (False, False, False)),
    ],
)
@pytest.mark.usefixtures("isolated_hardware")
def test_hardware(capability, sms, optin_kib, arch, budget_kib, features, monkeypatch):
    major, minor = capability
    props = SimpleNamespace(
        major=major,
        minor=minor,
        multi_processor_count=sms,
        shared_memory_per_block_optin=optin_kib * 1024,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    hw = hardware("cuda:1")
    assert (hw.capability, hw.sms, hw.gpu_arch) == (capability, sms, arch)
    assert hw.smem_bytes == budget_kib * 1024
    assert (hw.gb10, hw.tcgen05, hw.b200_class) == features


def test_unknown_device_target_is_rejected(fake_gpu):
    """Even a fallback kernel must target an architecture known to CuTeDSL."""
    fake_gpu((99, 9))
    with pytest.raises(ValueError, match=r"CuTeDSL .* cannot target sm_999a"):
        _ = hardware("cuda:0").gpu_arch


def test_without_a_gpu_the_device_reports_its_absence(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    device = current_device()
    assert device == torch.device("cuda") and available_hardware(device) is None
    with pytest.raises(ValueError, match="^no CUDA GPU is available$"):
        indexed(device)


def test_capture_survives_an_older_graph_becoming_garbage(requires_cuda):
    """A cycle holding an older graph becomes garbage inside the captured step. Freeing that
    graph while the stream captures would invalidate the capture."""
    device = current_device()
    x = torch.zeros(4, device=device)

    def step():
        x.add_(1)

    older = [capture_graph(device, step, step)[0]]
    assert gc.isenabled()

    def churn():
        x.add_(1)
        while older:
            cycle = [older.pop()]
            cycle.append(cycle)
        del cycle
        _ = [[] for _ in range(100_000)]  # many times the collector's youngest threshold
        x.add_(1)

    graph, _ = capture_graph(device, step, churn)
    assert gc.isenabled()
    gc.collect()  # free the older graph here, not inside a later test's capture
    x.zero_()
    graph.replay()
    assert x.tolist() == [2.0] * 4

"""The current device, for the entry points that select one."""

import pytest
import torch

from mega_decode.megakernel.device import current_device, device_capability, indexed


def test_current_device_is_the_selected_gpu_with_its_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert current_device() == torch.device("cuda", 1)


def test_a_capability_is_the_named_gpus_not_the_current_ones(gpus):
    gpus({0: (10, 0), 1: (12, 1)}, current=0)
    assert device_capability(torch.device("cuda", 1)) == (12, 1)


def test_without_a_gpu_the_device_reports_its_absence(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    device = current_device()
    assert device == torch.device("cuda") and device_capability(device) is None
    with pytest.raises(ValueError, match="^no CUDA GPU is available$"):
        indexed(device)

"""Local checkpoint resolution and selected tensor transfers."""

import errno
import os
import sys

import pytest
import torch
from safetensors.torch import save_file

from mega_decode.inkling import ref as inkling
from mega_decode.megakernel import checkpoint
from mega_decode.megakernel.device import current_device
from mega_decode.qwen4 import ref as qwen4


@pytest.mark.parametrize("family", [inkling, qwen4])
def test_local_checkpoint_needs_no_hub(tmp_path, family, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    config = tmp_path / "config.json"
    config.touch()
    assert family.checkpoint_dir(config) == tmp_path
    assert family.checkpoint_dir(tmp_path) == tmp_path


@pytest.mark.parametrize("failure", [errno.EINVAL, None, errno.EIO])
def test_short_or_unsupported_reads_retry_without_hiding_io_errors(tmp_path, monkeypatch, failure):
    path = tmp_path / "data"
    data = bytes(range(251)) * 30
    path.write_bytes(data)
    preadv = os.preadv
    with path.open("rb") as buffered, path.open("rb") as direct:

        def short(fd, buffers, offset):
            if fd == direct.fileno() and failure:
                raise OSError(failure, "read failed")
            return preadv(fd, [buffers[0][:157]], offset)

        monkeypatch.setattr(os, "preadv", short)
        staging = torch.empty(16384, dtype=torch.uint8)[1:]

        def read(size):
            return checkpoint._read(buffered.fileno(), direct.fileno(), 4011, size, staging)

        if failure == errno.EIO:
            with pytest.raises(OSError, match="read failed"):
                read(1023)
        else:
            assert bytes(read(1023).numpy()) == data[4011:5034]
            with pytest.raises(EOFError):
                read(len(data) - 4011 + 1)


def test_selected_shards_on_caller_stream(tmp_path, monkeypatch, gpu_hardware):
    # Cross both the read boundary and the ring capacity with a small checkpoint.
    monkeypatch.setattr(checkpoint, "_CHUNK", 8192)
    first, last = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    expected = {
        "a": torch.arange(37),
        "c": torch.arange(333337, dtype=torch.int32).view(torch.uint8),
        "scalar": torch.tensor(3.5, dtype=torch.bfloat16),
        "empty": torch.empty(0, 3),
    }
    save_file({**expected, "b": torch.ones(87).to(torch.float8_e8m0fnu)}, first)
    expected["a"] = torch.arange(11, dtype=torch.float32)
    save_file({"a": expected["a"]}, last)
    device = current_device()
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        view = torch.empty(2, 11, device=device)[1] if gpu_hardware.gb10 else None
        state = checkpoint.load_safetensors_cuda(
            [first, last],
            lambda src: [k for k in src.offset_keys() if k != "b"],
            device,
            into={"a": view} if view is not None else None,
        )
        if view is not None:
            assert state["a"] is view
        assert all(t.device == device for t in state.values())
        torch.testing.assert_close(
            {k: v.cpu() for k, v in state.items()}, expected, atol=0, rtol=0
        )

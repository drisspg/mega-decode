"""CUDA hardware facts and graph capture for an explicit device. Only entry points without
operands ask for the current device. Keep CuTeDSL out of the oracle and CPU tools: only
accessing a kernel's compile target needs the compiler."""

import gc
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, cached_property

import torch

from .constants import SMEM_BYTES

B200_SMS = 148  # Physical SM count; each family chooses its own grid.


@dataclass(frozen=True)
class Hardware:
    """CUDA properties used for dispatch. ``smem_bytes`` is the per-block opt-in budget
    capped at the largest size the kernels were designed for."""

    capability: tuple[int, int]
    sms: int
    smem_bytes: int

    @cached_property
    def gpu_arch(self) -> str:
        """CuTeDSL compile target, independent of the ambient device and compiler default."""
        from attn_gym.warpdrive import compat

        major, minor = self.capability
        suffix = "a" if major >= 9 else ""
        arch = f"sm_{major}{minor}{suffix}"
        if arch not in compat.Arch.__members__:
            raise ValueError(f"CuTeDSL {compat.CUTEDSL_VERSION} cannot target {arch}")
        return arch

    @property
    def gb10(self) -> bool:
        return self.capability == (12, 1)

    @property
    def tcgen05(self) -> bool:
        """Datacenter Blackwell. SM103 shares SM100's TMEM and SMEM limits; the new
        dispatch has been compiled offline but not tested on a real GB300."""
        return self.capability in {(10, 0), (10, 3)}

    @property
    def b200_class(self) -> bool:
        """Datacenter Blackwell with at least as many SMs as a B200."""
        return self.tcgen05 and self.sms >= B200_SMS


def _read_hardware(device: torch.device) -> Hardware:
    props = torch.cuda.get_device_properties(device)
    return Hardware(
        (props.major, props.minor),
        props.multi_processor_count,
        min(props.shared_memory_per_block_optin, SMEM_BYTES),
    )


_indexed_hardware = cache(_read_hardware)


def hardware(device: torch.device | str) -> Hardware:
    """Query each indexed GPU once. An explicit index-less device passed to a standalone
    stage can resolve to different GPUs on successive calls, so never cache it."""
    dev = torch.device(device)
    return _read_hardware(dev) if dev.index is None else _indexed_hardware(dev)


def available_hardware(device: torch.device | str) -> Hardware | None:
    """For host-side checks that also run without CUDA."""
    dev = torch.device(device)
    return hardware(dev) if dev.type == "cuda" and torch.cuda.is_available() else None


def current_device() -> torch.device:
    """The current CUDA device, with its index. Without a GPU, the index-less device lets
    device checks report its absence."""
    if not torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cuda", torch.cuda.current_device())


def indexed(device: torch.device | str) -> torch.device:
    """``device``, refusing an index-less CUDA device: libraries resolve one differently
    (torch to the current device, safetensors to ordinal 0), so where it is kept or handed on,
    the caller names the GPU."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        if not torch.cuda.is_available():
            raise ValueError("no CUDA GPU is available")
        raise ValueError(f"pass an indexed CUDA device, e.g. current_device(), not {device}")
    return device


def refuse_capture(device: torch.device, message: str) -> None:
    """Reject a cold launch during capture on its operands' stream."""
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(message)


def capture_graph[T](
    device: torch.device, warm_up: Callable[[], None], step: Callable[[], T]
) -> tuple[torch.cuda.CUDAGraph, T]:
    """Run ``warm_up`` on a side stream of ``device``, then capture ``step`` into a CUDA graph on
    that stream; returns the graph and the captured call's result. ``device`` stays current
    throughout, for the kernels that launch on the current device. Entering ``torch.cuda.graph``
    synchronizes ``device`` and empties the device and pinned-host caches, returning the
    loaders' staging and warm-up memory once per capture (on GB10, unified memory).

    CUDA invalidates a capture when another graph is destroyed meanwhile. The cyclic collector
    could do that at any allocation, so it stays off until the capture ends. Neither ``step``
    nor another thread may release a graph then."""
    with torch.cuda.device(device):
        stream = torch.cuda.Stream(device)
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            warm_up()
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        collecting = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.graph(graph, stream=stream):
                result = step()
        finally:
            if collecting:
                gc.enable()
    return graph, result

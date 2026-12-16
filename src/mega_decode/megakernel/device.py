"""The current CUDA device, for entry points that allocate before they hold a tensor; the
visible GPUs' capabilities (``visible_capabilities``), for checks that span every GPU; and
CUDA-graph capture on a given device. Code that holds a tensor uses its device instead. Only
torch: benchmarks and the oracle's tools import it without the chat driver."""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch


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


def device_capability(device: torch.device) -> tuple[int, int] | None:
    """``device``'s compute capability; None without a GPU."""
    return torch.cuda.get_device_capability(device) if torch.cuda.is_available() else None


def can_parallel_h2d(device: torch.device | str) -> bool:
    """Whether ``device`` is a real, non-GB10 (non-DGX-Spark) CUDA GPU suitable for
    multi-threaded pinned H2D checkpoint loading."""
    dev = torch.device(device)
    if dev.type != "cuda" or dev.index is None or not torch.cuda.is_available():
        return False
    try:
        cap = device_capability(dev)
    except (AssertionError, RuntimeError):
        return False
    return cap is not None and cap != (12, 1)


def load_safetensors_cuda(
    shards: Sequence[Path],
    select_keys: Callable[[Any], list[str]],
    device: torch.device | str,
    *,
    workers: int = 8,
) -> dict[str, torch.Tensor]:
    """Load selected safetensors keys onto an indexed CUDA ``device`` via threaded pinned H2D."""
    from safetensors import safe_open

    target = indexed(device)
    # Deduplicate in shard order (last shard wins) before dispatching across workers.
    selected: dict[str, Path] = {}
    for shard in shards:
        with safe_open(str(shard), "pt", device="cpu") as fh:
            for key in select_keys(fh):
                selected[key] = shard
    if not selected:
        return {}
    items = [(shard, key) for key, shard in selected.items()]
    caller = torch.cuda.current_stream(target)
    n = min(workers, len(items))

    def load_chunk(chunk: list[tuple[Path, str]]) -> dict[str, torch.Tensor]:
        stream = torch.cuda.Stream(device=target)
        out: dict[str, torch.Tensor] = {}
        by_shard: dict[Path, list[str]] = {}
        for shard, key in chunk:
            by_shard.setdefault(shard, []).append(key)
        with torch.cuda.stream(stream):
            for shard, keys in by_shard.items():
                with safe_open(str(shard), "pt", device="cpu") as fh:
                    for key in keys:
                        tensor = fh.get_tensor(key).pin_memory().to(target, non_blocking=True)
                        tensor.record_stream(caller)
                        out[key] = tensor
        stream.synchronize()
        return out

    if n == 1:
        return load_chunk(items)
    chunks = [items[i::n] for i in range(n)]
    result: dict[str, torch.Tensor] = {}
    with ThreadPoolExecutor(max_workers=n) as pool:
        for part in pool.map(load_chunk, chunks):
            result.update(part)
    return result


def visible_capabilities() -> set[tuple[int, int]]:
    """The compute capabilities of all visible GPUs; empty without a GPU."""
    if not torch.cuda.is_available():
        return set()
    return {torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())}


def capture_graph[T](
    device: torch.device, warm_up: Callable[[], None], step: Callable[[], T]
) -> tuple[torch.cuda.CUDAGraph, T]:
    """Run ``warm_up`` on a side stream of ``device``, then capture ``step`` into a CUDA graph on
    that stream; returns the graph and the captured call's result. ``device`` stays current
    throughout, for the kernels that launch on the current device. Entering ``torch.cuda.graph``
    synchronizes ``device`` and empties the device and pinned-host caches, returning the
    loaders' staging and warm-up memory once per capture (on GB10, unified memory)."""
    with torch.cuda.device(device):
        stream = torch.cuda.Stream(device)
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            warm_up()
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = step()
    return graph, result

"""File-order safetensors reads into decoder storage on DGX Spark.

The file cache competes with CUDA allocations for the same physical memory on GB10.
Read aligned ranges into pinned buffers instead of faulting in a second copy of the model.
"""

import errno
import json
import os
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch

_ALIGNMENT = 4096
_CHUNK = 16 << 20
_WORKERS = 6
type _Spans = list[tuple[int, torch.Tensor]]
type _Chunk = tuple[int, int, _Spans]
type _Job = tuple[int, int | None, int, int, _Spans]

_UNSUPPORTED = {errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS}


def _read(
    fd: int, direct: int | None, offset: int, size: int, buffer: torch.Tensor
) -> torch.Tensor:
    # A header or an unselected tensor can put either end between disk blocks.
    skip = offset % _ALIGNMENT
    length = (skip + size + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
    data = buffer.narrow(0, -buffer.data_ptr() % _ALIGNMENT, length)
    view = memoryview(data.numpy())
    if direct is not None:
        try:
            if os.preadv(direct, [view], offset - skip) >= skip + size:
                return data.narrow(0, skip, size)
        except OSError as exc:
            if exc.errno not in _UNSUPPORTED:
                raise
    # Retry short or unsupported direct reads through the buffered descriptor.
    done = 0
    while done < size:
        n = os.preadv(fd, [view[done:size]], offset + done)
        if not n:
            raise EOFError(f"checkpoint ended at byte {offset + done}")
        done += n
    return data[:size]


def _chunks(tensors: _Spans) -> Iterator[_Chunk]:
    """Coalesce adjacent byte ranges, splitting large tensors without crossing gaps."""
    start = size = 0
    spans = []
    for offset, tensor in tensors:
        if not tensor.numel():
            continue
        for part in tensor.reshape(-1).view(torch.uint8).split(_CHUNK):
            if size and (offset != start + size or size + part.numel() > _CHUNK):
                yield start, size, spans
                size, spans = 0, []
            if not size:
                start = offset
            spans.append((size, part))
            size += part.numel()
            offset += part.numel()
    if size:
        yield start, size, spans


def _transfer(jobs: list[_Job], device: torch.device) -> None:
    if not jobs:
        return
    stream = torch.cuda.current_stream(device)
    depth = 2 * _WORKERS
    free = deque(
        (
            torch.empty(_CHUNK + 2 * _ALIGNMENT, dtype=torch.uint8, device="cpu", pin_memory=True),
            torch.cuda.Event(),
        )
        for _ in range(min(len(jobs), depth + _WORKERS))
    )
    pending = deque()

    def issue() -> None:
        future, spans, buffer, done = pending.popleft()
        data = future.result()
        for offset, out in spans:
            out.copy_(data.narrow(0, offset, out.numel()), non_blocking=True)
        done.record(stream)
        free.append((buffer, done))

    with ThreadPoolExecutor(_WORKERS) as pool:
        for fd, direct, offset, size, spans in jobs:
            buffer, done = free.popleft()
            # Only backpressure from a full ring can block reuse. Never drain the stream.
            if not done.query():
                done.synchronize()
            pending.append(
                (pool.submit(_read, fd, direct, offset, size, buffer), spans, buffer, done)
            )
            if len(pending) >= depth:
                issue()
        while pending:
            issue()


def _open_direct(path: Path, stack: ExitStack) -> int | None:
    if not hasattr(os, "O_DIRECT"):
        return None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError as exc:
        if exc.errno not in _UNSUPPORTED:
            raise
        return None
    stack.callback(os.close, fd)
    return fd


def load_direct(
    shards: Sequence[Path],
    select_keys: Callable[[Any], list[str]],
    device: torch.device,
    *,
    into: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Load selected keys on the caller's stream, optionally into contiguous packed views.

    As in the threaded CUDA loader, later shards replace earlier keys. The model owns
    layout and validation; the transport never casts or repacks a tensor.
    """
    from safetensors import safe_open

    selected = {}
    layouts = {}
    for path in shards:
        with safe_open(path, framework="pt") as source, path.open("rb") as f:
            keys = select_keys(source)
            if not keys:
                continue
            # safe_open validates the header but doesn't expose byte offsets. Only
            # selected tensors need a torch layout; packed shapes can differ on disk.
            header_size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(header_size))
            for key in keys:
                entry = header[key]
                start, end = entry["data_offsets"]
                layout = entry["dtype"], tuple(entry["shape"])
                if layout not in layouts:
                    # Avoid touching mmap pages for every identically shaped expert.
                    value = source.get_tensor(key)
                    layouts[layout] = value.shape, value.dtype
                shape, dtype = layouts[layout]
                if end - start != shape.numel() * dtype.itemsize:
                    raise ValueError(f"{key}: unexpected safetensors byte length")
                selected[key] = path, 8 + header_size + start, shape, dtype
    state = {} if into is None else into.copy()
    for key, out in state.items():
        if key not in selected:
            raise ValueError(f"{key}: expected {out.dtype} {tuple(out.shape)}")
    files: dict[Path, _Spans] = {}
    for key, (path, offset, shape, dtype) in selected.items():
        out = state.get(key)
        if out is None:
            state[key] = out = torch.empty(shape, dtype=dtype, device=device)
        elif (
            out.shape != shape
            or out.dtype != dtype
            or not out.is_contiguous()
            or out.device != device
        ):
            raise ValueError(
                f"{key}: expected contiguous {out.dtype} {tuple(out.shape)} on {device}"
            )
        files.setdefault(path, []).append((offset, out))

    with ExitStack() as stack, torch.cuda.device(device):
        jobs = []
        for path, tensors in files.items():
            fd = stack.enter_context(path.open("rb", buffering=0)).fileno()
            direct = _open_direct(path, stack)
            jobs.extend(
                (fd, direct, *chunk) for chunk in _chunks(sorted(tensors, key=lambda x: x[0]))
            )
        _transfer(jobs, device)
    return state

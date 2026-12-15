"""Bytecode that Python trusts although its source changed."""

import os
import py_compile
import sys
from pathlib import Path


def seed_stale_bytecode(source: Path, stale: str) -> Path:
    """Compile ``stale`` as ``source``'s bytecode, which Python reuses while the source keeps
    its size and modification time; returns the bytecode's path."""
    current = source.read_text()
    assert len(stale.encode()) == len(current.encode())
    source.write_text(stale)
    mtime = source.stat().st_mtime_ns
    cache = source.parent / "__pycache__" / f"{source.stem}.{sys.implementation.cache_tag}.pyc"
    py_compile.compile(
        str(source),
        cfile=str(cache),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
    )
    source.write_text(current)
    os.utime(source, ns=(mtime, mtime))
    return cache

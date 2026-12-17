"""Compile one architecture per fresh interpreter: CuTeDSL fixes its target on import."""

import hashlib
import json
import multiprocessing
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch
from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope
from attn_gym.warpdrive.ptx_check import capture_ptx

import mega_decode


def cute_ptx(name: str, call: tuple) -> bytes:
    fn, *args = call
    # Several specializations share one mangled filename. Each gets a private dump.
    with (
        tempfile.TemporaryDirectory(prefix=name.replace("/", "-") + "-") as scratch,
        capture_ptx(scratch) as out,
    ):
        fn.__wrapped__(*args)  # bypass both levels of Warpdrive's jit_cache
        (file,) = out.glob("*.ptx")
        return file.read_bytes()


def compile_one(name: str) -> tuple[str, str]:
    call = calls[name]
    arch = name.split("/")[0]
    try:
        ptx = call.ptx() if isinstance(call, TritonBuild) else cute_ptx(name, call)
        if f".target {arch}".encode() not in ptx or b".entry " not in ptx:
            raise ValueError(f"expected a kernel for {arch}")
        return name, hashlib.sha256(ptx).hexdigest()
    except Exception as exc:
        raise RuntimeError(f"PTX compile failed: {name}") from exc


if __name__ == "__main__":
    output, workers, scope, *families = sys.argv[1:]
    # gate_environment puts the snapshot's src first. Don't fall back to the editable
    # install if the requested revision predates the package or lacks its __init__.py.
    source = Path(os.environ["PYTHONPATH"].split(os.pathsep)[0])
    if not Path(mega_decode.__file__).resolve().is_relative_to(source.resolve()):
        raise RuntimeError(f"loaded {mega_decode.__file__}, not the snapshot at {source}")
    arch = os.environ["CUTE_DSL_ARCH"]
    with (
        patch.object(torch.cuda, "is_available", lambda: False),
        patch.object(torch.cuda, "device_count", lambda: 0),
        compile_target_scope(CompileTarget("cuda", configured_arch=arch)),
    ):
        from tools.verify.ptx_cases import kernels
        from tools.verify.ptx_triton import TritonBuild

        calls = kernels(arch, families, triton=scope == "all")
        if {name.split("/")[1] for name in calls} != set(families):
            raise RuntimeError(f"missing kernels for one of {families} on {arch}")
        # Like Warpdrive's precompiler, fork a CPU-only driver before any compilation. The
        # workers inherit the constructed ops and isolate CuTeDSL's process-wide state.
        print(f"{arch}: compiling {len(calls)} kernels", flush=True)
        with ProcessPoolExecutor(
            int(workers), mp_context=multiprocessing.get_context("fork")
        ) as pool:
            hashes = {}
            for name, digest in pool.map(compile_one, calls):
                hashes[name] = digest
                if len(hashes) % 20 == 0:
                    print(f"{arch}: {len(hashes)}/{len(calls)}", flush=True)
        Path(output).write_text(json.dumps(hashes, sort_keys=True, indent=2) + "\n")

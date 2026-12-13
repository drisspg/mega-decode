"""Fingerprint the local device helpers and Warpdrive compiler used by model kernels."""

from pathlib import Path

from attn_gym.warpdrive import cache

# Warpdrive's import walk stops at a local helper, even if it imports compile_tvm_ffi.
shared = Path(__file__).resolve().parent
jit_cache = cache.jit_cache(
    extra_sources=(shared, shared.parent / "qwen4", Path(cache.__file__).resolve().parent)
)

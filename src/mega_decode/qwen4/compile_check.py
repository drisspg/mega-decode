"""The compile-target check every Qwen4 kernel compiles through. A leaf of the compile keys: it
imports neither the oracle nor the operand checks, so it adds no oracle or operand-check
dependency to a kernel's compile key."""

from attn_gym.warpdrive import cache as warpdrive_cache
from attn_gym.warpdrive.cache import CompileTarget, get_compile_target

from mega_decode.megakernel.device import visible_capabilities


def check_compile_target() -> None:
    """Qwen4's kernels and Attention Gym's prefill name no compile target. They compile for
    CuTeDSL's target in this process (CUTE_DSL_ARCH as CuTeDSL was imported, else GPU 0's
    architecture), and for Warpdrive's process target in its compiler processes (CUTE_DSL_ARCH
    as Warpdrive was first asked, else the architecture of the GPU then current). Both match
    every device only if the visible GPUs share one architecture, which both name. Profiles and
    the runners (``check_model``) check it as they start, and prefill on every call. A stage or
    kernel used directly checks it only when it compiles cold: a warm ``jit_cache`` entry loads
    its cached binary without the check."""
    capabilities = visible_capabilities()
    if not capabilities:
        return
    warpdrive = get_compile_target()
    # Each GPU's architecture as Warpdrive names the one it detects.
    archs = sorted(
        {CompileTarget(warpdrive.device_type, capability=c).gpu_arch for c in capabilities}
    )
    if len(archs) > 1:
        raise ValueError(
            f"Qwen4 compiles for one architecture, but the visible GPUs are {' and '.join(archs)};"
            " set CUDA_VISIBLE_DEVICES to GPUs of one"
        )
    # Importing CuTeDSL fixes its target: only with a GPU, after profile's CUTE_DSL_ARCH default.
    from cutlass.cutlass_dsl import CuTeDSL

    for compiler, target in (
        ("CuTeDSL", CuTeDSL._get_dsl().envar.arch),
        ("Warpdrive", warpdrive.gpu_arch),
    ):
        if target != archs[0]:
            raise ValueError(
                f"{compiler} compiles for {target}, but the visible GPUs are {archs[0]}"
            )


def checked_compile_tvm_ffi(*args, **kwargs):
    """Warpdrive's ``compile_tvm_ffi`` after ``check_compile_target``: every Qwen4 kernel
    compiles through it, so no stage compiles cold for another architecture than its GPU's. A
    warm ``jit_cache`` entry skips the compile and so the check."""
    check_compile_target()
    return warpdrive_cache.compile_tvm_ffi(*args, **kwargs)

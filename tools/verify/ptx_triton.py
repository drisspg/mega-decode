"""Bind the decoders' handwritten Triton launches without initializing the CUDA driver.

Triton compiles on first launch, outside kernels(). Intercept that boundary on meta inputs,
keeping the real specialization rules, constexpr arguments and launch options. A driver's
current GPU is not the compile target here: pass GPUTarget to both the binder and compiler.
"""

import hashlib
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, make_backend
from triton.runtime.jit import JITFunction, create_function_from_signature

from mega_decode.glimmer import dflash, heads, modelopt, packing
from mega_decode.glimmer import ref as glimmer_ref
from mega_decode.qwen4 import mtp_kernel


@dataclass
class TritonBuild:
    name: str
    source: ASTSource
    target: GPUTarget
    options: dict

    def ptx(self) -> bytes:
        kernel = triton.compile(self.source, target=self.target, options=self.options)
        return kernel.asm["ptx"].encode()


def pointer(arg):
    """Meta pointers are always zero; preserve even the alignment of a one-token slice."""
    if isinstance(arg, tuple):
        return tuple(map(pointer, arg))
    if isinstance(arg, torch.Tensor):
        return torch.empty(16, dtype=arg.dtype, device="cpu")[arg.storage_offset() % 16 :]
    return arg


def capture(arch: str, invoke: Callable, *args) -> list[TritonBuild]:
    target = GPUTarget("cuda", int(arch.removeprefix("sm_").removesuffix("a")), 32)
    backend = make_backend(target)
    builds = []

    def record(fn, *inputs, grid, warmup, **kwargs):
        bind = create_function_from_signature(fn.signature, fn.params, backend)
        options, signature, constants, attrs = fn._pack_args(
            backend, kwargs, *bind(*map(pointer, inputs), **kwargs)
        )
        # Exclude source, file paths and JIT cache keys: editing the kernel must leave
        # the identity of a given launch signature unchanged.
        key = repr((signature, constants, attrs, sorted(kwargs.items())))
        suffix = hashlib.sha256(key.encode()).hexdigest()[:16]
        source = ASTSource(fn, signature, constants, attrs)
        builds.append(TritonBuild(f"triton{fn.__name__}_{suffix}", source, target, vars(options)))

    with patch.object(JITFunction, "run", record), patch.object(torch.cuda, "device", nullcontext):
        invoke(*args)
    return builds


def mtp_launches(draft: mtp_kernel.MTPMegakernel, tokens: int) -> None:
    c = draft.context.weights.decoder.config
    positions = draft.drafts.new_empty(tokens)
    draft.repair(draft.hidden.new_empty((tokens, c.hc_size)), positions)
    if tokens == 2 and hasattr(draft.context.cache, "slot"):
        # DecodeBatch repairs two slots separately; only the first position pair is aligned.
        pairs = positions.new_empty((2, tokens), dtype=torch.int32)
        features = draft.hidden.new_empty((2, tokens, c.hc_size))
        for rows, pos in zip(features, pairs, strict=True):
            draft.repair(rows, pos)
    for i in (0, 1):
        row = positions[i : i + 1]
        draft.inputs(draft.hidden, row)
        # Full vocabulary, ids_comb-96 shortlist and a single-tile custom shortlist.
        for n in (c.vocab_size, 98304, 512):
            ids = None if n == c.vocab_size else positions.new_empty(n)
            winners = positions.new_empty(triton.cdiv(n, mtp_kernel.ARGMAX_TILE))
            mtp_kernel.draft_argmax(draft.logits[:n], ids, winners, row)


def glimmer_launches(draft: dflash.DFlash, weights: glimmer_ref.Weights, tokens: int) -> None:
    c = weights.config
    h, v = c.hidden_size, c.vocab_size
    x = weights.embed.new_empty((tokens, h))
    draft.kv(x, draft.offsets[:tokens].long())
    if tokens != 16:
        return
    heads.rms_norm(x, c.rms_norm_eps)
    heads.rms_norm(x, c.rms_norm_eps, weights.norm)
    heads.rms_norm(x[1:], draft.model.config.rms_norm_eps, draft.model.norm.weight)
    heads.softcap(x.new_empty((tokens, v)), c.output_multiplier, c.final_logit_softcapping)
    shapes = {(n, k) for _, n, k in glimmer_ref._projections(c).values()}
    for n, k in sorted(shapes):
        # unpack_projection's meta path is a transpose. Bind the CUDA path directly.
        panels = x.new_empty(packing.packed_shape(n, k))
        packing._unpack[(n * k // (32 * 64),)](panels, x.new_empty((k, n)), n)
    for n, k in sorted(shapes | {(v, h)}):
        projection = modelopt.NVFP4(
            x.new_empty((n, k // 2), dtype=torch.uint8),
            x.new_empty((n, k // 16), dtype=torch.float8_e4m3fn),
            x.new_empty((), dtype=torch.float32),
        )
        # M specializes on one and alignment; prefill also changes the tile shape.
        for m in (1, 15, 16, 63, 64):
            projection.linear(x.new_empty((m, k)))

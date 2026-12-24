"""Token-batched Qwen4 prompt processing, shared by all decode backends."""

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from functools import cache, partial

import torch
import torch.nn.functional as F
from attn_gym.warpdrive.cache.target import CompileTarget, compile_target_scope, get_compile_target

from mega_decode.megakernel import vision
from mega_decode.megakernel.device import hardware
from mega_decode.qwen4 import dflash, fast, prefill_attention, prefill_gdn, prefill_moe, ref
from mega_decode.qwen4 import vision as qwen_vision

# Bound the routed activations (eight rows per token) independently of the KV capacity.
CHUNK = 16384

ple_values = fast.compile_rows(ref.ple_values)


def ple(config, w, cache, slot, h, positions, start):
    # Keep ring bounds and the start-0 convolution outside Dynamo's shape guards.
    gated, normed = ple_values(config, w, cache.tokens, h, positions)
    conv = ref.causal_conv(
        cache.ple_conv[slot], normed, w.conv, positions, start,
        state=config.ple_state, dilation=config.ngram_size,
    )  # fmt: skip
    return gated + conv


@fast.compile_rows
def hyper_connection(config, hc, h):
    # Every layer mixer has injection weights. Compute both projections in one aligned GEMM
    # rather than streaming the same wide normalized activation twice.
    normed = ref.rms_norm(h, hc.norm, config.rms_eps, group=config.hidden_size)
    w = torch.cat((hc.down, hc.inject))
    both = F.linear(normed, F.pad(w, (0, 0, 0, -w.shape[0] % 16)))
    down, injection = both[:, : w.shape[0]].split((hc.down.shape[0], config.hc_count), dim=-1)
    return ref.mix_streams(config, hc, normed, down, injection)


KERNELS = ref.Kernels(
    moe=fast.compile_rows(fast.grouped_moe),
    ple=ple,
    hyper_connection=hyper_connection,
    inject=fast.compile_rows(ref.inject),
    linear_attention=prefill_gdn.linear_attention,
    indexed_attention=prefill_attention.indexed_attention,
)


SPARK_KERNELS = replace(
    KERNELS, moe=partial(fast.grouped_moe, grouped_mm=prefill_moe.grouped_mm), ple=ref.ple
)
SPARK_CHUNK = 8192


@cache
def gdn_target(gpu_arch: str, *, device_type: str) -> CompileTarget:
    """Only Attention Gym's GDN prefill still uses CuTeDSL's process default.

    Check once at startup, including for direct prefill callers that skip the CLI.
    Replace this check when causal_conv1d and chunk_gdn expose a compile target.
    """
    from cutlass.cutlass_dsl import CuTeDSL

    target = CuTeDSL._get_dsl().envar.arch
    if target != gpu_arch:
        raise ValueError(
            f"Qwen4 GDN prefill targets {target}, but the selected GPU is {gpu_arch}; "
            f"set CUTE_DSL_ARCH={gpu_arch} before importing CuTeDSL"
        )
    # Key Attention Gym's binaries by their actual target, not Warpdrive's first current GPU.
    return CompileTarget(device_type, configured_arch=gpu_arch)


def compile_scope(weights: ref.Qwen4Weights, kernels: ref.Kernels):
    # Warpdrive keys all kernels in this scope by target, including the routed experts.
    if weights.config.linear_layers and kernels.linear_attention is prefill_gdn.linear_attention:
        device = weights.embed.device
        target = gdn_target(hardware(device).gpu_arch, device_type=device.type)
        # Keep the parallel precompiler's cache key when it already targets this GPU.
        if get_compile_target().gpu_arch != target.gpu_arch:
            return compile_target_scope(target)
    return nullcontext()


def image_positions(images: vision.Images, ids: list[int], start: int, mrope: torch.Tensor):
    """Merged image patches occupy H*W cache rows but only max(H,W) rotary positions.
    Charge the compression at the final patch so a split image keeps the same origin.
    """
    step = qwen_vision.PATCH * qwen_vision.MERGE
    axes = torch.empty(len(ids), 3, dtype=torch.int32, device="cpu")
    delta = cursor = 0
    for rows, image, first in images.locate(ids):
        h, w = (n // step for n in image.shape[-2:])
        base = start + delta
        axes[cursor : rows.start] = torch.arange(base + cursor, base + rows.start, device="cpu")[
            :, None
        ]
        origin = base + rows.start - first
        stop = first + rows.stop - rows.start
        patches = torch.arange(first, stop, device="cpu")
        axes[rows, 0] = origin
        axes[rows, 1] = origin + patches // w
        axes[rows, 2] = origin + patches % w
        if stop == image.tokens:
            delta += max(h, w) - image.tokens
        cursor = rows.stop
    axes[cursor:] = torch.arange(start + delta + cursor, start + delta + len(ids), device="cpu")[
        :, None
    ]
    return axes.to(mrope.device) + mrope[0], delta


def commit_positions(mrope: torch.Tensor, axes: torch.Tensor, delta: int, start: int, group: int):
    # The next chunk or a decode graph can finish a QSA group begun in this image.
    first = (start + len(axes) - 1) // group * group
    if first >= start:
        mrope[2:] = axes[first - start]
    else:
        mrope[2:] = torch.where(mrope[1] == first, mrope[2:], first + mrope[0])
    mrope[1] = first
    mrope[0].add_(delta)


@torch.no_grad()
def prefill_prompt(
    weights: ref.Qwen4Weights,
    cache: ref.Qwen4Cache,
    ids: list[int],
    start: int,
    commit: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
    *,
    kernels: ref.Kernels = KERNELS,
    chunk_size: int | None = None,
    taps: tuple[int, ...] = (),
) -> torch.Tensor:
    """Feed the uncached suffix and score its last row, with batched bf16 rounding on all
    backends. The prefix through ``start - 1`` must be live (or ``start == 0``). Each chunk
    stores only its tip GDN state: decode can discard a replay and resume at that tip, not
    rewind to arbitrary rows inside a prefilled chunk. MTP needs every row's final HC
    streams. DFlash2 needs taps only for the suffix still in its ring at the next proposal.
    """
    end = start + len(ids)
    if not 0 <= start < end <= cache.max_len:
        raise ValueError(
            f"empty or out-of-bounds prefill [{start}, {end}) for capacity {cache.max_len}"
        )
    if start == 0:
        cache.mrope.zero_()
    images = None
    vocabulary = ids
    if vision.has_images(ids):
        images = weights.images
        if images is None:
            raise ValueError("this Qwen4 checkpoint cannot embed images")
        # PLE n-grams and MTP still consume actual vocabulary IDs, not image row handles.
        vocabulary = vision.vocabulary_ids(ids, qwen_vision.IMAGE_TOKEN_ID)
    offset = start
    keep_from = end - dflash.CAPACITY if taps else start
    with compile_scope(weights, kernels):
        tokens = torch.tensor(vocabulary, device=weights.embed.device)
        for chunk in tokens.split(CHUNK if chunk_size is None else chunk_size):
            end = start + chunk.numel()
            rows = torch.arange(start, end, device=tokens.device)
            keep = end - max(start, keep_from)
            capture = ref.HCTaps(weights, keep, taps) if taps and keep > 0 else None
            embeddings = axes = None
            if images is not None:
                part = ids[start - offset : end - offset]
                if vision.has_images(part):
                    embeddings = images.scatter(part, F.embedding(chunk, weights.embed))
                    axes, delta = image_positions(images, part, start, cache.mrope)
            h = ref.hidden_states(
                weights,
                chunk,
                rows,
                start,
                cache,
                kernels,
                capture,
                embeddings=embeddings,
                axes=axes,
            )
            if axes is not None:
                commit_positions(cache.mrope, axes, delta, start, weights.config.index_group)
            if commit is not None and keep > 0:
                commit(h if capture is None else capture.values, rows[-keep:])
            start = end
    return ref.project_logits(weights, h[-1:])[0]

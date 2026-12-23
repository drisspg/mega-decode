"""Compile calls of tiny, checkpoint-free decoders at production tile widths.

The HF parity fixtures have deliberately small heads that the decode kernels reject. Use the
kernel tests' weight builders instead, with meta storage even for a full vocabulary. No kernel
runs: the compilers get CuTe fake tensors or bound Triton signatures.
"""

from collections.abc import Iterator
from dataclasses import fields, is_dataclass, replace
from inspect import signature
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from attn_gym.warpdrive.cache import canonical_key
from attn_gym.warpdrive.scheduling import WorkStream

from mega_decode.glimmer import chat as glimmer_chat
from mega_decode.glimmer import dflash, head_sm100, layer, modelopt, packing, runner
from mega_decode.glimmer import ref as glimmer_ref
from mega_decode.glimmer.head_sm100 import VocabHead
from mega_decode.inkling import chat as inkling_chat
from mega_decode.inkling import dspark, megakernel
from mega_decode.inkling import ref as inkling_ref
from mega_decode.inkling.draft import DSparkMegakernel
from mega_decode.inkling.head_kernel import InklingHeadKernel
from mega_decode.inkling.spec import BLOCK_TOKENS
from mega_decode.megakernel.constants import MMA_N, STRICT_CHECKS
from mega_decode.megakernel.formats import BF16, MXFP8, NVFP4
from mega_decode.qwen4 import chat as qwen4_chat
from mega_decode.qwen4 import geometry, mtp, ple_kernel, visit_kernel
from mega_decode.qwen4 import ref as qwen4_ref
from mega_decode.qwen4.runner import KERNEL_STAGES
from mega_decode.qwen4.tma_block_common import compile_tma_block
from tests.qwen4_tiny import fp8_layer
from tests.test_inkling_megakernel_visit import random_core_layer

from .ptx_triton import TritonBuild, capture, glimmer_launches, mtp_launches

META = torch.device("meta")


def bf16(*shape: int) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.bfloat16, device=META)


def inkling(arch: str) -> Iterator[tuple]:
    c = inkling_ref.InklingConfig()
    h = c.hidden_size
    sliding, full = (random_core_layer(c, i, 0, device="cpu") for i in (1, c.full_layers[0]))
    layers = tuple(full if c.is_full(i) else sliding for i in range(c.num_layers))
    weights = inkling_ref.InklingWeights(
        bf16(c.vocab_size, h),
        bf16(h),
        bf16(h),
        bf16(h),
        bf16(c.vocab_size, h),
        bf16(c.loop_layers, 4, h),
        layers,
        c,
    )
    cache = inkling_ref.InklingCache.empty(c, 1024, device=META)
    draft = dspark.random_weights(dspark.DSparkConfig(), c.vocab_size, c.vocab_size, device=META)
    props = torch.cuda.get_device_properties(META)
    with (
        patch.object(inkling_chat, "load_dspark_weights", return_value=draft),
        # The test builder constructs BF16-exact gate and router weights. Their equality
        # check would read data from a meta tensor.
        patch.object(megakernel, "bf16_exact", lambda t, name: t.bfloat16()),
    ):
        for tokens in (1, *BLOCK_TOKENS):
            if arch == "sm_121a" and tokens == 8:  # exceeds GB10's shared memory
                continue
            if tokens == 1:
                backend = inkling_chat.Megakernel(weights, cache, Path())
                runners = backend.decoder.token_runners
            else:
                backend = inkling_chat.MegakernelSpec(weights, cache, Path(), tokens)
                backend.parallel_prefill = True
                if tokens == 2:
                    fn, backbone, target = backend.drafter.kernels()[1]
                    if hasattr(backbone, "blocks"):  # Older --revision snapshots only run solo.
                        yield fn, backbone.with_settings(blocks=2), target
                runners = backend.target.decoder.block_runners
                msg = megakernel.InklingMsgMegakernel(c, runners.gates)
                yield megakernel.compile_msg_kernel, msg.launch.op, arch
                if arch != "sm_121a":
                    # The draft head compiles a different number of vocabulary slots per CTA.
                    for count in (132, 148, 152):
                        with patch.object(props, "multi_processor_count", count):
                            yield from DSparkMegakernel(draft, cache.max_len, tokens - 1).kernels()
            yield from backend.kernels()
            # The declared-precision head shares its symbol name with the BF16 head.
            op = runners.head.launch.op.with_settings(fp32_lm_head=True)
            yield megakernel.compile_head_kernel, op, arch, op.final_norm
            for fmt, full, messages in product((NVFP4, MXFP8), (False, True), (False, True)):
                # Both the dequantized and the packed checkpoints quantize activations.
                for storage, native in ((BF16, False), (fmt, False), (fmt, True)):
                    if native and (tokens == 1 or arch == "sm_121a"):
                        continue
                    op = megakernel.visit_kernel_for(
                        c,
                        full,
                        messages,
                        storage,
                        fmt,
                        tokens,
                        smem_bytes=props.shared_memory_per_block_optin,
                        tcgen05=native,
                        max_ctas=props.multi_processor_count,
                    )
                    yield megakernel.compile_visit_kernel, op, arch

        # Older --revision snapshots predate independent histories.
        if hasattr(cache, "slots"):
            # Older GB10 schedules need a complete second input stream in SMEM.
            compact = hasattr(megakernel.InklingMultiVisitKernel, "compact")
            limit = 4 if arch == "sm_121a" and not compact else 8
            for width in (2, 3, 4):
                for steps in (1, 2, 4):
                    if width * steps > limit:
                        continue
                    decoder = megakernel.InklingDecoder(
                        weights, None if steps == 1 else steps, sequences=width
                    )
                    yield from decoder.kernels(block=steps > 1)
                    for i, messages in product(range(c.num_layers), (False, True)):
                        if messages and not c.is_loop(i):
                            continue
                        fmt = NVFP4 if i < 20 else MXFP8
                        op = megakernel.visit_kernel_for(
                            c,
                            c.is_full(i),
                            messages,
                            fmt,
                            fmt,
                            width * steps,
                            smem_bytes=props.shared_memory_per_block_optin,
                            tcgen05=arch != "sm_121a",
                            max_ctas=props.multi_processor_count,
                            sequences=width,
                        )
                        yield megakernel.compile_visit_kernel, op, arch


def to_meta(value):
    """Move the remaining small CPU fields (PLE offsets, GDN decay) beside the matrices."""
    if isinstance(value, torch.Tensor):
        return value.to(META)
    if is_dataclass(value):
        return replace(value, **{f.name: to_meta(getattr(value, f.name)) for f in fields(value)})
    if isinstance(value, tuple):
        return tuple(map(to_meta, value))
    return value


def qwen4_dflash(arch: str) -> Iterator[tuple]:
    """The released assistant's launches; its selectors are Glimmer's."""
    try:
        from mega_decode.megakernel import topk
        from mega_decode.qwen4 import dflash, dflash_kernel
    except ImportError:  # Before the fused assistant.
        return
    layers = 5
    denoise = dflash_kernel.DenoiseKernel.get_or_build(layers, dflash.EPS, **STRICT_CHECKS)
    yield dflash_kernel.compile_denoise, denoise, arch
    commit = dflash_kernel.CommitKernel.get_or_build(layers, dflash.EPS, **STRICT_CHECKS)
    yield dflash_kernel.compile_commit, commit, arch
    yield topk.compile_dense_topk, topk.DenseTopK.get_or_build(**STRICT_CHECKS), arch


def qwen4(arch: str, triton: bool) -> Iterator[tuple | TritonBuild]:
    sm100 = arch in ("sm_100a", "sm_103a")
    c = qwen4_ref.Qwen4Config(layer_types=(qwen4_ref.LINEAR, qwen4_ref.INDEXED), ple_layers=(0,))
    length = 524288 if sm100 else 32768
    cache = qwen4_ref.Qwen4Cache.empty(c, length, device=META)
    dense = to_meta(qwen4_ref.random_weights(c, device="cpu"))
    packed = replace(dense, layers=tuple(map(fp8_layer, dense.layers)))
    indexed = replace(c, layer_types=(qwen4_ref.INDEXED,), ple_layers=())
    h = c.hidden_size
    with (
        patch.object(geometry, "runs_on", return_value=True),
        patch.object(geometry, "streams_fp8", return_value=sm100),
    ):
        for weights in (dense, packed):
            if not sm100 and hasattr(qwen4_chat.prefill, "prefill_moe"):
                # The prefill module is absent on older --revision baselines.
                module = qwen4_chat.prefill.prefill_moe
                moe = weights.layers[0].moe
                if hasattr(module, "kernels"):
                    yield from module.kernels(moe, arch)
                else:  # Before the startup inventory.
                    for matrix in (moe.gate_up, moe.down):
                        fp8 = moe.gate_up_scale is not None
                        for tall in (False, True) if fp8 else (False,):
                            op = module.ExpertMM.get_or_build(*matrix.shape, fp8, tall)
                            yield module.compile_expert_mm, op, arch
            yield from qwen4_chat.Megakernel(weights, cache).kernels()
            if sm100:
                yield from qwen4_chat.Megakernel(weights, cache, layer_mode="visit").kernels()
            if hasattr(cache, "slot"):
                from mega_decode.qwen4.block import BlockTarget

                # DFlash-2 on B200-class GPUs can fill the tile with a single history.
                if sm100 and 8 in getattr(geometry, "SOLO_BLOCK_ROWS", ()):
                    yield from BlockTarget(weights, cache, 8).kernels()
                for width in (2, 3, 4):
                    slots = qwen4_ref.Qwen4Cache.empty(c, length, device=META, sequences=width)
                    # Older revisions only supported one verification block across two slots.
                    limit = getattr(geometry, "MAX_BLOCK_ROWS", geometry.MAX_VERIFY_TOKENS)
                    for rows in range(width, min(2 * width, limit) + 1, width):
                        yield from BlockTarget(weights, slots, rows).kernels()
            decoder = replace(weights, config=indexed, layers=(weights.layers[-1],))
            draft = mtp.MTPWeights(decoder, bf16(h), bf16(c.hc_size), bf16(h, h), bf16(h, h))
            for tokens in range(2, geometry.MAX_VERIFY_TOKENS + 1):
                backend = qwen4_chat.MegakernelSpec(weights, cache, draft, tokens)
                if triton:
                    yield from capture(arch, mtp_launches, backend.drafter, tokens)
                for call in backend.kernels():
                    yield call
                    if call[0] is compile_tma_block:
                        # Standalone halves own private epochs. Before explicit GPU
                        # targeting, compile_tma_block(op, leased=False) needed only the op.
                        yield (*call[:-1], False) if len(call) == 4 else call[:2]
        if sm100:
            yield from qwen4_chat.Megakernel(dense, cache, layer_mode="staged").kernels()
            yield from qwen4_dflash(arch)
        else:
            # GB10's runner only admits halves. Exercise the portable components directly.
            for name, stage in KERNEL_STAGES.items():
                kwargs = {"max_len": length} if name == "AttnFront" else {}
                yield from stage(c, device=META, **kwargs).kernels()
            for linear in (True, False):
                yield from visit_kernel.Visit(
                    c, linear=linear, max_len=length, device=META
                ).kernels()


# Recipes whose target kernels are built on an NVFP4 KV cache: Meta's Glimmer 1.5 NVFP4
# package, the one ``glimmer.chat.kv_format`` admits, then a mixed FP8/W4 recipe of the
# kernel tests, whose checkpoints chat rejects for --kv-cache nvfp4.
GLIMMER_KV_RECIPES = ("44444555", "22222444")

# Q, K, V, attention gate, O, MLP gate, up, down; 1=BF16, 2=FP8, 4=W4A16, 5=W4A4.
# Meta Glimmer 1.5 NVFP4, followed by legacy mixed-precision and custom test recipes.
GLIMMER_RECIPES = (
    "44444555",
    "22222444",
    "44442444",
    "44444444",
    "11112222",
    "22222442",
    "22222222",
    "11112442",
    "22224444",
    "41112224",
    "41112222",
    "11111444",
)


def glimmer_assistant(*, quantized: bool) -> "dflash.DFlash2Weights":
    # Other families can still compile --revision snapshots that predate DFlash-2.
    from tests.test_glimmer_dflash import make_dflash2_state

    config = dflash.DFlash2Config()
    state = make_dflash2_state(config, device=META, quantized=quantized)
    return dflash.dflash2_weights_from_state_dict(config, state, quantized=quantized)


def glimmer(arch: str, triton: bool) -> Iterator[tuple | TritonBuild]:
    try:
        from mega_decode.megakernel.draft_selector import DraftSelector
    except ModuleNotFoundError:  # Older --revision trees keep the selector with Glimmer.
        from mega_decode.glimmer.draft_selector import DraftSelector

    c = glimmer_ref.MuseGlimmerTextConfig()
    assistant = glimmer_assistant(quantized=False)
    with torch.device(META):
        h, v = c.hidden_size, c.vocab_size
        head = modelopt.NVFP4(
            torch.empty(v, h // 2, dtype=torch.uint8),
            torch.empty(v, h // 16, dtype=torch.float8_e4m3fn),
            torch.ones(()),
        )
    cache = glimmer_ref.Cache.empty(c, 64, device=META)
    norm = bf16(h)
    with (
        patch.object(dflash.DFlash2Config, "from_pretrained", return_value=assistant.config),
        patch.object(dflash, "load_dflash2_weights", return_value=assistant),
        # The GPU builds this table with the same softcap captured by glimmer_launches.
        patch.object(
            head_sm100,
            "greedy_keys",
            return_value=torch.empty(65536, device=META, dtype=torch.int32),
        ),
    ):
        for tokens in range(1, glimmer_chat.BLOCK + 1):
            packed = layer.b200_block(c, tokens, META)
            matrices = {
                field: bf16(*packing.packed_shape(n, k)) if packed else bf16(n, k)
                for field, n, k in glimmer_ref._projections(c).values()
            }
            block = glimmer_ref.Layer(norm, norm, norm, norm, **matrices)
            weights = glimmer_ref.Weights(
                c, bf16(v, h), head, (block,) * c.num_hidden_layers, norm
            )
            if tokens == 1:
                # The reductions also assemble on GB10. Older --revision trees used Inductor.
                if hasattr(head_sm100, "GreedyHead"):
                    dense = replace(weights, lm_head=weights.embed)
                    yield from head_sm100.GreedyHead(dense, None).kernels()
                if hasattr(runner, "BlockIO"):
                    for embed, draft in product((weights.embed, head), (False, True)):
                        yield from runner.BlockIO(
                            embed, norm, c.rms_norm_eps, draft=draft
                        ).kernels()
                calls = runner.Target(weights, cache).kernels()
                yield from glimmer_prefill(weights, assistant, arch)
                yield from glimmer_batch(weights, assistant)
                yield from glimmer_drafts(assistant)
                if not layer.b200_block(c, glimmer_chat.BLOCK, META):
                    # GB10 assembles the selector, which DFlash dispatches on B200-class GPUs only.
                    yield from DraftSelector(assistant.candidate_selector).kernels()
            else:
                draft = dflash.DFlash(Path(), weights, 64, tokens)
                if triton and tokens == assistant.config.block_size:
                    yield from capture(arch, glimmer_launches, draft, weights)
                target = runner.Target(weights, cache, tokens, draft.taps)
                calls = target.kernels() + draft.kernels()
                if tokens == 16 and hasattr(runner, "GlimmerTreeStep"):
                    # Solo tree verification uses the ordinary BF16 KV layout,
                    # not the batch attention kernel.
                    yield DraftSelector(assistant.candidate_selector).tree_kernel()
                    for model in (assistant, glimmer_assistant(quantized=True)):
                        yield from runner.CommitKV(model, draft.cache, 16, target=cache).kernels()
                    if not packed:
                        long_cache = glimmer_ref.Cache.empty(c, 16384, device=META)
                        stack = layer.Layers(c, weights.layers, long_cache, tokens, tree=True)
                        for fn, tree, gpu_arch in stack.kernels():
                            yield fn, tree, gpu_arch
                            yield fn, tree.with_settings(packing=layer.META_RECIPE), gpu_arch
                    else:
                        for fn, op, gpu_arch in target.layers.kernels():
                            for variant in (op, layer._mixed_target(c, layer.META_RECIPE)):
                                tree = variant.with_settings(tree=True)
                                for grid in (tree, tree.compact()):
                                    yield fn, grid, gpu_arch
                                    yield fn, grid.with_settings(full=True), gpu_arch
            if packed:
                yield from DraftSelector(assistant.candidate_selector).kernels()
                # Older --revision snapshots have only a solo fixed-grid target.
                if "batch" in signature(layer._mixed_target).parameters:
                    meta = layer.META_RECIPE
                    recipes = (((), BF16), (meta, BF16), (meta, NVFP4))
                    for slots, full, (factors, kv) in product(range(1, 5), (False, True), recipes):
                        op = layer._mixed_target(c, factors, full, kv=kv, batch=slots)
                        yield layer.compile_layer, op, arch
                        yield layer.compile_layer, op.compact(), arch
                props = torch.cuda.get_device_properties(META)
                for count in (148, 152):
                    with patch.object(props, "multi_processor_count", count):
                        # The draft adds per-CTA top-16 to the target's logits and argmax modes.
                        yield from VocabHead(head).kernels()
                        if "slots" in signature(VocabHead).parameters:
                            for slots in (2, 3, 4):
                                yield from VocabHead(head, c, slots=slots).kernels()
                # Below 148 SMs DFlash uses the portable context projection and the portable
                # noise layers even at 16 rows.
                with patch.object(props, "multi_processor_count", 132):
                    yield from dflash.DFlash(Path(), weights, 64, tokens).kernels()
                    yield from glimmer_drafts(assistant)
            for call in calls:
                yield call
                if call[0] is not layer.compile_layer or call[1].draft:
                    continue
                fn, op, gpu_arch = call
                if packed:
                    yield fn, op.compact(), gpu_arch
                    for grid in (op, op.compact()):
                        yield fn, grid.with_settings(kv=NVFP4), gpu_arch
                        yield fn, grid.with_settings(full=True), gpu_arch
                else:
                    yield fn, op.with_settings(kv=NVFP4), gpu_arch
                    if arch == "sm_121a" and tokens == 16:
                        # Older --revision trees split only on a flag for 48 CTAs.
                        grid = (
                            {"split_ctas": 48}
                            if hasattr(op, "split_ctas")
                            else {"spark_split": True}
                        )
                        for recipe in ("", *GLIMMER_RECIPES):
                            split = op.with_settings(packing=tuple(map(int, recipe)), **grid)
                            yield fn, split, gpu_arch
                            if recipe in GLIMMER_KV_RECIPES:
                                yield fn, split.with_settings(kv=NVFP4), gpu_arch
                for recipe in GLIMMER_RECIPES:
                    factors = tuple(map(int, recipe))
                    stores = (BF16, NVFP4) if recipe in GLIMMER_KV_RECIPES else (BF16,)
                    for kv in stores:
                        if packed:
                            for full in (False, True):
                                mixed = layer._mixed_target(c, factors, full, kv=kv)
                                yield fn, mixed.compact(), gpu_arch
                                yield fn, mixed, gpu_arch
                        else:
                            yield fn, op.with_settings(packing=factors, kv=kv), gpu_arch


def glimmer_prefill(weights, assistant, arch: str) -> Iterator[tuple]:
    from mega_decode.glimmer import prefill, prefill_gemm, prefill_kv, prefill_rows
    from tests.test_glimmer_layer import _nvfp4_matrix

    # Probe rows independently of the runtime hardware and shape checks.
    for quantized in (False, True):
        embedding = prefill_rows.Embedding.get_or_build(quantized, **STRICT_CHECKS)
        yield from prefill_rows.kernels(arch, embedding=embedding, draft=True)
    yield from prefill_kv.kernels(arch, draft=True, packed=True)

    # Compare across the split of host projection binding from the GEMM kernels.
    host = getattr(prefill, "prefill_projections", prefill_gemm)

    fields = glimmer_ref._projections(weights.config).values()
    quant = {
        field: _nvfp4_matrix(
            n, k, device=META, input_scale=0.01 if field.endswith("_proj") else None
        )
        for field, n, k in fields
    }
    packed = {field: bf16(*packing.packed_shape(n, k)) for field, n, k in fields}
    for matrices, draft in (
        (quant, glimmer_assistant(quantized=True)),
        (packed, assistant),
        ({}, None),  # Unpacked target when decoding fewer than 16 rows.
    ):
        target = replace(weights, layers=(replace(weights.layers[0], **matrices),))
        # The synthetic planes have nonnegative scales and equal gate/up input
        # scales. Don't read their meta storage.
        with patch.object(host, "_native_scales", lambda ws: dict.fromkeys(ws, 0.01)):
            binding = prefill.bind(target, draft)
        if binding.encoder is not None:
            yield prefill_gemm.compile_activations, binding.encoder, arch
            if getattr(binding, "spark", None) is not None:
                yield from binding.spark.kernels()
        projections = binding.projections
        if projections is None:
            continue
        yield from projections.kernels()
        if projections.groups:
            # Mixed layers bind single-width groups even at the same shapes.
            with patch.object(host, "_native_scales", return_value=projections.native_scales):
                singles = host.Projections(list(projections.args), projections.live)
            yield from singles.kernels()
        if projections.native_scales:
            # Signed scales still require BF16 products at these sizes.
            with patch.object(host, "_native_scales", return_value={}):
                fallback = host.Projections(list(projections.args), projections.live)
            yield from fallback.kernels()


def glimmer_drafts(assistant) -> Iterator[tuple]:
    """The noise layers of the BF16 and the W4A16 assistant, for one block and for one to four
    slots: the fixed grids on a B200-class GPU, else the portable schedule."""
    for model in (assistant, glimmer_assistant(quantized=True)):
        for slots in (None, 1, 2, 3, 4):
            cache = glimmer_ref.Cache.empty(model.config, 64, device=META, sequences=slots)
            for fn, op, arch in layer.DraftLayers(model, cache).kernels():
                yield fn, op, arch
                # Meta tensors cannot test the checkpoint's exponent range.
                if getattr(op, "stream_draft", False):
                    yield fn, op.with_settings(packed_draft=True), arch


def glimmer_batch(weights, assistant):
    from mega_decode.glimmer.commit_kv import CommitKV
    from mega_decode.glimmer.mlp import CommitContext

    c = weights.config
    draft = assistant.config
    capacity = layer.row_capacity(torch.cuda.get_device_properties(META).multi_processor_count)
    # One target row per slot spans every static MMA group count: the number
    # of slots and the rows within a slot are dynamic in this ABI.
    for rows in range(1, capacity + 1, MMA_N):
        target_cache = glimmer_ref.Cache.empty(c, 64, device=META, sequences=rows)
        target = layer.Layers(c, weights.layers, target_cache, rows)
        for fn, op, gpu_arch in target.kernels():
            yield fn, op, gpu_arch
            yield fn, op.with_settings(kv=NVFP4), gpu_arch
            for recipe in GLIMMER_RECIPES:
                factors = tuple(map(int, recipe))
                yield fn, op.with_settings(packing=factors), gpu_arch
                if recipe == GLIMMER_KV_RECIPES[0]:
                    yield fn, op.with_settings(packing=factors, kv=NVFP4), gpu_arch

    for model in (assistant, glimmer_assistant(quantized=True)):
        # Both commits specialize on the rows of a batch: the context on its MMA groups, KV
        # on how a B200-class grid splits the heads of a short one.
        for width in range(1, capacity // draft.block_size + 1):
            cache = glimmer_ref.Cache.empty(draft, 64, device=META, sequences=width)
            for steps in range(2, draft.block_size + 1):
                yield from CommitKV(model, cache, steps).kernels()
                yield from CommitContext(model, steps, sequences=width).kernels()


def identity(call: tuple) -> str:
    fn, op, *args = call
    if isinstance(op, str):  # Inkling parallel prefill: format and/or target only
        return fn.__name__ if op.startswith("sm_") else f"{fn.__name__}_{op}"
    if op.checked:
        raise ValueError(f"checked=True embeds source locations: {fn.__name__}")
    if isinstance(op, ple_kernel.NgramGather):
        return "qwen4_ngram_gather_fp8" if op.fp8 else "qwen4_ngram_gather"
    if isinstance(op, ple_kernel.PleResidual):
        return "qwen4_ple_residual"
    name = op.get_name()
    if isinstance(op, InklingHeadKernel) and op.fp32_lm_head:
        return name + "_fp32"
    if fn is compile_tma_block and args and args[-1]:
        return name + "_leased"
    return name


def kernels(
    arch: str, families: list[str], *, triton: bool = True
) -> dict[str, tuple | TritonBuild]:
    major, minor, sms, smem = {
        "sm_100a": (10, 0, 152, 232448),
        "sm_103a": (10, 3, 148, 232448),
        "sm_121a": (12, 1, 48, 101376),
    }[arch]
    props = SimpleNamespace(
        major=major,
        minor=minor,
        multi_processor_count=sms,
        shared_memory_per_block_optin=smem,
    )
    builders = {
        "inkling": inkling(arch),
        "qwen4": qwen4(arch, triton),
        "glimmer": glimmer(arch, triton),
    }
    calls = {}
    # torch.device contexts cache the factories they cover on first use. Fill that cache before
    # rand and randn are replaced, or later contexts in this process miss the real ones.
    with torch.device(META):
        torch.empty(0)
    with (
        patch.object(torch.cuda, "get_device_capability", return_value=(major, minor)),
        patch.object(torch.cuda, "get_device_properties", return_value=props),
        patch.object(
            WorkStream, "launch_args", lambda self, device: (None, props.multi_processor_count)
        ),
        patch.object(
            torch,
            "randn",
            lambda *shape, **opts: torch.empty(*shape, device=META, dtype=opts.get("dtype")),
        ),
        patch.object(torch, "rand", lambda *shape, **opts: torch.empty(*shape, device=META)),
    ):
        for family in families:
            for call in builders[family]:
                if isinstance(call, TritonBuild):
                    calls[f"{arch}/{family}/{call.name}"] = call
                    continue
                key = f"{arch}/{family}/{identity(call)}"
                # Different specializations can share a symbol; don't silently drop one.
                other = calls.setdefault(key, call)
                if other != call and (
                    other[0] != call[0] or canonical_key(other[1:]) != canonical_key(call[1:])
                ):
                    raise ValueError(f"distinct compile calls named {key}: {other} vs {call}")
    return calls

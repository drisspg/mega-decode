"""Placement on a GPU other than the current one, without a GPU: fake tensors stand in for
the devices, and ``CurrentGpu`` resolves an index-less "cuda" as CUDA would."""

import contextlib
import dataclasses
import functools
import importlib
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from attn_gym.warpdrive.cache.target import CompileTarget
from attn_gym.warpdrive.scheduling import WorkStream
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_leaves

from mega_decode.glimmer import (
    commit_kv,
    dflash,
    head_sm100,
    heads,
    modelopt,
    packing,
    prefill,
    prefill_projections,
)
from mega_decode.glimmer import dims as glimmer_dims
from mega_decode.glimmer import layer as glimmer_layer
from mega_decode.glimmer import mlp as glimmer_mlp
from mega_decode.glimmer import ref as glimmer_ref
from mega_decode.inkling import act_quant, draft, dspark
from mega_decode.inkling import chat as inkling_chat
from mega_decode.inkling import megakernel as inkling_megakernel
from mega_decode.inkling import ref as inkling_ref
from mega_decode.megakernel import bench_support, code_prefetch
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.chat import ChatOptions
from mega_decode.megakernel.launch import LaunchEpochs, index_rows
from mega_decode.megakernel.spec import SpecStep
from mega_decode.qwen4 import bench as qwen4_bench
from mega_decode.qwen4 import common, mtp_kernel, mtp_repair
from mega_decode.qwen4 import ref as qwen4_ref
from mega_decode.qwen4.indexed_half import IndexedWorkspace

from .conftest import CudaOnCpu, CurrentGpu
from .test_glimmer_dflash import make_dflash2_state


@pytest.fixture
def fake_tensors():
    """Fake tensors, which take any device without CUDA; conftest's ``gpus`` fakes
    capabilities."""
    with FakeTensorMode():
        yield


@pytest.fixture(autouse=True)
def rope_tables():
    """Every test here starts and ends with an empty cache of shared RoPE tables: a fake table
    left for cuda:0 would reach a later test's real kernels on that GPU."""
    qwen4_ref.inverse_frequencies.cache_clear()
    yield
    qwen4_ref.inverse_frequencies.cache_clear()


@pytest.mark.usefixtures("fake_tensors")
def test_indexed_workspaces_on_two_gpus_each_keep_their_rope_table():
    """The RoPE table is shared per device; a workspace built for "cuda" must get the one on the
    GPU that holds its other buffers, not the first GPU that was current."""
    for ordinal in (0, 1):
        with CurrentGpu(ordinal):
            workspace = IndexedWorkspace(qwen4_ref.Qwen4Config(), max_len=4096, device="cuda")
        buffers = workspace.buffers
        assert buffers["ifreq"].device == buffers["irows"].device == torch.device("cuda", ordinal)


@pytest.fixture
def launches(monkeypatch):
    """The current GPU as the CUDA runtime keeps it (GPU 0 until ``torch.cuda.device`` selects
    another), and ``record(kernel)``, which replaces a Triton kernel's launch with a note of the
    GPU current when it would launch: Triton launches there, on that GPU's current stream.

    Tests build their operands under a default device, then leave it before calling the code
    under test, so only the operands can tell it their GPU."""
    current = [0]

    @contextmanager
    def select(device):
        # As torch.cuda.device: an ordinal or index-less "cuda" is a GPU, a CPU device is refused.
        device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        if device.type != "cuda":
            raise ValueError(f"Expected a cuda device, but got: {device}")
        previous, current[0] = current[0], current[0] if device.index is None else device.index
        try:
            yield
        finally:
            current[0] = previous

    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(torch.cuda, "device", select)
    seen = []

    def record(kernel):
        monkeypatch.setattr(kernel, "run", lambda *_, **__: seen.append(current[0]))

    record.seen = seen
    return record


@pytest.mark.usefixtures("fake_tensors")
def test_eager_draft_argmax_launches_on_its_operands_gpu(launches):
    launches(mtp_kernel._draft_argmax)
    with torch.device("cuda:1"):
        logits, ids = torch.empty(4096), torch.empty(4096, dtype=torch.long)
        out = torch.empty(1, dtype=torch.long)
        winners = torch.empty(1, dtype=torch.long), torch.empty(4, dtype=torch.long)
    for each in winners:
        mtp_kernel.draft_argmax(logits, ids, each, out)
    assert launches.seen == [1, 1, 1]


H, N, LOWRANK, KEYS = 256, 2, 8, 64  # MTP widths: hidden, HC streams, low rank, key columns
MTP_CONFIG = SimpleNamespace(
    hidden_size=H,
    hc_count=N,
    hc_size=N * H,
    hc_lowrank=LOWRANK,
    rms_eps=1e-6,
    index_group=4,
    num_kv_heads=1,
    head_dim=32,
    index_head_dim=32,
    rotary_dim=16,
)


@pytest.mark.usefixtures("fake_tensors")
def test_eager_mtp_input_fusion_launches_on_its_operands_gpu(launches):
    launches(mtp_kernel._norm_rows)
    # GPU 1 is current; the operands are on GPU 0, which slicing's device guard needs to exist.
    with torch.cuda.device(1):
        with torch.device("cuda:0"):
            weights = SimpleNamespace(
                decoder=SimpleNamespace(config=MTP_CONFIG, embed=torch.empty(16, H)),
                fc_hidden=torch.empty(H, H),
                fc_embedding=torch.empty(H, H),
            )
            inputs = object.__new__(mtp_kernel.MTPInputs)
            inputs.weights, inputs.scale = weights, torch.empty(3 * H)
            inputs.means, inputs.squares = torch.empty(2), torch.empty(3 * H)
            inputs.normed, inputs.streams = torch.empty(3 * H), torch.empty(N, H)
            inputs.embedding = torch.empty(1, H)
            hidden, ids = torch.empty(N * H), torch.zeros(1, dtype=torch.long)
        inputs(hidden, ids)
    assert launches.seen == [0, 0]


@pytest.mark.usefixtures("fake_tensors")
def test_eager_mtp_repair_launches_on_its_operands_gpu(launches):
    for kernel in ("_prepare", "_fuse_norm", "_silu", "_mix", "_write_cache"):
        launches(getattr(mtp_repair, kernel))
    rows, t = 4, 2
    # GPU 1 is current; the operands are on GPU 0, which slicing's device guard needs to exist.
    with torch.cuda.device(1):
        with torch.device("cuda:0"):
            layer = SimpleNamespace(
                attn_hc=SimpleNamespace(
                    norm=torch.empty(N * H),
                    down=torch.empty(LOWRANK, N * H),
                    up=torch.empty(N * H, LOWRANK),
                ),
                mixer=SimpleNamespace(k_norm=None, index_k_norm=None),
            )
            weights = SimpleNamespace(
                decoder=SimpleNamespace(config=MTP_CONFIG, embed=None, layers=[layer]),
                fc_hidden=torch.empty(H, H),
                fc_embedding=torch.empty(H, H),
                pre_fc_norm_hidden=None,
                pre_fc_norm_embedding=None,
            )
            cache = SimpleNamespace(k=None, v=None, index_k=None, index_groups=None, max_len=64)
            repair = object.__new__(mtp_repair.MTPRepair)
            repair.context = SimpleNamespace(
                weights=weights, cache=cache, target_tokens=None, features=torch.empty(8, N * H)
            )
            repair.keys, repair.freq = torch.empty(H, KEYS), None
            repair.h_in, repair.h_proj = torch.empty(rows, N * H), torch.empty(rows, N * H)
            repair.e_in, repair.e_proj = torch.empty(rows, H), torch.empty(rows, H)
            repair.low, repair.proj = torch.empty(rows, LOWRANK), torch.empty(rows, KEYS)
            hidden, positions = torch.empty(t, N * H), torch.arange(t)
        repair(hidden, positions)
    assert launches.seen == [0] * 5


@pytest.fixture
def primary() -> tuple[int, int]:
    """Capability of GPU 0, where the tests put their operands."""
    return (10, 0)


@pytest.fixture
def sms() -> int:
    """SM count of GPU 0, a B200 by default."""
    return 148


@pytest.fixture
def others() -> tuple[int, int]:
    """The capability of every GPU but GPU 0: a GB10's; a test parametrizes GPU 0's SM100, so
    that only their indices tell the GPUs apart."""
    return (12, 1)


# Each compiler's target under gpus_apart, configured rather than detected: Warpdrive's process
# target and CuTeDSL's, which no GPU there has.
PROCESS_TARGET = CompileTarget("cuda", configured_arch="sm_90a", capability=(9, 0))


@pytest.fixture
def gpus_apart(monkeypatch, primary, sms, others, isolated_hardware):
    """GPU 0, which holds the tests' operands, with ``sms`` SMs (a B200 by default),
    and every other GPU, including the current one an index-less "cuda" names, of capability
    ``others``: a 24-SM GB10 (SM121) unless a test asks for SM100, so asking the wrong GPU
    changes a compile target, a launch grid and Glimmer's B200 dispatch. The CUDA queries and
    Warpdrive's launch arguments are stubbed, so ``hardware`` and ``Launch`` run;
    returns the devices asked about. Warpdrive's process target and CuTeDSL's target are SM90's,
    which no GPU here has, so code that compiles for either rather than for its operands'
    architecture shows."""
    from attn_gym.warpdrive.cache import target
    from cutlass.cutlass_dsl import CuTeDSL

    asked = []

    def ordinal(device) -> int:
        device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        asked.append(device)
        return torch.cuda.current_device() if device.index is None else device.index

    def capability(device):
        return primary if ordinal(device) == 0 else others

    def properties(device):
        major, minor = capability(device)
        count, smem = (sms, 232448) if major == 10 else (24, 101376)
        return SimpleNamespace(
            major=major, minor=minor, name="GPU", multi_processor_count=count,
            shared_memory_per_block_optin=smem,
        )  # fmt: skip

    def launch_args(work, device, max_ctas=None):  # a workspace, and one CTA per SM
        count = properties(device).multi_processor_count
        return torch.zeros(4, dtype=torch.int32, device=device), max_ctas or count

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(WorkStream, "launch_args", launch_args)
    target._query_compile_target.cache_clear()
    monkeypatch.setattr(target, "_target", PROCESS_TARGET)
    monkeypatch.setattr(CuTeDSL._get_dsl().envar, "_arch", PROCESS_TARGET.gpu_arch)
    yield asked
    target._query_compile_target.cache_clear()


GPU0 = torch.device("cuda", 0)


@contextmanager
def on_gpu1():
    """GPU 1 current, and an index-less "cuda" resolved to it, for the code under test. The
    operands are on GPU0, a device run's one real GPU, which a fake tensor's device guard enters;
    tests build them under torch.device(GPU0) and leave it first, so only the operands can tell
    that code their GPU."""
    with torch.cuda.device(1), CurrentGpu(1):
        yield


@pytest.mark.usefixtures("fake_tensors", "launches")
@pytest.mark.filterwarnings("ignore:Accessing the data pointer of FakeTensor")
@pytest.mark.parametrize("quantized", [False, True])
def test_eager_dflash_commit_launches_on_its_operands_gpu(monkeypatch, gpus_apart, quantized):
    """Warpdrive must get the weights' architecture and only operands on that GPU."""
    seen = []

    def compile_fn(op, gpu_arch):
        def launch(*args):
            devices = {arg.device for arg in tree_leaves(args) if isinstance(arg, torch.Tensor)}
            seen.append((gpu_arch, devices))

        return launch

    monkeypatch.setattr(glimmer_mlp, "compile_projection", compile_fn)
    monkeypatch.setattr(commit_kv, "compile_commit_kv", compile_fn)
    config = dflash.DFlash2Config(hidden_size=512, num_hidden_layers=1, target_layer_ids=(0,))
    state = make_dflash2_state(config, device=GPU0, quantized=quantized)
    model = dflash.dflash2_weights_from_state_dict(config, state, quantized=quantized)
    cache = glimmer_ref.Cache.empty(config, 64, device=GPU0)
    features = torch.empty(2, 1, 512, device=GPU0, dtype=torch.bfloat16)
    positions = torch.arange(2, device=GPU0)
    with on_gpu1():
        context = glimmer_mlp.CommitContext(model, 2)
        commit = commit_kv.CommitKV(model, cache, 2)
        commit(context(features), positions)
    assert seen == [("sm_100a", {GPU0})] * 2
    assert gpus_apart and set(gpus_apart) == {GPU0}


@pytest.mark.usefixtures("fake_tensors")
def test_eager_glimmer_heads_and_unpacking_launch_on_their_operands_gpu(launches):
    """test_glimmer_heads' two-GPU replay without two GPUs: each launch selects its operands'
    GPU, not the current one, and its output is there."""
    for kernel in (packing._unpack, heads._rms_norm, heads._softcap):
        launches(kernel)
    config = glimmer_ref.MuseGlimmerTextConfig()
    with torch.device(GPU0):
        w = torch.empty(64, 256, dtype=torch.bfloat16)
        x = torch.empty(16, config.hidden_size, dtype=torch.bfloat16)
    with on_gpu1():
        packed = packing.pack_projection(w)
        outputs = [
            packed,
            packing.unpack_projection(packed),
            heads.rms_norm(x, config.rms_norm_eps),
            heads.softcap(x, config.output_multiplier, config.final_logit_softcapping),
        ]
    assert launches.seen == [0, 0, 0]
    assert {tensor.device for tensor in outputs} == {GPU0}


@pytest.mark.usefixtures("fake_tensors", "launches")
@pytest.mark.parametrize("primary", [(10, 3), (12, 1)], ids=["GB300", "GB10"])
def test_glimmer_vocab_uses_the_weights_gpu(primary, gpus_apart, monkeypatch):
    calls = []

    def record(*args, grid, **kwargs):
        calls.append((torch.cuda.current_device(), grid))

    monkeypatch.setattr(modelopt._w4a16, "run", record)
    n, k = modelopt.VOCAB, glimmer_dims.H
    with torch.device(GPU0):
        head = modelopt.NVFP4(
            torch.empty(n, k // 2, dtype=torch.uint8),
            torch.empty(n, k // 16, dtype=torch.float8_e4m3fn),
            torch.ones(()),
        )
        x = torch.empty(16, k, dtype=torch.bfloat16)
    with on_gpu1():
        for rows in (1, 15, 16):
            assert head.linear(x[:rows]).device == GPU0
    assert set(gpus_apart) == {GPU0}
    tile = 16 if primary == (12, 1) else 64
    assert calls == [(0, (1, n // tile))] * 3


@pytest.fixture
def compiler(monkeypatch):
    """``compiler(calls)`` runs the cold bodies of the decoder's compile calls
    ``(fn, op, gpu_arch, ...)`` and returns each kernel and target that reaches Warpdrive's
    compiler. A compile that names no target records sm_90a, a sentinel for the omitted
    argument; real Warpdrive would compile for CuTeDSL's default in process and for Warpdrive's
    target in its workers, both ``gpus_apart``' SM90. A compile that reaches CuTeDSL without
    the recorder, through a compiler bound before the test (a parameter's default), fails."""
    from cutlass import cute

    compiled, compilers = [], set()

    def compile_tvm_ffi(op, *args, gpu_arch="sm_90a", **kwargs):
        compiled.append((type(op).__name__, gpu_arch))
        return lambda *_: None

    class Unrecorded:
        def __getitem__(self, options):
            raise AssertionError(
                f"a compile bypassed the recorder, its target unchecked: {options}"
            )

    monkeypatch.setattr(cute, "compile", Unrecorded())
    monkeypatch.setenv("CUTE_DSL_NO_CACHE", "1")

    def compile_cold(calls):
        # Prefetched kernels and Qwen4 halves delegate the final compile to a shared helper.
        modules = {sys.modules[fn.__module__] for fn, *_ in calls}
        for module in modules | {code_prefetch, common}:
            if "compile_tvm_ffi" in vars(module):
                monkeypatch.setattr(module, "compile_tvm_ffi", compile_tvm_ffi)
        for fn, *args in calls:
            fn.cache_clear()
            compilers.add(fn)
            fn(*args)
        return compiled

    yield compile_cold
    for fn in compilers:
        fn.cache_clear()


@pytest.mark.usefixtures("fake_tensors", "launches")
@pytest.mark.filterwarnings("ignore:Accessing the data pointer of FakeTensor")
def test_glimmer_vocab_head_compiles_and_allocates_on_its_weights_gpu(
    gpus_apart, sms, compiler, monkeypatch, launches
):
    launches(heads._softcap)
    monkeypatch.setattr(torch, "compile", lambda *a, **kw: pytest.fail("unexpected torch.compile"))
    c = glimmer_ref.MuseGlimmerTextConfig()
    with torch.device(GPU0):
        weight = modelopt.NVFP4(
            torch.empty(c.vocab_size, c.hidden_size // 2, dtype=torch.uint8),
            torch.empty(c.vocab_size, c.hidden_size // 16, dtype=torch.float8_e4m3fn),
            torch.ones(()),
        )
        x = torch.empty(16, c.hidden_size, dtype=torch.bfloat16)
    with on_gpu1():
        head = head_sm100.VocabHead(weight, c)
        assert compiler(head.kernels()) == [
            ("HeadKernel", "sm_100a"),
            ("HeadKernel", "sm_100a"),
        ]
        logits, partials = head(x), head.project(x, greedy=True)
    assert launches.seen == [0]
    assert head.ctas == sms and set(gpus_apart) == {GPU0}
    assert misplaced(head) == {}
    assert logits.device == partials.device == GPU0


@pytest.mark.usefixtures("fake_tensors", "launches")
@pytest.mark.filterwarnings("ignore:Accessing the data pointer of FakeTensor")
@pytest.mark.parametrize("native", [False, True])
def test_glimmer_prefill_gemm_uses_the_weights_gpu(gpus_apart, compiler, native, monkeypatch):
    with torch.device(GPU0):
        weight = modelopt.NVFP4(
            torch.empty(256, 256, dtype=torch.uint8),
            torch.empty(256, 32, dtype=torch.float8_e4m3fn),
            torch.ones(()),
            torch.ones(()),
        )
        x = torch.empty(17, 512, dtype=torch.bfloat16)
        live = torch.zeros(1, dtype=torch.int32)
    # Fake tensors have no scale data. The device tests exercise this check.
    monkeypatch.setattr(
        prefill_projections, "_native_scales", lambda ws: {weight: 1.0} if native else {}
    )
    with on_gpu1():
        plain = torch.empty(256, 512, dtype=torch.bfloat16, device=GPU0)
        packed = packing.pack_projection(plain)
        projections = prefill_projections.Projections([weight, plain, packed], live)
        assert compiler(projections.kernels()) == [
            ("NativeGemm" if native else "Gemm", "sm_100a"),
            ("Dense", "sm_100a"),
            ("Dense", "sm_100a"),
            ("Activations", "sm_100a"),
        ]
        for w in (weight, plain, packed):
            assert projections.linear(x, w).device == GPU0
    assert set(gpus_apart) == {GPU0}
    assert misplaced(projections) == {}


@pytest.mark.usefixtures("fake_tensors", "launches", "gpus_apart")
@pytest.mark.filterwarnings("ignore:Accessing the data pointer of FakeTensor")
@pytest.mark.parametrize("primary", [(10, 3), (12, 1)], ids=["GB300", "GB10"])
def test_glimmer_prefill_binds_only_eligible_weights(primary, compiler, monkeypatch):
    monkeypatch.setattr(prefill, "flash_attention", lambda _: None)
    reports = []
    monkeypatch.setattr(prefill, "_report_projections", reports.append)
    config, layers, _ = glimmer_target_layer(packed=False)
    with torch.device(GPU0):

        def nvfp4(rows):
            return modelopt.NVFP4(
                torch.empty(rows, 3328, dtype=torch.uint8),
                torch.empty(rows, 416, dtype=torch.float8_e4m3fn),
                torch.ones(()),
            )

        q, short = nvfp4(4096), nvfp4(64)
        fp8 = modelopt.FP8(
            torch.empty(256, 6656, dtype=torch.float8_e4m3fn), torch.ones(()), torch.ones(())
        )
        x = torch.empty(17, 6656, dtype=torch.bfloat16)
        draft = SimpleNamespace(fc=torch.empty(6656, 33280, dtype=torch.bfloat16), layers=())
    layer = dataclasses.replace(layers[0], k=fp8, v=short)
    weights = glimmer_ref.Weights(config, x, x, (layer,), x[0])
    unsupported = {field: short for field, _, _ in glimmer_ref._projections(config).values()}
    unsupported["k"] = fp8
    only_fallback = dataclasses.replace(layer, **unsupported)
    binding = prefill.bind(dataclasses.replace(weights, layers=(only_fallback,)), None)
    assert binding.rows is not None and binding.projections is None
    mixed = dataclasses.replace(weights, layers=(dataclasses.replace(layer, q=q),))
    with on_gpu1():
        binding = prefill.bind(mixed, draft)
        assert binding is not None
        names = ["Centered", "Centered", "QK", "Gate"]
        if primary == (12, 1):
            assert binding.projections is None
            assert compiler(binding.kernels()) == [(name, "sm_121a") for name in names]
        else:
            assert "8 matrices use the reference projection" in reports[0]
            assert "2 matrices use the reference projection" in reports[1]
            expected = ["Gemm", *(["Dense"] * 5), *names]
            assert compiler(binding.kernels()) == [(name, "sm_103a") for name in expected]
        assert misplaced(binding) == {}
        # FakeTensorMode cannot pin the host descriptor, so call the bound rows directly.
        assert binding.rows.centered_norm(x, x[0], config.rms_norm_eps).device == GPU0
        if primary == (12, 1):
            return
        projections = binding.projections
        fallback = MagicMock(return_value=x)
        monkeypatch.setattr(glimmer_ref, "linear", fallback)
        assert projections.linear(x, q).shape == (17, 4096)
        assert projections.linear(x.new_empty(17, 33280), draft.fc).shape == (17, 6656)
        fallback.assert_not_called()
        for weight in (short, fp8):
            assert projections.linear(x, weight) is x
            fallback.assert_called_with(x, weight)


@pytest.mark.usefixtures("fake_tensors", "launches")
@pytest.mark.filterwarnings("ignore:Accessing the data pointer of FakeTensor")
@pytest.mark.parametrize("quantized", [False, True])
def test_glimmer_prefill_buffers_and_append_compiles_use_weights_gpu(
    gpus_apart, compiler, monkeypatch, quantized
):
    monkeypatch.setattr(prefill, "flash_attention", lambda _: MagicMock())
    config, layers, _ = glimmer_target_layer()
    assistant = dflash.DFlash2Config(num_hidden_layers=1, target_layer_ids=(0,))
    draft = dflash.dflash2_weights_from_state_dict(
        assistant, make_dflash2_state(assistant, device=GPU0)
    )
    with torch.device(GPU0):
        table = torch.empty(128, config.hidden_size, dtype=torch.bfloat16)
        if quantized:
            table = modelopt.NVFP4(
                torch.empty(128, 3328, dtype=torch.uint8),
                torch.empty(128, 416, dtype=torch.float8_e4m3fn),
                torch.ones(()),
            )
    weights = glimmer_ref.Weights(config, table, table, tuple(layers), layers[0].input_norm)
    with on_gpu1():
        binding = prefill.bind(weights, draft, kv="nvfp4" if quantized else "bf16")
        calls = compiler(binding.kernels())
    assert binding.capturable
    assert set(gpus_apart) == {GPU0} and misplaced(binding) == {}
    assert {arch for _, arch in calls} == {"sm_100a"}
    assert [name for name, _ in calls] == [
        *(["Dense"] * 6),  # Four packed target groups and two row-major draft shapes.
        "Centered",
        "Centered",
        "QK",
        "Gate",
        "Centered",
        "Centered",
        "Embedding",
        "Append",
        "Append",
    ] + (["Append"] if quantized else [])


def glimmer_target_layer(packed: bool = True):
    """The config, layer and cache of one 30B target layer on GPU 0, made of fake tensors, packed
    unless told otherwise."""
    config = glimmer_ref.MuseGlimmerTextConfig(
        num_hidden_layers=1, layer_types=["sliding_attention"], layer_rope_theta=[500000]
    )
    shape = packing.packed_shape if packed else lambda rows, cols: (rows, cols)
    with torch.device(GPU0):
        cache = glimmer_ref.Cache.empty(config, 64, device=GPU0)
        projections = {
            field: torch.empty(shape(rows, cols), dtype=torch.bfloat16)
            for field, rows, cols in glimmer_ref._projections(config).values()
        }
        norms = ("input_norm", "post_attn_norm", "pre_ffn_norm", "post_ffn_norm")
        norms = {name: torch.empty(config.hidden_size, dtype=torch.bfloat16) for name in norms}
    return config, [glimmer_ref.Layer(**norms, **projections)], cache


@pytest.mark.filterwarnings("ignore:Accessing the data pointer of FakeTensor")
@pytest.mark.parametrize(
    "primary, sms, arch, packed_grid, portable",
    [
        ((10, 0), 148, "sm_100a", True, (136, 6, 4, True)),
        ((10, 0), 152, "sm_100a", True, (136, 6, 4, True)),
        ((10, 0), 147, "sm_100a", False, (147, 6, 4, True)),
        ((10, 3), 152, "sm_103a", True, (136, 6, 4, True)),
        ((10, 3), 136, "sm_103a", False, (136, 6, 4, True)),
        ((12, 1), 24, "sm_121a", False, (24, 2, 1, False)),
    ],
    ids=["B200", "GB200", "smaller-SM100", "GB300", "smaller-SM103", "GB10"],
)
def test_glimmer_b200_kernels_are_chosen_for_and_allocate_on_their_caches_gpu(
    launches, gpus_apart, primary, sms, arch, packed_grid, portable, compiler
):
    """The full block needs the widest grid. Shorter blocks always use the portable layer,
    whose pipeline and K/V split depend on the architecture even below that grid size."""
    assistant = dflash.DFlash2Config()
    with FakeTensorMode(allow_non_fake_inputs=True):
        with on_gpu1():
            packed = glimmer_layer.b200_block(glimmer_ref.MuseGlimmerTextConfig(), 16, GPU0)
        target = glimmer_target_layer(packed)
        row_major = glimmer_target_layer(False)
        model = dflash.dflash2_weights_from_state_dict(
            assistant, make_dflash2_state(assistant, device=GPU0)
        )
        draft_cache = glimmer_ref.Cache.empty(assistant, 64, device=GPU0)
        with on_gpu1():
            layers = glimmer_layer.Layers(*target, 16)
            draft = glimmer_layer.DraftLayers(model, draft_cache)
            context = glimmer_mlp.CommitContext(model, 16)
            commit = commit_kv.CommitKV(model, draft_cache, 16)
            short = glimmer_layer.Layers(*row_major, 1)
            compiled = compiler(
                [*layers.kernels(), *draft.kernels(), *context.kernels(), *short.kernels()]
            )
    assert packed == packed_grid
    assert (short.ctas, short.op.w.n, short.op.k_unroll, short.op.split_kv) == portable
    if packed_grid:
        kernels = ["TargetKernel", "DraftKernel", "ContextKernel"]
        grid, stages = (148, 144, sms), (10, 7, 6, 6)
    else:
        kernels = ["LayerKernel", "LayerKernel", "Projection"]
        # The portable context commit pipelines as deep as the portable layer; the KV commit, 2.
        grid, stages = (sms, sms, sms), (short.op.w.n, short.op.w.n, short.op.w.n, 2)
    assert (layers.ctas, draft.ctas, context.ctas) == grid
    assert (layers.op.w.n, draft.op.w.n, context.op.w.n, commit.stages) == stages
    assert compiled == [(kernel, arch) for kernel in [*kernels, "LayerKernel"]]
    assert draft.op.split_kv == (not packed_grid)
    assert gpus_apart and set(gpus_apart) == {GPU0}
    assert {"state", "freq", "scratch[0]"} <= held_tensors(layers).keys()
    assert {"state", "out"} <= held_tensors(context).keys()
    assert misplaced(layers, draft, context, commit) == {}


@pytest.mark.filterwarnings("ignore:Accessing the data pointer of FakeTensor")
@pytest.mark.parametrize(
    "capacity,kv,split", [(4111, "bf16", False), (4112, "bf16", True), (4112, "nvfp4", False)]
)
def test_packed_glimmer_long_stack_on_cache_gpu(launches, gpus_apart, capacity, kv, split):
    with FakeTensorMode():
        _, layers, _ = glimmer_target_layer()
        config = glimmer_ref.MuseGlimmerTextConfig(
            num_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"],
            layer_rope_theta=[500000, 0],
        )
        cache = glimmer_ref.Cache.empty(config, capacity, device=GPU0, kv=kv)
        with on_gpu1():
            stack = glimmer_layer.Layers(config, layers * 2, cache, 16)
    assert stack.split_from == (4096 if split else None)
    assert [op.full for op in stack.split_ops] == ([False, True] if split else [])
    assert misplaced(stack) == {}


@pytest.mark.filterwarnings("ignore:Accessing the data pointer of FakeTensor")
def test_the_packed_glimmer_target_checks_its_operands_gpu_for_capture(
    launches, gpus_apart, monkeypatch
):
    """Its first launch must run eagerly; it asks whether the stream of its operands' GPU, not
    the current one, is capturing. Its features are on that GPU too."""
    asked = []

    def capturing():
        asked.append(torch.cuda.current_device())
        return False

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", capturing)
    monkeypatch.setattr(glimmer_layer, "compile_layer", lambda op, gpu_arch: lambda *_: None)
    with FakeTensorMode():
        config, layer, cache = glimmer_target_layer()
        x = torch.empty(16, config.hidden_size, dtype=torch.bfloat16, device=GPU0)
        pos = torch.zeros(1, dtype=torch.long, device=GPU0)
        with on_gpu1():
            features = glimmer_layer.Layers(config, layer, cache, 16)(x, pos)
    assert asked == [0] and features.device == GPU0


@pytest.mark.parametrize("operands, default", [("cpu", "meta"), ("gpu", "cpu")])
def test_host_constants_follow_their_operands_not_the_default_device(operands, default):
    """The oracle's quantization constants combine with operands on any device, here the CPU or
    a fake GPU, whatever the default device; the instruction tables stay on the CPU."""
    # Fake GPU 0, a device run's one real GPU, which indexing enters, with an index-less "cuda"
    # resolved to GPU 1, so a constant on it shows.
    fake = operands == "gpu"
    operands = "cuda:0" if fake else operands
    with (
        FakeTensorMode() if fake else contextlib.nullcontext(),
        CurrentGpu(1) if fake else contextlib.nullcontext(),
    ):
        weight = torch.zeros(2, 4, 64, dtype=torch.float8_e4m3fn, device=operands)
        exponents = torch.zeros(2, 4, 2, dtype=torch.uint8, device=operands)
        x = torch.zeros(4, 64, dtype=torch.bfloat16, device=operands)
        # NVFP4: two codes per byte, a scale per 16
        codes = torch.zeros(2, 4, 32, dtype=torch.uint8, device=operands)
        scales = torch.zeros(2, 4, 4, dtype=torch.float8_e4m3fn, device=operands)
        amax = torch.ones(2, device=operands)
        with torch.device(default):
            assert inkling_ref.dequantize_experts(weight, exponents, None, None).device == x.device
            assert inkling_ref.dequantize_experts(codes, scales, amax, amax).device == x.device
            assert act_quant.nvfp4_quantize(x).values.device == x.device
            assert act_quant.mxfp8_quantize(x)[0].device == x.device
            assert index_rows([[7, 8]]).device == torch.device("cpu")


@pytest.mark.parametrize("profiled", ["replay_timed", "graph_nodes"])
def test_a_profiled_graph_keeps_its_gpu_current_until_the_profiler_exits(
    launches, monkeypatch, profiled
):
    """The profiler synchronizes the current GPU when it exits."""
    exits = []

    class Profile:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            exits.append(torch.cuda.current_device())

        def events(self):
            return [SimpleNamespace(device_type=None)]

    monkeypatch.setattr(torch.profiler, "profile", lambda **_: Profile())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "Event", lambda **_: MagicMock())
    graph = SimpleNamespace(replay=lambda: None)
    captured = bench_support.Captured(graph, 1, None, None, torch.device("cuda", 1))
    with contextlib.suppress(RuntimeError):  # graph_nodes finds no CUDA nodes
        if profiled == "replay_timed":
            bench_support.replay_timed(captured, 2, 0)
        else:
            qwen4_bench.graph_nodes(captured)
    assert exits == [1]


def test_a_benchmark_waits_for_its_capture_on_the_graphs_gpu(monkeypatch):
    synchronized = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: synchronized.append(device))
    monkeypatch.setattr(bench_support, "capture_graph", lambda device, *_: (device, None))
    assert bench_support.capture(lambda: None, 1, device=GPU1).graph == GPU1
    assert synchronized == [GPU1]


def test_a_benchmark_captures_only_on_a_named_gpu(monkeypatch):
    """Its graph is timed and synchronized later, when "cuda" may name another GPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bench_support, "capture_graph", lambda *_: pytest.fail("captured"))
    with pytest.raises(ValueError, match="indexed CUDA device"):
        bench_support.capture(lambda: None, 1, device=torch.device("cuda"))


def test_settling_replays_every_graph_and_waits_for_each_of_their_gpus(monkeypatch):
    synchronized, replays = [], []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: synchronized.append(device))
    monkeypatch.setattr(bench_support.time, "monotonic", iter([0, 0, 1]).__next__)
    graphs = [
        bench_support.Captured(
            SimpleNamespace(replay=lambda i=i: replays.append(i)), 1, None, None, device
        )
        for i, device in enumerate([torch.device("cuda", d) for d in (1, 0, 1)])
    ]
    bench_support.settle(graphs, seconds=1)
    assert replays == [0, 1, 2]
    assert sorted(synchronized, key=str) == [torch.device("cuda", 0), torch.device("cuda", 1)]


@pytest.mark.usefixtures("fake_tensors")
def test_a_trace_session_runs_on_the_traced_launchs_gpu_and_restores_it(launches, monkeypatch):
    """The session allocates its buffer on the current GPU, so the trace selects the launch's;
    on exit, even by an error, the placeholder buffer and the previous GPU return."""
    placeholder = torch.empty(1, device="cuda:1")
    launch = SimpleNamespace(op=None, max_ctas=1, trace_buffer=placeholder)
    runner = SimpleNamespace(gpu_arch="sm_100a", launch_of=lambda *_: launch)
    compiled = []

    @contextmanager
    def trace_session(op, ctas):
        current = torch.device("cuda", torch.cuda.current_device())
        yield SimpleNamespace(prof=SimpleNamespace(tensor=torch.empty(1, device=current)))

    monkeypatch.setattr(
        inkling_megakernel,
        "compile_visit_kernel",
        lambda *_: compiled.append(torch.cuda.current_device()),
    )
    monkeypatch.setattr(inkling_megakernel, "trace_session", trace_session)
    traced = inkling_megakernel.InklingVisitMegakernel.traced
    with pytest.raises(KeyError), traced(runner, None, 0) as session:
        assert launch.trace_buffer is session.prof.tensor
        raise KeyError
    assert compiled == [1]
    assert session.prof.tensor.device == placeholder.device
    assert launch.trace_buffer is placeholder and torch.cuda.current_device() == 0


GPU1 = torch.device("cuda", 1)


def test_rope_frequencies_are_computed_on_the_cpu_whatever_the_default_device():
    """As HF computes them; here the default device is meta, which nothing may land on."""
    with torch.device("meta"):
        qwen4 = qwen4_ref.inverse_frequencies(1e7, 64, torch.device("cpu"))
        glimmer = glimmer_ref.inverse_frequency(dflash.DFlash2Config(), torch.device("cpu"))
    assert qwen4.device == glimmer.device == torch.device("cpu")


def test_the_shared_rope_table_refuses_an_index_less_gpu(monkeypatch):
    """Its cache would hand the table made for the GPU current first to every later one."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(ValueError, match="pass an indexed CUDA device"):
        qwen4_ref.inverse_frequencies(1e7, 64, torch.device("cuda"))


class Target:
    """A greedy target over blocks of three tokens, whatever they are."""

    tokens = 3

    def __call__(self, tokens, pos):
        return torch.eye(3, 8, device=pos.device), None


class Drafter:
    num_drafts = 2

    def propose(self, anchor, pos):
        return anchor.new_tensor([1, 2])

    def commit(self, features, positions, last=None):
        pass


def test_a_new_epoch_resets_generations_in_place_whatever_the_default_device():
    """Here the default device is meta: out= alone would take its device from the context."""
    bank = torch.full((4,), 9, dtype=torch.int32)
    epochs = LaunchEpochs([], per_step=4, generations=bank)
    epochs.remaining = 0
    with torch.device("meta"):
        epochs.reserve_steps(1)
    assert bank.tolist() == [0, 1, 2, 3] and epochs.remaining == epochs.capacity - 1


class NamedDevices(TorchFunctionMode):
    """Records each device a torch function is given by keyword, and refuses any but the
    operands' as it is given: a CPU scalar combines with tensors on any device, so a result's
    device need not show a misplaced constant, and on another GPU the next operation would refuse
    the mix before a test could name it."""

    def __init__(self, operands: torch.device):
        super().__init__()
        self.operands, self.devices = operands, set()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if kwargs.get("device") is not None:
            device = torch.device(kwargs["device"])
            assert device == self.operands, f"{func.__name__} on {device}"
            self.devices.add(device)
        return func(*args, **kwargs)


class OnlyOnGpu0(TorchFunctionMode):
    """Refuses each torch function given or making a CUDA tensor off GPU0, naming the line of
    mega_decode that called it: a misplaced tensor that construction goes on to use would
    otherwise fail the fake mode's device check there, which names neither."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        self.check((args, kwargs))
        result = func(*args, **kwargs)
        self.check(result)
        return result

    @staticmethod
    def check(value):
        for tensor in tree_leaves(value):
            if isinstance(tensor, torch.Tensor) and tensor.is_cuda and tensor.device != GPU0:
                stack = reversed(traceback.extract_stack())
                caller = next(frame.line for frame in stack if "/mega_decode/" in frame.filename)
                raise AssertionError(f"{caller} is on {tensor.device}")


def test_speculative_and_quantized_steps_allocate_on_their_operands_device():
    """Here the default device is meta, which nothing may land on."""
    step, quant = SpecStep(Target(), Drafter()), inkling_ref.ExpertQuant(None)  # unscaled
    token, pos = torch.zeros(2, 1, dtype=torch.long)
    out, amax = torch.zeros(4, dtype=torch.long), torch.ones(1)
    with torch.device("meta"):
        step(token, pos, out)
        assert quant.row_scale(amax, 2).device == amax.device
    # The target rejects both drafts and commits its own next token.
    assert out.tolist() == [1, 0, 1, 2] and pos.item() == 1
    # On meta operands, with the CPU the default, a device="cpu" constant would show too.
    step, meta = SpecStep(Target(), Drafter()), torch.device("meta")
    with torch.device(meta):
        token, pos = torch.zeros(2, 1, dtype=torch.long)
        out, amax = torch.zeros(4, dtype=torch.long), torch.ones(1)
    with NamedDevices(meta) as named:
        step(token, pos, out)
        assert quant.row_scale(amax, 2).device == amax.device
    assert named.devices == {meta}


@pytest.fixture
def capturing(launches, monkeypatch):
    """``asked``, the GPUs whose current stream is asked whether it is capturing, and its
    ``answer``, False unless a test sets it."""
    state = SimpleNamespace(asked=[], answer=False)

    def is_current_stream_capturing():
        state.asked.append(torch.cuda.current_device())
        return state.answer

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", is_current_stream_capturing)
    return state


@pytest.mark.usefixtures("fake_tensors")
def test_a_speculative_step_builds_its_offsets_once_on_its_operands_gpu(capturing):
    """With GPU 1 current, a step on operands on GPU 0 checks that GPU's stream for capture and
    builds its block's position offsets there, and the next step reuses them, as a captured one
    does."""
    step = SpecStep(Target(), Drafter())
    with torch.device(GPU0):
        token, pos = torch.zeros(2, 1, dtype=torch.long)
        out = torch.zeros(4, dtype=torch.long)
    with on_gpu1(), NamedDevices(GPU0) as named:
        step(token, pos, out)
        offsets = step.offsets
        step(token, pos, out)
    assert named.devices == {GPU0}
    assert offsets is not None and offsets.device == GPU0
    assert step.offsets is offsets and misplaced(step) == {}
    assert capturing.asked == [0]


@pytest.mark.usefixtures("fake_tensors")
def test_a_fresh_speculative_step_refuses_capture_on_its_operands_gpu(capturing):
    """Its first step builds the offsets later steps reuse, so it must run eagerly."""
    capturing.answer = True
    step = SpecStep(Target(), Drafter())
    with torch.device(GPU0):
        token, pos = torch.zeros(2, 1, dtype=torch.long)
        out = torch.zeros(4, dtype=torch.long)
    with on_gpu1(), pytest.raises(RuntimeError, match="eagerly before graph capture"):
        step(token, pos, out)
    assert capturing.asked == [0] and step.offsets is None


def on_gpu0(value):
    """``value`` with each tensor in it, through dataclasses, tuples, lists and dicts, copied to
    GPU0: weights built on the CPU, where their values can be read, then faked on the GPU."""
    if isinstance(value, torch.Tensor):
        return value.to(GPU0)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {
            f.name: on_gpu0(getattr(value, f.name)) for f in dataclasses.fields(value) if f.init
        }
        return dataclasses.replace(value, **fields)
    if isinstance(value, (tuple, list)):
        return type(value)(map(on_gpu0, value))
    if isinstance(value, dict):
        return {key: on_gpu0(item) for key, item in value.items()}
    return value


def held_tensors(owner) -> dict[str, torch.Tensor]:
    """The tensors ``owner`` holds as attributes, alone, in tuples, lists and dicts, or in the
    attributes of the mega_decode objects it holds (its launches, selectors, runners and their
    weights), directly or bound into a method or a partial, by name."""
    held, seen = {}, {id(owner)}

    def walk(name, value):
        if isinstance(value, torch.Tensor):
            held[name] = value
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(f"{name}.{key}" if name else key, item)
        elif isinstance(value, (tuple, list)):
            for i, item in enumerate(value):
                walk(f"{name}[{i}]", item)
        elif isinstance(value, MethodType):
            walk(name, value.__self__)
        elif isinstance(value, functools.partial):
            walk(name, (value.func, *value.args, value.keywords))
        elif type(value).__module__.startswith("mega_decode.") and id(value) not in seen:
            seen.add(id(value))
            walk(name, vars(value))

    walk("", vars(owner))
    return held


def misplaced(*owners) -> dict[str, torch.device]:
    """The tensors ``owners`` hold off GPU0, by owner and name."""
    return {
        f"{type(owner).__name__}.{name}": tensor.device
        for owner in owners
        for name, tensor in held_tensors(owner).items()
        if tensor.device != GPU0
    }


@pytest.mark.filterwarnings("ignore:Accessing the data pointer of FakeTensor")
@pytest.mark.parametrize(
    "primary, sms, arch, native, stages",
    [
        ((10, 0), 148, "sm_100a", True, (12, 6)),
        ((10, 3), 152, "sm_103a", True, (12, 6)),
        ((10, 7), 160, "sm_107a", True, (12, 6)),
        ((12, 1), 24, "sm_121a", False, (5, 4)),
    ],
)
def test_inkling_runners_allocate_and_compile_for_their_weights_gpu(
    launches, gpus_apart, primary, sms, arch, native, stages
):
    """With GPU 1 current, the visit, message and head runners of weights on GPU 0 target GPU
    0's architecture and build their launches, buffers and placeholders there."""
    from .test_inkling_megakernel_visit import random_core_layer

    config = inkling_ref.InklingConfig()
    h, layer = config.hidden_size, random_core_layer(config, 1, seed=0, device="cpu")
    args = inkling_megakernel.VisitLayer.of(config, layer)  # reads the weights' values
    with FakeTensorMode(allow_non_fake_inputs=True):
        layer, args = on_gpu0(layer), on_gpu0(args)
        with torch.device(GPU0):
            weights = SimpleNamespace(
                config=config,
                final_query=torch.empty(h),
                final_norm=torch.empty(h),
                lm_head=torch.empty(config.vocab_size, h),
            )
            queries = torch.empty(4, h)
        gates = SimpleNamespace(
            tokens=1, queries=queries, allocate_standalone_outputs=lambda: None
        )
        with on_gpu1():
            visit = inkling_megakernel.InklingVisitMegakernel(
                config, (layer,), args={id(layer): args}, tcgen05=native
            )
            msg = inkling_megakernel.InklingMsgMegakernel(config, gates)
            head = inkling_megakernel.InklingHeadMegakernel(weights, tokens=4)
    assert [runner.gpu_arch for runner in (visit, msg, head)] == [arch] * 3
    assert {launch.max_ctas for launch in visit.launches.values()} == {sms}
    assert (msg.launch.op.stages, head.launch.op.stages) == stages
    assert {"no_embed[0]", "no_gates[0]"} <= held_tensors(visit).keys()
    assert {"launch.table", "launch.scratch"} <= held_tensors(msg).keys()
    assert misplaced(visit, msg, head) == {}
    assert gpus_apart and set(gpus_apart) == {GPU0}


@pytest.mark.filterwarnings("ignore:Accessing the data pointer of FakeTensor")
@pytest.mark.parametrize("sms", [32])  # at most the small experts' 48 gate/up tiles
def test_the_inkling_decoder_keeps_its_step_state_on_its_weights_gpu(
    launches, gpus_apart, monkeypatch, compiler
):
    """With GPU 1 current, a decoder of weights on GPU 0 builds and compiles its one-token and
    block runners for GPU 0's architecture, and puts their states, its block features and every
    buffer its runners hold there."""
    from .test_inkling_megakernel_host import small_inkling_weights

    # Fake tensors hold no values for its check that the gates' fp32 weights are bf16 values.
    monkeypatch.setattr(inkling_megakernel, "bf16_exact", lambda tensor, _: tensor.bfloat16())
    weights = small_inkling_weights()
    with FakeTensorMode(allow_non_fake_inputs=True):
        weights = on_gpu0(weights)
        with on_gpu1():
            decoder = inkling_megakernel.InklingDecoder(weights, block_tokens=4)
            compiled = compiler([*decoder.kernels(), *decoder.kernels(block=True)])
    kinds = {"InklingVisitKernel", "InklingMsgKernel", "InklingHeadKernel"}
    assert kinds <= {kernel for kernel, _ in compiled}
    assert {target for _, target in compiled} == {"sm_100a"}
    tokens, block = decoder.token_runners, decoder.block_runners
    runners = [tokens.visit, tokens.msg, tokens.head, block.visit, block.head]
    assert [runner.gpu_arch for runner in runners] == ["sm_100a"] * 5
    held = held_tensors(decoder).keys()
    assert {"token_runners.states", "block_runners.states", "block_features"} <= held
    assert misplaced(decoder) == {}
    assert gpus_apart and set(gpus_apart) == {GPU0}


@pytest.mark.filterwarnings("ignore:Accessing the data pointer of FakeTensor")
def test_the_dspark_drafter_allocates_launches_and_compiles_on_its_weights_gpu(
    launches, gpus_apart, monkeypatch
):
    """With GPU 1 current, a drafter whose weights are on GPU 0 puts its cache, state, outputs,
    packed weights and launches on GPU 0, compiles for GPU 0's architecture, and hands every
    launch operands of GPU 0 alone. The eager drafter keeps its cache and context there too."""

    targets, operands = [], []

    def compile_fn(op, gpu_arch):
        targets.append(gpu_arch)
        return lambda *args: operands.append(
            {arg.device for arg in args if isinstance(arg, torch.Tensor)}
        )

    for name in ("ctx", "backbone", "head"):
        monkeypatch.setattr(draft, f"compile_draft_{name}_kernel", compile_fn)
    config = dspark.DSparkConfig(
        hidden_size=768, num_layers=1, num_q_heads=6, num_kv_heads=2, intermediate_size=1024,
        local_layers=(),
    )  # fmt: skip
    with FakeTensorMode():
        weights = dspark.random_weights(config, 32, 32, device=GPU0)
        rows = torch.zeros(1, len(config.target_visits), config.hidden_size, device=GPU0)
        with on_gpu1():
            drafter = draft.DSparkMegakernel(weights, 128, num_drafts=1)
            drafter.commit_rows(rows.bfloat16(), 0)  # a host position is not fake: commit's work
            anchor, pos = torch.arange(2, device=GPU0).split(1)
            drafter.propose(anchor, pos)
            eager = dspark.DSparkDrafter(weights, 128, static=True)
    held = held_tensors(drafter).keys()
    assert {"cache.k", "f_rnn", "rope", "wkv", "wqkv", "hidden", "drafts", "ctx.state"} <= held
    assert {"cache.k", "f_rnn"} <= held_tensors(eager).keys()
    assert misplaced(drafter, eager) == {}
    assert targets == ["sm_100a"] * 3
    assert operands == [{GPU0}] * 3  # commit's context launch, then the backbone and head
    assert gpus_apart and set(gpus_apart) == {GPU0}


@pytest.mark.parametrize(
    "capability, stream_fp8, stages",
    [((10, 0), True, (8, 8, 8)), ((10, 3), True, (8, 8, 8)), ((12, 1), False, (6, 4, 4))],
)
def test_qwen4_compile_budgets(fake_gpu, capability, stream_fp8, stages):
    from mega_decode.qwen4 import geometry, head_kernel, tma_block_common

    fake_gpu(capability)
    config = qwen4_ref.Qwen4Config()
    geometry.check_device(GPU0)
    assert geometry.streams_fp8(GPU0) == stream_fp8
    fixed = tma_block_common.input_bytes(4, config.hidden_size, 512)
    assert (
        head_kernel.row_stages(config.hidden_size, GPU0),
        common.half_stages(config, GPU0, limit=8),
        tma_block_common.block_stages(GPU0, fixed),
    ) == stages


def qwen4_on_gpu0(weights, monkeypatch):
    """CPU ``weights`` faked on GPU0, and an empty 64-token cache there, in the active fake mode.
    The runners check for a GPU: one is faked only after the copies, which keeps the mode's no-op
    device guard and the copies fake, not real."""
    weights = on_gpu0(weights)
    cache = qwen4_ref.Qwen4Cache.empty(weights.config, 64, device=GPU0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    return weights, cache


@pytest.mark.filterwarnings("ignore:Accessing the data pointer of FakeTensor")
@pytest.mark.parametrize(
    "layer_mode",
    [None, ("attention", "mlp", "visit", "staged"), "visit", "staged"],
    ids=["halves", "mixed", "visits", "staged"],
)
@pytest.mark.usefixtures("launches")
def test_the_qwen4_runner_allocates_and_launches_on_its_weights_gpu(
    gpus_apart, monkeypatch, layer_mode, compiler
):
    """With GPU 1 current, the stages, launches, selectors and buffers of a runner whose weights
    are on GPU 0 are there, in every layer schedule, linear and indexed visits included."""
    from mega_decode.qwen4.runner import Qwen4Megakernel

    weights = qwen4_ref.random_weights(qwen4_ref.KERNEL_TEST_CONFIG, device="cpu")
    with FakeTensorMode(allow_non_fake_inputs=True):
        weights, cache = qwen4_on_gpu0(weights, monkeypatch)
        with on_gpu1():
            runner = Qwen4Megakernel(weights, cache, layer_mode=layer_mode)
            compiled = compiler(runner.kernels())
    assert compiled and {arch for _, arch in compiled} == {"sm_100a"}
    assert len(runner.stage_runners) > 5 and "logits" in held_tensors(runner)
    assert misplaced(runner) == {}
    assert gpus_apart and set(gpus_apart) == {GPU0}


@pytest.mark.filterwarnings("ignore:Accessing the data pointer of FakeTensor")
@pytest.mark.parametrize("primary, arch", [((10, 3), "sm_103a"), ((12, 1), "sm_121a")])
@pytest.mark.parametrize("others", [(10, 0)])
@pytest.mark.usefixtures("launches")
def test_the_qwen4_spec_backend_keeps_its_verifier_and_drafter_on_its_weights_gpu(
    gpus_apart, monkeypatch, compiler, primary, arch
):
    """The verifier and MTP drafter compile for GPU 0 and keep their generations, caches,
    buffers and shortlist there, even when the current GPU has a different architecture."""
    from mega_decode.qwen4 import mtp
    from mega_decode.qwen4.chat import MegakernelSpec

    config = qwen4_ref.KERNEL_TEST_CONFIG
    h, streams = config.hidden_size, config.hc_size
    weights = qwen4_ref.random_weights(config, device="cpu")
    indexed = dataclasses.replace(config, layer_types=(qwen4_ref.INDEXED,), ple_layers=())
    decoder = qwen4_ref.random_weights(indexed, device="cpu")
    with FakeTensorMode(allow_non_fake_inputs=True):
        with torch.device(GPU0):
            norms = (torch.empty(n, dtype=torch.bfloat16) for n in (h, streams))
            projections = (torch.empty(h, h, dtype=torch.bfloat16) for _ in range(2))
            draft = mtp.MTPWeights(on_gpu0(decoder), *norms, *projections)
        weights, cache = qwen4_on_gpu0(weights, monkeypatch)
        with on_gpu1(), OnlyOnGpu0():
            backend = MegakernelSpec(weights, cache, draft, draft_token_ids=(2, 1, 3))
            compiled = compiler(backend.kernels())
    assert compiled and {target for _, target in compiled} == {arch}
    held = held_tensors(backend).keys()
    assert {"target.generations", "drafter.context.cache.k", "drafter.repair.h_in"} <= held
    assert "drafter.token_ids" in held  # the --draft-vocab shortlist
    assert misplaced(backend) == {}
    assert gpus_apart and set(gpus_apart) == {GPU0}


@pytest.mark.usefixtures("launches")
def test_the_sampling_benchmarks_target_row_is_on_its_backends_gpu(monkeypatch):
    """With GPU 1 current, a target row evaluated by a backend of weights on GPU 0 puts its
    position and anchor there."""
    monkeypatch.syspath_prepend(Path(__file__).parents[1] / "examples")  # it imports a sibling
    sampling = importlib.import_module("bench_qwen4_sampling")
    backend = SimpleNamespace(
        weights=SimpleNamespace(embed=SimpleNamespace(device=GPU0)),
        reserve_steps=lambda steps: None,
        step=lambda token, pos: token,
    )
    with CudaOnCpu() as cuda, on_gpu1():
        sampling.target_row(backend, position=2, anchor=3)
    assert cuda.requested == [GPU0, GPU0]


@pytest.mark.usefixtures("fake_tensors")
def test_a_chat_decodes_into_rows_on_its_models_gpu():
    """With GPU 1 current, a conversation with a model on GPU 0 keeps its position and its
    decoder's token and output rows there."""
    model = SimpleNamespace(max_len=64, device=GPU0, backend=SimpleNamespace(capturable=False))
    with CurrentGpu(1):
        chat = driver.Chat(model)
        _, token, rows = chat.decoder(driver.Sampling())
    assert {id(chat.pos), id(token), id(rows)} <= set(map(id, held_tensors(chat).values()))
    assert misplaced(chat) == {}


@pytest.fixture
def opened(monkeypatch):
    """The devices safetensors files are opened for, each opened on the CPU instead."""
    import safetensors

    devices, safe_open = [], safetensors.safe_open

    def open_on_cpu(path, framework, device="cpu"):
        devices.append(torch.device(device))
        return safe_open(path, framework, device="cpu")

    monkeypatch.setattr(safetensors, "safe_open", open_on_cpu)
    return devices


def test_a_lora_merges_on_its_weights_gpu(opened, tmp_path):
    from safetensors.torch import save_file

    (tmp_path / "adapter_config.json").write_text('{"r": 1, "lora_alpha": 1}')
    layer, tensors = SimpleNamespace(), {}
    for name in "qkvo":
        prefix = f"language_model.layers.0.self_attn.{name}_proj.linear"
        tensors[f"{prefix}.lora_A.weight"] = torch.zeros(1, 2)
        tensors[f"{prefix}.lora_B.weight"] = torch.zeros(2, 1)
        setattr(layer, f"w{name}", torch.ones(2, 2, dtype=torch.bfloat16))
    save_file(tensors, tmp_path / "adapter_model.safetensors")
    inkling_chat.merge_lora(
        SimpleNamespace(embed=SimpleNamespace(device=GPU1), layers=[layer]), tmp_path
    )
    assert opened == [GPU1]


def test_the_dspark_drafter_loads_its_checkpoint_onto_its_targets_gpu(
    opened, monkeypatch, tiny_drafter_dir
):
    requested = []

    def checkpoint_dir(path_or_repo, drafter=False):
        requested.append(drafter)
        return tiny_drafter_dir

    monkeypatch.setattr(dspark, "checkpoint_dir", checkpoint_dir)
    target = SimpleNamespace(embed=SimpleNamespace(device=GPU1))
    with contextlib.suppress(Exception):  # the stand-in target holds no tensors to share
        dspark.load_dspark_weights(target, "org/inkling")
    assert requested == [True] and opened[:1] == [GPU1]


def test_qwen4_checkpoint_tensors_load_onto_the_requested_gpu(tmp_path, cuda_on_cpu):
    """Every tensor of an FP8 checkpoint, including the PLE table its shards fill, the table's
    hash heads and the packed experts, lands on the requested GPU."""
    from safetensors.torch import save_file

    config = qwen4_ref.Qwen4Config(
        hidden_size=128, layer_types=(qwen4_ref.INDEXED,), num_experts=1,
        moe_intermediate_size=128, ple_layers=(0,), heads_per_ngram=2,
    )  # fmt: skip
    ple = "model.language_model.layers.0.ple.ple_embedding"
    experts = "model.language_model.layers.0.mlp.experts.0"
    tensors = {
        "model.language_model.norm.weight": torch.ones(4, dtype=torch.bfloat16),
        "lm_head.weight": torch.ones(2, 4, dtype=torch.bfloat16),
        f"{ple}.ngram_embedding.weight_scale": torch.ones((), dtype=torch.bfloat16),
        f"{ple}.ngram_heads_offsets": torch.zeros(4, dtype=torch.long),
        f"{ple}.ngram_heads_vocab_sizes": torch.ones(4, dtype=torch.long),
        **{
            f"{experts}.{part}_proj.{name}": torch.ones(shape, dtype=dtype)
            for part in ("gate", "up", "down")
            for name, shape, dtype in (
                ("weight", (128, 128), torch.float8_e4m3fn),
                ("weight_scale_inv", (1, 1), torch.float32),
            )
        },
    }
    for shard in range(2):  # the PLE table, split across files
        save_file(
            {
                f"{ple}.ngram_embedding.shard_{shard}.weight": torch.ones(4, 8).to(
                    torch.float8_e4m3fn
                )
            },
            tmp_path / f"model-{shard}.safetensors",
        )
    save_file(tensors, tmp_path / "model-2.safetensors")
    state = qwen4_ref._load_text_state(tmp_path, config, GPU1, fp8=True)
    assert len(state) == 10 and all(map(cuda_on_cpu.made_for_a_gpu, state.values()))
    assert set(cuda_on_cpu.requested) == {GPU1}


def test_the_inkling_chat_model_keeps_its_cache_beside_its_weights(monkeypatch, tmp_path):
    from transformers import AutoTokenizer

    caches = []
    weights = SimpleNamespace(
        embed=SimpleNamespace(device=GPU1), config=SimpleNamespace(conv_kernel=1)
    )
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_: None)
    monkeypatch.setattr(inkling_chat, "load_inkling_weights", lambda *_, device: weights)

    def allocate(config, max_len, *, device):
        caches.append(device)
        return SimpleNamespace(k=None, v=None)

    monkeypatch.setattr(inkling_chat.InklingCache, "empty", allocate)
    monkeypatch.setattr(inkling_chat.ref, "stop_tokens", lambda _: set())
    backend = SimpleNamespace(quantized=False, from_options=lambda *_: None)
    monkeypatch.setitem(inkling_chat.BACKENDS, "megakernel", backend)
    options = ChatOptions("megakernel", max_len=64)
    inkling_chat.InklingChatModel(tmp_path, options, device=torch.device("cuda"))
    assert caches == [GPU1]


@pytest.fixture
def timeline(launches, monkeypatch):
    """The replays, synchronizations, event records and event reads of a benchmark, in order;
    events record on the stream named by its device."""
    log = []

    class Event:
        def __init__(self, **_):
            self.stream = None

        def record(self, stream=None):  # as torch's, the current stream when absent
            self.stream = stream
            log.append(("record", stream))

        def synchronize(self):  # waits for the GPU of the stream it was recorded on
            log.append(("sync", self.stream))

        def query(self):
            return True

        def wait(self, stream=None):
            pass

        def elapsed_time(self, other):
            log.append(("read",))
            return 1.0

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: device)
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device=None: log.append(("sync", device))
    )
    monkeypatch.setattr(torch.profiler, "profile", lambda **_: MagicMock())
    graph = SimpleNamespace(replay=lambda: log.append(("replay",)))
    return bench_support.Captured(graph, 1, None, None, GPU1), log


def test_benchmarks_time_and_wait_for_the_graphs_gpu(timeline):
    """Each benchmark records its events on, and waits for, the graph's GPU only, and reads an
    event only once it has waited for every record before."""
    captured, log = timeline
    for benchmark in (
        functools.partial(bench_support.benchmark_cuda_graph_stats, num_iters=2, warmup_iters=1),
        functools.partial(bench_support.replay_timed, reps=2, warmup=1),
    ):
        log.clear()
        benchmark(captured)
        assert set(log) - {("replay",), ("read",)} == {("record", GPU1), ("sync", GPU1)}
        for i, entry in enumerate(log):
            if entry == ("read",):
                before = [kind for kind, *_ in log[:i] if kind in ("record", "sync")]
                assert before[-1] == "sync", log


def test_preparing_a_chat_waits_for_its_gpu(monkeypatch):
    synchronized = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: synchronized.append(device))
    model = SimpleNamespace(backend=SimpleNamespace(kernels=list), warm_prefill=lambda: None)
    chat = SimpleNamespace(
        model=model, decoder=lambda sampling: None, pos=SimpleNamespace(device=GPU1)
    )
    driver.prepare(chat, driver.Sampling())
    assert synchronized == [GPU1]


def test_loading_a_chat_builds_its_model_on_the_gpu_it_is_given(monkeypatch):
    monkeypatch.setattr(driver, "download", lambda model, resolve: model)
    synchronized = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: synchronized.append(device))
    monkeypatch.setattr(driver, "Chat", lambda model: model)
    monkeypatch.setattr(driver, "prepare", lambda chat, sampling: None)
    family = SimpleNamespace(
        checkpoint_dir=lambda *args, **kwargs: None,
        load_chat_model=lambda checkpoint, options, *, device: SimpleNamespace(device=device),
    )
    chat = driver.load_chat(family, "org/model", ChatOptions("megakernel"), device=GPU1)
    assert chat.device == GPU1 and synchronized == [GPU1]

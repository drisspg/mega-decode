"""One CUDA graph for every live prefix; no weights or decode setup needed."""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mega_decode.glimmer import chat, dflash, modelopt, prefill, prefill_gemm, ref
from mega_decode.glimmer.dims import MLP, D, H, K, Q
from mega_decode.glimmer.prefill_rows import Embedding, Rows, compile_rows, kernels
from mega_decode.megakernel.constants import STRICT_CHECKS
from mega_decode.megakernel.device import Hardware, capture_graph, hardware

from .test_glimmer_layer import _nvfp4_matrix

on_gpu = pytest.mark.usefixtures("requires_sm100_or_sm121")


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (12, 1), (12, 0)])
def test_row_dispatch_requires_validated_hardware_and_shape(capability):
    hw = Hardware(capability, 132, 232448)
    config = ref.MuseGlimmerTextConfig()
    assert prefill.supports_rows(config, hw) == (capability != (12, 0))
    config.num_key_value_heads = 8  # The assistant has the same query shape.
    assert not prefill.supports_rows(config, hw)


@on_gpu
def test_row_dispatch_preserves_short_spark_reductions() -> None:
    device = torch.device("cuda")
    binding = prefill.Binding(device, [], hardware(device), torch.ones(D // 2, device=device))
    assert binding.rows is not None
    short = binding.begin(0, 15)
    assert (short is prefill.KERNELS) == hardware(device).gb10
    assert binding.begin(15, 16).centered_norm == binding.rows.centered_norm


@pytest.mark.parametrize("weights", ["bf16", "nvfp4"])
@pytest.mark.parametrize("kv", ["bf16", "nvfp4"])
def test_prefill_hashes_are_split_invariant(weights: str, kv: str) -> None:
    fixture = Path(__file__).parents[1] / "examples" / "glimmer_prefill_gb300.json"
    cases = json.loads(fixture.read_text())["hashes"][f"{weights}/{kv}"]
    assert cases["1+2048"] == cases["2048+1"]
    assert cases["1024+1024"] == cases["2048"]


def exact(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


def random(n: int, w: int) -> torch.Tensor:
    return torch.randn(n, w, device="cuda", dtype=torch.bfloat16)


def oracle(
    q: torch.Tensor, k: torch.Tensor, angles: tuple[torch.Tensor, torch.Tensor], rotate: bool
):
    a = ref.rms_norm(q.view(-1, 32, D), 1e-5) * 3.87
    b = ref.rms_norm(k.view(-1, 2, D), 1e-5)
    if not rotate:
        return a, b
    return ref.rotate(a, *angles), ref.rotate(b, *angles)


@on_gpu
@pytest.mark.parametrize("checked", [False, True])
def test_replay_changes_only_the_live_prefix(checked: bool) -> None:
    torch.manual_seed(44)
    capacity = chat.CHUNK
    meta = torch.zeros(2, device="cuda", dtype=torch.int32)
    inv = torch.rand(D // 2, device=meta.device)
    x, r, q, k, g, u, v, a = (random(capacity, d) for d in (H, H, Q, K, MLP, MLP, Q, Q))
    w, w2 = random(2, H)
    wd = Rows(meta, inv, checked=checked)
    if not checked:
        for fn, *args in kernels(wd.arch, draft=True):
            fn(*args)
        before = compile_rows.cache_info()

    def step():
        wd.prepare_angles()
        return (
            wd.rms_norm(x, 1e-5),
            wd.context_norm(x, w, 1e-5),
            wd.centered_norm(x, w, 1e-5),
            wd.post_norm(r, x, w, 1e-8),
            *wd.post_pre(r, x, w, 1e-8, w2, 1e-5),
            *wd.qk(q, k, 1e-5, 3.87, False),
            *wd.qk(q, k, 1e-5, 3.87, True),
            wd.swiglu(g, u),
            wd.attention_gate(v, a),
        )

    graph, outputs = capture_graph(meta.device, step, step)
    after_capture = compile_rows.cache_info()
    if not checked:
        assert before.misses == after_capture.misses
    for n in (capacity, 1, 15, 16, 17, 512, 1024, capacity - 1, 0, capacity):
        start = chat.MAX_LEN - n
        for t in (x, r, q, k, g, u, v, a):
            t[:n].normal_()
            t[n::2].fill_(torch.nan)
            t[n + 1 :: 2].fill_(torch.inf)
            if n >= 16:
                t[0].zero_()
                t[1].fill_(torch.finfo(t.dtype).tiny / 2)
                t[2].fill_(2.0**55)
                t[3].fill_(-(2.0**100))
        for t in outputs:
            t.view(torch.int16).fill_(0x5A5A)
        meta.copy_(torch.tensor([start, n], dtype=torch.int32))
        graph.replay()
        # Use the same inputs at a different live count for the uncentered
        # norms; ATen can choose a different reduction tree below 16 rows.
        m = max(n, 16)
        meta[1].fill_(capacity)
        post = r[:m] + ref.centered_norm(x[:m], w, 1e-8)
        rotary = ref._angles(torch.arange(start, start + n, device=meta.device), inv)
        expected = (
            wd.rms_norm(x, 1e-5),
            wd.context_norm(x, w, 1e-5),
            ref.centered_norm(x[:m], w, 1e-5),
            post,
            post,
            ref.centered_norm(post, w2, 1e-5),
            *oracle(q[:n], k[:n], rotary, False),
            *oracle(q[:n], k[:n], rotary, True),
            F.silu(g[:n]) * u[:n],
            v[:n] * a[:n].sigmoid(),
        )
        for got, want in zip(outputs, expected, strict=True):
            exact(got[:n], want[:n])
            assert (got[n:].view(torch.int16) == 0x5A5A).all(), n
    assert compile_rows.cache_info().misses == after_capture.misses


@on_gpu
def test_row_identity_survives_relocation_and_active_poison() -> None:
    torch.manual_seed(70)
    m = 1024
    meta = torch.tensor([113, 17], device="cuda", dtype=torch.int32)
    inv = torch.rand(D // 2, device=meta.device)
    wd = Rows(meta, inv)
    w, w2 = random(2, H)
    tensors = [random(m, d) for d in (H, H, Q, K, MLP, MLP, Q, Q)]
    x, r, q, k, g, u, v, a = tensors

    def step():
        wd.prepare_angles()
        return (
            *wd.post_pre(r, x, w, 1e-8, w2, 1e-5),
            *wd.qk(q, k, 1e-5, 3.87, True),
            wd.swiglu(g, u),
            wd.attention_gate(v, a),
        )

    expected = step()
    for lo, hi in ((0, 16), (16, 17)):
        meta.copy_(torch.tensor([113 + lo, hi - lo], dtype=torch.int32))
        x, r, q, k, g, u, v, a = (t[lo:hi] for t in tensors)
        for got, want in zip(step(), expected, strict=True):
            exact(got, want[lo:hi])
    x, r, q, k, g, u, v, a = tensors
    for t in tensors:
        t[0].copy_(t[16])
        t[1::2].fill_(torch.nan)
        t[2::2].fill_(torch.inf)
    for live in (1, 15, m):
        meta.copy_(torch.tensor([129, live], dtype=torch.int32))
        for got, want in zip(step(), expected, strict=True):
            exact(got[0], want[16])
    # Active poison must stay nonfinite, not be rounded to zero by an integer cast trick.
    rotary = ref._angles(torch.arange(129, 129 + m, device=meta.device), inv)
    for got, want in zip(wd.qk(q, k, 1e-5, 3.87, True), oracle(q, k, rotary, True), strict=True):
        exact(got, want)


@on_gpu
@pytest.mark.parametrize("quantized", [False, True], ids=["bf16", "nvfp4"])
def test_embedding_reads_only_live_ids(quantized, seed_torch):
    device = torch.device("cuda")
    vocab = 202_048
    ids = torch.full((chat.CHUNK,), -1, device=device, dtype=torch.int32)
    ids[:3] = torch.tensor([vocab - 1, 0, 65537], device=device)
    meta = torch.tensor([17, 3], device=device, dtype=torch.int32)
    rows = Rows(meta, torch.ones(D // 2, device=device))
    if quantized:
        table = _nvfp4_matrix(vocab, H, device=device)
        expected = table.embedding(ids[:3].long())
    else:
        table = torch.randn(vocab, H, dtype=torch.bfloat16, device=device)
        expected = F.embedding(ids[:3], table)
    out = expected.new_full((chat.CHUNK, H), torch.nan)
    op = Embedding.get_or_build(quantized, **STRICT_CHECKS)
    prefill._embed(ids, table, rows=rows, op=op, out=out)
    assert torch.equal(out[:3].view(torch.int16), expected.view(torch.int16))
    assert out[3:].isnan().all()


@on_gpu
@pytest.mark.parametrize("live", [1, 3, 7, 15])
def test_short_norm_rounding(live: int) -> None:
    """ATen varies its tree below 16. Check against FP64 on identical BF16 inputs."""
    torch.manual_seed(0)
    meta = torch.tensor([0, live], dtype=torch.int32, device="cuda")
    wd = Rows(meta, torch.ones(D // 2, device=meta.device))
    x, r = random(live, H), random(live, H)
    w, w2 = random(2, H)
    for eps in (1e-5, 1e-8):
        norm = wd.centered_norm(x, w, eps)
        eager = ref.centered_norm(x, w, eps)
        ideal = x.double() * (x.double().square().mean(-1, keepdim=True) + eps).rsqrt()
        # Allow one BF16 rounding per conversion (two for the assistant).
        for got, baseline, truth, rounds in (
            (wd.rms_norm(x, eps), ref.rms_norm(x, eps), ideal, 1),
            (wd.context_norm(x, w, eps), dflash._rms_norm(x, w, eps), ideal * w.double(), 2),
        ):
            assert got.isfinite().all()
            slack = rounds * torch.finfo(torch.bfloat16).eps * truth.abs()
            assert (
                (got.double() - truth).abs() <= (baseline.double() - truth).abs() + slack
            ).all()
        ideal *= 1 + w.double()
        assert norm.isfinite().all()
        # Different FP32 sums can straddle one BF16 midpoint, not a full bin.
        assert (norm.view(torch.int16).int() - eager.view(torch.int16).int()).abs().max() <= 1
        slack = torch.finfo(torch.bfloat16).eps * ideal.abs()
        assert ((norm.double() - ideal).abs() <= (eager.double() - ideal).abs() + slack).all()
        post, pre = wd.post_pre(r, x, w, eps, w2, 1e-5)
        exact(post, wd.post_norm(r, x, w, eps))
        exact(post, r + norm)
        exact(pre, wd.centered_norm(post, w2, 1e-5))
        # Cancellation can magnify the ULP count at the add. Bound its error
        # in units of the operands, allowing one more BF16 rounding.
        expected = r.double() + ideal
        slack += torch.finfo(torch.bfloat16).eps * expected.abs()
        baseline = (r + eager).double()
        assert ((post.double() - expected).abs() <= (baseline - expected).abs() + slack).all()


def test_spark_swiglu_quantization_preserves_rounding_and_padding(requires_gb10):
    torch.manual_seed(44)
    gate, up = random(18, MLP), random(18, MLP)
    gate[0, :16] = -0.0
    up[1].mul_(2**-24)
    up[2].mul_(2**16)
    scale = torch.tensor(0.009, device=gate.device)
    live = torch.tensor([17], device=gate.device, dtype=torch.int32)
    out = torch.full_like(gate, torch.nan)
    op = prefill_gemm.Activations.get_or_build(swiglu=True)
    prefill_gemm.compile_activations(op, hardware(gate.device).gpu_arch)(
        (gate, up), scale.view(1), live, out
    )
    expected = modelopt.quantize_nvfp4_activations(F.silu(gate) * up, scale)
    exact(out[:17], expected[:17])
    assert out[17].isnan().all()


@on_gpu
@pytest.mark.parametrize("width", [Q, MLP])
def test_gates_round_before_product_on_every_bf16_input(width: int) -> None:
    m = 1024
    meta = torch.tensor([0, m], device="cuda", dtype=torch.int32)
    g = random(m, width)
    g.view(-1)[:65536].copy_(torch.arange(65536, device=g.device).short().view(torch.bfloat16))
    v = random(m, width)
    v.view(-1)[:65536].fill_(1)
    wd = Rows(meta, torch.ones(D // 2, device=meta.device))
    if width == Q:
        exact(wd.attention_gate(v, g), v * g.sigmoid())
    else:
        exact(wd.swiglu(g, v), F.silu(g) * v)

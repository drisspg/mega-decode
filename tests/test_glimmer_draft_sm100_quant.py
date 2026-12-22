"""W4A16 DFlash-2 noise layers on B200 against the Triton oracle and exact FP64 weights."""

from dataclasses import replace
from math import prod
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mega_decode.glimmer import dflash, draft_sm100, layer, modelopt, ref
from mega_decode.glimmer.dflash import DFlash2Config, DFlash2Weights
from mega_decode.glimmer.draft_sm100_quant import W4DraftKernel
from mega_decode.glimmer.target_sm100_quant import CODES, SCALES
from mega_decode.megakernel.constants import SMEM_BYTES, SMEM_HEADROOM, STRICT_CHECKS
from mega_decode.megakernel.dflash import grouped_conv_ref

from .test_glimmer_dflash import dequant_nvfp4, make_dflash2_state
from .test_glimmer_draft_layer import check_replay, precise_block
from .test_glimmer_layer import capture_layer_graph
from .test_glimmer_ref import assert_bf16_accuracy

TOKENS = draft_sm100.TOKENS
REAL = (
    Path.home()
    / ".cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant"
    / "snapshots/29586efd3008f8df8f0c6fd573ec283e3cd85e43"
)


def assistant(layers: int) -> DFlash2Weights:
    config = DFlash2Config(num_hidden_layers=layers, vocab_size=64, mask_token_id=1)
    state = make_dflash2_state(config, quantized=True, device="cuda")
    return dflash.dflash2_weights_from_state_dict(config, state, quantized=True)


def w4_layers(weights: DFlash2Weights, cache: ref.Cache) -> layer.DraftLayers:
    stack = layer.DraftLayers(weights, cache)
    slots = cache.k.shape[1] if cache.k.ndim == 5 else 0
    assert isinstance(stack.op, W4DraftKernel) and stack.op.batch == slots and stack.ctas == 144
    assert not stack.mixed_ops and len(stack.scratch) == len(stack.op.widths)
    return stack


def eager(weights: DFlash2Weights, cache: ref.Cache, x: torch.Tensor, start: int):
    """The Triton oracle's residual and appended KV, on a copy of the cache."""
    oracle = ref.Cache(cache.k.clone(), cache.v.clone())
    device = x.device
    out = dflash.denoise_blocks(
        weights,
        oracle,
        x.clone(),
        torch.tensor([start], device=device),
        torch.arange(TOKENS, device=device),
        torch.zeros((1, 1), device=device, dtype=torch.long),
    )
    slots = slice(start, start + TOKENS)
    return out, oracle.k[:, slots], oracle.v[:, slots]


def check_block(cache: ref.Cache, x, start: int, expected, exact, peak: bool = True):
    slots = slice(start, start + TOKENS)
    actual = x, cache.k[:, slots], cache.v[:, slots]
    for got, low, high in zip(actual, expected, exact, strict=True):
        assert got.isfinite().all()
        # Both kernels' rounding errors are independent samples. Compare whole token rows:
        # five layers deep, one 128-wide head is too few channels for the 2x budget.
        got, low, high = (t.flatten(2) if t.ndim == 4 else t for t in (got, low, high))
        if peak or got is not x:
            assert_bf16_accuracy(got, low, high)
        else:
            error, baseline, scale = (
                torch.linalg.vector_norm(t, dim=-1) for t in (got - high, low - high, high)
            )
            assert (error <= 2 * baseline + torch.finfo(torch.bfloat16).eps * scale).all()


def exact_weight(weight: modelopt.Projection) -> torch.Tensor:
    return dequant_nvfp4(weight) if isinstance(weight, modelopt.NVFP4) else weight.double()


def check_projection(actual: torch.Tensor, weight: modelopt.Projection, x: torch.Tensor) -> None:
    """One BF16 rounding of an FP32 K reduction of exact products."""
    w, x = exact_weight(weight), x.double()
    expected = F.linear(x, w)
    slack = 2e-6 * F.linear(x.abs(), w.abs())
    half_ulp = torch.finfo(torch.bfloat16).eps / 2 * expected.abs()
    assert ((actual.double() - expected).abs() <= half_ulp + slack).all()


@pytest.mark.parametrize("batch", range(5))
def test_w4_draft_fits_sm100_resources(batch):
    op = W4DraftKernel.get_or_build(1e-5, batch, **STRICT_CHECKS)
    assert op.fixed_tokens == TOKENS * max(1, batch)
    sizes = {
        "A": op.w.n * op.w.producer.tx_bytes,
        "B": op.b.n * op.b.producer.tx_bytes,
        "DB": 4 * prod(draft_sm100.DB_SHAPE),
        "Codes": op.raw.n * 2 * prod(CODES) * 2,
        "Scales": op.raw.n * 2 * prod(SCALES),
    }
    usage = SMEM_HEADROOM
    for buf in op.smem_plan.buffers.values():
        if buf.overlaps is None:
            usage += -usage % buf.align + sizes[buf.name]
    assert usage <= SMEM_BYTES
    assert op.tmem_plan.used_cols <= op.tmem_plan.alloc_cols == 512
    op.describe()
    assert op.num_warps == 20


@pytest.mark.usefixtures("seed_torch", "release_cuda_memory", "requires_b200")
@torch.no_grad()
def test_projection_phases_match_exact_nvfp4():
    weights = assistant(1)
    block = weights.layers[0]
    cache = ref.Cache.empty(weights.config, 64, device="cuda")
    stack = w4_layers(weights, cache)
    x = torch.randn(TOKENS, weights.config.hidden_size, device="cuda", dtype=torch.bfloat16)
    stack(x, torch.zeros(1, device="cuda", dtype=torch.long))
    norm, proj, _, _, _, _, act, delta, _ = stack.scratch
    conv = block.mlp_conv
    # The scratch keeps the MLP's inputs: its normalized residual and delta row.
    check_projection(delta, conv.kernel_projection, norm)
    split = delta.view(TOKENS, 2, 2, -1)
    prepared = grouped_conv_ref(norm, conv.base_kernel[0], split[:, 0], TOKENS, 16)
    gate, up = (
        F.linear(prepared.double(), exact_weight(w)).float().bfloat16().float()
        for w in (block.gate_proj, block.up_proj)
    )
    # regmath.swiglu rounds gate, up, SiLU and their product to BF16 separately. An FP32
    # K reduction can move an operand next to a BF16 tie by one ulp, or a canceling up.
    silu = (gate / (1 + torch.exp(-gate))).bfloat16().float()
    expected = (silu * up).bfloat16()
    assert (act != expected).float().mean() < 1e-2
    bound = (gate.abs() + 1) * (up.abs() / 32 + 1e-4)
    assert ((act.float() - expected.float()).abs() <= bound).all()
    check_projection(proj, block.down_proj, act)


@pytest.mark.usefixtures(
    "seed_torch", "fp32_bf16_matmul_reductions", "release_cuda_memory", "requires_b200"
)
@pytest.mark.parametrize("layers", [1, 5])
@torch.no_grad()
def test_stack_replays_match_oracle(layers):
    weights = assistant(layers)
    window = weights.config.sliding_window
    cache = ref.Cache.empty(weights.config, window + 17 + TOKENS, device="cuda")
    stack = w4_layers(weights, cache)
    x = torch.randn(TOKENS, weights.config.hidden_size, device="cuda", dtype=torch.bfloat16)
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    graph, result = capture_layer_graph(stack, x, pos)
    assert result is x

    kv = (cache.k, cache.v)
    split_start = draft_sm100.SPLIT_MIN_KEYS - TOKENS
    # Around the first block, the split-KV threshold and the window's edge.
    for start in (0, 128, 117, split_start - 1, split_start, window + 17, window - 1):
        pos.fill_(start)
        first = max(0, start - window)
        # Poison everything outside the block's window, and the rows it appends.
        for tensor in kv:
            tensor.fill_(torch.nan)
            tensor[:, first:start].uniform_(-1, 1)
        x.normal_()
        expected = eager(weights, cache, x, start)
        exact = precise_block(weights, cache, x, start)
        for tensor in stack.scratch:
            tensor.fill_(torch.nan)
        # Include partially active writer cohorts at both counter boundaries.
        if start == 128:
            stack.state.fill_(-8)
        elif start == 117:
            stack.state.fill_(2**31 - 8)
        graph.replay()
        check_block(cache, x, start, expected, exact)
        for tensor in kv:
            assert tensor[:, :first].isnan().all() and tensor[:, start + TOKENS :].isnan().all()


@pytest.mark.parametrize("slots,layers", [(1, 1), (2, 1), (3, 1), (4, 1), (2, 3), (4, 2)])
@pytest.mark.usefixtures(
    "seed_torch", "fp32_bf16_matmul_reductions", "release_cuda_memory", "requires_b200"
)
@torch.no_grad()
def test_batch_replays_match_oracle(record_compiles, slots, layers):
    config = DFlash2Config(num_hidden_layers=layers, vocab_size=256, target_layer_ids=(0,))
    # Slots on either side of the split-KV threshold and the window's edge share a grid.
    starts = ((495, 0, 12, 29), (0, 496, 2048, 4080), (4080, 1, 0, 2047), (1, 2, 3, 4))
    check_replay(record_compiles, config, True, slots, starts, W4DraftKernel)


@pytest.mark.parametrize("slots", [None, 4])
@pytest.mark.usefixtures(
    "seed_torch", "fp32_bf16_matmul_reductions", "release_cuda_memory", "requires_b200"
)
@torch.no_grad()
def test_real_assistant_layers_match_oracle(slots):
    if not REAL.is_dir():
        pytest.skip("the pinned NVFP4 assistant is not cached")
    weights = dflash.load_dflash2_weights(REAL, device="cuda")
    window = weights.config.sliding_window
    batch, capacity = slots or 1, window + 64
    cache = ref.Cache.empty(weights.config, capacity, device="cuda", sequences=slots)
    pos = torch.zeros(batch, device="cuda", dtype=torch.int32 if slots else torch.long)
    offsets = torch.arange(TOKENS, device="cuda")
    bases = torch.arange(batch, device="cuda")[:, None] * capacity

    def blocks(kv: ref.Cache) -> list[ref.Cache]:
        return [kv.slot(b) for b in range(batch)] if slots else [kv]

    for starts in ((3, window + 40, 600, 0), (window + 40, 3, 17, 500)):
        starts = starts[:batch]
        pos.copy_(pos.new_tensor(starts))
        for tensor in (cache.k, cache.v):
            tensor.fill_(torch.nan)
        for block, start in zip(blocks(cache), starts, strict=True):
            for tensor, std in ((block.k, 1.45), (block.v, 1.4)):
                tensor[:, max(0, start - window) : start].normal_(std=std)
        # An anchor and 15 copies of one mask row per block, at the embedding's scale.
        x = torch.randn(batch, TOKENS, weights.config.hidden_size, device="cuda")
        x = x.mul_(0.0625).bfloat16()
        x[:, 2:] = x[:, 1:2]
        x = x.flatten(0, 1)
        # Synthetic noise is chaotic over five layers. Give each layer the oracle's input.
        for i, layer_weights in enumerate(weights.layers):
            one = replace(weights, layers=(layer_weights,))
            kv = ref.Cache(cache.k[i : i + 1], cache.v[i : i + 1])
            oracle = ref.Cache(kv.k.clone(), kv.v.clone())
            exact = [
                precise_block(one, block, rows, start)
                for block, rows, start in zip(blocks(kv), x.view(batch, TOKENS, -1), starts)
            ]
            expected = dflash.denoise_blocks(one, oracle, x.clone(), pos, offsets, bases)
            actual = x.clone()
            stack = w4_layers(one, kv)
            stack(actual, pos)
            for b, start in enumerate(starts):
                rows, new = slice(b * TOKENS, (b + 1) * TOKENS), slice(start, start + TOKENS)
                low = blocks(oracle)[b]
                check_block(
                    blocks(kv)[b],
                    actual[rows],
                    start,
                    (expected[rows], low.k[:, new], low.v[:, new]),
                    exact[b],
                    # The trained residual has one channel hundreds of times the rest. Its
                    # error is a single sample in either kernel, not a budget for the other.
                    peak=False,
                )
            x = expected

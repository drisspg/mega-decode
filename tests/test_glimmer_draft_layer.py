"""DFlash-2 grouped convolution and cooperative noise layers against independent oracles."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from attn_gym.warpdrive import Local, SmemPlan, WarpSpecialized, role
from attn_gym.warpdrive.cache import compile_tvm_ffi, make_fake_compact_tensor
from cuda.bindings import driver as cuda
from cutlass import BFloat16, cute

from mega_decode.glimmer import dflash, draft_conv, layer, modelopt, ref
from mega_decode.glimmer.draft_sm100_tmem import BatchDraftKernel
from mega_decode.megakernel.constants import COMPUTE_WARPS
from mega_decode.megakernel.device import Hardware

from .test_glimmer_dflash import dequant_nvfp4, make_dflash2_state
from .test_glimmer_layer import capture_layer_graph
from .test_glimmer_ref import assert_bf16_accuracy


@pytest.mark.parametrize(
    "capability,sms,fused_batch",
    [((10, 3), 152, True), ((10, 0), 132, False), ((12, 1), 48, False)],
)
def test_draft_dispatch(monkeypatch, capability, sms, fused_batch):
    monkeypatch.setattr(layer, "hardware", lambda device: Hardware(capability, sms, 101376))
    config = dflash.DFlash2Config()
    solo = ref.Cache.empty(config, 16, device="meta")
    assert layer.draft_fast_path(config, solo)
    assert not layer.draft_fast_path(replace(config, head_dim=64), solo)
    for slots in (1, 4, 5):
        cache = ref.Cache.empty(config, 16, device="meta", sequences=slots)
        assert layer.draft_fast_path(config, cache) == (fused_batch and slots <= 4)
    oversized = ref.Cache.empty(config, 1 << 20, device="meta", sequences=2)
    assert not layer.draft_fast_path(config, oversized)
    # Whatever the kernels reject falls back instead of raising in ``DraftLayers``.
    for unsupported in (
        ref.Cache.empty(config, 15, device="meta"),  # less than one noise block
        ref.Cache.empty(config, 16, device="cpu"),
    ):
        assert not layer.draft_fast_path(config, unsupported)


def test_draft_keeps_the_oracle_off_the_kernels_hardware(monkeypatch):
    monkeypatch.setattr(layer, "hardware", lambda device: Hardware((9, 0), 132, 233472))
    config = dflash.DFlash2Config()
    assert not layer.draft_fast_path(config, ref.Cache.empty(config, 16, device="meta"))


class ConvProbe(WarpSpecialized):
    def __init__(self, vectorized: bool):
        self.vectorized = vectorized
        self.smem_plan = SmemPlan()

    @role(warps=range(COMPUTE_WARPS), raw=True)
    @cute.jit
    def compute(self, p, me: Local):
        src, prepared, residual, base, delta = p.tensors
        t = cute.arch.block_idx()[0]
        draft_conv.apply(src, prepared, base, delta, t, me, False, self.vectorized)
        draft_conv.apply(src, residual, base, delta, t, me, True, self.vectorized)

    @cute.kernel
    def kernel(self, tensors):
        self.begin_roles(layouts={})
        self.run_roles(SimpleNamespace(tensors=tensors))

    @cute.jit
    def __call__(self, tensors: tuple, stream: cuda.CUstream):
        self.kernel.set_name_prefix("glimmer_conv_probe")
        self.kernel(tensors).launch(
            **self.launch_config(grid=(tensors[0].shape[0], 1, 1)), stream=stream
        )


def test_grouped_conv_and_residual_are_bitwise(requires_sm100_or_sm121):
    torch.manual_seed(0)
    tokens, h = 32, 6656
    shapes = ((tokens, h),) * 3 + ((2, 2, h), (tokens, h // 4))
    run = compile_tvm_ffi(
        ConvProbe(vectorized=requires_sm100_or_sm121.gb10),
        tuple(make_fake_compact_tensor(BFloat16, shape) for shape in shapes),
        name="glimmer_conv_probe",
        gpu_arch=requires_sm100_or_sm121.gpu_arch,
    )
    args = tuple(torch.randn(shape, device="cuda", dtype=torch.bfloat16) for shape in shapes)
    src, prepared, residual, base, delta = args
    src[15].fill_(torch.nan)
    coeff = delta.view(tokens, 2, 2, h // 16)
    before, after = [dflash.grouped_conv(src, base[i], coeff[:, i], 16, 16) for i in range(2)]
    expected = residual + after
    run(args)
    for result, want in ((prepared, before), (residual, expected)):
        assert result[15].isnan().all()
        valid = torch.arange(tokens, device="cuda") != 15
        assert torch.equal(result[valid].view(torch.int16), want[valid].view(torch.int16))


def precise_block(
    weights: dflash.DFlash2Weights, cache: ref.Cache, x: torch.Tensor, start: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP64 residual and newly appended KV, starting from the exact same BF16 prefix."""
    cfg = weights.config
    positions = torch.arange(start, start + len(x), dtype=torch.double, device=x.device)
    first = max(0, start - cfg.sliding_window)
    keys = torch.arange(first, start + len(x), device=x.device)
    mask = (positions[:, None] - keys).abs() <= cfg.sliding_window
    phase = (positions[:, None] * weights.inv_freq.double()).repeat(1, 2)[:, None]
    x = x.double()

    def norm(y, w):
        return F.rms_norm(y, w.shape, w.double(), cfg.rms_norm_eps)

    def linear(y, w):
        matrix = dequant_nvfp4(w) if isinstance(w, modelopt.NVFP4) else w.double()
        return F.linear(y, matrix)

    def rotated(y, w):
        heads = norm(y.view(len(y), -1, cfg.head_dim), w)
        return ref.rotate(heads, phase.cos(), phase.sin())

    def prepare(y, conv):
        delta = linear(y, conv.kernel_projection).view(len(y), 2, 2, -1)
        return conv.base_kernel.double() + delta.repeat_interleave(conv.group_size, dim=-1)

    def apply(y, coeff):
        result = y * coeff[:, 0]
        result[1:] += y[:-1] * coeff[1:, 1]
        return result

    blocks = []
    for i, block in enumerate(weights.layers):
        y = norm(x, block.input_layernorm)
        coeff = prepare(y, block.attention_conv)
        y = apply(y, coeff[:, 0])
        q = rotated(linear(y, block.q_proj), block.q_norm)
        k = rotated(linear(y, block.k_proj), block.k_norm)
        v = linear(y, block.v_proj).view_as(k)
        blocks.append((k, v))
        kv = [
            torch.cat((old[i, first:start].double(), new)).transpose(0, 1)
            for old, new in ((cache.k, k), (cache.v, v))
        ]
        attn = F.scaled_dot_product_attention(q.transpose(0, 1), *kv, mask, enable_gqa=True)
        x += apply(linear(attn.transpose(0, 1).flatten(1), block.o_proj), coeff[:, 1])
        y = norm(x, block.post_attention_layernorm)
        coeff = prepare(y, block.mlp_conv)
        y = apply(y, coeff[:, 0])
        act = F.silu(linear(y, block.gate_proj)) * linear(y, block.up_proj)
        x += apply(linear(act, block.down_proj), coeff[:, 1])
    return x, *(torch.stack(t) for t in zip(*blocks, strict=True))


@pytest.mark.parametrize("quantized", [False, True], ids=["bf16", "w4a16"])
@pytest.mark.parametrize("slots,depth", [(None, 1), (3, 5)])
@pytest.mark.usefixtures("requires_sm100_or_sm121", "seed_torch", "fp32_bf16_matmul_reductions")
@torch.no_grad()
def test_noise_stack_replay(record_compiles, quantized, slots, depth):
    # A single packed K box must zero-fill, not repeat three times. A wider
    # batched Down also exercises a partial second stage.
    config = dflash.DFlash2Config(
        num_hidden_layers=depth,
        hidden_size=256 if slots is None else 512,
        intermediate_size=1536,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        target_layer_ids=(0, 1),
        sliding_window=37,
    )
    starts = ((0, 37, 4080), (37, 4080, 0), (4080, 1, 36), (1, 12, 11))
    check_replay(record_compiles, config, quantized, slots, starts, layer.LayerKernel)


@pytest.mark.parametrize("slots", [1, 2, 3, 4])
@pytest.mark.usefixtures(
    "requires_b200", "seed_torch", "release_cuda_memory", "fp32_bf16_matmul_reductions"
)
@torch.no_grad()
def test_sm100_batch_replay(record_compiles, slots):
    # Two layers: the second starts from the first one's scratch.
    config = dflash.DFlash2Config(num_hidden_layers=2, vocab_size=256, target_layer_ids=(0,))
    # Choose the split uniformly across the grid even if the longest prefix
    # is not slot 0. A one-tile slot must not read unused partials.
    starts = ((495, 0, 12, 29), (0, 496, 2048, 4080), (4080, 1, 0, 2047), (1, 2, 3, 4))
    check_replay(record_compiles, config, False, slots, starts, BatchDraftKernel)


def check_replay(record_compiles, config, quantized, slots, positions, kernel):
    weights = dflash.dflash2_weights_from_state_dict(
        config,
        make_dflash2_state(config, device="cuda", quantized=quantized),
        quantized=quantized,
    )
    batch, capacity = slots or 1, 4096
    cache, oracle = (
        ref.Cache.empty(config, capacity, device="cuda", sequences=slots) for _ in range(2)
    )
    stack = layer.DraftLayers(weights, cache)
    assert isinstance(stack.op, kernel)
    listed = set(stack.kernels())
    # Capacity and depth are runtime values, not compile specializations.
    shorter = ref.Cache.empty(config, 128, device="cuda", sequences=slots)
    short = layer.DraftLayers(replace(weights, layers=weights.layers[:1]), shorter)
    compile_layer = layer.compile_layer
    calls = record_compiles(layer)
    offsets = torch.arange(16, device="cuda")
    bases = torch.arange(batch, device="cuda")[:, None] * capacity
    pos = torch.zeros(batch, device="cuda", dtype=torch.int32 if slots else torch.long)
    x = torch.empty(batch * 16, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    graph, result = capture_layer_graph(stack, x.zero_(), pos)
    assert result is x
    assert calls == listed
    misses = compile_layer.cache_info().misses
    short(x, pos)
    assert compile_layer.cache_info().misses == misses
    for starts in positions:
        pos.copy_(pos.new_tensor(starts[:batch]))
        x.normal_()
        for scratch in stack.scratch:
            scratch.fill_(torch.nan)
        for tensor in (cache.k, cache.v):
            tensor.fill_(torch.nan)
        bounds = []
        for b, start in enumerate(starts[:batch]):
            slot = cache.slot(b) if slots else cache
            for tensor in (slot.k, slot.v):
                tensor[:, max(0, start - config.sliding_window) : start].normal_()
            bounds.append(precise_block(weights, slot, x.view(batch, 16, -1)[b], start))
        oracle.k.copy_(cache.k)
        oracle.v.copy_(cache.v)
        eager = dflash.denoise_blocks(weights, oracle, x, pos, offsets, bases)
        graph.replay()
        for b, (high, high_k, high_v) in enumerate(bounds):
            rows = slice(16 * b, 16 * (b + 1))
            assert_bf16_accuracy(result[rows], eager[rows], high)
            start, end = starts[b], starts[b] + 16
            slot, ref_slot = (c.slot(b) if slots else c for c in (cache, oracle))
            for got, low, precise in ((slot.k, ref_slot.k, high_k), (slot.v, ref_slot.v, high_v)):
                assert_bf16_accuracy(got[:, start:end], low[:, start:end], precise)
                for untouched in (slice(None, start), slice(end, None)):
                    assert torch.equal(
                        got[:, untouched].view(torch.int16), low[:, untouched].view(torch.int16)
                    )

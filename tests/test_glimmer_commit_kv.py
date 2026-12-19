"""DFlash context KV projections: one graph node, all layers, BF16 and W4A16_NVFP4."""

import pytest
import torch
import torch.nn.functional as F

from mega_decode.glimmer import commit_kv, modelopt, ref
from mega_decode.glimmer.commit_kv import CommitKV, CommitKVKernel
from mega_decode.glimmer.dflash import (
    DFlash2Config,
    _rms_norm,
    _rotary_angles,
    dflash2_weights_from_state_dict,
)
from mega_decode.megakernel.bench_support import capture

from .test_glimmer_dflash import dequant_nvfp4, make_dflash2_state
from .test_glimmer_ref import assert_bf16_accuracy


@pytest.fixture
def single_head(requires_cuda):
    config = DFlash2Config(
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        vocab_size=256,
        mask_token_id=255,
        target_layer_ids=(0,),
        selector_rank=32,
        selector_top_k=8,
    )
    return dflash2_weights_from_state_dict(config, make_dflash2_state(config, device="cuda"))


@pytest.mark.parametrize("taps", [48, 49])
def test_fc_beyond_int32_offsets_commits_in_pytorch(taps):
    """A 6656-wide FC over 49 taps has more than 2**31 elements: the commit kernels refuse it
    before any weights exist, so the drafter commits in PyTorch."""
    config = DFlash2Config(head_dim=128, target_layer_ids=tuple(range(taps)))
    assert config.hidden_size == 6656
    assert commit_kv.supported(config, 16) == (taps == 48)


@torch.no_grad()
def test_commit_kv_skips_out_of_bounds_positions(single_head):
    backing = ref.Cache.empty(single_head.config, 4, device="cuda", sequences=3)
    commit = CommitKV(single_head, backing.slot(1), 4)
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    positions = torch.tensor([0, -1, 4, 3], device=x.device)
    for kv in (backing.k, backing.v):
        kv.fill_(torch.inf)
    commit(x, positions)
    for kv in (backing.k, backing.v):
        assert kv[:, [0, 2]].isinf().all()
        assert kv[:, 1, [0, 3]].isfinite().all()
        assert kv[:, 1, 1:3].isinf().all()


@torch.no_grad()
def test_commit_kv_long_context(single_head):
    # The final 128-wide row starts beyond 2**31 elements. Touch only four rows.
    config = single_head.config
    capacity = 2**24 + 64
    cache = ref.Cache.empty(config, capacity, device="cuda")
    positions = torch.tensor([1, 2**20 - 1, 2**24 + 1, capacity - 1], device=cache.k.device)
    # Signs and one nonzero per projection row make the dots and sum of squares exact.
    x = torch.randint(2, (4, 256), device=cache.k.device).bfloat16().mul_(2).sub_(1)
    (layer,) = single_head.layers
    eye = torch.eye(128, 256, device=x.device, dtype=x.dtype)
    layer.k_proj.copy_(eye)
    layer.v_proj.copy_(eye.roll(128, dims=1))
    CommitKV(single_head, cache, 4)(x, positions)

    cos, sin = _rotary_angles(positions, single_head.inv_freq)
    k = _rms_norm(x[:, None, :128], layer.k_norm, config.rms_norm_eps)
    assert torch.equal(cache.k[0, positions], ref.rotate(k, cos, sin))
    assert torch.equal(cache.v[0, positions], x[:, None, 128:])


@pytest.mark.usefixtures("requires_cuda", "fp32_bf16_matmul_reductions")
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize(
    "h,heads,layers,tokens,sequences,stripes",
    [
        (256, 2, 2, 16, None, None),  # Exactly one 128-byte box per packed weight row.
        (512, 2, 1, 2, None, None),
        (512, 2, 5, 7, None, None),
        (512, 2, 5, 7, 3, None),
        (6656, 8, 5, 16, None, None),
        # Four CTAs a head, no W4 pairing: each takes its own tiles and block scales.
        (6656, 8, 5, 16, None, 4),
        (6656, 8, 5, 9, 2, None),
        (6656, 8, 5, 16, 3, None),  # One per-slot wave on B200.
        (6656, 8, 5, 9, 4, None),  # W4 multicast with a partial final row block.
        (6656, 8, 5, 16, 4, None),
        (6656, 8, 5, 9, 9, None),
    ],
)
@torch.no_grad()
def test_commit_kv_replay(
    request, monkeypatch, quantized, h, heads, layers, tokens, sequences, stripes
):
    torch.manual_seed(14)
    if stripes is not None:
        request.getfixturevalue("requires_b200")  # The only grid that splits heads.
        build = CommitKVKernel.get_or_build
        monkeypatch.setattr(
            CommitKVKernel,
            "get_or_build",
            lambda *args, **kw: build(*args, **kw | {"stripes": stripes}),
        )
    config = DFlash2Config(
        hidden_size=h,
        intermediate_size=256,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        head_dim=128,
        vocab_size=256,
        mask_token_id=255,
        target_layer_ids=(0,),
        selector_rank=32,
        selector_top_k=8,
    )
    state = make_dflash2_state(config, quantized=quantized, device="cuda")
    if quantized:
        # Make selecting the wrong projection's scalar scale observable.
        for i in range(layers):
            for j, projection in enumerate(("k", "v")):
                key = f"layers.{i}.self_attn.{projection}_proj.weight_scale_2"
                state[key].mul_(1 + 2 * i + j)
    weights = dflash2_weights_from_state_dict(config, state, quantized=quantized)
    if sequences is None:
        cache = ref.Cache.empty(config, 4096, device="cuda")
    else:
        # Nonzero base and a gap between layers, as when running only active slots.
        backing = ref.Cache.empty(config, 4096, device="cuda", sequences=sequences + 2)
        backing.k.fill_(torch.inf)
        backing.v.fill_(torch.inf)
        cache = backing.slot(slice(1, -1))
    commit = CommitKV(weights, cache, tokens)
    rows = tokens * (sequences or 1)
    x = torch.randn(rows, h, device="cuda", dtype=torch.bfloat16)
    stride = 2 if tokens == 7 else 1
    positions = torch.arange(rows * stride, device=x.device)[stride - 1 :: stride]
    graph = capture(lambda: commit(x, positions), reps=1, device=x.device).graph
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        graph.replay()
        torch.cuda.synchronize()
    events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert len(events) == 1 and "commit_kv" in events[0].name

    keys, values = (kv.view(layers, -1, heads, 128) for kv in (cache.k, cache.v))
    row = torch.arange(rows, device=x.device)
    for start in (cache.max_len - 2 * tokens + 1, 0):
        # Each sequence writes different data at the same logical RoPE positions.
        positions.copy_(start + 2 * ((row + 1) % tokens))
        slots = (row // tokens) * cache.max_len + positions
        x.normal_()
        x[0].mul_(2**-9)  # Make the K norm epsilon matter.
        cache.k.fill_(torch.nan)
        cache.v.fill_(torch.nan)
        graph.replay()
        untouched = torch.ones(keys.size(1), device=x.device, dtype=torch.bool)
        untouched[slots] = False
        assert keys[:, untouched].isnan().all() and values[:, untouched].isnan().all()

        cos, sin = _rotary_angles(positions, weights.inv_freq)
        angle = (positions[:, None, None] * weights.inv_freq.double()).repeat(1, 1, 2)
        shape = (rows, heads, 128)
        for i, layer in enumerate(weights.layers):
            eager_k = ref.rotate(
                _rms_norm(
                    ref.linear(x, layer.k_proj).view(shape), layer.k_norm, config.rms_norm_eps
                ),
                cos,
                sin,
            )
            eager_v = ref.linear(x, layer.v_proj).view(shape)
            wk = (
                dequant_nvfp4(layer.k_proj, torch.float64)
                if isinstance(layer.k_proj, modelopt.NVFP4)
                else layer.k_proj.double()
            )
            wv = (
                dequant_nvfp4(layer.v_proj, torch.float64)
                if isinstance(layer.v_proj, modelopt.NVFP4)
                else layer.v_proj.double()
            )
            k = F.linear(x.double(), wk).view(shape)
            k = F.rms_norm(k, (128,), layer.k_norm.double(), config.rms_norm_eps)
            precise_k = ref.rotate(k, angle.cos(), angle.sin())
            precise_v = F.linear(x.double(), wv).view(shape)
            assert_bf16_accuracy(keys[i, slots], eager_k, precise_k)
            assert_bf16_accuracy(values[i, slots], eager_v, precise_v)

        # A rejection poisons only that slot's suffix. Check both writes by
        # sentinel: K's integer BF16 rounding can turn NaNs into signed zeros.
        accepted = row % tokens <= row // tokens
        live = slots[accepted]
        before = keys[:, live], values[:, live]
        rejected = slots[~accepted]
        keys[:, rejected] = torch.inf
        values[:, rejected] = torch.inf
        x[~accepted] = torch.nan
        graph.replay()
        for kv, expected in zip((keys, values), before, strict=True):
            assert torch.equal(kv[:, live], expected)
            assert not kv[:, rejected].isinf().any()
        assert values[:, rejected].isnan().all()
        if sequences is not None:
            for kv in (backing.k, backing.v):
                assert kv[:, [0, -1]].isinf().all()

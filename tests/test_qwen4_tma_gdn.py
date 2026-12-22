"""Reusing a fused TMA half across layers must not reuse another layer's ready tiles."""

from dataclasses import replace

import pytest
import torch

from mega_decode.megakernel.device import capture_graph, current_device
from mega_decode.megakernel.launch import tagged_values
from mega_decode.qwen4 import ref
from mega_decode.qwen4.tma_gdn import BlockGdnHalf

from .test_qwen4_block_gdn import CONFIG, check_rows, fp32_weights, reference
from .test_qwen4_gdn_state import oracle as state_oracle

pytestmark = pytest.mark.usefixtures(
    "requires_qwen4_gpu", "release_cuda_memory", "fp32_bf16_matmul_reductions"
)


@pytest.mark.parametrize("tokens,checked", [(2, True), (3, False), (4, False), (8, False)])
@torch.inference_mode()
def test_two_layers_share_tma_workspace_across_rewind(tokens, checked):
    torch.manual_seed(0)
    # One graph alternates between unrelated weights and caches on the same half. Stale
    # flags can pass a single-layer replay if its scratch already holds the desired value.
    half = BlockGdnHalf(CONFIG, tokens, checked=checked, device="cuda")
    [(compile_fn, op, *args)] = half.kernels()
    compile_fn(op, *args)
    assert op.checks().channels["w"].tma == "verified"
    layers = []
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    for seed in (501, 502):
        layer = ref.random_weights(CONFIG, seed=seed, device="cuda").layers[0]
        h = torch.empty((tokens, CONFIG.hc_size), dtype=torch.bfloat16, device="cuda")
        cache = ref.Qwen4Cache.empty(CONFIG, 36, device="cuda")
        conv, state = cache.conv[0].fill_(torch.nan), cache.state[0].fill_(torch.nan)
        layers.append((layer.attn_hc, layer.mixer, conv, state, h, torch.empty_like(h)))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for hc, w, conv, state, h, out in layers:
            half(hc, w, conv, state, h, pos, out)
    # Only the first row of the previous block is accepted. Poison every discarded row.
    for start in (0, 1, 2):
        pos.fill_(start)
        idx = torch.arange(start, start + tokens, device="cuda")
        lows, highs = [], []
        for hc, w, conv, state, h, out in layers:
            h.normal_()
            out.fill_(torch.nan)
            conv[idx % ref.CONV_RING] = torch.nan
            state[idx % ref.STATE_RING] = torch.nan
            lows.append(reference(hc, w, h, start, conv, state))
            highs.append(
                reference(fp32_weights(hc), fp32_weights(w), h.float(), start, conv, state)
            )
        graph.replay()
        for low, high, (_, _, conv, state, _, out) in zip(lows, highs, layers):
            rows = (out, conv[idx % ref.CONV_RING], state[idx % ref.STATE_RING])
            for actual, eager, promoted in zip(rows, low, high):
                check_rows(actual, eager, promoted)


@torch.inference_mode()
def test_wide_recurrence_matches_fp64_through_ring_wrap(requires_b200):
    device = current_device()
    layer = ref.random_weights(CONFIG, seed=501, device=device).layers[0]
    w = layer.mixer
    half = BlockGdnHalf(CONFIG, 8, device=device)
    cache = ref.Qwen4Cache.empty(CONFIG, 40, device=device)
    rng = torch.Generator(device=device).manual_seed(84)
    conv, state = cache.conv[0], cache.state[0]
    conv.normal_(generator=rng)
    state.normal_(generator=rng)
    h = w.qkv.new_empty(8, CONFIG.hc_size).normal_(generator=rng)
    start = ref.CONV_RING - 1
    pos = torch.tensor([start], device=device, dtype=torch.int32)
    half(layer.attn_hc, w, conv, state, h, pos, torch.empty_like(h))

    # Isolate the recurrence from projection and convolution rounding. All inputs below
    # are BF16, including the rounded sigmoid gate; the state itself stays FP32.
    def rows(name):
        return tagged_values(half.shell.buffers[name]).view(8, -1).bfloat16()

    qkv, a, b = rows("qkv"), rows("aa"), rows("bb")
    eager = state[(start - 1) % ref.STATE_RING]
    precise = eager.double()
    for i in range(8):
        _, updated = state_oracle(w, qkv[i], a[i], b[i], eager)
        eager = updated[0]
        _, key, value = qkv[i].double().split((2048, 2048, 4096))
        key = ref.l2norm(key.view(16, 128)).repeat_interleave(2, dim=0)
        decay = -w.A_log.double().exp() * torch.nn.functional.softplus(a[i].double() + w.dt_bias)
        precise = precise * decay.exp()[:, None, None]
        delta = value.view(32, 128) - (precise * key[:, :, None]).sum(1)
        precise += key[:, :, None] * (delta * b[i].sigmoid().double()[:, None])[:, None, :]
        actual = state[(start + i) % ref.STATE_RING]
        check_rows(actual, eager, precise)


@pytest.mark.parametrize(
    "sequences,steps,hidden",
    [
        (2, 1, 2048),
        (3, 1, 2048),
        (4, 1, 2048),
        (2, 2, 2048),
        (3, 2, 2048),
        (4, 2, 2048),
        (3, 2, 512),
    ],
)
@torch.inference_mode()
def test_independent_recurrences_and_rewind(sequences, steps, hidden):
    config = replace(CONFIG, hidden_size=hidden)
    device = current_device()
    rows = sequences * steps
    layer = ref.random_weights(config, seed=501, device=device).layers[0]
    hc, w = layer.attn_hc, layer.mixer
    half = BlockGdnHalf(config, rows, device=device, sequences=sequences)
    solo = BlockGdnHalf(config, 2, device=device)
    rng = torch.Generator(device=device).manual_seed(7)
    h = w.qkv.new_empty(rows, config.hc_size)
    out = torch.empty_like(h)
    pos = torch.zeros(sequences, device=device, dtype=torch.int32)
    conv = h.new_zeros(sequences, ref.CONV_RING, config.linear_conv_dim)
    state = h.new_zeros(
        sequences,
        ref.STATE_RING,
        config.linear_v_heads,
        config.linear_k_dim,
        config.linear_v_dim,
        dtype=torch.float32,
    )

    def run():
        half(hc, w, conv, state, h, pos, out)

    h.zero_()
    graph, _ = capture_graph(device, run, run)
    conv.normal_(generator=rng)
    state.normal_(generator=rng)
    conv[0].fill_(torch.nan)
    state[0].fill_(torch.nan)
    # The second sequence crosses both rings, then reuses its slot. A two-row
    # verifier may accept a different number of rows in each sequence.
    for starts in ((0, 31, 1, 15), (1, 31 + steps, 2, 16), (2, 0, 3, 17)):
        pos.copy_(pos.new_tensor(starts[:sequences]))
        h.normal_(generator=rng)
        expected_conv, expected_state = conv.clone(), state.clone()
        graph.replay()
        for i, start in enumerate(starts[:sequences]):
            x = h[i * steps : (i + 1) * steps]
            if steps == 1:
                x = x.repeat(2, 1)
            y = torch.empty_like(x)
            solo(hc, w, expected_conv[i], expected_state[i], x, pos[i : i + 1], y)
            assert torch.equal(out[i * steps : (i + 1) * steps], y[:steps])
            for ring, expected in ((conv, expected_conv), (state, expected_state)):
                idx = torch.arange(start, start + steps, device=device) % ring.shape[1]
                assert torch.equal(ring[i, idx], expected[i, idx])

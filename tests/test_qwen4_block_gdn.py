"""A speculative GDN half writes every block row and its rewindable convolution/state."""

from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import torch

from mega_decode.qwen4 import ref
from mega_decode.qwen4.tma_gdn import BlockGdnHalf

from .qwen4_tiny import compare_logits

pytestmark = pytest.mark.usefixtures(
    "requires_sm100", "release_cuda_memory", "fp32_bf16_matmul_reductions"
)
CONFIG = replace(ref.KERNEL_TEST_CONFIG, layer_types=(ref.LINEAR,), ple_layers=(), num_experts=8)


def fp32_weights(obj):
    return replace(obj, **{f.name: getattr(obj, f.name).float() for f in fields(obj)})


def reference(hc, w, h, start, conv, state):
    positions = torch.arange(start, start + h.shape[0], device=h.device)
    # Independent copies: the oracle writes all rows in both rings.
    cache = SimpleNamespace(conv=conv[None].to(h.dtype, copy=True), state=state[None].clone())
    x, weights = ref.hyper_connection(CONFIG, hc, h)
    body = ref.linear_attention(CONFIG, w, cache, 0, x, positions, start, recurrent=True)
    return (
        ref.inject(h, body, weights),
        cache.conv[0, positions % ref.CONV_RING],
        cache.state[0, positions % ref.STATE_RING],
    )


def check_rows(actual, eager, high):
    # Per-token, including each intermediate recurrent state. Allow at most twice eager
    # bf16's max and RMS error to the promoted-input oracle (the repo's GEMV budget).
    for row, expected, fp32 in zip(actual, eager, high):
        metrics = compare_logits(row.reshape(-1), expected.reshape(-1), fp32.reshape(-1))
        assert metrics["passed"], metrics


@pytest.mark.parametrize("tokens,checked", [(2, False), (4, False), (4, True)])
@torch.no_grad()
def test_block_gdn_checks_every_intermediate_state_and_rewinds(tokens, checked):
    layer = ref.random_weights(CONFIG, seed=501, device="cuda").layers[0]
    hc, w = layer.attn_hc, layer.mixer
    hc32, w32 = fp32_weights(hc), fp32_weights(w)
    rng = torch.Generator(device="cuda").manual_seed(92)
    h = w.qkv.new_empty(tokens, CONFIG.hc_size)
    output = torch.empty_like(h)
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    cache = ref.Qwen4Cache.empty(CONFIG, 36, device="cuda")
    conv, state = cache.conv[0], cache.state[0]
    half = BlockGdnHalf(CONFIG, tokens, checked=checked, device="cuda")
    [(compile_half, op, *args)] = half.kernels()
    compile_half(op, *args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        half(hc, w, conv, state, h, pos, output)

    for case, now in enumerate((0, 31, 32, 31)):
        # 31 writes around both rings; 32 rewinds to the first verified row, *not* the
        # final one. A discarded write can't make the repeated position nondeterministic.
        if now == 0:
            state.fill_(torch.nan)
            conv.fill_(torch.nan)
        elif case == 1:
            state[30 % ref.STATE_RING].normal_(generator=rng)
            conv[27:31].normal_(generator=rng)
        pos.fill_(now)
        h.normal_(generator=rng)
        expected = reference(hc, w, h, now, conv, state)
        high = reference(hc32, w32, h.float(), now, conv, state)
        positions = torch.arange(now, now + tokens, device="cuda")
        ci, si = positions % ref.CONV_RING, positions % ref.STATE_RING
        output.fill_(torch.nan)
        conv[ci] = torch.nan
        state[si] = torch.nan
        graph.replay()
        for actual, eager, promoted in zip((output, conv[ci], state[si]), expected, high):
            check_rows(actual, eager, promoted)

        saved = (output.clone(), conv.clone(), state.clone())
        graph.replay()
        for actual, previous in zip((output, conv, state), saved):
            assert torch.equal(actual.view(torch.uint8), previous.view(torch.uint8))
    assert op.checks().channels["w"].tma == "verified"  # immutable weight ring

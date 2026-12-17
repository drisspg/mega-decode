"""Reusing a fused TMA half across layers must not reuse another layer's ready tiles."""

import pytest
import torch

from mega_decode.qwen4 import ref
from mega_decode.qwen4.tma_gdn import BlockGdnHalf

from .test_qwen4_block_gdn import CONFIG, check_rows, fp32_weights, reference

pytestmark = pytest.mark.usefixtures(
    "requires_qwen4_gpu", "release_cuda_memory", "fp32_bf16_matmul_reductions"
)


@pytest.mark.parametrize("tokens,checked", [(2, True), (3, False), (4, False)])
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

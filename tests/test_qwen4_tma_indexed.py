"""TMA indices, flags and selected K/V must belong to the current layer and verify row."""

from dataclasses import replace

import pytest
import torch

from mega_decode.qwen4 import ref
from mega_decode.qwen4.tma_indexed import BlockIndexedHalf

from .qwen4_tiny import compare_logits
from .test_qwen4_block_indexed import as_float, oracle

pytestmark = pytest.mark.usefixtures(
    "requires_qwen4_gpu", "release_cuda_memory", "fp32_bf16_matmul_reductions"
)


@pytest.mark.parametrize("tokens,checked", [(2, True), (3, False), (4, False)])
@torch.inference_mode()
def test_two_layers_rewind_across_attention_split(tokens, checked):
    torch.manual_seed(0)
    cfg = replace(ref.KERNEL_TEST_CONFIG, layer_types=(ref.INDEXED,), ple_layers=(), num_experts=8)
    capacity = 40
    half = BlockIndexedHalf(cfg, tokens, max_len=capacity, checked=checked, device="cuda")
    ((compile_fn, op, *args),) = half.kernels()
    compile_fn(op, *args)
    assert op.checks().channels["w"].tma == "verified"
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)
    cases = []
    for seed in (45, 48):
        layer = ref.random_weights(cfg, seed=seed, device="cuda").layers[0]
        cache = ref.Qwen4Cache.empty(cfg, capacity, device="cuda")
        args = tuple(x[0] for x in (cache.k, cache.v, cache.index_k, cache.index_groups))
        h = cache.k.new_empty((tokens, cfg.hc_size))
        cases.append((layer.attn_hc, layer.mixer, args, h, torch.empty_like(h)))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for hc, w, args, h, out in cases:
            half(hc, w, *args, h, pos, out)

    # Lengths cross the split boundary at 32. The earlier split must acquire every KV
    # append it might see, not just the split containing the last token. Earlier layers'
    # probabilities and appends cannot satisfy this layer's wait on any replay.
    for start in (31, 30, 29):
        pos.fill_(start)
        refs = []
        for hc, w, args, h, out in cases:
            k, v, raw, pooled = (x.normal_() for x in args)
            k[:, start:] = v[:, start:] = raw[start:] = pooled[start // 4 :] = torch.nan
            h.normal_()
            out.fill_(torch.nan)
            finite = [x.nan_to_num() for x in args]
            refs.append(
                (
                    oracle(cfg, hc, w, h, start, finite, h.dtype),
                    oracle(
                        cfg, as_float(hc), as_float(w), h.float(), start, finite, torch.float32
                    ),
                )
            )
        graph.replay()
        for (_, _, (k, v, raw, pooled), _, out), (low, high) in zip(cases, refs):
            for y, eager, fp32 in zip(out, low, high):
                result = compare_logits(y, eager, fp32)
                assert result["passed"], result
            end = start + tokens
            assert all(torch.isfinite(x[:, start:end]).all() for x in (k, v))
            assert torch.isfinite(raw[start:end]).all()
            assert torch.isfinite(pooled[: end // 4]).all()

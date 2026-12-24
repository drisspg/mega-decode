"""TMA indices, flags and selected K/V must belong to the current layer and verify row."""

from dataclasses import replace

import pytest
import torch

from mega_decode.megakernel.device import capture_graph, current_device
from mega_decode.qwen4 import ref
from mega_decode.qwen4.tma_indexed import BlockIndexedHalf

from .qwen4_tiny import compare_logits
from .test_qwen4_block_indexed import as_float, oracle

pytestmark = pytest.mark.usefixtures(
    "requires_qwen4_gpu", "release_cuda_memory", "fp32_bf16_matmul_reductions"
)


@pytest.mark.parametrize("tokens,checked", [(2, True), (3, False), (4, False), (8, False)])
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


@pytest.mark.parametrize("sequences,steps", [(2, 1), (3, 1), (4, 1), (2, 2), (3, 2), (4, 2)])
@torch.inference_mode()
def test_disjoint_dense_and_sparse_histories(sequences, steps):
    device = current_device()
    rows, capacity = sequences * steps, 8216
    cfg = replace(ref.KERNEL_TEST_CONFIG, layer_types=(ref.INDEXED,), ple_layers=(), num_experts=8)
    layer = ref.random_weights(cfg, seed=45, device=device).layers[0]
    hc, w = layer.attn_hc, layer.mixer
    axes = ref.empty_mrope(device, sequences)
    single = ref.empty_mrope(device)
    half = BlockIndexedHalf(
        cfg, rows, max_len=capacity, device=device, sequences=sequences, mrope=axes
    )
    solo = BlockIndexedHalf(cfg, 2, max_len=capacity, device=device, mrope=single)
    rng = torch.Generator(device=device).manual_seed(7)
    h = hc.norm.new_zeros(rows, cfg.hc_size)
    out = torch.empty_like(h)
    pos = torch.zeros(sequences, device=device, dtype=torch.int32)
    k = h.new_zeros(sequences, cfg.num_kv_heads, capacity, cfg.head_dim)
    v = torch.zeros_like(k)
    raw = h.new_zeros(sequences, capacity, cfg.index_head_dim)
    pool = h.new_zeros(sequences, capacity // cfg.index_group, cfg.index_head_dim)
    caches = (k, v, raw, pool)

    def run():
        half(hc, w, *caches, h, pos, out)

    graph, _ = capture_graph(device, run, run)
    for starts in ((31, 8195, 0, 2051), (0, 8196, 1, 2052)):
        pos.copy_(pos.new_tensor(starts[:sequences]))
        # Two different images end mid-group. Reuse the same graph for plain text next.
        axes.zero_()
        if starts[0]:
            axes[:2].copy_(axes.new_tensor([[-6, 28, 18, 19, 22], [-12, 8192, 8177, 8179, 8180]]))
        h.normal_(generator=rng)
        for x in caches:
            x.normal_(generator=rng)
        for i, start in enumerate(starts[:sequences]):
            k[i, :, start:] = v[i, :, start:] = raw[i, start:] = pool[i, start // 4 :] = torch.nan
        expected = [x.clone() for x in caches]
        graph.replay()
        if starts[0]:
            # Check the first pooled key independently of the solo and batched GPU paths.
            mean = raw[0, 28:32].float().mean(0, keepdim=True).bfloat16()
            key = ref.rms_norm(mean, w.index_k_norm, cfg.rms_eps)
            cos, sin = ref.rope_cos_sin(cfg, axes[0:1, 2:])
            torch.testing.assert_close(pool[0, 7], ref.rope(key, cos, sin)[0], rtol=0, atol=0)
        for i, start in enumerate(starts[:sequences]):
            batch_rows = slice(i * steps, (i + 1) * steps)
            x = h[batch_rows]
            if steps == 1:
                x = x.repeat(2, 1)
            y = torch.empty_like(x)
            single.copy_(axes[i])
            solo(hc, w, *(c[i] for c in expected), x, pos[i : i + 1], y)
            assert torch.equal(out[batch_rows], y[:steps])
            assert torch.equal(half.groups[batch_rows], solo.groups[:steps])
            for got, want in zip(caches, expected, strict=True):
                end = start + steps
                if got is pool:
                    end //= cfg.index_group
                assert torch.equal(got[i, ..., :end, :], want[i, ..., :end, :])
                assert torch.isnan(got[i, ..., end:, :]).all()
        if starts[0]:
            # Text at the compressed position must write exactly the same K.
            compressed = k[0, :, 31].clone()
            axes.zero_()
            pos[0] = 25
            graph.replay()
            assert torch.equal(k[0, :, 25], compressed)

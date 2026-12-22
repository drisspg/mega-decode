"""Block target integration: T-row logits, raw MTP features and overwrite after rejection."""

import sys
from dataclasses import fields, replace

import pytest
import torch

from mega_decode.megakernel.bench_support import capture
from mega_decode.megakernel.device import current_device
from mega_decode.qwen4 import fp8_experts, geometry, ref
from mega_decode.qwen4.block import BlockTarget, DoubleBlock

from .qwen4_tiny import compare_logits, fp8_layer, fp32_copy

pytestmark = pytest.mark.usefixtures("requires_qwen4_gpu")


@pytest.mark.parametrize("tokens,packed", [(2, False), (3, False), (4, False), (3, True)])
@torch.no_grad()
def test_block_matches_t_token_oracle_and_replays_after_rejection(tokens, packed, record_compiles):
    # All experts participate: avoid an unrelated near tie in the MoE's discrete top-k while
    # checking the composed block against FP32. The per-half tests check sparse expert unions.
    c = replace(ref.KERNEL_TEST_CONFIG, num_experts=8)
    weights = ref.random_weights(c, seed=24, device="cuda")
    kernels = ref.REFERENCE
    if packed:
        if not geometry.streams_fp8(weights.embed.device):
            pytest.skip("W8A8 verification is specific to datacenter Blackwell")
        weights = replace(weights, layers=tuple(fp8_layer(layer) for layer in weights.layers))
        kernels = fp8_experts.KERNELS
    first = ref.CONV_RING - 1
    prompt = torch.arange(first, device="cuda", dtype=torch.long)
    caches = [ref.Qwen4Cache.empty(c, 64, device="cuda") for _ in range(2)]
    for cache in caches:
        # Batched prompt uses W8A16; only the subsequent verify rows use W8A8 on SM100.
        ref.forward_tokens(weights, prompt, 0, cache)
    baseline, actual_cache = caches
    ids = torch.arange(tokens, device="cuda", dtype=torch.long) + 37
    pos = torch.tensor([first], device="cuda", dtype=torch.int32)
    decoder = BlockTarget(weights, actual_cache, tokens)
    calls = decoder.kernels()
    recorded = record_compiles(*(sys.modules[fn.__module__] for fn, *_ in calls))
    eager_logits, eager_h = decoder(ids, pos)
    assert recorded == set(calls)
    eager_h = eager_h.clone()
    # Tie-breaking uses the original BF16 projection, even if two FP32 logits differ.
    mixed, _ = ref.hyper_connection(c, weights.final_mixer, eager_h)
    expected_logits = torch.nn.functional.linear(mixed, weights.lm_head).float()
    torch.testing.assert_close(eager_logits, expected_logits, rtol=0, atol=0)

    def oracle(w, cache):
        streams = []
        logits = ref.forward_tokens(
            w,
            ids,
            first,
            cache,
            all_logits=True,
            recurrent=True,
            observe=streams.append,
            kernels=kernels,
        )
        return logits, streams[0]

    fp32_outputs = oracle(fp32_copy(weights), fp32_copy(baseline))
    bf16_outputs = oracle(weights, baseline)
    for observed, low, high in zip((eager_logits, eager_h), bf16_outputs, fp32_outputs):
        for actual, bf16, fp32 in zip(observed, low, high):
            metrics = compare_logits(actual, bf16, fp32)
            assert metrics["passed"], metrics

    # Replaying the identical block again after alternately poisoning speculative suffixes
    # must not leak later KV, pooled keys, conv states, or tokens through any row.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits, hidden = decoder(ids, pos)
    graph.replay()
    torch.testing.assert_close(logits, eager_logits, rtol=0, atol=0)
    torch.testing.assert_close(hidden, eager_h, rtol=0, atol=0)
    pos.add_(1)  # only the original anchor was accepted
    ids.add_(11)
    graph.replay()
    pos.sub_(1)
    ids.sub_(11)
    graph.replay()
    torch.testing.assert_close(logits, eager_logits, rtol=0, atol=0)
    torch.testing.assert_close(hidden, eager_h, rtol=0, atol=0)


@torch.inference_mode()
def test_wide_fp8_target_matches_two_passes_after_rewind(requires_b200):
    device = current_device()
    cfg = ref.KERNEL_TEST_CONFIG
    weights = ref.random_weights(cfg, seed=24, device=device)
    weights = replace(weights, layers=tuple(map(fp8_layer, weights.layers)))
    capacity = cfg.index_budget + 12
    live, expected = (ref.Qwen4Cache.empty(cfg, capacity, device=device) for _ in range(2))
    wide = BlockTarget(weights, live, 8, taps=(0, 2))
    split = DoubleBlock(BlockTarget(weights, expected, 4, taps=(0, 2)))
    ids = torch.arange(8, device=device)
    pos = torch.zeros(1, dtype=torch.int32, device=device)
    graph = capture(lambda: wide(ids, pos), reps=1, device=device)
    rng = torch.Generator(device=device).manual_seed(17)
    # Cross both rings and the last dense attention split, then overwrite rejected rows
    # inside a newly pooled group and finish exactly at capacity.
    first = cfg.index_budget - 1
    for field in fields(live):
        plane = getattr(live, field.name)
        if plane.is_floating_point():
            plane.normal_(generator=rng)
        getattr(expected, field.name).copy_(plane)
    for start in (first, first + 1, capacity - 8, first + 2, first + 3):
        pos.fill_(start)
        ids.add_(13)
        graph.graph.replay()
        logits, taps = graph.output
        baseline, features = split(ids, pos)
        torch.testing.assert_close(logits, baseline, atol=0, rtol=0)
        torch.testing.assert_close(taps, features, atol=0, rtol=0)
        for field in fields(live):
            name = field.name
            assert torch.equal(getattr(live, name), getattr(expected, name)), name

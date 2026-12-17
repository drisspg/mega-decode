"""A Qwen4 block's leased TMA kernels specialize on verify width, not context length."""

from dataclasses import replace

import torch

from mega_decode.qwen4 import ref
from mega_decode.qwen4.block import BlockTarget
from mega_decode.qwen4.tma_block_common import compile_tma_block


@torch.no_grad()
def test_leased_block_kernels_reuse_compiles_across_contexts(requires_sm100, release_cuda_memory):
    config = replace(
        ref.KERNEL_TEST_CONFIG, layer_types=(ref.LINEAR, ref.INDEXED), ple_layers=(), num_experts=8
    )
    weights = ref.random_weights(config, seed=34, device="cuda")
    # Both caches span the first sparse selection; only the longer one's table has merge jobs.
    small, large = (
        ref.Qwen4Cache.empty(config, capacity, device="cuda") for capacity in (2052, 8196)
    )
    rng = torch.Generator(device="cuda").manual_seed(7)
    for name in ("k", "v", "index_k", "index_groups"):
        history, longer = getattr(small, name), getattr(large, name)
        longer.fill_(torch.nan)
        longer[..., : history.size(-2), :].copy_(history.normal_(generator=rng))

    tokens = torch.arange(3, device="cuda")
    short = BlockTarget(weights, small, tokens.numel())
    for compile_fn, op, gpu_arch, leased in short.kernels():
        assert leased
        compile_fn(op, gpu_arch, leased)
    warmed = compile_tma_block.cache_info()
    long = BlockTarget(weights, large, tokens.numel())
    pos = torch.empty(1, dtype=torch.int32, device="cuda")
    phases = torch.arange(2 * config.num_layers, dtype=torch.int32, device="cuda")
    # Cross a GDN ring boundary, reach 513 complete index groups, then rewind one position.
    for step, start in enumerate((2047, 2049, 2048), 1):
        pos.fill_(start)
        tokens.add_(3)
        for a, b in zip(short(tokens, pos), long(tokens, pos), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        for target in (short, long):
            # The owner advances the bank once per call; the layer halves only read its slots.
            assert torch.equal(target.generations, phases + step * phases.numel())

    after = compile_tma_block.cache_info()
    assert after.currsize == warmed.currsize and after.misses == warmed.misses
    assert after.hits > warmed.hits

"""Batched GDN prefill: the eager oracle's layer output and caches across chunk splits, at
bf16 precision, with a bounded set of kernel specializations across prompt lengths."""

from dataclasses import replace
from itertools import accumulate

import pytest
import torch
from attn_gym.linear._delta_rule.warpdrive.bundles import gdn_chain_forward as chain
from attn_gym.linear._delta_rule.warpdrive.bundles import gdn_warmup_forward as warmup
from attn_gym.linear.short_conv import forward as short_conv

from mega_decode.qwen4 import ref
from mega_decode.qwen4.prefill_gdn import linear_attention

from .qwen4_tiny import compare_logits, fp32_copy

pytestmark = pytest.mark.usefixtures(
    "requires_qwen4_gpu", "release_cuda_memory", "fp32_bf16_matmul_reductions"
)
# One GDN layer and few experts: the tests use only the mixer.
CONFIG = replace(ref.KERNEL_TEST_CONFIG, layer_types=(ref.LINEAR,), ple_layers=(), num_experts=8)
# Head dimensions below the chunked kernels' smallest: HF's tiny model (32) and the chat's (16).
TINY = replace(CONFIG, hidden_size=256, hc_lowrank=32, linear_k_heads=2, linear_v_heads=4)
CONFIGS = {
    "real": CONFIG,
    "tiny32": replace(TINY, linear_k_dim=32, linear_v_dim=32),
    "tiny16": replace(TINY, linear_k_dim=16, linear_v_dim=16),
}


def prefill(fn, config, w, cache, x, splits):
    """Feed ``x`` in consecutive chunks of ``splits`` tokens; returns each chunk's output."""
    outputs, start = [], 0
    for count in splits:
        positions = torch.arange(start, start + count, device=x.device)
        outputs.append(fn(config, w, cache, 0, x[start : start + count], positions, start))
        start += count
    return outputs


@pytest.mark.parametrize(
    "name,splits",
    [
        ("real", (200,)),  # several 64-token chunks and a partial one, from no state
        ("real", (2, 1, 100)),  # a prefix shorter than the lookback, then a one-token resume
        ("real", (40, 1, 70)),  # one-token resume; both rings wrap
        ("real", (64, 8192)),  # long enough for the rule to chain pieces, from a live state
        ("tiny32", (2, 130)),  # padded heads; the lookback reaches before the first chunk
        ("tiny16", (1, 63)),  # padded heads; one token, then an odd resume
    ],
)
@torch.no_grad()
def test_prefill_matches_oracle_layer_and_caches(name, splits):
    config = CONFIGS[name]
    w = ref.random_weights(config, seed=11, device="cuda").layers[0].mixer
    rng = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(sum(splits), config.hidden_size, device="cuda", generator=rng).bfloat16()
    # No indexed layers: a long cache costs only its token row.
    test, oracle = (ref.Qwen4Cache.empty(config, 1 << 14, device="cuda") for _ in range(2))
    high_cache = fp32_copy(oracle)
    # Prefill from position 0 reads neither ring, and resumes read only rows it wrote.
    test.conv.fill_(float("nan"))
    test.state.fill_(float("nan"))
    actual = prefill(linear_attention, config, w, test, x, splits)
    eager = prefill(ref.linear_attention, config, w, oracle, x, splits)
    high = prefill(ref.linear_attention, config, fp32_copy(w), high_cache, x.float(), splits)
    for chunk in zip(actual, eager, high):
        metrics = compare_logits(*(t.flatten() for t in chunk))
        assert metrics["passed"], metrics
    # The ring holds the projected inputs, from the same GEMM; rows past the prompt keep the
    # poison.
    end = sum(splits)
    assert torch.equal(
        test.conv[:, :end].view(torch.int16), oracle.conv[:, :end].view(torch.int16)
    )
    assert test.conv[:, end:].isnan().all()
    # Only each chunk's final state is written.
    written = {(stop - 1) % ref.STATE_RING for stop in accumulate(splits)}
    assert test.state[:, sorted(set(range(ref.STATE_RING)) - written)].isnan().all()
    # The rule reads keys rounded to bf16 after normalization, an extra rounding as large as
    # eager's own: a state of a few tokens' outer products can see it on single elements.
    for row in sorted(written):
        states = (cache.state[0, row].flatten() for cache in (test, oracle, high_cache))
        metrics = compare_logits(*states, error_factor=4.0)
        assert metrics["passed"] and metrics["rms_error_ratio"] <= 2.0, (row, metrics)


def compiled_kernel_count() -> int:
    """Kernels the convolution's and the rule's compile caches hold in this process."""
    compiles = (
        short_conv._compile_forward,
        warmup._compile_warmup_forward,
        chain._compile_chain_forward,
    )
    return sum(fn.cache_info().currsize for fn in compiles)


@torch.no_grad()
def test_prompt_lengths_reuse_a_bounded_set_of_kernels(requires_sm100):
    """The convolution's kernels vary with whether a history enters and whether the length fills
    whole time tiles; the rule's with whether a state enters and with the length regime (short
    sequences scan whole, long ones chain pieces); neither with the exact length. The pointwise
    fusions take every length above one, and every layer's weights."""
    layers = [
        ref.random_weights(CONFIG, seed=seed, device="cuda").layers[0].mixer for seed in (5, 6)
    ]
    cache = ref.Qwen4Cache.empty(CONFIG, 1 << 15, device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(3)

    def feed(w, lengths):
        for start, count in lengths:
            x = torch.randn(count, CONFIG.hidden_size, device="cuda", generator=rng).bfloat16()
            positions = torch.arange(start, start + count, device="cuda")
            linear_attention(CONFIG, w, cache, 0, x, positions, start)

    feed(layers[0], [(0, 1), (0, 64), (64, 64), (128, 3), (0, 16384), (16384, 16384)])
    kernels = compiled_kernel_count()
    with torch._dynamo.config.patch(error_on_recompile=True):
        feed(layers[1], [(0, 65), (3, 1000), (0, 5000), (100, 12345), (0, 20000), (7, 3)])
    assert compiled_kernel_count() == kernels

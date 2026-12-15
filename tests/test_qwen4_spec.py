"""Qwen4 speculative acceptance, target features and bounded cache rewind on a CPU oracle."""

import itertools
from dataclasses import replace

import pytest
import torch

from mega_decode.megakernel.sampling import Sampling, probabilities
from mega_decode.qwen4 import mtp, ref, spec

from .qwen4_spec_oracle import spec_max_len, speculative_generate

pytestmark = pytest.mark.usefixtures("seed_cpu")

CONFIG = ref.Qwen4Config(
    hidden_size=32, hc_count=2, hc_lowrank=8, vocab_size=97, eos_token_id=2,
    layer_types=(ref.LINEAR, ref.INDEXED), ple_layers=(0,), ple_embed_dim=32, heads_per_ngram=2,
    num_q_heads=2, num_kv_heads=1, head_dim=8, rotary_dim=4,
    index_heads=2, index_head_dim=8, index_budget=8, index_group=4,
    linear_k_heads=1, linear_v_heads=2, linear_k_dim=8, linear_v_dim=8,
    num_experts=4, experts_per_token=2, moe_intermediate_size=16, shared_intermediate_size=16,
)  # fmt: skip


@pytest.fixture(scope="module")
def model():
    # Small CPU convolutions and GEMMs do not need the host's full thread pool.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield ref.random_weights(CONFIG, device="cpu")
    finally:
        torch.set_num_threads(threads)


class ScriptedDrafter:
    """Mirror the target in a separate cache. Given a scheduled mismatch index, draft every
    other row correctly, including rows *after* that mismatch on the wrong continuation."""

    num_drafts = 3

    def __init__(self, model, prompt, capacity, chunk, counts):
        self.model, self.chunk, self.counts = model, chunk, iter(counts)
        self.cache = ref.Qwen4Cache.empty(model.config, capacity, device="cpu")
        ref.forward_tokens(model, prompt, 0, self.cache)
        self.features, self.positions, self.expected_tokens = [], [], []

    def commit(self, features, positions, last=None):
        count = len(positions) if last is None else int(last) + 1
        self.features.extend(features[:count].unbind())
        self.positions.extend(positions[:count].tolist())

    def verify(self, block: torch.Tensor, pos: int) -> torch.Tensor:
        return torch.cat([
            ref.forward_tokens(
                self.model, ids, pos + i * self.chunk, self.cache,
                all_logits=True, recurrent=len(ids) > 1,
            ).argmax(-1)
            for i, ids in enumerate(block.split(self.chunk))
        ])  # fmt: skip

    def propose(self, anchor: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        count = next(self.counts)
        block = anchor.repeat(self.num_drafts + 1)
        # Causality: the ith draft's teacher prediction no longer depends on the guesses
        # for rows i+1..k. Keep the verify shape fixed, even when constructing early rows.
        for i in range(self.num_drafts):
            prediction = self.verify(block, int(pos.item()))[i]
            block[i + 1] = (prediction + (i == count)) % self.model.config.vocab_size
        actual = self.verify(block, int(pos.item()))
        self.expected_tokens.extend(actual[: count + 1].tolist())
        return block[1:]


def plain_greedy(model, prompt, capacity, count):
    cache = ref.Qwen4Cache.empty(model.config, capacity, device="cpu")
    features = []
    logits = ref.forward_tokens(model, prompt, 0, cache, observe=features.append)
    tokens = []
    for i in range(count):
        token = logits.argmax().reshape(1)
        tokens.append(int(token.item()))
        if i + 1 < count:
            logits = ref.forward_tokens(
                model, token, len(prompt) + i, cache, observe=features.append
            )
    return tokens, torch.cat(features)


def test_torch_mtp_conditionals_follow_the_sampled_tokens(model):
    config = replace(CONFIG, layer_types=(ref.INDEXED,), ple_layers=())
    h = config.hidden_size
    weights = mtp.MTPWeights(
        replace(model, config=config, layers=(model.layers[1],)),
        model.final_mixer.norm[:h], model.final_mixer.norm, model.embed[:h], model.lm_head[:h],
    )  # fmt: skip
    tokens = torch.arange(12)
    drafter = mtp.MTPDrafter(weights, tokens, num_drafts=3)
    hidden = torch.randn(1, config.hc_size).bfloat16()
    drafter.commit(hidden, torch.tensor([0]))
    token = tokens[1:2]
    sampling = Sampling(0.7, 8, 0.9)
    torch.random.default_generator.manual_seed(17)
    drafts, q = drafter.sample(token, torch.tensor([1]), sampling)
    assert (drafts[:-1] != q[:-1].argmax(-1)).any()  # Exercise a non-greedy continuation.

    # Teacher-force the actual draws in a fresh MTP cache; compare each filtered row.
    cache = ref.Qwen4Cache.empty(config, len(tokens), device="cpu")
    supports = []
    for i in range(drafter.num_drafts):
        logits, hidden = mtp.forward_tokens(weights, hidden, token, i, cache)
        expected = probabilities(logits[0], *sampling)
        supports.append(expected.count_nonzero())
        torch.testing.assert_close(q[i], expected)
        token = drafts[i : i + 1]
        assert q[i, token] > 0
    assert min(supports) < sampling.top_k  # top-p cuts inside the top k


@pytest.mark.parametrize("chunk", [1, None], ids=["one-token", "whole-block"])
def test_speculate_commits_only_verified_prefix_and_bonus(model, chunk):
    # Start before a ring wrap and QSA group end. The first verify rejects every draft:
    # its first, not last, GDN state is needed in the very next step.
    prompt = torch.arange(ref.CONV_RING - 2) % CONFIG.vocab_size
    counts = list(range(ScriptedDrafter.num_drafts + 1)) * 2
    limit = 1 + sum(1 + a for a in counts)
    capacity = spec_max_len(CONFIG, len(prompt), limit, ScriptedDrafter.num_drafts)
    drafter = ScriptedDrafter(model, prompt, capacity, chunk or 4, counts)
    cache = ref.Qwen4Cache.empty(CONFIG, capacity, device="cpu")
    cache.state.fill_(torch.nan)  # HF prefill writes only the final prompt state
    result = speculative_generate(model, drafter, prompt, limit, cache=cache, verify_chunk=chunk)

    assert result.accepted == counts
    assert result.matches == [[i != a for i in range(drafter.num_drafts)] for a in counts]
    assert result.tokens[1:] == drafter.expected_tokens
    assert drafter.positions == list(range(len(prompt) + limit - 1))
    committed = torch.stack(drafter.features)
    assert torch.isfinite(committed).all()
    if chunk == 1:
        expected, features = plain_greedy(model, prompt, capacity, limit)
        assert result.tokens == expected
        assert torch.equal(committed, features)


@pytest.mark.parametrize(
    "stop_at,limit", [(0, 8), (2, 8), (None, 2)], ids=["first-anchor", "in-block", "max-new"]
)
def test_stop_and_length_trim_a_verified_step(model, stop_at, limit):
    prompt = torch.tensor([4, 13, 7])
    k = ScriptedDrafter.num_drafts
    capacity = spec_max_len(CONFIG, len(prompt), limit, k)
    expected, _ = plain_greedy(model, prompt, capacity, limit)
    stops = set() if stop_at is None else {expected[stop_at]}
    assert not stops.intersection(expected[:stop_at])
    drafter = ScriptedDrafter(model, prompt, capacity, 1, itertools.repeat(k))
    cache = ref.Qwen4Cache.empty(CONFIG, capacity, device="cpu")
    result = speculative_generate(
        model, drafter, prompt, limit, cache=cache, stops=stops, verify_chunk=1
    )
    assert result.tokens == (expected if stop_at is None else expected[: stop_at + 1])
    assert result.accepted == ([] if stop_at == 0 else [k])


def test_every_gdn_state_survives_a_full_ring_verify(model):
    # One nonzero term per projection and convolution dot: here a change in GEMM/conv shape
    # cannot change a reduction's rounding. The token-by-token states are an exact oracle for
    # *every* possible rewind, even when the speculative write fills the entire ring.
    mixer = model.layers[0].mixer
    taps = torch.zeros_like(mixer.conv)
    taps[:, -1] = 1
    # PyTorch's scalar and vectorized CPU softplus can differ by an fp32 ulp. Use its
    # exact linear branch (input > 20), with a modest, varying decay at each position.
    mixer = replace(
        mixer,
        conv=taps,
        dt_bias=torch.full_like(mixer.dt_bias, 32),
        A_log=torch.full_like(mixer.A_log, -4),
    )
    k = ref.STATE_RING
    pos = ref.CONV_RING - 2
    positions = torch.arange(pos, pos + k)
    x = torch.zeros(k, CONFIG.hidden_size, dtype=torch.bfloat16)
    x[:, 0] = torch.linspace(-1, 2, steps=k)
    actual, clean = [ref.Qwen4Cache.empty(CONFIG, 64, device="cpu") for _ in range(2)]
    actual.state.fill_(torch.nan)
    initial = torch.randn_like(clean.state[0, 0])
    for cache in (actual, clean):
        cache.state[0, (pos - 1) % k] = initial
    ref.linear_attention(CONFIG, mixer, actual, 0, x, positions, pos, recurrent=True)
    for i in range(k):
        ref.linear_attention(CONFIG, mixer, clean, 0, x[i : i + 1], positions[i : i + 1], pos + i)
    assert torch.equal(actual.state, clean.state)


@pytest.mark.parametrize(
    "config,legal,ring",
    [
        (CONFIG, ref.STATE_RING - 1, "GDN state"),
        (replace(CONFIG, ple_conv=9), ref.CONV_RING - 8 * CONFIG.ngram_size, "convolution"),
    ],
)
def test_rewind_fits_entire_live_history(config, legal, ring):
    spec.check_rewind(config, legal)
    with pytest.raises(ValueError, match=ring):
        spec.check_rewind(config, legal + 1)

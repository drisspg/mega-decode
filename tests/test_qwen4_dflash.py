"""Qwen4's causal DFlash-2 block, projected context ring and graph replay."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from mega_decode.glimmer.dflash import DFlash2Config, dflash2_weights_from_state_dict
from mega_decode.megakernel.bench_support import capture
from mega_decode.megakernel.chat import Chat
from mega_decode.megakernel.device import current_device
from mega_decode.megakernel.history import Histories
from mega_decode.megakernel.sampling import Sampling
from mega_decode.megakernel.spec import greedy_host_loop
from mega_decode.qwen4 import chat, dflash, ref
from mega_decode.qwen4.serve import session_views

from .test_glimmer_dflash import make_dflash2_state, oracle_dflash2
from .test_glimmer_ref import assert_bf16_accuracy

TINY = DFlash2Config(
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=8,
    rms_norm_eps=1e-6,
    vocab_size=64,
    block_size=8,
    mask_token_id=63,
    target_layer_ids=(19, 23, 27, 31, 35),
    selector_rank=8,
    rope_parameters={"rope_theta": 10_000_000, "rope_type": "default"},
)


def assistant(tmp_path, monkeypatch, config):
    metadata = config.to_dict()
    metadata.update(
        is_causal=True, use_gemma_norm=False, rope_theta=config.rope_parameters["rope_theta"]
    )
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(ref, "checkpoint_dir", lambda model, *, revision: tmp_path)
    return tmp_path / "model.safetensors", make_dflash2_state(config)


@pytest.fixture
def checkpoint(tmp_path, monkeypatch, seed_cpu):
    return assistant(tmp_path, monkeypatch, TINY)


def target(device: torch.device | str = "cpu") -> ref.Qwen4Weights:
    config = ref.Qwen4Config(hidden_size=16, vocab_size=64)
    # Only the shared embedding and head are needed, not the 40 decoder layers.
    weights = ref.random_weights(replace(config, layer_types=()), device=device)
    return replace(weights, config=config)


@pytest.mark.parametrize("num_drafts", [0, 8, True])
def test_draft_width(num_drafts):
    with pytest.raises(ValueError, match="num_drafts"):
        dflash.DFlash(target(), num_drafts)


def test_bf16_required(checkpoint):
    file, state = checkpoint
    state["fc.weight"] = state["fc.weight"].float()
    save_file(state, file)
    with pytest.raises(ValueError, match="fc.weight: expected BF16"):
        dflash.DFlash(target(), 1)


def test_commit_rotates_projected_keys_at_absolute_positions(checkpoint):
    file, state = checkpoint
    # Project just the last tap. A unit vector becomes length 4 after hidden
    # normalization and length sqrt(8) after the per-head key normalization.
    state["fc.weight"].zero_()[:, -16:].fill_diagonal_(1)
    state["hidden_norm.weight"].fill_(1)
    state["layers.0.self_attn.k_norm.weight"].fill_(1)
    for kind in ("k", "v"):
        state[f"layers.0.self_attn.{kind}_proj.weight"].zero_().fill_diagonal_(1)
    save_file(state, file)
    draft = dflash.DFlash(target(), 3)
    features = torch.zeros(2, 80, dtype=torch.bfloat16)
    features[:, -16] = 1
    positions = torch.tensor([4159, 4160])
    draft.commit(features, positions)
    keys, values = draft.session_tensors()
    assert keys.shape == values.shape == (1, 2080, 1, 8)
    slots = [2079, 0]
    key = torch.zeros(2, 8, dtype=torch.bfloat16)
    length = torch.tensor(8**0.5, dtype=torch.bfloat16)
    key[:, 0] = length * positions.double().cos()
    key[:, 4] = length * positions.double().sin()
    assert torch.equal(keys[0, slots, 0], key)
    assert torch.equal(values[0, slots, 0], features[:, -16:-8] * 4)


def test_proposal_matches_causal_fp64_oracle(checkpoint):
    file, state = checkpoint
    save_file(state, file)
    weights = target()
    draft = dflash.DFlash(weights, 7)
    anchor = torch.tensor([1])
    features = torch.randn(13, 80, dtype=torch.bfloat16)
    draft.commit(features, torch.arange(len(features)))
    oracle = dflash2_weights_from_state_dict(TINY, state)
    args = oracle, weights, anchor, len(features), features, 8
    precise, _, expected = oracle_dflash2(*args, causal=True)
    eager, _, _ = oracle_dflash2(*args, causal=True, dtype=torch.bfloat16)
    position = torch.tensor([len(features)])
    assert_bf16_accuracy(draft.denoise(anchor, position), eager, precise)
    assert torch.equal(draft.propose(anchor, position), expected)


def test_causal_window_and_rewind(checkpoint):
    """Uniform attention counts the anchor and preceding masks in separate channels."""
    file, state = checkpoint
    for name, tensor in state.items():
        tensor.zero_()
        if "norm.weight" in name:
            tensor.fill_(1)
        elif name.endswith("base_kernel"):
            tensor[:, 0].fill_(1)
    for name in (
        "fc",
        "layers.0.self_attn.k_proj",
        "layers.0.self_attn.v_proj",
        "layers.0.self_attn.o_proj",
    ):
        state[f"{name}.weight"].fill_diagonal_(1)
    save_file(state, file)
    weights = target()
    weights.embed.zero_()
    weights.embed[1, 0] = weights.embed[63, 1] = 1
    # Read the second query head, which shares V but has no embedding residual.
    weights.lm_head.zero_()
    weights.lm_head[5, 8], weights.lm_head[6, 9], weights.lm_head[7, 10] = 2.5, 1, 10
    draft = dflash.DFlash(weights, 7)
    anchor = torch.tensor([1])
    for plane in draft.session_tensors():
        plane.fill_(torch.nan)
    # One anchor beats one or two masks, not three. No future masks may participate.
    expected = [5, 5, 6, 6, 6, 6, 6]
    assert draft.propose(anchor, torch.tensor([0])).tolist() == expected

    pos = 4200
    features = torch.zeros(2100, 80, dtype=torch.bfloat16)
    # Oldest visible row for mask 1; outside mask 2's 2048-token window.
    features[-2046, 2] = 1
    draft.prefill_commit(features, torch.arange(pos - len(features), pos))
    # Overrun by 32 and rewind. Poison past the real prefix must not leak in.
    draft.commit(
        torch.full_like(features[:32], torch.nan),
        torch.arange(pos, pos + 32),
        last=torch.tensor([0]),
    )
    ids, probs = draft.sample(anchor, torch.tensor([pos]), Sampling(0.7))
    assert probs is None
    assert ids.tolist() == [7, *expected[1:]]
    short = dflash.DFlash(weights, 1)
    short.prefill_commit(features, torch.arange(pos - len(features), pos))
    assert torch.equal(short.propose(anchor, torch.tensor([pos])), ids[:1])


def test_replay_commit_and_propose(requires_cuda, checkpoint):
    file, state = checkpoint
    save_file(state, file)
    device = current_device()
    weights = target(device)
    draft, eager = (dflash.DFlash(weights, 7) for _ in range(2))
    anchor = torch.tensor([1], device=device)
    rows = torch.arange(8, device=device)
    features = torch.zeros(8, 80, device=device, dtype=torch.bfloat16)
    last = torch.tensor([0], device=device)
    generator = torch.Generator(device=device).manual_seed(0)

    def step():
        draft.commit(features, rows, last=last)
        return draft.propose(anchor, rows[:1] + last + 1)

    captured = capture(step, reps=1, device=device)
    for start, accepted in [(0, 2), (3, 7)]:
        anchor.add_(3)
        rows.copy_(torch.arange(start, start + 8, device=device))
        features.normal_(generator=generator)
        last.fill_(accepted)
        captured.graph.replay()
        eager.prefill_commit(features[: accepted + 1], rows[: accepted + 1])
        pos = start + accepted + 1
        expected = eager.propose(anchor, torch.tensor([pos], device=device))
        assert torch.equal(captured.output, expected)
        for actual, reference in zip(
            draft.session_tensors(), eager.session_tensors(), strict=True
        ):
            assert torch.equal(actual[:, :pos], reference[:, :pos])


@pytest.mark.parametrize("passes", [1, 2])
@torch.no_grad()
def test_wide_verifier_replays_after_rejection(
    requires_qwen4_gpu, gpu_hardware, tmp_path, monkeypatch, seed_cpu, passes
):
    """Compare to a host committing only the accepted prefix, across a GDN wrap."""
    if not gpu_hardware.b200_class:
        if passes == 1:
            pytest.skip("needs a B200-class GPU")
    elif passes == 2:  # what a smaller GPU selects
        monkeypatch.setattr(chat, "hardware", lambda _: replace(gpu_hardware, sms=132))
    device = current_device()
    cfg = replace(ref.KERNEL_TEST_CONFIG, num_experts=8, vocab_size=2)
    weights = ref.random_weights(cfg, seed=17, device=device)
    monkeypatch.setattr(dflash, "TAPS", (0, 2))
    config = replace(
        TINY,
        hidden_size=cfg.hidden_size,
        num_attention_heads=16,
        head_dim=128,
        vocab_size=cfg.vocab_size,
        mask_token_id=1,
        target_layer_ids=dflash.TAPS,
    )
    file, state = assistant(tmp_path, monkeypatch, config)
    save_file(state, file)
    cache = ref.Qwen4Cache.empty(cfg, 96, device=device)
    backend = chat.DFlashSpec(weights, cache, 8)
    draft = backend.drafter
    model = SimpleNamespace(
        max_len=cache.max_len, backend=backend, device=device, prefill=backend.prefill, stops=set()
    )
    conversation = Chat(model)
    prompt = [0, 1] * 15 + [0]
    propose = draft.propose

    def verify(tokens, pos):
        backend.reserve_steps(1)
        logits, features = backend.target(tokens, conversation.pos.new_tensor([pos]))
        return logits.argmax(-1), features

    def host_loop():
        return greedy_host_loop(
            backend.batched_prefill(prompt, 0),
            len(prompt),
            36,
            propose=lambda anchor, p: draft.propose(anchor, conversation.pos.new_tensor([p])),
            verify=verify,
            commit=draft.commit,
        )

    # An untrained assistant rarely reaches the second half. Script the first draft from the
    # target's own reply and spoil the next, then leave the rest to the assistant.
    script = torch.tensor([*prompt, *host_loop().tokens, *[0] * 8], device=device)
    spoiled = len(prompt) + 8
    ahead = torch.arange(1, 8, device=device)

    def scripted(anchor, pos):
        reply = script[(pos + ahead).clamp(max=len(script) - 1)]
        reply = torch.where(pos < spoiled, reply, 1 - reply)
        return torch.where(pos <= spoiled, reply, propose(anchor, pos))

    monkeypatch.setattr(draft, "propose", scripted)
    # Top-p 0.5 on two tokens is a single winner, including ties. Check both accept paths.
    decoders = [conversation.decoder(policy) for policy in (Sampling(), Sampling(1.0, 1, 0.5))]
    expected = host_loop()
    assert min(expected.accepted) < 4 <= max(expected.accepted), expected.accepted

    def views(length):
        return session_views(cache, backend.prefill_context, length)

    history = Histories(device)
    for run, token, rows in decoders:
        token.copy_(backend.batched_prefill(prompt, 0).argmax())
        history.park(prompt, views(len(prompt)))
        for plane in draft.session_tensors():
            plane.fill_(torch.nan)
        assert history.resume(prompt + [token.item()], views) == prompt
        for plane in draft.session_tensors():
            assert plane[:, : len(prompt)].isfinite().all()
        conversation.pos.fill_(len(prompt) - 1)
        # Force a reset before the replay. Each target pass must lease exactly one bank.
        backend.epochs.remaining = passes - 1
        tokens = [token.item()]
        for i, accepted in enumerate(expected.accepted):
            run(len(prompt) + len(tokens) - 1)
            if i == 0:
                phases = 2 * cfg.num_layers
                start = passes * phases
                assert backend.epochs.generations.tolist() == list(range(start, start + phases))
                assert backend.epochs.remaining == backend.epochs.capacity - passes
            count, *out = rows[0].tolist()
            assert count == accepted + 1
            tokens.extend(out[:count])
        assert tokens[:36] == expected.tokens

    # Stop on prefill's token with a full replay in flight, then replace its first rows.
    # Reusing the prefix must give the same recurrence and tokens as feeding the edit fresh.
    model.stops.update((0, 1))
    stopped = conversation.generate(prompt, 1, Sampling(), lambda *_: None)
    assert stopped.stopped and not stopped.tokens and conversation.cached == prompt
    model.stops.clear()
    edited = prompt + [1, 1, 0]
    resumed = conversation.generate(edited, 10, Sampling(), lambda *_: None)
    assert resumed.prompt_tokens == 3
    end = conversation.pos.item()
    state = cache.state[:, end % ref.STATE_RING].clone()
    conversation.restart()
    conversation.prefill(prompt)  # Match prefill chunk boundaries, without the discarded replay.
    fresh = conversation.generate(edited, 10, Sampling(), lambda *_: None)
    assert fresh.tokens == resumed.tokens and conversation.pos.item() == end
    assert torch.equal(cache.state[:, end % ref.STATE_RING], state)

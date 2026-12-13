"""A captured megakernel MTP step vs a host decision on the identical block forward."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from mega_decode.megakernel.chat import Chat
from mega_decode.megakernel.spec import prefill_blocks
from mega_decode.qwen4 import block, chat, mtp, ref

pytestmark = pytest.mark.usefixtures("requires_sm100")


def make_backends(
    verify_tokens: int | None, *, tied_head: bool = False
) -> tuple[chat.MegakernelSpec, ...]:
    capacity = 64
    cfg = replace(ref.KERNEL_TEST_CONFIG, num_experts=8)
    weights = ref.random_weights(cfg, seed=17)
    if tied_head:
        weights.lm_head.zero_()  # Both real heads pick token zero; hidden states still vary.
    draft = ref.random_weights(replace(cfg, layer_types=(ref.INDEXED,), ple_layers=()), seed=11)
    h = cfg.hidden_size
    # Use nonzero checkpoint-shaped projections without another weight bank.
    attn = draft.layers[0].mixer
    draft_weights = mtp.MTPWeights(
        replace(draft, embed=weights.embed, lm_head=weights.lm_head),
        draft.final_mixer.norm[:h],
        draft.final_mixer.norm,
        attn.q[:h],
        attn.q[h : 2 * h],
    )
    return tuple(
        chat.MegakernelSpec(
            weights, ref.Qwen4Cache.empty(cfg, capacity), draft_weights, verify_tokens
        )
        for _ in range(2)
    )


@pytest.mark.parametrize("verify_tokens,k", [(None, 3), (4, 4)], ids=["default-T3", "T4"])
@torch.no_grad()
def test_spec_graph_matches_host_acceptance_and_padded_prefill(verify_tokens, k):
    live, host = make_backends(verify_tokens)
    # Chat captures before it prefills. The prompt ends mid-block, so the next step must
    # overwrite both the draft and target caches rather than consume the padded rows.
    conversation = Chat(SimpleNamespace(max_len=live.cache.max_len, backend=live))
    run, input_token, rows = conversation.decoder(0.0)
    assert rows.shape == (1, 1 + k)
    ids = list(range(ref.CONV_RING - 1))
    # Reference projects every block; chat may omit only the unused intermediate logits.
    full = prefill_blocks(host.target, host.drafter, torch.tensor(ids, device="cuda"), 0)
    with patch.object(block, "block_logits", wraps=block.block_logits) as project:
        logits = live.prefill(ids, 0)
    project.assert_called_once()
    assert project.call_args.args[1].shape[0] == k
    torch.testing.assert_close(logits, full, rtol=0, atol=0)
    anchor = full.argmax().reshape(1)
    input_token.copy_(logits.argmax())
    pos = len(ids)
    conversation.pos.fill_(pos - 1)
    # Fast-forward the host budget to the final leased generation; the next replay must
    # clear both target and draft readiness without resetting their prompt caches.
    phases = 2 * live.weights.config.num_layers
    live.reserve_steps((2**32 - 1) // phases - 1 - 2)  # two steps reserved at capture
    bank = live.target.generations
    bank.fill_(-1)
    stripes = (
        live.target.indexed.workspace.buffers["istripes"],
        live.drafter.attention.workspace.buffers["istripes"],
    )
    for buf in stripes:
        buf.fill_(-1)
    for step in range(5):
        positions = torch.arange(pos, pos + k, device="cuda")
        drafts = host.drafter.propose(anchor, positions[:1])
        logits, features = host.target(torch.cat([anchor, drafts]), positions[:1])
        target = logits.argmax(-1)
        accepted = next(
            (i for i, ok in enumerate((drafts == target[:-1]).tolist()) if not ok), k - 1
        )
        host.drafter.commit(features, positions, last=positions.new_tensor([accepted]))
        run()
        if step == 0:
            assert bank.tolist() == list(range(phases, 2 * phases))
            assert all(buf.ne(-1).all() for buf in stripes)
            assert live.drafter.mlp.launch.state.tolist() == [k - 1, 0]
        count, *tokens = rows[0].tolist()
        assert count == accepted + 1
        assert tokens[:count] == target[:count].tolist()
        anchor, pos = target[accepted : accepted + 1], pos + count
        assert input_token.item() == anchor.item()
        assert conversation.pos.item() == pos - 1


@torch.no_grad()
def test_spec_chat_resumes_after_discarding_a_fully_accepted_block(monkeypatch):
    # Oracle prefill has arbitrary chunk widths, including a three-row tail. The suffix
    # takes block prefill instead and overwrites the discarded positions.
    monkeypatch.setattr(chat, "PREFILL_CHUNK", 6)
    live, clean = make_backends(None, tied_head=True)
    resumed, fresh = (
        Chat(SimpleNamespace(max_len=b.cache.max_len, backend=b, prefill=b.prefill, stops={0}))
        for b in (live, clean)
    )
    prompt = list(range(ref.CONV_RING + 1))
    suffix = [127, 95]  # different from the discarded tokens; prefill pads its final block
    k = live.tokens_per_step

    first = resumed.generate(prompt, 1, 0.0, lambda *_: None)
    assert first.stopped and first.tokens == [] and resumed.cached == prompt
    assert resumed.decoder(0.0)[2].tolist() == [[k] + [0] * k]
    assert resumed.pos.item() == len(prompt) - 1 + k

    # The clean branch sees the prompt but none of the discarded drafts. Compare after the
    # next replay, not just after prefill: both the target and MTP read the repaired history.
    fresh.decoder(0.0)
    fresh.prefill(prompt)
    for conversation in (resumed, fresh):
        conversation.model.stops.clear()
        reply = conversation.generate(prompt + suffix, 2, 0.0, lambda *_: None)
        assert reply.prompt_tokens == len(suffix) and reply.tokens == [0, 0]
    end = resumed.pos.item() + 1
    assert fresh.pos.item() + 1 == end
    for actual, expected, rows in (
        (live.cache, clean.cache, end),
        (live.drafter.context.cache, clean.drafter.context.cache, end - 1),
    ):
        torch.testing.assert_close(actual.k[:, :, :rows], expected.k[:, :, :rows], rtol=0, atol=0)
        torch.testing.assert_close(actual.v[:, :, :rows], expected.v[:, :, :rows], rtol=0, atol=0)
    torch.testing.assert_close(live.cache.state, clean.cache.state, rtol=0, atol=0)

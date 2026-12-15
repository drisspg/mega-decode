"""A captured megakernel MTP step vs a host decision on the identical block forward."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from mega_decode.megakernel.chat import Chat
from mega_decode.qwen4 import chat, mtp, mtp_kernel, prefill, ref

from .qwen4_tiny import assert_mtp_prefix_close, prefill_mtp_oracle

pytestmark = pytest.mark.usefixtures("requires_qwen4_gpu")


def fp8_layer(layer: ref.LayerWeights) -> ref.LayerWeights:
    def pack(weight):
        e, m, k = weight.shape
        scale = torch.linspace(0.5, 1.5, m * k // ref.FP8_BLOCK**2, device=weight.device)
        scale = scale.view(1, m // ref.FP8_BLOCK, k // ref.FP8_BLOCK).repeat(e, 1, 1) / 256
        return (weight * 256).to(torch.float8_e4m3fn), scale

    w, ple = layer.moe, layer.ple
    gate, gs = pack(w.gate_up)
    down, ds = pack(w.down)
    moe = replace(w, gate_up=gate, gate_up_scale=gs, down=down, down_scale=ds)
    if ple is not None:
        ple = replace(
            ple,
            table=(ple.table * 16).to(torch.float8_e4m3fn),
            table_scale=ple.table.new_full((1,), 1 / 16),
        )
    return replace(layer, moe=moe, ple=ple)


def make_backends(
    verify_tokens: int | None,
    *,
    tied_head: bool = False,
    capacity: int = 64,
    fp8: bool = False,
    draft_token_ids=None,
) -> tuple[chat.MegakernelSpec, ...]:
    cfg = replace(ref.KERNEL_TEST_CONFIG, num_experts=8)
    weights = ref.random_weights(cfg, seed=17)
    if fp8:
        weights = replace(weights, layers=tuple(map(fp8_layer, weights.layers)))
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
            weights,
            ref.Qwen4Cache.empty(cfg, capacity),
            draft_weights,
            verify_tokens,
            draft_token_ids=draft_token_ids,
        )
        for _ in range(2)
    )


@pytest.mark.parametrize(
    "verify_tokens,k,fp8",
    [(None, 3, False), (4, 4, False), (None, 3, True)],
    ids=["default-T3", "T4", "fp8-T3"],
)
@torch.no_grad()
def test_spec_graph_matches_host_acceptance_after_batched_prefill(
    verify_tokens, k, fp8, monkeypatch
):
    if fp8 and torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("GB10 FlexGEMM prefill")
    monkeypatch.setattr(prefill, "SPARK_CHUNK", 32)
    monkeypatch.setattr(prefill, "CHUNK", 17)
    monkeypatch.setattr(chat.MegakernelSpec, "BATCH_PREFILL_MIN_TOKENS", 0)
    live, host = make_backends(verify_tokens, fp8=fp8)
    # Chat captures before prefill and starts the first verify immediately after the prompt.
    conversation = Chat(SimpleNamespace(max_len=live.cache.max_len, backend=live))
    run, input_token, rows = conversation.decoder(0.0)
    assert rows.shape == (1, 1 + k)
    ids = torch.arange(33 if fp8 else ref.CONV_RING - 1, device="cuda")
    logits = live.prefill(ids.tolist(), 0)
    cache = ref.Qwen4Cache.empty(live.weights.config, live.cache.max_len)
    oracle = mtp.MTPDrafter(live.drafter.context.weights, cache.tokens, k - 1)
    prefill_mtp_oracle(live.weights, ids, 0, cache, oracle)
    assert_mtp_prefix_close(live.drafter.context, oracle, len(ids))

    # Acceptance is exact only for the same block rounding, including the prefilled caches.
    full = host.prefill(ids.tolist(), 0)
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
def test_sampled_chat_accepts_then_rejects_shortlist_drafts(monkeypatch):
    # With tied heads, uniform draws from odd IDs have acceptance probability 1/2.
    vocab = ref.KERNEL_TEST_CONFIG.vocab_size
    live, _ = make_backends(3, tied_head=True, draft_token_ids=range(vocab - 1, 0, -2))
    draws = torch.tensor([[0.25], [0.75]], device="cuda")
    monkeypatch.setattr(torch, "rand_like", lambda _: draws)
    monkeypatch.setattr(mtp_kernel, "categorical", lambda q: q.new_full((), 2, dtype=torch.long))
    conversation = Chat(SimpleNamespace(max_len=live.cache.max_len, backend=live))
    run, anchor, rows = conversation.decoder(1.0)
    live.prefill([1, 2, 3], 0)
    conversation.pos.fill_(2)
    anchor.fill_(4)
    for pos in (4, 6):
        run()
        count, first, replacement, _ = rows[0].tolist()
        assert count == 2 and first == 5  # compact draw 2 in sorted odd IDs
        assert replacement % 2 == 0  # residual has no mass on the shortlist
        assert anchor.item() == replacement and conversation.pos.item() == pos


@torch.no_grad()
def test_spec_short_prompt_repairs_mtp_and_hands_its_caches_to_batched_prefill(monkeypatch):
    monkeypatch.setattr(chat.MegakernelSpec, "BATCH_PREFILL_MIN_TOKENS", 5)
    live, host = make_backends(3, capacity=16)
    model = chat.Qwen4ChatModel.__new__(chat.Qwen4ChatModel)
    model.backend, model.max_len = live, live.cache.max_len
    torch.compiler.reset()
    model.warm_prefill()
    monkeypatch.setattr(live, "_prompt_step", lambda: pytest.fail("capturing during user turn"))
    cache = ref.Qwen4Cache.empty(live.weights.config, 16)
    oracle = mtp.MTPDrafter(live.drafter.context.weights, cache.tokens, 2)
    start = 0
    for count in (6, 4, 5, 1):
        ids = torch.arange(start + 1, start + count + 1, device="cuda")
        graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        with torch.compiler.set_stance("fail_on_recompile"):
            actual = live.prefill(ids.tolist(), start)
        assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == graphs
        if count == 4:
            # Two blocks, one real row on the last. Change the padding tokens: neither the
            # returned row nor the next turn's usable caches should depend on them.
            host.reserve_steps(2)
            for i, block in enumerate(torch.cat([ids, ids.new_tensor([91, 92])]).split(3)):
                positions = torch.arange(3, device="cuda") + start + i * 3
                logits, features = host.target(block, positions[:1])
                host.drafter.commit(features, positions)
            expected = logits[0]
        else:
            # At the threshold, or too near the cache end to pad, use a real batched call.
            expected = host.batched_prefill(ids.tolist(), start)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        prefill_mtp_oracle(live.weights, ids, start, cache, oracle)
        start += count
        assert_mtp_prefix_close(live.drafter.context, oracle, start)


@pytest.mark.parametrize("threshold", [0, 3], ids=["batched", "replayed-suffix"])
@torch.no_grad()
def test_spec_chat_resumes_after_discarding_a_fully_accepted_block(monkeypatch, threshold):
    # Cross chunk and pool-group boundaries, then overwrite the discarded positions.
    monkeypatch.setattr(prefill, "CHUNK", 6)
    monkeypatch.setattr(chat.MegakernelSpec, "BATCH_PREFILL_MIN_TOKENS", threshold)
    live, clean = make_backends(None, tied_head=True)
    resumed, fresh = (
        Chat(SimpleNamespace(max_len=b.cache.max_len, backend=b, prefill=b.prefill, stops={0}))
        for b in (live, clean)
    )
    prompt = list(range(ref.CONV_RING + 1))
    suffix = [127, 95]  # different from the discarded tokens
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
    # Prefill stores its tip, not one state per token. Only states from that tip through
    # the last verify row can be read when resuming this conversation.
    states = torch.arange(len(prompt + suffix) - 1, end, device="cuda") % ref.STATE_RING
    torch.testing.assert_close(
        live.cache.state[:, states], clean.cache.state[:, states], rtol=0, atol=0
    )

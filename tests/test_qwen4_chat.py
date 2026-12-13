"""Qwen4 chat selection and the torch step on a tiny, checkpoint-free hybrid decoder."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from typer.testing import CliRunner

from mega_decode.megakernel.chat import SYNC_EVERY, Chat, ChatOptions, family_module, run_turn
from mega_decode.qwen4 import chat, fast, mtp, prefill, ref

from .qwen4_tiny import compare_logits, fp32_copy


@pytest.fixture
def checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "vocab_size": 10})
    )
    return tmp_path


@pytest.mark.parametrize("shortlist", [False, True], ids=["default", "shortlist"])
def test_chat_defaults_to_speculation_and_forwards_the_draft_vocab(
    checkpoint, monkeypatch, shortlist
):
    assert family_module(str(checkpoint)) is chat
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    loaded = []

    class Loaded(Exception):
        pass

    def load_model(path, options):
        loaded.append((path, options))
        raise Loaded

    monkeypatch.setattr(chat, "load_chat_model", load_model)
    args = ["--model", str(checkpoint), "--thinking"]
    expected = ChatOptions("megakernel-spec", thinking=True)
    if shortlist:
        vocab = checkpoint / "draft.json"
        vocab.write_text("[1, 9, 4]")
        args.extend(["--draft-vocab", str(vocab)])
        expected = replace(expected, draft_token_ids=(1, 9, 4))
    result = CliRunner().invoke(chat.app, args)
    assert isinstance(result.exception, Loaded), result.output
    assert loaded == [(checkpoint, expected)]


@pytest.mark.parametrize(
    ("args", "capability", "error"),
    [
        (["--backend", "unknown"], (10, 0), "Qwen4 backends"),
        (["--max-len", "33"], (10, 0), "multiple of 4"),
        (["--max-len", "1048580"], (10, 0), "1048576"),
        (["--backend", "visit"], (9, 0), "SM100"),
        (["--backend", "torch", "--verify-tokens", "2"], (10, 0), "applies to speculative"),
        (["--backend", "megakernel-spec", "--verify-tokens", "5"], (10, 0), "must be in 2 .. 4"),
        (["--backend", "megakernel-spec"], (9, 0), "SM100"),
        (["--backend", "spec-torch", "--verify-tokens", "1"], (10, 0), "must be in 2 .. 4"),
        (["--backend", "spec-torch", "--temperature", "0.5"], (10, 0), "greedily only"),
        (["--backend", "spec-torch"], (8, 0), "SM90-SM110"),
        (
            ["--backend", "spec-torch", "--draft-vocab", "ids.json"],
            (10, 0),
            "only to megakernel-spec",
        ),
    ],
)
def test_cli_rejects_qwen4_options_before_loading(
    checkpoint, args, capability, error, monkeypatch
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(chat, "load_chat_model", lambda *_: pytest.fail("loaded invalid model"))
    result = CliRunner().invoke(chat.app, ["--model", str(checkpoint), *args])
    assert result.exit_code == 2 and error in result.output, result.output


def test_dev_cli_uses_the_requested_revision_for_config_and_weights(checkpoint, monkeypatch):
    import huggingface_hub

    def config(repo, filename, *, revision):
        assert (repo, filename, revision) == ("user/fork", "config.json", "candidate")
        return str(checkpoint / filename)

    class Resolved(Exception):
        pass

    def weights(repo, *, revision, **kwargs):
        assert (repo, revision) == ("user/fork", "candidate")
        raise Resolved

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", config)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", weights)
    result = CliRunner().invoke(
        chat.app, ["--backend", "reference", "--model", "user/fork", "--revision", "candidate"]
    )
    assert isinstance(result.exception, Resolved), (result.output, result.exception)


def test_terminal_streams_raw_tags_and_split_utf8_without_redecoding_the_reply(capsys):
    model = chat.Qwen4ChatModel.__new__(chat.Qwen4ChatModel)
    model.thinking = True
    decoded = 0

    def decode(ids, *, skip_special_tokens):
        nonlocal decoded
        decoded += len(ids)
        return bytes(ids).decode(errors="replace")

    model.tokenizer = SimpleNamespace(decode=decode)
    raw = b"x" * 128 + "✨</think>answer".encode() + b"\xff"

    def reply(prompt, cap, temperature, on_token):
        tokens = []
        for byte in raw:
            tokens.append(byte)
            on_token(tokens, 0.1)
        return SimpleNamespace(tokens=tokens, prompt_tokens=2, decode_s=0.1, prefill_s=0.01)

    run_turn(SimpleNamespace(model=model, reply=reply), "Hi", None, 0.0)
    assert capsys.readouterr().out.splitlines()[0] == "<think>" + raw.decode(errors="replace")
    assert decoded < 2 * len(raw), "stream work should scale with new tokens, not reply length"


@pytest.mark.parametrize(
    ("text", "thinking", "expected"),
    [
        ("plain", False, {"content": "plain"}),
        ("why</think>answer", True, {"reasoning_content": "why", "content": "answer"}),
        ("still thinking", True, {"reasoning_content": "still thinking", "content": ""}),
    ],
)
def test_reply_history_separates_reasoning_from_the_answer(text, thinking, expected):
    assert chat.assistant_message(text, thinking) == {"role": "assistant", **expected}


@torch.no_grad()
def test_batched_prefill_resumes_then_decodes_from_oracle_history(weights, monkeypatch):
    """Cross chunk, PLE/conv ring and pool group boundaries; then compare eight decode steps."""
    monkeypatch.setattr(prefill, "CHUNK", 17)
    cfg = weights.config
    cache = ref.Qwen4Cache.empty(cfg, 64)
    eager = ref.Qwen4Cache.empty(cfg, 64)
    high = fp32_copy(eager)
    fp32 = fp32_copy(weights)
    ids = torch.randint(
        0, cfg.vocab_size, (43,), generator=torch.Generator().manual_seed(19)
    ).cuda()
    ids[16] = cfg.eos_token_id  # a 3-gram reset at the chunk boundary
    backend = chat.Reference(weights, cache)
    start = 0
    for chunk in ids.split([39, 4]):
        logits = backend.prefill(chunk.tolist(), start)
        expected = ref.forward_tokens(weights, chunk, start, eager)
        precise = ref.forward_tokens(fp32, chunk, start, high)
        metrics = compare_logits(logits, expected, precise)
        assert metrics["passed"], metrics
        start += len(chunk)
        # Intermediate GDN states within a prefill chunk aren't consumed; only its tip is.
        row = (start - 1) % ref.STATE_RING
        torch.testing.assert_close(cache.tokens[:start], eager.tokens[:start])
        for got, want in (
            (cache.conv, eager.conv),
            (cache.ple_conv, eager.ple_conv),
            (cache.state[:, row], eager.state[:, row]),
            (cache.k[:, :, :start], eager.k[:, :, :start]),
            (cache.v[:, :, :start], eager.v[:, :, :start]),
            (cache.index_k[:, :start], eager.index_k[:, :start]),
            (
                cache.index_groups[:, : start // cfg.index_group],
                eager.index_groups[:, : start // cfg.index_group],
            ),
        ):
            # BF16 projections after two mixing/sparse sublayers can differ by several ulps.
            torch.testing.assert_close(
                got,
                want,
                rtol=0,
                atol=4 * torch.finfo(torch.bfloat16).eps * want.abs().max().item(),
            )
    # A nearly tied indexer group can change which four values a decode query reads, so
    # later logits need not be ulp-close even when the greedy continuation is unchanged.
    for pos in range(start, start + 8):
        logits = ref.forward_tokens(weights, logits.argmax().reshape(1), pos, cache)
        expected = ref.forward_tokens(weights, expected.argmax().reshape(1), pos, eager)
        assert logits.isfinite().all()
        assert logits.argmax() == expected.argmax(), (pos, logits.topk(2), expected.topk(2))


@torch.no_grad()
def test_batched_prefill_compiled_ops_reuse_prompt_length_variants(weights):
    cache = ref.Qwen4Cache.empty(weights.config, 96)
    backend = chat.Reference(weights, cache)
    for length in (15, 37):
        backend.prefill(list(range(length)), 0)
    # These lengths change prompt bounds, not model geometry or the algorithms' tiles.
    with torch.compiler.set_stance("fail_on_recompile"):
        for length in (19, 41, 53):
            logits = backend.prefill(list(range(length)), 0)
            assert logits.isfinite().all()


@pytest.fixture(scope="module")
def weights(requires_sm100):
    return tiny_weights()


def tiny_weights() -> ref.Qwen4Weights:
    """Two layers: PLE + GDN, then indexed attention. No HF modeling or checkpoint needed."""
    config = ref.Qwen4Config(
        hidden_size=64, vocab_size=96, eos_token_id=1, layer_types=(ref.LINEAR, ref.INDEXED),
        hc_count=2, hc_lowrank=8, num_q_heads=4, num_kv_heads=2, head_dim=16, rotary_dim=8,
        linear_k_heads=1, linear_v_heads=2, linear_k_dim=16, linear_v_dim=16,
        index_heads=2, index_head_dim=8, index_budget=8, num_experts=4, experts_per_token=2,
        moe_intermediate_size=32, shared_intermediate_size=32, ple_layers=(0,),
        ple_embed_dim=64, heads_per_ngram=1,
    )  # fmt: skip
    return ref.random_weights(config, seed=123)


@pytest.mark.parametrize(
    "grouped", [fast.grouped_moe, prefill.KERNELS.moe], ids=["decode", "prefill"]
)
@torch.no_grad()
def test_grouped_experts_keep_bf16_additions_in_expert_order(weights, grouped):
    """Small contributions between two large, cancelling experts round away in bf16."""
    h = weights.config.hidden_size
    config = replace(weights.config, experts_per_token=4, moe_intermediate_size=h)
    w = weights.layers[0].moe
    eye = torch.eye(h, device=w.down.device, dtype=w.down.dtype)
    scales = eye.new_tensor([512, 1, 1, -512])
    w = replace(
        w,
        router=torch.zeros_like(w.router),  # uniform weights over all four experts
        gate_up=torch.cat([eye, eye]).repeat(4, 1, 1),
        down=scales[:, None, None] * eye,
    )
    x = eye.new_tensor([1, 2, 3])[:, None].expand(-1, h)
    torch.testing.assert_close(grouped(config, w, x), ref.moe(config, w, x), atol=0, rtol=0)


@torch.no_grad()
def test_fast_greedy_decode_matches_oracle_and_graph_replay(weights):
    """Replay two steps at changing positions across a wrap of both persistent rings."""
    config = weights.config
    oracle, eager, captured = (ref.Qwen4Cache.empty(config, 64) for _ in range(3))
    prompt = torch.tensor([2, 17, 8, 1, 51], device="cuda")
    graph_token = torch.zeros(1, device="cuda", dtype=torch.long)
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)

    def two_steps():
        logits = []
        for _ in range(2):
            out = fast.decode_step(weights, graph_token, pos, captured)
            graph_token.copy_(out.argmax())
            pos.add_(1)
            logits.append(out)
        return torch.stack(logits)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        two_steps()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graphed = two_steps()

    for cache in (oracle, eager, captured):
        prefill = ref.forward_tokens(weights, prompt, 0, cache)
    token = prefill.argmax().reshape(1)
    graph_token.copy_(token)
    pos.fill_(prompt.numel())
    for i in range(0, ref.CONV_RING + 2, 2):
        graph.replay()
        for j in range(2):
            t = prompt.numel() + i + j
            expected = ref.forward_tokens(weights, token, t, oracle)
            logits = fast.decode_step(weights, token, pos.new_tensor([t]), eager)
            torch.testing.assert_close(graphed[j], logits, atol=0, rtol=0)
            # Both return bf16 LM-head products cast to fp32; allow a few ulps of the
            # row's scale for different reduction orders in grouped GEMM and masked attention.
            atol = 4 * torch.finfo(torch.bfloat16).eps * expected.abs().max().item()
            torch.testing.assert_close(logits, expected, atol=atol, rtol=0)
            token = expected.argmax().reshape(1)
            assert logits.argmax() == token[0], f"greedy token at position {t}"


@torch.no_grad()
def test_prefill_rewinds_after_eight_discarded_steps(weights):
    config = weights.config
    clean, overrun = (ref.Qwen4Cache.empty(config, 64) for _ in range(2))
    length = ref.CONV_RING + 1  # wrapped rings and an unfinished indexer group
    rng = torch.Generator().manual_seed(2)
    prefix, discarded, suffix = (
        torch.randint(config.vocab_size, (length + SYNC_EVERY + 5,), generator=rng)
        .cuda()
        .split([length, SYNC_EVERY, 5])
    )
    for cache in (clean, overrun):
        ref.forward_tokens(weights, prefix, 0, cache)
    for i, token in enumerate(discarded):
        pos = torch.tensor([length + i], device="cuda", dtype=torch.int32)
        fast.decode_step(weights, token.reshape(1), pos, overrun)
    expected = ref.forward_tokens(weights, suffix, length, clean, all_logits=True)
    actual = ref.forward_tokens(weights, suffix, length, overrun, all_logits=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.no_grad()
@pytest.mark.parametrize("k", [2, 3, 4])
def test_speculative_chat_resumes_after_a_discarded_replay(weights, k, tmp_path, monkeypatch):
    """Stop at prefill's prediction, discard the graph's overrun, then extend the prefix.
    Compare the next turn to a clean, host-accepted greedy loop with the same verify shape.
    """
    from transformers import AutoTokenizer

    device, c = weights.embed.device, weights.config
    layer = ref.random_weights(replace(c, layer_types=(ref.INDEXED,), ple_layers=()), seed=17)
    rng = torch.Generator(device=device).manual_seed(9)

    def rand(*shape):
        return torch.randn(shape, device=device, generator=rng).bfloat16()

    h = c.hidden_size
    draft_weights = mtp.MTPWeights(
        replace(layer, embed=weights.embed, lm_head=weights.lm_head),
        rand(h),
        rand(c.hc_size),
        rand(h, h) / h**0.5,
        rand(h, h) / h**0.5,
    )
    monkeypatch.setattr(ref, "load_qwen4_weights", lambda *_: weights)
    monkeypatch.setattr(mtp, "load_mtp_weights", lambda *_: draft_weights)
    tokenizer = SimpleNamespace(eos_token_id=0, convert_tokens_to_ids=lambda token: 0)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_: tokenizer)
    # More than one prefill chunk, including one that starts inside an indexer group.
    monkeypatch.setattr(prefill, "CHUNK", 5)
    capacity = 64
    options = ChatOptions("spec-torch", max_len=capacity, verify_tokens=None if k == 4 else k)
    model = chat.load_chat_model(tmp_path, options)
    assert model.backend.tokens_per_step == k
    conversation = Chat(model)
    cache = ref.Qwen4Cache.empty(c, capacity)
    oracle = mtp.MTPDrafter(draft_weights, cache.tokens, k - 1, kernels=fast.FAST)
    prompt = torch.arange(13, device=device)
    suffix = torch.arange(21, 28, device=device)

    def clean_prefill(ids, start):
        return prefill.prefill_prompt(weights, cache, ids.tolist(), start, oracle.commit)

    model.stops = {int(clean_prefill(prompt, 0).argmax())}
    stopped = conversation.generate(prompt.tolist(), 5, 0.0, lambda *_: None)
    assert stopped.stopped and stopped.tokens == []
    assert conversation.cached == prompt.tolist()
    model.stops.clear()
    pos = prompt.numel() + suffix.numel()
    anchor = clean_prefill(suffix, len(prompt)).argmax().reshape(1)
    expected = anchor.tolist()
    target = fast.TorchTargetBlock(weights, cache, k)
    while len(expected) < 6:
        positions = torch.arange(pos, pos + k, device=device)
        drafts = oracle.propose(anchor, positions[:1])
        logits, features = target(torch.cat([anchor, drafts]), positions[:1])
        verified = logits.argmax(-1)
        a = next(
            (i for i, (x, y) in enumerate(zip(drafts.tolist(), verified.tolist())) if x != y),
            k - 1,
        )
        oracle.commit(features[: a + 1], positions[: a + 1])
        expected.extend(verified[: a + 1].tolist())
        anchor = verified[a : a + 1]
        pos += a + 1
    reply = conversation.generate(torch.cat([prompt, suffix]).tolist(), 6, 0.0, lambda *_: None)
    assert reply.prompt_tokens == len(suffix)
    assert reply.tokens == expected[:6]
    # Missing per-chunk drafter commits can leave the *tokens* correct (verification corrects
    # the drafts) but destroy acceptance. All settled MTP KV rows must match the clean branch.
    end = len(prompt) + len(suffix) - 1
    for live, clean in (
        (model.backend.drafter.cache.k, oracle.cache.k),
        (model.backend.drafter.cache.v, oracle.cache.v),
    ):
        torch.testing.assert_close(live[:, :, :end], clean[:, :, :end], rtol=0, atol=0)

"""Qwen4 chat selection and the torch step on a tiny, checkpoint-free hybrid decoder."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
import typer
from huggingface_hub.errors import (
    GatedRepoError,
    HFValidationError,
    LocalEntryNotFoundError,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
)
from torch._inductor.utils import fresh_cache
from typer.testing import CliRunner

from mega_decode.megakernel import sampling
from mega_decode.megakernel.chat import (
    SYNC_EVERY,
    Chat,
    ChatOptions,
    Sampling,
    family_module,
    prepare,
    run_turn,
)
from mega_decode.qwen4 import chat, fast, geometry, mtp, mtp_kernel, prefill, prefill_moe, ref

from .qwen4_tiny import (
    assert_mtp_prefix_close,
    compare_logits,
    fp8_layer,
    fp32_copy,
    prefill_mtp_oracle,
    tiny_weights,
)

# check_options validates the reference backend without touching its device.
CUDA = torch.device("cuda")


@pytest.fixture
def checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "vocab_size": 10})
    )
    return tmp_path


@pytest.mark.parametrize("shortlist", [False, True], ids=["default", "shortlist"])
def test_chat_defaults_to_speculation_and_forwards_the_draft_vocab(
    fake_gpu, checkpoint, monkeypatch, shortlist
):
    assert family_module(str(checkpoint)) is chat
    fake_gpu((10, 0))
    loaded = []

    class Loaded(Exception):
        pass

    def load_model(path, options, *, device):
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


class GpuStage:
    """A decode stage that needs the GPU, here leaving its output buffer as it was."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args):
        return args[0]  # input fusion returns its row, which the next stages only reshape

    pre = __call__


class Head(GpuStage):
    def __call__(self, weight, x, out):
        out.copy_(F.linear(x, weight).float())


def first_argmax(logits, ids, winners, out):
    """draft_argmax's result on the CPU: torch.argmax's choice, as its original token ID."""
    best = logits.argmax()
    out.copy_(best if ids is None else ids[best])


@torch.no_grad()
def test_mtp_drafter_scores_and_samples_only_its_draft_vocabulary(monkeypatch):
    """The drafter applies the shortlist around its GPU stages, so with those stubbed the host
    shows it: the head scores the shortlisted rows in ascending ID order, each draft step reads
    the previous draft's original token ID at the next position, greedy and top-1 sampled drafts
    are the best shortlisted IDs, a tempered draw off the greedy chain is the draft, sampled
    proposals are the tempered shortlist distributions in full-vocabulary coordinates, and an
    invalid shortlist is rejected."""
    vocab = 64
    config = replace(
        ref.KERNEL_TEST_CONFIG, layer_types=(ref.INDEXED,), ple_layers=(), vocab_size=vocab
    )
    target = ref.random_weights(config, seed=51, device="cpu")
    steps = []  # [token ID, position] that each draft step's input fusion and attention read

    class Inputs(GpuStage):
        def __call__(self, hidden, token):
            steps.append([token.item()])
            return hidden

    class Attention(GpuStage):
        def __call__(self, *args):
            *_, pos, _out = args
            steps[-1].append(pos.item())

    class Mixer(GpuStage):
        def pre(self, mixer, hidden, out, inject):
            out.copy_(target.embed[steps[-1][0]])  # so each step's scores follow its token

    for stage in ("MTPRepair", "MlpHalf"):
        monkeypatch.setattr(mtp_kernel, stage, GpuStage)
    stubs = {"MTPInputs": Inputs, "IndexedHalf": Attention, "Mixer": Mixer, "Head": Head}
    for stage, stub in stubs.items():
        monkeypatch.setattr(mtp_kernel, stage, stub)
    monkeypatch.setattr(mtp_kernel, "draft_argmax", first_argmax)
    monkeypatch.setattr(geometry, "runs_on", lambda device: True)
    weights = mtp.MTPWeights(target, *(None,) * 4)  # only the stubbed input fusion reads these
    tokens = torch.zeros(48, dtype=torch.long)
    for invalid in ([], [9, 64], [9, 9]):
        with pytest.raises(ValueError, match="draft"):
            mtp_kernel.MTPMegakernel(weights, tokens, 2, draft_token_ids=invalid)
    allowed = [51, 17, 43, 9, 35]
    shortlist = sorted(allowed)
    drafter = mtp_kernel.MTPMegakernel(weights, tokens, 2, draft_token_ids=allowed)

    def scores(token):
        return F.linear(target.embed[token], target.lm_head).float()[shortlist]

    def best(token):
        return shortlist[scores(token).argmax()]

    anchor, pos = torch.tensor([5]), torch.tensor([12], dtype=torch.int32)
    logits, _ = drafter.draft_step(drafter.context.features[:1], anchor, pos)
    assert torch.equal(logits, scores(5))
    first = best(5)
    chain = [first, best(first)]
    # Distinct, so a step reading the wrong token or a lookup ignoring the draw changes a draft.
    assert len({*chain, shortlist[0]}) == 3
    steps.clear()
    assert drafter.propose(anchor, pos).tolist() == chain
    assert steps == [[5, 11], [first, 12]]
    steps.clear()
    with torch.random.fork_rng(devices=[]):  # the top-1 draw still consumes noise
        drafts, proposals = drafter.sample(anchor, pos, Sampling(0.5, top_k=1))
    assert drafts.tolist() == chain
    assert steps == [[5, 11], [first, 12]]
    expected = torch.zeros(2, vocab)
    expected[[0, 1], chain] = 1
    assert torch.equal(proposals, expected)
    # Two distinct draws off the greedy chain, so a draft ignoring its draw or a step reading
    # the wrong token shows.
    draws = [0, 2]
    sampled = [shortlist[i] for i in draws]
    assert sampled[0] != first and sampled[1] != best(sampled[0])
    weights = []

    def draw(row):
        weights.append(row)
        return torch.tensor(draws[len(weights) - 1])

    monkeypatch.setattr(sampling, "categorical", draw)
    steps.clear()
    policy = Sampling(0.5, 4, 0.9)
    drafts, proposals = drafter.sample(anchor, pos, policy)
    assert drafts.tolist() == sampled and steps == [[5, 11], [sampled[0], 12]]
    expected = torch.zeros(2, vocab)
    for row, token in enumerate((5, sampled[0])):
        expected[row, shortlist] = sampling.probabilities(scores(token), *policy)
    assert (expected.count_nonzero(-1) < policy.top_k).all()  # top-p cuts inside the top k
    torch.testing.assert_close(proposals, expected)
    assert torch.equal(proposals[:, shortlist], torch.stack(weights))
    assert anchor.tolist() == [5]


@pytest.mark.parametrize(
    ("args", "capability", "error"),
    [
        (["--backend", "unknown"], (10, 0), "Qwen4 backends"),
        (["--temperature", "-1"], (10, 0), "--temperature"),
        (["--temperature", "inf"], (10, 0), "--temperature"),
        (["--max-len", "33"], (10, 0), "multiple of 4"),
        (["--max-len", "1048580"], (10, 0), "1048576"),
        (["--backend", "visit"], (9, 0), "SM100"),
        (["--backend", "torch", "--verify-tokens", "2"], (10, 0), "applies to speculative"),
        (["--backend", "megakernel-spec", "--verify-tokens", "5"], (10, 0), "must be in 2 .. 4"),
        (["--backend", "megakernel-spec"], (9, 0), "SM100"),
        (["--backend", "spec-torch", "--verify-tokens", "1"], (10, 0), "must be in 2 .. 4"),
        (["--backend", "spec-torch"], (8, 0), "SM90-SM110"),
        (
            ["--backend", "spec-torch", "--draft-vocab", "ids.json"],
            (10, 0),
            "only to megakernel-spec",
        ),
    ],
)
def test_cli_rejects_qwen4_options_before_loading(
    fake_gpu, checkpoint, args, capability, error, monkeypatch
):
    fake_gpu(capability)
    monkeypatch.setattr(chat, "load_chat_model", lambda *_: pytest.fail("loaded invalid model"))
    result = CliRunner().invoke(chat.app, ["--model", str(checkpoint), *args])
    assert result.exit_code == 2 and error in result.output, result.output


@pytest.mark.parametrize(
    "backend, args, expected",
    [
        ("megakernel-spec", [], (0.6, 7, 0.85)),
        ("spec-torch", ["--prompt", "Hi", "--top-k", "3"], (0.6, 3, 0.85)),
        ("reference", ["--temperature", "0.4", "--top-p", "1"], (0.4, 7, 1.0)),
    ],
)
def test_dev_cli_uses_resolved_sampling_for_each_turn(
    fake_gpu, checkpoint, monkeypatch, backend, args, expected
):
    (checkpoint / "generation_config.json").write_text(
        json.dumps({"do_sample": True, "temperature": 0.6, "top_k": 7, "top_p": 0.85})
    )
    fake_gpu((10, 0))
    # Keep real load_chat policy display and forwarding, without loading weights or graphs.
    monkeypatch.setattr(
        chat, "load_chat_model", lambda path, options, device: SimpleNamespace(device=device)
    )
    synchronized = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: synchronized.append(device))
    monkeypatch.setattr(chat.driver, "Chat", lambda model: SimpleNamespace(model=model))
    prepared = []
    monkeypatch.setattr(
        chat.driver, "prepare", lambda session, sampling: prepared.append(sampling)
    )
    turns, limits = [], []

    def run(session, model_or_prompt, max_tokens, sampling):
        turns.append(sampling)
        limits.append(max_tokens)

    monkeypatch.setattr(chat.driver, "run_turn" if "--prompt" in args else "run_chat", run)
    result = CliRunner().invoke(
        chat.app,
        ["--model", str(checkpoint), "--backend", backend, "--max-new-tokens", "9", *args],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert prepared == turns == [chat.driver.Sampling(*expected)]
    assert limits == [9]
    assert synchronized == [torch.device("cuda", 0)]  # the model loaded on the current GPU
    temperature, top_k, top_p = expected
    assert result.output.count(f"Sampling: T={temperature:g}, top-k={top_k}, top-p={top_p:g}") == 1


@pytest.mark.parametrize(
    "document, error",
    [
        ("[", "Expecting value"),
        ("[]", "object"),
        ('{"do_sample": "false"}', "do_sample"),
        ('{"do_sample": true, "temperature": "1"}', "temperature"),
        ('{"do_sample": false, "temperature": -1}', "temperature"),
        ('{"do_sample": true, "temperature": 0}', "temperature"),
        ('{"top_k": true}', "top-k"),
        ('{"top_p": 1.1}', "top-p"),
    ],
)
def test_malformed_generation_config_is_not_a_greedy_fallback(checkpoint, document, error):
    (checkpoint / "generation_config.json").write_text(document)
    with pytest.raises(typer.BadParameter) as exc:
        chat.check_options(str(checkpoint), "reference", 128, None, False, None, None, device=CUDA)
    assert "generation_config.json" in str(exc.value) and error in str(exc.value)


@pytest.mark.parametrize(
    "data, expected",
    [
        ({"do_sample": True}, (1.0, 50, 1.0)),
        ({"do_sample": True, "temperature": None, "top_k": None, "top_p": None}, (1.0, 50, 1.0)),
        ({"do_sample": True, "top_k": 0}, (1.0, 0, 1.0)),
        ({}, (0.0, 50, 1.0)),
        ({"do_sample": None, "temperature": 0.4}, (0.0, 50, 1.0)),
        (None, (0.0, 0, 1.0)),
    ],
    ids=["unset", "null", "explicit-no-top-k", "default-greedy", "null-do-sample", "no-file"],
)
def test_hf_generation_defaults_for_local_checkpoint_file(checkpoint, data, expected):
    if data is not None:
        (checkpoint / "generation_config.json").write_text(json.dumps(data))
    assert chat.checkpoint_sampling(str(checkpoint / "config.json"), "local") == expected


def test_only_confirmed_missing_local_config_falls_back(checkpoint):
    config = checkpoint / "generation_config.json"
    assert chat.checkpoint_sampling(str(checkpoint), "local") == (0.0, 0, 1.0)
    config.symlink_to(checkpoint / "missing-blob")
    with pytest.raises(typer.BadParameter, match="generation_config.json"):
        chat.checkpoint_sampling(str(checkpoint), "local")


def test_model_family_requires_a_model_config_object(tmp_path):
    with pytest.raises(typer.BadParameter, match="config.json"):
        family_module(str(tmp_path))
    (tmp_path / "config.json").write_text("[]")
    with pytest.raises(typer.BadParameter, match="object"):
        family_module(str(tmp_path))


@pytest.mark.parametrize("missing_file", [True, False], ids=["absent", "offline-cache-miss"])
def test_only_confirmed_missing_hub_config_falls_back(monkeypatch, missing_file):
    def download(repo, filename, *, revision):
        assert (repo, filename, revision) == (
            chat.MODEL,
            "generation_config.json",
            ref.CHECKPOINT_REVISION,
        )
        if missing_file:
            raise RemoteEntryNotFoundError(
                "file not found", response=SimpleNamespace(headers={}, request=None)
            )
        raise LocalEntryNotFoundError("offline")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    if missing_file:
        settings = chat.check_options(
            chat.MODEL, "reference", 128, None, False, None, None, device=CUDA
        )
        assert settings.sampling == (0.0, 0, 1.0)
    else:
        with pytest.raises(typer.BadParameter, match="offline"):
            chat.check_options(chat.MODEL, "reference", 128, None, False, None, None, device=CUDA)


@pytest.mark.parametrize(
    "error, expected",
    [
        (GatedRepoError, "request access"),
        (RepositoryNotFoundError, "neither a checkpoint directory nor a Hub repo"),
        (HFValidationError, "neither a checkpoint directory nor a Hub repo"),
    ],
)
def test_model_config_reports_hub_access_and_invalid_repo_errors(monkeypatch, error, expected):
    def download(*_, **__):
        if error is HFValidationError:
            raise error("invalid repo ID")
        raise error("request access", response=SimpleNamespace(headers={}, request=None))

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    with pytest.raises(typer.BadParameter, match=expected):
        family_module("user/fork", revision="candidate")


@pytest.mark.parametrize("filters", [{"top_k": -1}, {"top_p": 0.0}])
def test_invalid_filter_does_not_contact_hub(monkeypatch, filters):
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", lambda *_, **__: pytest.fail("accessed Hub")
    )
    with pytest.raises(typer.BadParameter, match="--top-"):
        chat.check_options(
            chat.MODEL, "reference", 128, None, False, None, None, device=CUDA, **filters
        )


@pytest.mark.parametrize(
    "temperature, filters, expected",
    [
        (0.0, {}, (0.0, 0, 1.0)),
        (-1.0, {}, (-1.0, 0, 1.0)),
        (0.5, {"top_k": 0, "top_p": 0.8}, (0.5, 0, 0.8)),
    ],
    ids=["greedy", "negative-greedy", "complete-sampled-policy"],
)
def test_explicit_policy_needs_no_generation_config(monkeypatch, temperature, filters, expected):
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", lambda *_, **__: pytest.fail("accessed Hub")
    )
    settings = chat.check_options(
        chat.MODEL, "reference", 128, temperature, False, None, None, device=CUDA, **filters
    )
    assert settings.sampling == expected


def test_checkpoint_do_sample_controls_default_temperature(checkpoint):
    (checkpoint / "generation_config.json").write_text(
        '{"do_sample": false, "temperature": 0.9, "top_k": 3}'
    )
    for override, expected in ((None, 0.0), (0.4, 0.4)):
        settings = chat.check_options(
            str(checkpoint), "reference", 128, override, False, None, None, device=CUDA
        )
        assert settings.sampling == (expected, 3, 1.0)


@pytest.mark.parametrize(
    "model,args,pin",
    [
        ("user/fork", ["--revision", "candidate"], "candidate"),
        (ref.FP8_MODEL, [], ref.FP8_REVISION),
    ],
)
def test_dev_cli_uses_the_requested_revision_for_config_and_weights(
    checkpoint, monkeypatch, model, args, pin
):
    import huggingface_hub

    (checkpoint / "generation_config.json").write_text('{"do_sample": true}')
    files = []

    def config(repo, filename, *, revision):
        assert (repo, revision) == (model, pin)
        files.append(filename)
        return str(checkpoint / filename)

    class Resolved(Exception):
        pass

    def weights(repo, *, revision, **kwargs):
        assert (repo, revision) == (model, pin)
        raise Resolved

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", config)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", weights)
    result = CliRunner().invoke(chat.app, ["--backend", "reference", "--model", model, *args])
    assert isinstance(result.exception, Resolved), (result.output, result.exception)
    assert set(files) == {"config.json", "generation_config.json"}


def resident_model(monkeypatch, tmp_path, options, tokenizer):
    """The chat model ``options`` load, on Qwen4's configuration but no checkpoint: its caches
    on the meta device."""
    (tmp_path / "config.json").write_text("{}")
    weights = SimpleNamespace(config=ref.Qwen4Config(), embed=torch.zeros(1))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda _: tokenizer)
    monkeypatch.setattr(ref, "load_qwen4_weights", lambda _, *, device: weights)
    empty = ref.Qwen4Cache.empty
    monkeypatch.setattr(ref.Qwen4Cache, "empty", lambda *args, device: empty(*args, device="meta"))
    return chat.Qwen4ChatModel(tmp_path, options, device=weights.embed.device)


def test_terminal_streams_raw_tags_and_split_utf8_without_redecoding_the_reply(
    monkeypatch, tmp_path, capsys
):
    decoded = 0

    def decode(ids, *, skip_special_tokens):
        nonlocal decoded
        decoded += len(ids)
        return bytes(ids).decode(errors="replace")

    options = ChatOptions("reference", 128, thinking=True)
    model = resident_model(monkeypatch, tmp_path, options, Mock(decode=decode))
    raw = b"x" * 128 + "✨</think>answer".encode() + b"\xff"

    def reply(prompt, cap, sampling, on_token):
        tokens = []
        for byte in raw:
            tokens.append(byte)
            on_token(tokens, 0.1)
        return SimpleNamespace(tokens=tokens, prompt_tokens=2, decode_s=0.1, prefill_s=0.01)

    run_turn(SimpleNamespace(model=model, reply=reply), "Hi", None, chat.driver.Sampling())
    assert capsys.readouterr().out.splitlines()[0] == "<think>" + raw.decode(errors="replace")
    assert decoded < 2 * len(raw), "stream work should scale with new tokens, not reply length"


def test_prompt_renders_every_turn(monkeypatch, tmp_path):
    tokenizer = Mock(apply_chat_template=lambda messages, **_: [m["content"] for m in messages])
    model = resident_model(monkeypatch, tmp_path, ChatOptions("reference"), tokenizer)
    turns = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ]
    assert model.prompt_ids(turns) == ["a", "b", "c"]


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
    cache = ref.Qwen4Cache.empty(cfg, 64, device="cuda")
    eager = ref.Qwen4Cache.empty(cfg, 64, device="cuda")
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
def test_fp8_batched_prefill_matches_bf16_weights_on_short_chunks(requires_sm100, monkeypatch):
    cfg = replace(
        tiny_weights().config, layer_types=(ref.INDEXED,), ple_layers=(), hidden_size=256,
        moe_intermediate_size=128, num_experts=8,
    )  # fmt: skip
    source = ref.random_weights(cfg, device="cuda")
    layer = source.layers[0]
    packed = fp8_layer(layer).moe

    def expand(w, scale):
        full = scale.repeat_interleave(ref.FP8_BLOCK, 1).repeat_interleave(ref.FP8_BLOCK, 2)
        return (w.float() * full).bfloat16()

    dense = replace(
        layer.moe,
        gate_up=expand(packed.gate_up, packed.gate_up_scale),
        down=expand(packed.down, packed.down_scale),
    )
    monkeypatch.setattr(prefill, "CHUNK", 7)

    def run(moe):
        weights = replace(source, layers=(replace(layer, moe=moe),))
        backend = chat.Reference(weights, ref.Qwen4Cache.empty(cfg, 16, device="cuda"))
        # Full chunk, two-row last chunk, then a resumed singleton on that live cache.
        return backend.prefill(list(range(9)), 0), backend.prefill([2], 9)

    torch.testing.assert_close(run(packed), run(dense), atol=0, rtol=0)

    # A data-dependent active expert count would read back to the host during capture.
    x = source.embed[:2].clone()
    prefill.KERNELS.moe(cfg, packed, x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = prefill.KERNELS.moe(cfg, packed, x)
    for rows in (source.embed[2:4], source.embed[4:6]):
        x.copy_(rows)
        graph.replay()
        torch.testing.assert_close(result, prefill.KERNELS.moe(cfg, dense, x), atol=0, rtol=0)


@torch.no_grad()
def test_batched_prefill_compiled_ops_reuse_prompt_length_variants(weights):
    def exercise(capacity, lengths):
        backend = chat.Reference(
            weights, ref.Qwen4Cache.empty(weights.config, capacity, device="cuda")
        )
        start = 0
        for count in lengths:
            logits = backend.prefill(list(range(count)), start)
            assert logits.isfinite().all()
            start += count

    # Singleton and multi-row paths, including a dense-only prefix, a dense/sparse split,
    # then sparse-only resumes. Neither convolution ring bounds nor capacity are model shapes.
    exercise(96, [1, 3, 17, 1, 37])
    exercise(96, [41])
    graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    with torch.compiler.set_stance("fail_on_recompile"):
        for capacity in (96, 144):
            exercise(capacity, [1, 4, 19, 1, 36])
            exercise(capacity, [43])
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == graphs


@torch.no_grad()
def test_batched_moe_rounding_is_independent_of_first_compile_shape(requires_sm100):
    # Keep the checkpoint's 256-way softmax and top-8 renormalization, but use narrow experts.
    cfg = replace(
        ref.KERNEL_TEST_CONFIG, layer_types=(ref.LINEAR,), ple_layers=(), hidden_size=64,
        num_experts=256, moe_intermediate_size=32, shared_intermediate_size=64,
    )  # fmt: skip
    w = ref.random_weights(cfg, device="cuda").layers[0].moe
    generator = torch.Generator(device="cuda").manual_seed(6)
    x = torch.randn(2048, cfg.hidden_size, device="cuda", generator=generator).bfloat16()

    def compile_then_run(first: int) -> torch.Tensor:
        torch.compiler.reset()
        # A cached FX graph from the other order would mask a first-shape-dependent schedule.
        with fresh_cache():
            prefill.KERNELS.moe(cfg, w, x[:first])
            return prefill.KERNELS.moe(cfg, w, x).cpu()

    torch.testing.assert_close(compile_then_run(32), compile_then_run(2048), rtol=0, atol=0)


@torch.no_grad()
def test_prepared_chat_prefills_new_turns_without_compiling(requires_qwen4_gpu, triton_compiles):
    # Start with cold Dynamo guards even if a previous test ran the same model geometry.
    torch.compiler.reset()
    model = chat.Qwen4ChatModel.__new__(chat.Qwen4ChatModel)
    model.max_len = 8192
    cfg = ref.KERNEL_TEST_CONFIG
    model.backend = chat.Reference(
        ref.random_weights(cfg, device="cuda"),
        ref.Qwen4Cache.empty(cfg, model.max_len, device="cuda"),
    )
    model.device = model.backend.weights.embed.device
    conversation = Chat(model)
    prepare(conversation, chat.driver.Sampling())
    graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    triton_compiles.clear()
    ids = [i % cfg.vocab_size for i in range(5001)]
    with torch.compiler.set_stance("fail_on_recompile"):
        # Cross the dense boundary (2051 rows), then vary the number of sparse queries
        # independently of the cache length. These lengths exercise different split counts.
        for end, new in ((5000, 5000), (5001, 1), (2000, 2000), (2100, 100)):
            logits, fed = conversation.prefill(ids[:end])
            assert fed == new and logits.isfinite().all()
        if model.backend.gb10:
            for new in (2, 4, 8, 11, 24, 128):
                logits, fed = conversation.prefill(ids[: len(conversation.cached) + new])
                assert fed == new and logits.isfinite().all()
            assert not triton_compiles
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == graphs


def test_compiled_row_shapes_have_independent_model_budgets():
    # Give each width room only for the singleton and multi-row schedules. A shared cache
    # would already be full when the second geometry runs its first prompt.
    @fast.compile_rows
    def reduce(x):
        return x.sum(-1)

    def run(width, count):
        x = torch.arange(count * width).view(count, width)
        assert torch.equal(reduce(x), x.sum(-1))

    with torch._dynamo.config.patch(recompile_limit=2):
        for width in (4, 16):
            for count in (1, 3):
                run(width, count)
        with torch.compiler.set_stance("fail_on_recompile"):
            for width in (16, 4):
                run(width, 21)


@pytest.mark.parametrize(("start", "ids"), [(0, []), (-1, [2]), (62, [2, 3, 4])])
def test_invalid_batched_prefill_does_not_overwrite_prefix(weights, start, ids):
    cache = ref.Qwen4Cache.empty(weights.config, 64, device="cuda")
    cache.tokens.fill_(7)
    with pytest.raises(ValueError, match="out-of-bounds prefill"):
        prefill.prefill_prompt(weights, cache, ids, start)
    assert (cache.tokens == 7).all()


@pytest.fixture(scope="module")
def weights(requires_sm100):
    return tiny_weights()


@pytest.mark.parametrize(
    "grouped", [fast.grouped_moe, prefill.KERNELS.moe], ids=["decode", "prefill"]
)
@torch.no_grad()
def test_grouped_experts_keep_bf16_additions_in_expert_order(weights, grouped):
    """Small contributions between two large, cancelling experts round away in bf16."""
    _check_expert_order(weights, grouped)


@torch.no_grad()
def test_spark_grouped_experts_keep_bf16_additions_in_expert_order(requires_gb10):
    config = replace(tiny_weights().config, hidden_size=128)
    _check_expert_order(
        ref.random_weights(config, seed=123, device="cuda"), prefill.SPARK_KERNELS.moe
    )


def test_spark_swiglu_rounds_before_multiply(requires_gb10):
    gate = torch.ones((8, 512), device="cuda", dtype=torch.bfloat16)
    pair = torch.cat((gate, 9 * gate), dim=1)
    # Without the intermediate BF16 rounding the product rounds to 6.59375.
    assert torch.equal(fast._swiglu_rows(pair), torch.full_like(gate, 6.5625))


def _check_expert_order(weights, grouped):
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
def test_fast_greedy_decode_matches_oracle_and_graph_replay(requires_sm100_or_sm121):
    """Replay two steps at changing positions across a wrap of both persistent rings."""
    backend = chat.Spark if requires_sm100_or_sm121.gb10 else chat.Torch
    weights = tiny_weights()
    config = weights.config
    oracle, eager, captured = (ref.Qwen4Cache.empty(config, 64, device="cuda") for _ in range(3))
    replay = backend(weights, captured)
    direct = backend(weights, eager)
    prompt = torch.tensor([2, 17, 8, 1, 51], device="cuda")
    graph_token = torch.zeros(1, device="cuda", dtype=torch.long)
    pos = torch.zeros(1, device="cuda", dtype=torch.int32)

    def two_steps():
        logits = []
        for _ in range(2):
            out = replay.step(graph_token, pos)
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
            logits = direct.step(token, pos.new_tensor([t]))
            torch.testing.assert_close(graphed[j], logits, atol=0, rtol=0)
            # Both return bf16 LM-head products cast to fp32; allow a few ulps of the
            # row's scale for different reduction orders in grouped GEMM and masked attention.
            atol = 4 * torch.finfo(torch.bfloat16).eps * expected.abs().max().item()
            torch.testing.assert_close(logits, expected, atol=atol, rtol=0)
            token = expected.argmax().reshape(1)
            assert logits.argmax() == token[0], f"greedy token at position {t}"


@pytest.mark.parametrize(("width", "groups"), [(127, 2), (128, 1)])
def test_spark_grouped_mm_rejects_mismatched_expert_geometry(width, groups):
    x = torch.empty((8, width), dtype=torch.bfloat16)
    weight = torch.empty((2, 128, 128), dtype=x.dtype)
    offsets = torch.full((groups,), len(x), dtype=torch.int32)
    with pytest.raises(ValueError, match="expert"):
        prefill_moe.grouped_mm(x, weight, None, offsets)


def test_spark_grouped_mm_rejects_fp16_before_reinterpreting_pairs():
    x = torch.empty(8, 128, dtype=torch.bfloat16)
    weight = torch.empty(1, 128, 128, dtype=x.dtype)
    offsets = torch.tensor([8], dtype=torch.int32)
    for rows, matrix in [(x.half(), weight), (x, weight.half())]:
        with pytest.raises(ValueError, match="BF16"):
            prefill_moe.grouped_mm(rows, matrix, None, offsets)


@torch.no_grad()
@pytest.mark.parametrize("tokens", [4095, 4096, 4097])
@pytest.mark.parametrize("gather", [False, True])
def test_spark_expert_tails_across_long_prefill_crossover(requires_gb10, tokens, gather):
    # Independent exact sums for small integer inputs, including both sides
    # of the partial-tile cutoff and of the next full tile.
    counts = [0, 47, 48, 49, 111, 112, 113, 160, 161]
    counts.append(tokens * 8 - sum(counts))
    rows = tokens if gather else tokens * 8
    x = torch.randint(-2, 3, (rows, 128), device="cuda").bfloat16()
    source = (
        torch.randperm(tokens * 8, device=x.device, dtype=torch.int32) // 8 if gather else None
    )
    offsets = torch.zeros(256, device=x.device, dtype=torch.int32)
    offsets[: len(counts)] = offsets.new_tensor(counts)
    offsets.cumsum_(0)
    weights = torch.randint(-2, 3, (256, 128, 128), device=x.device).to(torch.float8_e4m3fn)
    scales = torch.randint(1, 8, (256, 1, 1), device=x.device).float() / 16
    actual = prefill_moe.grouped_mm(x, weights, scales, offsets, source)
    routed = x[source] if gather else x
    expected = torch.cat(
        [
            F.linear(rows.float(), weights[i].float() * scales[i])
            for i, rows in enumerate(routed.split(counts))
        ]
    )
    torch.testing.assert_close(actual, expected.bfloat16(), atol=0, rtol=0)


@torch.no_grad()
def test_spark_expert_scales_round_only_after_expansion(requires_gb10):
    x = torch.randn(73, 256, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(3, 256, 256, device=x.device).to(torch.float8_e4m3fn)
    scales = torch.rand(3, 2, 2, device=x.device)
    offsets = torch.tensor([8, 8, 73], device=x.device, dtype=torch.int32)
    dense = ref.expert_matrix(weights, scales)
    actual = prefill_moe.grouped_mm(x, weights, scales, offsets)
    expected = prefill_moe.grouped_mm(x, dense, None, offsets)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.no_grad()
def test_spark_grouped_mm_reads_changed_offsets(requires_gb10):
    # Integer inputs make the BF16 result exact, even with a different reduction tree.
    x = (
        torch.arange(64, device="cuda", dtype=torch.bfloat16)
        .view(64, 1)
        .expand(-1, 128)
        .contiguous()
    )
    # A contiguous input can start halfway through a packed BF16 pair.
    shifted = F.pad(x.flatten(), (1, 0))[1:].view_as(x)
    eye = torch.eye(128, dtype=x.dtype, device=x.device)
    w = torch.stack([eye, -eye, 2 * eye]).transpose(1, 2)
    offs = torch.empty(3, device=x.device, dtype=torch.int32)
    for ends in ([0, 17, 64], [33, 33, 64], [16, 64, 64]):
        offs.copy_(offs.new_tensor(ends))
        actual = prefill_moe.grouped_mm(shifted, w.transpose(1, 2), None, offs)
        expected = torch.nn.functional.grouped_mm(x, w, offs=offs)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.no_grad()
@pytest.mark.parametrize(("n", "k"), [(1024, 2048), (2048, 512)])
def test_spark_prefill_fp8_experts_on_odd_admission_tail(
    requires_gb10, fp32_bf16_matmul_reductions, n, k
):
    # 2,609 prompt tokens after two live 1,024-token chunks. Exercise empty
    # experts, both sides of a tile boundary, and an expert spanning many tiles.
    rows = 561 * 8
    x = torch.randint(-2, 3, (rows, k), device="cuda").bfloat16()
    weights = torch.randint(-2, 3, (256, n, k), device="cuda", dtype=torch.int8).to(
        torch.float8_e4m3fn
    )
    scales = torch.randint(1, 8, (256, n // 128, k // 128), device="cuda").float() / 16
    offsets = torch.empty(256, dtype=torch.int32, device="cuda")
    for counts in ([0, 63, 64, 65, 0, rows - 192], [rows - 192, 0, 65, 64, 63, 0]):
        groups = [0, 1, 17, 80, 154, 255]
        offsets.zero_()
        offsets[groups] = offsets.new_tensor(counts)
        offsets.cumsum_(0)
        actual = prefill_moe.grouped_mm(x, weights, scales, offsets)
        # Small dyadic inputs make every FP32 partial sum exact. Only the final
        # BF16 rounding remains; the oracle never reads the kernel's offsets.
        expected = torch.cat(
            [
                F.linear(chunk, ref.expert_matrix(weights, scales, expert))
                for chunk, expert in zip(x.split(counts), groups, strict=True)
                if chunk.numel()
            ]
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.no_grad()
def test_spark_chunked_prefill_resumes_into_decode(requires_gb10, monkeypatch):
    weights = tiny_weights()
    config = weights.config
    monkeypatch.setattr(prefill, "SPARK_CHUNK", 512)
    backend = chat.Spark(weights, ref.Qwen4Cache.empty(config, 544, device="cuda"))
    oracle = ref.Qwen4Cache.empty(config, 544, device="cuda")
    fp32, high = fp32_copy(weights), fp32_copy(oracle)
    ids = torch.arange(520, device="cuda") % config.vocab_size
    for first, end in [(0, 513), (513, 519), (519, 520)]:
        chunk = ids[first:end]
        if end == len(ids):
            actual = backend.step(chunk, ids.new_tensor([first]))
        else:
            actual = backend.prefill(chunk.tolist(), first)
        expected = ref.forward_tokens(weights, chunk, first, oracle)
        precise = ref.forward_tokens(fp32, chunk, first, high)
        metrics = compare_logits(actual, expected, precise)
        assert metrics["passed"], metrics


@torch.no_grad()
def test_spark_warmup_loads_long_experts_under_prefill_target(requires_gb10):
    cfg = replace(
        tiny_weights().config,
        hidden_size=128,
        moe_intermediate_size=128,
        num_experts=256,
        experts_per_token=8,
    )
    source = ref.random_weights(cfg, device="cuda")
    weights = replace(source, layers=tuple(map(fp8_layer, source.layers)))
    model = chat.Qwen4ChatModel.__new__(chat.Qwen4ChatModel)
    model.max_len = 4096
    model.backend = chat.Spark(weights, ref.Qwen4Cache.empty(cfg, model.max_len, device="cuda"))
    prefill_moe.compile_expert_mm.cache_clear()
    for fn, *args in model.backend.kernels():
        fn(*args)
    compiled = prefill_moe.compile_expert_mm.cache_info()
    model.warm_prefill()
    warmed = prefill_moe.compile_expert_mm.cache_info()
    assert compiled.currsize == warmed.currsize == 4  # short and tall gate/up and down
    model.prefill([2] * model.max_len, 0)
    after = prefill_moe.compile_expert_mm.cache_info()
    # A disk hit still loads a new kernel into this process.
    assert after.currsize == warmed.currsize and after.misses == warmed.misses
    assert after.hits > warmed.hits


@torch.no_grad()
def test_spark_fp8_matches_expanded_weights_across_replay(requires_gb10):
    cfg = replace(tiny_weights().config, hidden_size=256, moe_intermediate_size=128)
    source = ref.random_weights(cfg, device="cuda")
    fp8, expanded = [], []
    for layer in source.layers:
        moe = layer.moe
        gate = (moe.gate_up * 256).to(torch.float8_e4m3fn)
        down = (moe.down * 256).to(torch.float8_e4m3fn)
        scales = torch.full((cfg.num_experts, 2, 2), 1 / 256, device="cuda")
        packed = replace(
            moe, gate_up=gate, gate_up_scale=scales, down=down, down_scale=scales[:, :, :1]
        )
        dense = replace(moe, gate_up=gate.bfloat16() / 256, down=down.bfloat16() / 256)
        p = q = layer.ple
        if p is not None:
            table = (p.table * 16).to(torch.float8_e4m3fn)
            p = replace(p, table=table, table_scale=table.new_ones(1, dtype=torch.bfloat16) / 16)
            q = replace(q, table=table.bfloat16() / 16)
        fp8.append(replace(layer, moe=packed, ple=p))
        expanded.append(replace(layer, moe=dense, ple=q))

    def generate(layers):
        model = chat.Qwen4ChatModel.__new__(chat.Qwen4ChatModel)
        model.max_len = 64
        model.stops = set()
        model.backend = chat.Spark(
            replace(source, layers=tuple(layers)), ref.Qwen4Cache.empty(cfg, 64, device="cuda")
        )
        model.device = source.embed.device
        conversation = Chat(model)
        greedy = chat.driver.Sampling()
        prepare(conversation, greedy)
        first = conversation.generate([2, 17, 8], 5, greedy, lambda *_: None)
        second = conversation.generate(conversation.cached + [9], 5, greedy, lambda *_: None)
        assert second.prompt_tokens == 1
        return first.tokens, second.tokens

    assert generate(fp8) == generate(expanded)


@torch.no_grad()
def test_prefill_rewinds_after_eight_discarded_steps(weights):
    config = weights.config
    clean, overrun = (ref.Qwen4Cache.empty(config, 64, device="cuda") for _ in range(2))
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
@pytest.mark.parametrize("k,temperature", [(2, 0.0), (3, 0.0), (4, 0.0), (3, 1.0)])
def test_speculative_chat_resumes_after_a_discarded_replay(
    weights, k, temperature, checkpoint, monkeypatch
):
    """Stop at prefill's prediction, discard the graph's overrun, then extend the prefix.
    Compare the next turn to a clean, host-accepted greedy loop with the same verify shape.
    """
    from transformers import AutoTokenizer

    device, c = weights.embed.device, weights.config
    layer = ref.random_weights(
        replace(c, layer_types=(ref.INDEXED,), ple_layers=()), seed=17, device="cuda"
    )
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
    monkeypatch.setattr(ref, "load_qwen4_weights", lambda _, device: weights)
    monkeypatch.setattr(mtp, "load_mtp_weights", lambda *_: draft_weights)
    tokenizer = SimpleNamespace(eos_token_id=0, convert_tokens_to_ids=lambda token: 0)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_: tokenizer)
    # More than one prefill chunk, including one that starts inside an indexer group.
    monkeypatch.setattr(prefill, "CHUNK", 5)
    capacity = 64
    options = ChatOptions("spec-torch", max_len=capacity, verify_tokens=None if k == 4 else k)
    model = chat.load_chat_model(checkpoint, options, device=weights.embed.device)
    assert model.backend.tokens_per_step == k
    # A nucleus below 1/vocab selects just the lowest-ID maximum, even in a tie.
    conversation = Chat(model)
    sampling = chat.driver.Sampling(temperature, top_p=0.5 / c.vocab_size)
    cache = ref.Qwen4Cache.empty(c, capacity, device="cuda")
    oracle = mtp.MTPDrafter(draft_weights, cache.tokens, k - 1, kernels=fast.FAST)
    host = chat.SpecTorch(
        weights, ref.Qwen4Cache.empty(c, capacity, device="cuda"), draft_weights, k
    )
    prompt = torch.arange(13, device=device)
    suffix = torch.arange(21, 28, device=device)

    prefill_mtp_oracle(weights, prompt, 0, cache, oracle)
    model.stops = {int(host.prefill(prompt.tolist(), 0).argmax())}
    stopped = conversation.generate(prompt.tolist(), 5, sampling, lambda *_: None)
    assert stopped.stopped and stopped.tokens == []
    assert conversation.cached == prompt.tolist()
    model.stops.clear()
    pos = prompt.numel() + suffix.numel()
    prefill_mtp_oracle(weights, suffix, len(prompt), cache, oracle)
    anchor = host.prefill(suffix.tolist(), len(prompt)).argmax().reshape(1)
    # Verification can return correct tokens even if the prompt never reached the drafter.
    # Check the prompt features before another replay overwrites them in the ring.
    reply = conversation.generate(
        torch.cat([prompt, suffix]).tolist(),
        6,
        sampling,
        lambda *_: None,
        on_prefill=lambda: assert_mtp_prefix_close(model.backend.drafter, oracle, pos),
    )
    expected = anchor.tolist()
    while len(expected) < 6:
        positions = torch.arange(pos, pos + k, device=device)
        drafts = host.drafter.propose(anchor, positions[:1])
        logits, features = host.decode.target(torch.cat([anchor, drafts]), positions[:1])
        verified = logits.argmax(-1)
        a = next(
            (i for i, (x, y) in enumerate(zip(drafts.tolist(), verified.tolist())) if x != y),
            k - 1,
        )
        host.drafter.commit(features[: a + 1], positions[: a + 1])
        expected.extend(verified[: a + 1].tolist())
        anchor = verified[a : a + 1]
        pos += a + 1
    assert reply.prompt_tokens == len(suffix)
    assert reply.tokens == expected[:6]

"""Glimmer's native target and DFlash through the shared chat driver."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import (
    AutoTokenizer,
    MuseGlimmerAssistantConfig,
    MuseGlimmerAssistantModel,
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
)
from typer.testing import CliRunner

from mega_decode import cli, runtime
from mega_decode.glimmer import chat, dflash, ref, runner, serve
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.spec import greedy_host_loop


class Loaded(Exception):
    pass


@pytest.mark.parametrize(
    ("backend", "drafted"),
    [(["--backend", "megakernel"], False), ([], True)],
    ids=["target-only", "speculative"],
)
def test_launch_options_reach_the_chat_model(tmp_path, monkeypatch, fake_gpu, backend, drafted):
    """From the CLI to Glimmer's chat model: --max-len sizes the target's cache and the
    drafter's, only the speculative backend loads a DFlash drafter, which shares its verify width
    and taps with the target, --reasoning-effort reaches the prompts and the sampling options the
    chat's policy. Stand-ins replace what
    needs the GPU or the checkpoint's weights."""
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "assistant").mkdir()
    config = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=1)
    weights = SimpleNamespace(config=config, embed=torch.zeros(1))
    tokenizer = SimpleNamespace(eos_token_id=1, convert_tokens_to_ids=lambda _: 2)
    drafters, efforts = [], []

    class Drafter:
        taps = (0, 2)

        def __init__(self, checkpoint, weights, max_len, tokens):
            self.num_drafts = tokens - 1
            drafters.append((max_len, tokens))

        def kernels(self):
            return [("shared-head",), ("draft",)]

    def target(weights, cache, tokens=1, taps=()):
        return SimpleNamespace(
            cache=cache,
            tokens=tokens,
            taps=taps,
            fast_head=False,
            vocab=None,
            kernels=lambda: [("target",), ("shared-head",)],
        )

    def load(family, model, options, *, device, revision=None):
        assert options.sampling == driver.Sampling(0.7, 5, 0.9)
        raise Loaded(family.load_chat_model(Path(model), options, device=device))

    def prompt_ids(tokenizer, messages, effort):
        efforts.append(effort)
        return [0]

    fake_gpu((10, 0))
    monkeypatch.setattr(driver, "load_chat", load)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_: tokenizer)
    monkeypatch.setattr(ref, "load_weights", lambda *_, **__: weights)
    monkeypatch.setattr(dflash, "DFlash", Drafter)
    monkeypatch.setattr(runner, "Target", target)
    monkeypatch.setattr(serve, "prompt_ids", prompt_ids)
    args = ["--model", "glimmer", "--checkpoint", str(tmp_path), *backend]
    args += ["--temperature", "0.7", "--top-k", "5", "--top-p", "0.9"]
    args += ["--reasoning-effort", "medium", "serve", "--max-len", "1024"]
    result = CliRunner().invoke(cli.app, args)
    assert isinstance(result.exception, Loaded), (result.output, result.exception)
    [model] = result.exception.args
    assert model.cache.max_len == 1024
    if drafted:
        loaded = model.backend.target
        assert model.backend.drafter is model.drafter
        assert model.backend.max_replay_steps == 1
        assert model.backend.kernels() == [("target",), ("shared-head",), ("draft",)]
    else:
        loaded = model.backend
    assert loaded.cache is model.cache
    assert (loaded.tokens, loaded.taps) == ((16, Drafter.taps) if drafted else (1, ()))
    assert drafters == ([(1024, 16)] if drafted else [])
    model.prompt_ids([{"role": "user", "content": "Hi"}])
    assert efforts == ["medium"]


@pytest.fixture
def checkpoint(tmp_path, monkeypatch, seed_cpu, requires_sm100_or_sm121):
    rope = {"rope_type": "default", "rope_theta": 500000.0}
    config = MuseGlimmerConfig(
        text_config=MuseGlimmerTextConfig(
            num_hidden_layers=4,
            hidden_size=512,
            intermediate_size=1024,
            num_attention_heads=32,
            num_key_value_heads=2,
            head_dim=128,
            sliding_window=19,
            vocab_size=256,
            eos_token_id=1,
            bos_token_id=2,
            rope_parameters=rope,
        ),
        vision_config=MuseGlimmerVisionConfig(
            num_hidden_layers=1, hidden_size=64, intermediate_size=64, num_attention_heads=4
        ),
        out_hidden_size=64,
        projector_hidden_size=64,
    )
    target = MuseGlimmerForConditionalGeneration._from_config(
        config, dtype=torch.bfloat16, attn_implementation="eager"
    )
    target.save_pretrained(tmp_path)
    draft = MuseGlimmerAssistantConfig(
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        target_layer_ids=[0, 2],
        mask_token_id=255,
        sliding_window=24,
        rope_parameters=rope,
    )
    MuseGlimmerAssistantModel._from_config(draft, dtype=torch.bfloat16).save_pretrained(
        tmp_path / "assistant"
    )
    tokenizer = SimpleNamespace(eos_token_id=1, convert_tokens_to_ids=lambda _: 2)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_: tokenizer)
    monkeypatch.setattr(chat, "CHUNK", 13)
    return tmp_path


@pytest.mark.parametrize("width", [2, 7, 16])
@torch.no_grad()
def test_spec_step_decodes_the_host_loop(checkpoint, width):
    """Eager and captured DFlash steps agree with host decisions on the same verifier."""
    options = driver.ChatOptions("megakernel-spec", max_len=128, verify_tokens=width)
    model = chat.load_chat_model(checkpoint, options, device=torch.device("cuda"))
    live = driver.Chat(model)
    decode = model.backend.decode
    ids = list(range(23))
    positions = torch.arange(model.max_len, device=model.device)

    def verify(block, pos):
        scores, features = decode.target(block, positions[pos : pos + 1])
        return scores.argmax(-1), features

    run, token, rows = live.decoder(driver.GREEDY)
    for replay in (False, True):
        logits = model.prefill(ids, 0)
        token.copy_(logits.argmax())
        live.pos.fill_(len(ids) - 1)
        generated, accepted = [token.item()], []
        for _ in range(4):
            if replay:
                run(live.pos.item() + 1)
            else:
                decode(token, live.pos, rows[0])
            count, *committed = rows[0].tolist()
            generated.extend(committed[:count])
            accepted.append(count - 1)
            assert live.pos.item() == len(ids) + len(generated) - 2
            assert token.item() == generated[-1]
        expected = greedy_host_loop(
            model.prefill(ids, 0),
            len(ids),
            len(generated),
            propose=lambda anchor, pos: model.drafter.propose(anchor, positions[pos : pos + 1]),
            verify=verify,
            commit=model.drafter.commit,
        )
        assert generated == expected.tokens
        assert accepted == expected.accepted


@pytest.mark.parametrize("width", [1, 2, 16])
@torch.no_grad()
def test_block_replays_and_recovers_after_rejected_suffix(checkpoint, width):
    spec = width != 1
    options = driver.ChatOptions(
        "megakernel-spec" if spec else "megakernel",
        max_len=128,
        verify_tokens=width if spec else None,
        reasoning_effort="high",
    )
    model = chat.load_chat_model(checkpoint, options, device=torch.device("cuda"))
    live = driver.Chat(model)
    model.stops = set()
    driver.prepare(live, driver.GREEDY)
    ids = list(range(23))
    if not spec:
        run, token, rows = live.decoder(driver.GREEDY)
        token.copy_(live.prefill(ids)[0].argmax())
        live.pos.fill_(len(ids) - 1)
        run(len(ids))
        assert live.pos.item() == len(ids) - 1 + driver.SYNC_EVERY
        assert rows[:, 0].eq(1).all()
    # A capped answer leaves speculative rows past the live prefix. The next turn
    # must overwrite them and agree with a clean prefill at the same chunk boundaries.
    live.restart()
    reply = live.generate(ids, 3, driver.GREEDY, lambda *_: None)
    followup = ids + reply.tokens + [65, 66]
    resumed = live.generate(followup, 5, driver.GREEDY, lambda *_: None)
    assert resumed.prompt_tokens == 2
    live.restart()
    live.prefill(followup[:-2])
    assert live.generate(followup, 5, driver.GREEDY, lambda *_: None).tokens == resumed.tokens
    sampled = live.generate(ids, 4, driver.Sampling(1.0, 8, 0.95), lambda *_: None)
    assert len(sampled.tokens) == 4 and all(0 <= t < 256 for t in sampled.tokens)


@pytest.mark.parametrize(
    "precision, target",
    [
        (None, (serve.MODEL, chat.REVISION)),
        ("bf16", (serve.MODEL, chat.REVISION)),
        ("nvfp4", (chat.NVFP4_MODEL, chat.NVFP4_REVISION)),
    ],
)
def test_profile_loads_the_pinned_target_on_the_current_gpu(
    gpus, monkeypatch, tmp_path, precision, target
):
    """The served profile downloads the target --precision names at its pin and loads it on the
    current GPU."""
    hub = pytest.importorskip("huggingface_hub")
    gpus({0: (10, 0), 1: (10, 0)}, current=1)
    downloads = []

    def snapshot_download(repo, *, revision, **_):
        downloads.append((repo, revision))
        return str(tmp_path)

    monkeypatch.setattr(hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(
        chat, "GlimmerChatModel", lambda *_, device: SimpleNamespace(device=device)
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(driver, "Chat", lambda model: SimpleNamespace(model=model))
    monkeypatch.setattr(driver, "prepare", lambda session, sampling: None)
    session = runtime.profile("glimmer", precision=precision).load()
    assert downloads == [target]
    assert session.model.device == torch.device("cuda", 1)


def test_chat_model_builds_on_its_device_with_the_pinned_assistant(
    monkeypatch, tmp_path, isolated_hardware
):
    """The model's device reaches the weights, the B200 packing check and the cache, and a
    checkpoint without assistant/ downloads the assistant at its pin."""
    hub = pytest.importorskip("huggingface_hub")
    device = torch.device("cuda", 1)
    placed = {}
    downloads = []

    def properties(device):
        placed["packing"] = device
        return SimpleNamespace(
            major=10, minor=0, multi_processor_count=148, shared_memory_per_block_optin=232448
        )

    def load_weights(checkpoint, *, device, pack_if):
        placed["weights"] = device
        assert pack_if(MuseGlimmerTextConfig())  # the 30B target's shape
        return SimpleNamespace(config=None, embed=SimpleNamespace(device=device))

    def empty(config, max_len, *, device):
        placed["cache"] = device
        return SimpleNamespace(k=SimpleNamespace(device=device))

    def snapshot_download(repo, *, revision, **_):
        downloads.append((repo, revision))
        return str(tmp_path / "assistant-snapshot")

    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        lambda *_: SimpleNamespace(eos_token_id=1, convert_tokens_to_ids=lambda _: 2),
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(ref, "load_weights", load_weights)
    monkeypatch.setattr(ref.Cache, "empty", empty)
    monkeypatch.setattr(hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(
        dflash, "DFlash", lambda *_: SimpleNamespace(taps=(0,), num_drafts=15, kernels=list)
    )
    monkeypatch.setattr(
        runner,
        "Target",
        lambda weights, cache, *_: SimpleNamespace(
            cache=cache, tokens=16, fast_head=False, vocab=None, kernels=list
        ),
    )
    options = driver.ChatOptions("megakernel-spec", max_len=128, verify_tokens=16)
    model = chat.load_chat_model(tmp_path, options, device=device)
    assert model.device == device
    assert placed == {"weights": device, "packing": device, "cache": device}
    assert downloads == [(chat.ASSISTANT, chat.ASSISTANT_REVISION)]

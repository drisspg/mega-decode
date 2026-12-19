"""Glimmer's native target and DFlash through the shared chat driver."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import typer
from huggingface_hub import try_to_load_from_cache
from transformers import (
    AutoTokenizer,
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
)
from typer.testing import CliRunner

from mega_decode import cli, runtime
from mega_decode.glimmer import chat, dflash, modelopt, ref, runner, serve
from mega_decode.glimmer.dflash import DFlash2Config
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.spec import greedy_host_loop

from .test_glimmer_dflash import save_dflash2_checkpoint


class Loaded(Exception):
    pass


def fake_tokenizer(top: int = 2) -> SimpleNamespace:
    """What the chat model reads of a tokenizer, whose largest id is ``top``."""
    return SimpleNamespace(
        eos_token_id=1, convert_tokens_to_ids=lambda _: 2, get_vocab=lambda: {"top": top}
    )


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
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {}}))  # the 30B's shape
    (tmp_path / "assistant").mkdir()
    (tmp_path / "assistant" / "config.json").write_text(json.dumps(DFlash2Config().to_dict()))
    config = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=1)
    weights = SimpleNamespace(config=config, embed=torch.zeros(1))
    tokenizer = fake_tokenizer()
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
    draft = DFlash2Config(
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=256,
        target_layer_ids=(0, 2),
        mask_token_id=255,
        sliding_window=24,
        rope_parameters=rope,
        selector_rank=32,
        selector_top_k=8,
    )
    save_dflash2_checkpoint(tmp_path / "assistant", draft)
    tokenizer = fake_tokenizer()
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


@pytest.mark.parametrize(
    "width,kv", [(1, "bf16"), (2, "bf16"), (16, "bf16"), (1, "nvfp4"), (16, "nvfp4")]
)
@torch.no_grad()
def test_block_replays_and_recovers_after_rejected_suffix(checkpoint, width, kv, monkeypatch):
    spec = width != 1
    # Which checkpoints may store NVFP4 is kv_format's test; this one tests the kernels.
    monkeypatch.setattr(chat, "kv_format", lambda _, kv_cache: kv_cache)
    options = driver.ChatOptions(
        "megakernel-spec" if spec else "megakernel",
        max_len=128,
        verify_tokens=width if spec else None,
        reasoning_effort="high",
        kv_cache=kv,
    )
    model = chat.load_chat_model(checkpoint, options, device=torch.device("cuda"))
    assert model.cache.kv_format == kv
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


W4A16 = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
W4A4 = {"quant_algo": "NVFP4", "group_size": 16}
FP8 = {"quant_algo": "FP8"}
MLP = "model.language_model.layers.0.mlp.down_proj"


def glimmer_config(recipes: dict | None = None, **text) -> dict:
    """A config.json of the 30B's shape, with ModelOpt ``recipes`` if any."""
    config = {"text_config": text}
    if recipes is not None:
        config["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": recipes,
        }
    return config


@pytest.mark.parametrize(
    ("recipes", "precision"),
    [
        (None, "bf16"),
        ({"lm_head": W4A16}, "nvfp4"),
        ({"lm_head": W4A16, MLP: W4A4, "model.vision_tower.fc": FP8}, "nvfp4"),
        ({"model.vision_tower.proj": W4A16}, "bf16"),
        ({"lm_head": FP8}, "fp8"),
        ({"lm_head": W4A16, MLP: FP8}, "fp8"),
        ({"model.language_model.layers.0.mlp.unread_proj": W4A4}, "bf16"),
    ],
    ids=["bf16", "nvfp4", "nvfp4-vision-fp8", "vision-only", "fp8", "mixed", "unread"],
)
def test_chat_model_builds_on_its_device_with_the_pinned_assistant(
    monkeypatch, tmp_path, isolated_hardware, recipes, precision
):
    """The model's device reaches the weights, the B200 packing check and the cache, and a
    checkpoint without assistant/ downloads the assistant at its pin that matches the
    precision of the text projections the loader reads: the NVFP4 one only for NVFP4 weights,
    whatever the recipes of other modules say."""
    hub = pytest.importorskip("huggingface_hub")
    (tmp_path / "config.json").write_text(json.dumps(glimmer_config(recipes)))
    expected_assistant = (
        (chat.NVFP4_ASSISTANT, chat.NVFP4_ASSISTANT_REVISION)
        if precision == "nvfp4"
        else (chat.ASSISTANT, chat.ASSISTANT_REVISION)
    )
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
        assert checkpoint.precision == precision
        assert pack_if(MuseGlimmerTextConfig())  # the 30B target's shape
        return SimpleNamespace(config=None, embed=SimpleNamespace(device=device))

    def empty(config, max_len, *, device, kv):
        assert kv == "bf16"
        placed["cache"] = device
        return SimpleNamespace(k=SimpleNamespace(device=device))

    def snapshot_download(repo, *, revision, **_):
        downloads.append((repo, revision))
        snapshot = tmp_path / "assistant-snapshot"
        snapshot.mkdir()
        (snapshot / "config.json").write_text(json.dumps(DFlash2Config().to_dict()))
        return str(snapshot)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_: fake_tokenizer())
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
    assert downloads == [expected_assistant]


FULL_LAYERS = [1, 3]
KV_SPEC = {
    "global_nope_layer_indices": FULL_LAYERS,
    "kv_cache": {
        "format": "nvfp4",
        "bits": 4,
        "element_format": "fp4_e2m1",
        "block_size": 16,
        "block_scale_format": "fp8_e4m3fn",
        "global_scale": "unit (1.0 fixed; no dynamic global scale)",
        "axis": "head_dim (per token, per KV head)",
        "layer_scope": "global_nope_only (2 layers: 1,3; 2 SWA layers stay BF16)",
        "placement": "post qk_norm for K; post v_proj for V",
    },
}


NVFP4_PACKAGE = {
    "quant_method": "modelopt",
    "quant_algo": "MIXED_PRECISION",
    "kv_cache_quant_algo": None,
    "quantized_layers": {"lm_head": {"quant_algo": "W4A16_NVFP4", "group_size": 16}},
}


def kv_checkpoint(
    path: Path,
    spec: object = KV_SPEC,
    *,
    rope_theta: tuple[float, ...] = (500000.0, 0, 500000.0, 0),
    quantization: dict | None = NVFP4_PACKAGE,
) -> Path:
    """A four-layer checkpoint's config.json, an NVFP4 package's unless ``quantization`` is
    None, whose full-attention layers have no RoPE, with ``spec`` as its QAT spec unless None."""
    layer_types = ["full_attention" if i in FULL_LAYERS else "sliding_attention" for i in range(4)]
    text = {
        "num_hidden_layers": 4,
        "layer_types": layer_types,
        "layer_rope_theta": list(rope_theta),
        "sliding_window": 8,
    }
    config = {"text_config": text}
    if quantization is not None:
        config["quantization_config"] = quantization
    (path / "config.json").write_text(json.dumps(config))
    if spec is not None:
        (path / modelopt.KV_SPEC).write_text(json.dumps(spec))
    return path


def kv_spec(**changes) -> dict:
    return {**KV_SPEC, "kv_cache": {**KV_SPEC["kv_cache"], **changes}}


def kv_format(checkpoint: Path, kv_cache: str) -> str:
    """What a local checkpoint's target cache stores, once it passes the startup checks."""
    options = driver.ChatOptions("megakernel", max_len=64, kv_cache=kv_cache)
    return chat.kv_format(chat.check_checkpoint(checkpoint, options), kv_cache)


def test_kv_cache_option_resolves_to_what_the_checkpoint_was_trained_for(tmp_path):
    """auto and bf16 keep BF16 whatever the checkpoint declares, and nvfp4 is NVFP4 on a
    checkpoint whose QAT spec declares it for the model's full-attention layers."""
    checkpoint = kv_checkpoint(tmp_path)
    assert [kv_format(checkpoint, kv) for kv in ("auto", "bf16", "nvfp4")] == [
        "bf16",
        "bf16",
        "nvfp4",
    ]
    (checkpoint / modelopt.KV_SPEC).unlink()
    assert kv_format(checkpoint, "auto") == kv_format(checkpoint, "bf16") == "bf16"


@pytest.mark.parametrize(
    "spec, error",
    [
        (None, "declares an NVFP4 KV cache"),
        ({"global_nope_layer_indices": FULL_LAYERS}, "declares an NVFP4 KV cache"),
        (kv_spec(format="mxfp8"), "format must be 'nvfp4'"),
        (kv_spec(element_format="fp8_e4m3fn"), "element_format"),
        (kv_spec(block_size=32), "block_size must be 16"),
        (kv_spec(block_scale_format="e8m0"), "block_scale_format"),
        (kv_spec(global_scale="dynamic per_token fp32"), "global_scale must start with 'unit'"),
        (kv_spec(global_scale=2.0), "global_scale must start with 'unit'"),
        (kv_spec(global_scale=True), "global_scale must start with 'unit'"),
        (kv_spec(layer_scope="all layers"), "global_nope_only"),
        (kv_spec(layer_scope="global_nope_only_and_sliding"), "layer_scope must start with"),
        (kv_spec(bits=8), "bits must be 4, not 8"),
        (kv_spec(axis="sequence"), "axis must start with 'head_dim'"),
        (kv_spec(placement="pre qk_norm for K"), "placement must be 'post qk_norm for K;"),
        ({**KV_SPEC, "global_nope_layer_indices": [3]}, "full-attention layers [1, 3]"),
        ({**KV_SPEC, "global_nope_layer_indices": []}, "must list the NVFP4 layers, not []"),
        ({"kv_cache": KV_SPEC["kv_cache"]}, "must list the NVFP4 layers, not None"),
        ({**KV_SPEC, "kv_cache": "nvfp4"}, "JSON object"),
        ([], "JSON object"),
    ],
    ids=[
        "no-spec",
        "no-kv-section",
        "format",
        "element",
        "block",
        "block-scale",
        "dynamic-scale",
        "scale",
        "true-scale",
        "scope",
        "scope-prefix",
        "bits",
        "axis",
        "placement",
        "other-layers",
        "empty-layers",
        "no-layers",
        "string",
        "list",
    ],
)
def test_nvfp4_kv_cache_needs_a_checkpoint_trained_for_it(tmp_path, spec, error):
    checkpoint = kv_checkpoint(tmp_path, spec)
    with pytest.raises(typer.BadParameter, match=re.escape(error)) as raised:
        kv_format(checkpoint, "nvfp4")
    assert raised.value.param_hint == "--kv-cache"


def recipes(layers: dict) -> dict:
    return {**NVFP4_PACKAGE, "quantized_layers": layers}


@pytest.mark.parametrize(
    "config, error",
    [
        ({"rope_theta": (1.0, 0, 1.0, 1.0)}, "layer_rope_theta is not 0 on layers [3]"),
        ({"quantization": None}, "text projections are bf16"),
        ({"quantization": recipes({"lm_head": FP8})}, "text projections are fp8"),
        ({"quantization": recipes({"lm_head": W4A16, MLP: FP8})}, "text projections are fp8"),
        ({"quantization": recipes({"model.language_model.x": W4A4})}, "projections are bf16"),
    ],
    ids=["rope", "bf16-weights", "fp8-weights", "mixed-weights", "unread-recipe"],
)
def test_nvfp4_kv_cache_needs_an_nvfp4_package_without_rope_on_those_layers(
    tmp_path, config, error
):
    """A valid spec is not enough: beside weights whose text projections are not all NVFP4,
    whatever recipes name other modules, it is a copied sidecar, and on a layer that rotates
    its keys it is not the trained placement."""
    checkpoint = kv_checkpoint(tmp_path, **config)
    with pytest.raises(typer.BadParameter, match=re.escape(error)) as raised:
        kv_format(checkpoint, "nvfp4")
    assert raised.value.param_hint == "--kv-cache"
    assert kv_format(checkpoint, "auto") == "bf16"


def test_a_quantized_kv_recipe_is_not_a_checkpoint_glimmer_loads(tmp_path):
    checkpoint = kv_checkpoint(
        tmp_path, quantization={**NVFP4_PACKAGE, "kv_cache_quant_algo": "FP8"}
    )
    for kv_cache in ("auto", "nvfp4"):
        with pytest.raises(typer.BadParameter, match="BF16 KV cache") as raised:
            kv_format(checkpoint, kv_cache)
        assert raised.value.param_hint == "--checkpoint"


def test_pinned_nvfp4_checkpoint_declares_an_nvfp4_kv_cache():
    """The published NVFP4 package's own spec passes, if this machine has it."""
    config = try_to_load_from_cache(chat.NVFP4_MODEL, "config.json", revision=chat.NVFP4_REVISION)
    spec = try_to_load_from_cache(chat.NVFP4_MODEL, modelopt.KV_SPEC, revision=chat.NVFP4_REVISION)
    if not (isinstance(config, str) and isinstance(spec, str)):
        pytest.skip(f"needs the cached config of {chat.NVFP4_MODEL}@{chat.NVFP4_REVISION}")
    assert kv_format(Path(config).parent, "nvfp4") == "nvfp4"


LEGACY_ASSISTANT = {
    "architectures": ["MuseGlimmerAssistantModel"],
    "model_type": "muse_glimmer_assistant",
    "block_size": 16,
    "hidden_size": 6656,
    "max_position_embeddings": 131072,
}

# What the Glimmer 1.0 target configs declare where the 1.5 ones differ (GLIMMER_1_5).
GLIMMER_1_0 = {"hidden_size": 6656, "num_hidden_layers": 52, "max_position_embeddings": 131072}
GLIMMER_1_5 = GLIMMER_1_0 | {"max_position_embeddings": 1048576, "pad_token_id": 200018}


def test_glimmer_1_5_config_is_not_legacy(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(glimmer_config(**GLIMMER_1_5)))
    (tmp_path / "chat_template.jinja").write_text("{{ reasoning_effort }}")
    options = driver.ChatOptions("megakernel", max_len=1048576, verify_tokens=16)
    assert not chat.check_checkpoint(tmp_path, options).legacy


def assistant(**changes) -> dict:
    return DFlash2Config(**changes).to_dict()


@pytest.mark.parametrize(
    "files, text, max_len, error, hint",
    [
        ({"chat_template.jinja": "{{ reasoning_strength }}"}, {}, 64, chat.LEGACY, "--checkpoint"),
        ({"chat_template.jinja": "{{ messages }}"}, {}, 64, "reasoning_effort", "--checkpoint"),
        ({}, GLIMMER_1_0, 64, chat.LEGACY, "--checkpoint"),
        (
            {"chat_template.jinja": "{{ reasoning_effort }}"},
            GLIMMER_1_0,
            64,
            chat.LEGACY,
            "--checkpoint",
        ),
        ({}, {}, 131073, "holds up to 131072 positions", "--max-len"),
        ({"assistant/config.json": LEGACY_ASSISTANT}, {}, 64, chat.LEGACY, "--checkpoint"),
        ({"assistant/config.json": assistant(hidden_size=512)}, {}, 64, "hidden", "--checkpoint"),
        (
            {"assistant/config.json": assistant(max_position_embeddings=131072)},
            {"max_position_embeddings": 1048576},
            131073,
            "max_len in 16 .. 131072",
            "--checkpoint",
        ),
    ],
    ids=[
        "1.0-template",
        "no-effort",
        "1.0-config",
        "1.0-config-1.5-template",
        "capacity",
        "1.0-assistant",
        "mismatch",
        "short-assistant",
    ],
)
def test_local_checkpoint_is_checked_before_anything_loads(
    tmp_path, monkeypatch, files, text, max_len, error, hint
):
    """A Glimmer 1.0 target (by its config, whatever its template, or by a template that takes
    reasoning_strength) or assistant, a template that would ignore the effort, a capacity
    beyond what the target declares and an assistant/ that cannot draft for it stop the chat
    model before its tokenizer or weights load."""
    (tmp_path / "config.json").write_text(json.dumps(glimmer_config(**text)))
    for name, content in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(content if isinstance(content, str) else json.dumps(content))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_: pytest.fail("tokenizer"))
    monkeypatch.setattr(ref, "load_weights", lambda *_, **__: pytest.fail("weights"))
    options = driver.ChatOptions("megakernel-spec", max_len=max_len, verify_tokens=16)
    with pytest.raises(typer.BadParameter, match=re.escape(error)) as raised:
        chat.load_chat_model(tmp_path, options, device=torch.device("cuda", 0))
    assert raised.value.param_hint == hint


def test_cached_glimmer_1_0_packages_are_rejected():
    """The published Glimmer 1.0 target and assistant, if this machine has them."""
    template = try_to_load_from_cache("meta-models/Muse-Glimmer-30B", "chat_template.jinja")
    config = try_to_load_from_cache("meta-models/Muse-Glimmer-30B-assistant", "config.json")
    if not (isinstance(template, str) and isinstance(config, str)):
        pytest.skip("needs the cached Glimmer 1.0 target template and assistant config")
    options = driver.ChatOptions("megakernel-spec", max_len=4096, verify_tokens=16)
    with pytest.raises(typer.BadParameter, match=re.escape(chat.LEGACY)):
        chat.check_checkpoint(Path(template).parent, options)
    with pytest.raises(typer.BadParameter, match=re.escape(chat.LEGACY)):
        chat.check_assistant(Path(config).parent, MuseGlimmerTextConfig(), options)


def test_every_token_id_needs_an_embedding_row(tmp_path, monkeypatch):
    """Ids address embedding rows unchecked on the device, so a tokenizer with an id past the
    vocabulary stops the chat model before its weights load."""
    (tmp_path / "config.json").write_text(json.dumps(glimmer_config(vocab_size=256)))
    options = driver.ChatOptions("megakernel", max_len=64)

    def load_weights(*_, **__):
        raise Loaded

    monkeypatch.setattr(ref, "load_weights", load_weights)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_: fake_tokenizer(256))
    with pytest.raises(typer.BadParameter, match="id 256 has no row in the 256-row embedding"):
        chat.load_chat_model(tmp_path, options, device=torch.device("cuda", 0))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_: fake_tokenizer(255))
    with pytest.raises(Loaded):
        chat.load_chat_model(tmp_path, options, device=torch.device("cuda", 0))


@pytest.mark.parametrize("context", [0, chat.DEFAULT_MAX_LEN - chat.BLOCK + 1])
def test_benchmark_rejects_a_prefix_its_cache_cannot_extend(context, monkeypatch):
    """The timed step appends a block after the prefix, so both must fit the default cache."""
    from mega_decode.glimmer import bench

    monkeypatch.setattr(bench, "profile", lambda *_, **__: pytest.fail("loaded"))
    with pytest.raises(typer.BadParameter, match="expected 1 .. 131056"):
        bench.main(context=[2048, context], rounds=1, iters=1, seed=0)

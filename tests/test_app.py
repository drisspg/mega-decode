import json
import os
import re
import socket
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
from unittest.mock import Mock

import pytest
import torch
import typer
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError
from transformers import AutoTokenizer
from typer.testing import CliRunner

from mega_decode import cli, pi
from mega_decode.inkling import chat, ref
from mega_decode.megakernel import chat as driver
from mega_decode.qwen4 import block, head_kernel, mtp, mtp_kernel, prefill
from mega_decode.qwen4 import chat as qwen4_chat
from mega_decode.qwen4 import ref as qwen4_ref
from mega_decode.qwen4.serve import EFFORTS
from mega_decode.runtime import Model, Profile, profile
from tools.verify import real

from .test_megakernel_serve import ScriptedChat, asgi_post


@pytest.fixture(autouse=True)
def pinned_generation_config(tmp_path, monkeypatch):
    config = tmp_path / "hub-generation-config.json"
    policies = {
        (qwen4_chat.MODEL, qwen4_ref.CHECKPOINT_REVISION): driver.Sampling(0.8, 9, 0.9),
        (qwen4_ref.FP8_MODEL, qwen4_ref.FP8_REVISION): driver.Sampling(0.65, 4, 0.75),
    }

    def download(repo, filename, *, revision):
        assert filename == "generation_config.json"
        # Another pin gets a valid policy of its own, so the test fails on the policy chosen.
        policy = policies.get((repo, revision), driver.Sampling(0.37, 3, 0.7))
        config.write_text(json.dumps({"do_sample": True, **policy._asdict()}))
        return str(config)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)


@pytest.fixture
def sm100_host(fake_gpu):
    fake_gpu((10, 0))


@pytest.mark.parametrize(
    ("capability", "sms", "tree"),
    [
        ((12, 1), 48, True),
        ((10, 0), 148, True),
        ((10, 3), 152, True),
        ((10, 0), 132, False),
    ],
)
def test_glimmer_tree_default(gpus, capability, sms, tree):
    gpus({0: capability}, sms=sms)
    assert profile("glimmer").settings.tree == tree
    assert profile("glimmer", precision="nvfp4", temperature=0).settings.tree == tree


def test_glimmer_tree_requires_solo_full_width_and_bf16_kv(gpus):
    gpus({0: (10, 0)}, sms=148)
    assert profile("glimmer", precision="bf16", temperature=0).settings.tree
    assert profile("glimmer", precision="nvfp4").settings.tree
    greedy = {"precision": "nvfp4", "temperature": 0}
    assert not profile("glimmer", **greedy, verify_tokens=8).settings.tree
    assert not profile(
        "glimmer", **greedy, backend="megakernel-spec", batch_size=2, verify_tokens=16
    ).settings.tree
    assert not profile("glimmer", **greedy, kv_cache="nvfp4").settings.tree


def test_qwen4_without_a_gpu_reports_it_before_loading(monkeypatch):
    """Without a GPU, the current device is index-less, so the device checks name the missing
    GPU instead of failing on CUDA initialization."""

    def no_gpu():
        raise RuntimeError("No CUDA GPUs are available")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", no_gpu)
    with pytest.raises(typer.BadParameter, match="no CUDA GPU"):
        profile("qwen4", temperature=0.0)
    with pytest.raises(typer.BadParameter, match="Glimmer requires SM100, SM103 or SM121"):
        profile("glimmer")


@pytest.mark.parametrize("model", ["glimmer", "qwen4", "inkling"])
def test_gb300_admits_the_speculative_backend(fake_gpu, model):
    fake_gpu((10, 3))
    assert profile(model, temperature=0.0).settings.backend == "megakernel-spec"


@pytest.fixture
def no_hub(monkeypatch):
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", lambda *_, **__: pytest.fail("accessed Hub")
    )


@pytest.mark.usefixtures("no_hub")
@pytest.mark.parametrize(
    "backend, capability, arch",
    [
        ("megakernel-spec", (10, 0), "sm_100a"),
        ("torch", (9, 0), "sm_90a"),
        ("reference", (8, 0), "sm_80"),
    ],
)
def test_qwen4_gdn_prefill_requires_only_the_selected_gpu_to_match(
    gpus, monkeypatch, backend, capability, arch
):
    """A mixed host is fine when Attention Gym can compile for the selected GPU."""
    from cutlass.cutlass_dsl import CuTeDSL

    gpus({0: (12, 1), 1: capability}, current=1)
    device = torch.device("cuda", 1)
    weights = SimpleNamespace(embed=SimpleNamespace(device=device), config=qwen4_ref.Qwen4Config())
    # A late environment change does not change the target CuTeDSL already read.
    monkeypatch.setattr(CuTeDSL._get_dsl().envar, "_arch", "sm_121a")
    monkeypatch.setenv("CUTE_DSL_ARCH", arch)
    error = f"GDN prefill targets sm_121a, but the selected GPU is {arch};"
    with pytest.raises(typer.BadParameter, match=error):
        profile("qwen4", backend=backend, temperature=0.0)
    with pytest.raises(ValueError, match=error):
        prefill.prefill_prompt(
            weights, SimpleNamespace(max_len=4, mrope=qwen4_ref.empty_mrope("cpu")), [1], 0
        )
    monkeypatch.setattr(CuTeDSL._get_dsl().envar, "_arch", arch)
    assert profile("qwen4", backend=backend, temperature=0.0).device == device


@pytest.mark.usefixtures("cuda_on_cpu")
def test_qwen4_prefill_keys_external_kernels_by_arch_without_changing_the_default(
    gpus, monkeypatch
):
    from attn_gym.warpdrive.cache.target import (
        CompileTarget,
        compile_target_scope,
        get_compile_target,
    )

    gpus({0: (10, 0), 1: (12, 1)})
    device = torch.device("cuda", 0)
    weights = SimpleNamespace(embed=SimpleNamespace(device=device), config=qwen4_ref.Qwen4Config())
    targets = []

    def hidden_states(*args, **kwargs):
        targets.append(get_compile_target().gpu_arch)
        return torch.zeros(1)

    monkeypatch.setattr(qwen4_ref, "hidden_states", hidden_states)
    monkeypatch.setattr(qwen4_ref, "project_logits", lambda weights, h: h)
    with compile_target_scope(CompileTarget("cuda", capability=(12, 1))):
        prefill.prefill_prompt(
            weights, SimpleNamespace(max_len=4, mrope=qwen4_ref.empty_mrope("cpu")), [1], 0
        )
        assert targets == ["sm_100a"]
        assert get_compile_target().gpu_arch == "sm_121a"


def test_qwen4_cold_decode_targets_the_selected_gpu(gpus, tmp_path, monkeypatch):
    """The same row kernel needs distinct binaries without changing either compiler default."""
    from attn_gym.warpdrive.ptx_check import capture_ptx, read_ptx

    gpus({0: (10, 0), 1: (12, 1)})
    monkeypatch.setenv("CUTE_DSL_NO_CACHE", "1")  # keep the in-memory Warpdrive cache
    head_kernel.compile_rows.cache_clear()
    try:
        for index, arch in enumerate(("sm_100a", "sm_121a")):
            stage = head_kernel.RowGemv(256, device=torch.device("cuda", index))
            [(compile_fn, *args)] = stage.kernels()
            with capture_ptx(tmp_path / arch) as out:
                compile_fn(*args)
            (ptx,) = out.glob("*.ptx")
            assert re.search(r"^\.target\s+(\S+)", read_ptx(ptx), re.MULTILINE)[1] == arch
    finally:
        head_kernel.compile_rows.cache_clear()


@pytest.mark.parametrize("model", get_args(Model))
def test_profile_loads_on_the_gpu_it_chose_its_settings_for(monkeypatch, gpus, model):
    """A later change of the current GPU does not move the load away from the GPU the profile
    validated."""
    gpus({0: (10, 0), 1: (10, 0), 2: (10, 0)}, current=1)
    selected = profile(model, temperature=0.0)
    assert selected.provider == model
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(driver, "load_chat", lambda *_, device, **__: device)
    assert selected.load() == torch.device("cuda", 1)


def test_qwen4_spark_profile(fake_gpu, monkeypatch, tmp_path):
    fake_gpu((12, 1))
    monkeypatch.setattr(
        driver, "model_config", lambda *a, **kw: pytest.fail("unexpected Hub lookup")
    )
    assert profile("qwen4", backend="megakernel-spec").settings.backend == "megakernel-spec"
    vocab = tmp_path / "ids.json"
    vocab.write_text("[1, 2]")
    selected = profile("qwen4", draft_vocab=vocab)
    assert selected.settings.draft_token_ids == (1, 2)
    assert selected.settings.backend == "megakernel-spec"
    assert selected.checkpoint == "Qwen/Qwen4-35B-A3B-FP8"
    assert selected.settings.sampling == driver.Sampling(0.65, 4, 0.75)
    assert selected.settings.max_len == 32768

    def load(family, checkpoint, settings, *, device, revision):
        assert checkpoint == selected.checkpoint
        assert revision == "96ea0a8503cae69ab63ba4710bce595e50d2998e"
        assert "CUTE_DSL_ARCH" not in os.environ

    monkeypatch.setattr(driver, "load_chat", load)
    selected.load()


@pytest.mark.parametrize("capability", [(10, 0), (12, 1)], ids=["gb200", "gb10"])
def test_qwen4_profile_is_greedy_for_missing_policy_or_explicit_zero(
    fake_gpu, monkeypatch, capability
):
    monkeypatch.setattr(qwen4_chat, "download_assistant", lambda: None)
    fake_gpu(capability)

    def missing(repo, filename, *, revision):
        assert filename == "generation_config.json"
        raise RemoteEntryNotFoundError(
            "file not found", response=SimpleNamespace(headers={}, request=None)
        )

    monkeypatch.setattr("huggingface_hub.hf_hub_download", missing)
    assert profile("qwen4").settings.sampling == driver.Sampling()
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", lambda *_, **__: pytest.fail("accessed Hub")
    )
    assert profile("qwen4", temperature=0.0).settings.sampling == driver.Sampling()


@pytest.mark.parametrize(
    "precision, model, revision, sampling",
    [
        (None, "Qwen/Qwen4-35B-A3B-FP8", qwen4_ref.FP8_REVISION, driver.Sampling(0.65, 4, 0.75)),
        ("fp8", "Qwen/Qwen4-35B-A3B-FP8", qwen4_ref.FP8_REVISION, driver.Sampling(0.65, 4, 0.75)),
        (
            "bf16",
            "Qwen/Qwen4-35B-A3B",
            qwen4_ref.CHECKPOINT_REVISION,
            driver.Sampling(0.8, 9, 0.9),
        ),
    ],
)
def test_qwen4_precision_selects_pinned_checkpoint(
    monkeypatch, sm100_host, precision, model, revision, sampling
):
    selected = profile("qwen4", precision=precision)
    assert selected.checkpoint == model
    assert selected.settings.sampling == sampling
    assert selected.settings.max_len == 524288

    class Downloading(Exception):
        pass

    def snapshot_download(repo, *, revision, **_):
        raise Downloading(repo, revision)

    # Follow the load to the Hub: the chat must fetch the pinned revision's weights.
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    with pytest.raises(Downloading) as downloading:
        selected.load()
    assert downloading.value.args == (model, revision)


def test_default_profile():
    settings = profile("inkling").settings
    chat.check_options(settings)
    assert settings.sampling == driver.Sampling(1.0)
    assert settings.adapter == ref.PI_ADAPTER
    assert settings.parallel_prefill and settings.verify_tokens == 4
    assert settings.max_len == 131072 and settings.reasoning_effort == "high"


@pytest.mark.parametrize(
    "files, backend",
    [
        ([], "reference"),
        (["hf_quant_config.json"], "megakernel"),
        (["hf_quant_config.json", "mtp.safetensors"], "megakernel-spec"),
    ],
)
def test_local_profiles(tmp_path, files, backend):
    for file in ["config.json", *files]:
        (tmp_path / file).touch()
    selected = profile("inkling", tmp_path, 0.0)
    settings = selected.settings
    chat.check_options(settings)
    assert settings.backend == backend
    assert settings.adapter is None and settings.sampling == driver.Sampling()
    assert settings.parallel_prefill == (backend == "megakernel-spec")
    assert settings.max_len == 40960


@pytest.mark.parametrize(
    "args, options, prompt, model, thinking, wire_effort, context",
    [
        pytest.param(
            ["--reasoning-effort", "0.25"],
            ["--max-len", "4096", "--no-tools"],
            ["-Hi"],
            "inkling/inkling-2-mini",
            "high",
            "0.25",
            4096,
            id="inkling-print",
        ),
        pytest.param(
            ["--model", "glimmer"],
            [],
            None,
            "glimmer/muse-glimmer-1.5-30b",
            "high",
            "high",
            524288,
            id="glimmer-interactive",
        ),
        pytest.param(
            ["--model", "qwen4"],
            ["--sessions", "2"],
            ["@shot.png", "Hi"],
            "qwen4/qwen4-35b-a3b",
            "high",
            "high",
            131072,
            id="qwen4-default-thinking",
        ),
        pytest.param(
            ["--model", "qwen4"],
            ["--no-thinking", "--codemode", "--no-paged-kv"],
            ["Hi"],
            "qwen4/qwen4-35b-a3b",
            "off",
            "off",
            131072,
            id="qwen4-codemode",
        ),
    ],
)
def test_pi_serves_only_its_own_endpoint(
    tmp_path, monkeypatch, sm100_host, args, options, prompt, model, thinking, wire_effort, context
):
    # Exercise the real client launch, request and teardown without loading weights.
    from fastapi import FastAPI
    from fastapi.responses import PlainTextResponse

    app = FastAPI()

    @app.get("/v1")
    async def connected():
        print("10 tokens in 0.50 s", file=sys.stderr)
        return PlainTextResponse("connected")

    @contextmanager
    def endpoint(selected, port, sessions, paged):
        assert sessions == (2 if "--sessions" in options else None)
        assert paged is (False if "--no-paged-kv" in options else None)
        assert port == 0 and selected.settings.max_len == context
        assert selected.settings.sampling == (
            driver.Sampling(0.65, 4, 0.75)
            if selected.provider == "qwen4"
            else driver.Sampling(1.0)
        )
        with socket.create_server(("127.0.0.1", port)) as listener:
            yield listener, cli.uvicorn.Server(cli.uvicorn.Config(app, log_config=None, ws="none"))

    binary = tmp_path / "pi"
    shebang = "#!/usr/bin/env python3"
    if prompt is None:  # Exercise PI_NODE for an npm-style launcher without requiring Node.
        shebang = "#!/usr/bin/env node"
        node = tmp_path / "node-22"
        node.write_text('#!/bin/sh\n[ "$1" = -e ] && exit 0\nexec python3 "$@"\n')
        node.chmod(0o755)
        monkeypatch.setenv("PI_NODE", str(node))
    pi_home = tmp_path / "pi-home"
    pi_home.mkdir()
    # A symlinked agent keeps its lexical parent for parent-relative extensions.
    user_agent_dir = pi_home / "agent"
    target = tmp_path / "dotfiles" / "agent"
    target.mkdir(parents=True)
    user_agent_dir.symlink_to(target)
    (pi_home / "shared.ts").write_text("// parent-relative extension")
    original_settings = {
        "theme": "herdr",
        "enabledModels": ["other/model"],
        "defaultTools": ["+codemode"],
        "codemode": {"mode": "only"},
        "compaction": {
            "enabled": True,
            "reserveTokens": 192000,
            "keepRecentTokens": 20000,
            "modelOverrides": {
                "inkling/inkling-2-mini": {"reserveTokens": 192000, "keepRecentTokens": 50000}
            },
        },
    }
    settings_path = user_agent_dir / "settings.json"
    settings_path.write_text(json.dumps(original_settings))
    settings_path.chmod(0o444)  # read-only dotfiles store must still stage cleanly
    (user_agent_dir / "settings.json.lock").write_text("stale lock")
    (user_agent_dir / "models.json").write_text(
        '{"providers":{"stale":{"baseUrl":"http://stale"}}}'
    )
    (user_agent_dir / "extensions").mkdir()
    (user_agent_dir / "extensions" / "custom.ts").write_text("// user extension")
    binary.write_text(
        shebang
        + """
import json, os, sys
from pathlib import Path
from urllib.request import urlopen
agent_dir = Path(os.environ["PI_CODING_AGENT_DIR"])
cfg = agent_dir / "models.json"
providers = json.loads(cfg.read_text())["providers"]
provider, = providers.values()
url = provider["baseUrl"]
# Parent-relative paths resolve against the user agent dir's parent, not /tmp.
assert (agent_dir / ".." / "shared.ts").resolve().read_text() == "// parent-relative extension"
assert not (agent_dir / "settings.json.lock").exists()
assert not (agent_dir / "settings.json").is_symlink()
settings = json.loads((agent_dir / "settings.json").read_text())
assert (agent_dir / "settings.json").stat().st_mode & 0o777 == 0o600
(agent_dir / "settings.json").write_text('{"mutated": true}')
assert (agent_dir / "extensions" / "custom.ts").read_text() == "// user extension"
with urlopen(url, timeout=5) as response:
    assert response.read() == b"connected"
Path("client.json").write_text(json.dumps({
    "config": str(cfg), "argv": sys.argv[1:], "providers": providers, "settings": settings,
}))
sys.exit(0 if "--print" in sys.argv else 7)
"""
    )
    binary.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(user_agent_dir))
    monkeypatch.setattr(cli, "endpoint", endpoint)
    arguments = [*args, "pi", *options]
    if prompt is not None:
        arguments.extend(["--", *prompt])
    result = CliRunner().invoke(cli.app, arguments)
    assert result.exit_code == (7 if prompt is None else 0), (result.output, result.exception)
    summary = "session: 1 turn, 10 tokens in 0.50 s (20 tok/s)"
    assert (summary in result.stderr) == (prompt is None)
    # User's own files stay untouched while the overlay exposed only our ephemeral server.
    assert json.loads((user_agent_dir / "models.json").read_text()) == {
        "providers": {"stale": {"baseUrl": "http://stale"}}
    }
    assert json.loads((user_agent_dir / "settings.json").read_text()) == original_settings
    client = json.loads(Path("client.json").read_text())
    argv = client["argv"]
    assert "--offline" in argv and ("--no-tools" in argv) == ("--no-tools" in options)
    # Older Pi releases honor PI_CODING_AGENT_DIR but don't support --agent-dir.
    assert "--agent-dir" not in argv
    assert not set(argv).intersection(
        {
            "--no-extensions",
            "--no-skills",
            "--no-context-files",
            "--no-themes",
            "--no-prompt-templates",
        }
    )
    if prompt is None:
        assert "--no-session" not in argv and "--print" not in argv
    else:
        assert argv[argv.index("--no-session") :] == ["--no-session", "--print", "--", *prompt]
    extension = Path(argv[argv.index("-e") + 1])
    assert extension.name == "tok_s.ts" and extension.is_file()
    assert argv[argv.index("--model") + 1] == model
    assert argv[argv.index("--thinking") + 1] == thinking
    provider, model_id = model.split("/")
    (entry,) = client["providers"][provider]["models"]
    assert entry["id"] == model_id and entry["contextWindow"] == context
    assert entry["maxTokens"] == min(65536, context)
    assert entry["thinkingLevelMap"][thinking] == wire_effort
    if provider == "qwen4":
        efforts = {EFFORTS.get(e, e) for e in entry["thinkingLevelMap"].values()}
        assert efforts == {"off", "low", "high", "xhigh"}
    assert not Path(client["config"]).exists()
    assert (tmp_path / "mega-decode").stat().st_mode & 0o077 == 0
    assert client["providers"][provider]["baseUrl"].startswith("http://127.0.0.1:")
    settings = client["settings"]
    assert settings["theme"] == "herdr" and "enabledModels" not in settings
    if "--codemode" in options:
        assert settings["defaultTools"] == ["+codemode"]
        assert settings["codemode"] == {"mode": "only"}
    else:
        assert "codemode" not in settings and "defaultTools" not in settings
    compaction = settings["compaction"]
    assert compaction["reserveTokens"] == context // 4
    assert compaction["keepRecentTokens"] == min(20000, context // 4)
    override = compaction["modelOverrides"]["inkling/inkling-2-mini"]
    assert override["reserveTokens"] == context // 4
    assert override["keepRecentTokens"] == min(50000, context // 4)


@pytest.mark.parametrize("context", [4096, 131072])
def test_pi_synthesizes_settings_only_for_small_contexts(tmp_path, context):
    pi.stage_pi_agent_dir(tmp_path / "missing", tmp_path, {"providers": {}}, context=context)
    settings = tmp_path / "settings.json"
    if context == 4096:
        assert json.loads(settings.read_text())["compaction"] == {
            "reserveTokens": 1024,
            "keepRecentTokens": 1024,
        }
    else:
        assert not settings.exists()


def test_pi_requires_a_writable_overlay_parent_before_loading(tmp_path, monkeypatch, sm100_host):
    source = tmp_path / "agent"
    source.mkdir()
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(source))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(pi, "pi_command", lambda: ["pi"])
    monkeypatch.setattr(os, "access", lambda p, mode: p != tmp_path)
    monkeypatch.setattr(driver, "load_chat", lambda *_, **__: pytest.fail("loaded"))
    result = CliRunner().invoke(cli.app, ["pi", "Hi"])
    assert result.exit_code == 2 and "not writable" in result.output


@pytest.mark.parametrize(
    "tools, expected",
    [
        ([], []),
        (["+codemode"], None),
        (["+codemode", "+tool_search"], ["+tool_search"]),
        (["read", "codemode"], ["read"]),
        (["codemode", "+grep"], []),
    ],
)
def test_pi_preserves_tool_allowlists_and_modifiers(tmp_path, tools, expected):
    source = tmp_path / "agent"
    source.mkdir()
    (source / "settings.json").write_text(
        json.dumps({"defaultTools": tools}), encoding="utf-8-sig"
    )
    pi.stage_pi_agent_dir(source, tmp_path, {"providers": {}}, context=131072)
    settings = json.loads((tmp_path / "settings.json").read_text())
    assert settings.get("defaultTools") == expected


@pytest.mark.parametrize("command", ["serve", "pi"])
def test_paged_kv_requires_multiple_sessions(command, monkeypatch, sm100_host, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "agent"))
    monkeypatch.setattr(pi, "pi_command", lambda: ["pi"])
    result = CliRunner().invoke(cli.app, [command, "--sessions", "1", "--paged-kv"])
    assert result.exit_code == 2 and "--paged-kv needs multiple sessions" in result.output


@pytest.mark.parametrize("pick", ["requested", "free"])
def test_serve_listens_on_the_port_it_reports(monkeypatch, pick, sm100_host):
    """``--port 0`` must report the port it bound, in the line ``tools.verify real`` reads to
    connect."""
    bound = []
    monkeypatch.setattr(Profile, "load", lambda self: ScriptedChat())
    monkeypatch.setattr(
        cli.uvicorn.Server, "run", lambda self, sockets: bound.append(sockets[0].getsockname()[1])
    )
    port = 0
    if pick == "requested":
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
    result = CliRunner().invoke(cli.app, ["--model", "qwen4", "serve", "--port", str(port)])
    assert result.exit_code == 0, result.output
    (listening,) = bound
    reported = real.LISTENING.search(result.output.encode())
    assert reported is not None, result.output
    assert port in (0, listening) and int(reported[1]) == listening


@pytest.mark.parametrize(
    "args, called",
    [
        (["generate", "Hi"], ("generate", "Hi", 512)),
        (["chat"], ("chat", None)),
        (["serve"], ("serve", 8765, 1, False)),
        (["serve", "--sessions", "2", "--paged-kv"], ("serve", 8765, 2, True)),
        (["generate", "Hi", "--max-tokens", "0"], "--max-tokens"),
        (["chat", "--max-tokens", "0"], "--max-tokens"),
        (["serve", "--port", "65536"], "--port"),
    ],
)
def test_command_defaults_and_bounds(monkeypatch, args, called):
    @contextmanager
    def endpoint(selected, port, sessions, paged):
        listener = SimpleNamespace(getsockname=lambda: ("127.0.0.1", port))
        yield (
            listener,
            SimpleNamespace(run=lambda sockets: calls.append(("serve", port, sessions, paged))),
        )

    calls = []
    monkeypatch.setattr(Profile, "generate", lambda self, *args: calls.append(("generate", *args)))
    monkeypatch.setattr(Profile, "chat", lambda self, *args: calls.append(("chat", *args)))
    monkeypatch.setattr(cli, "endpoint", endpoint)
    result = CliRunner().invoke(cli.app, args)
    if isinstance(called, str):
        assert result.exit_code == 2 and called in result.output and not calls, result.output
    else:
        assert result.exit_code == 0 and calls == [called], (result.output, result.exception)


@pytest.fixture
def launch(tmp_path, monkeypatch, sm100_host):
    """Invoke the CLI up to the point where it would load real weights."""

    class ReachedLoad(Exception):
        pass

    def load(family, checkpoint, options, **_):
        raise ReachedLoad(family, checkpoint, options)

    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "isolated-launch-pi"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(driver, "load_chat", load)
    monkeypatch.setattr("mega_decode.megakernel.dynamic.dynamic_kv", nullcontext)
    monkeypatch.setattr(pi, "pi_command", lambda: ["pi"])

    def invoke(args):
        result = CliRunner().invoke(cli.app, args)
        assert isinstance(result.exception, ReachedLoad), (result.output, result.exception)
        return result.exception.args

    return invoke


COMMANDS = [
    pytest.param(["generate", "Hi"], id="generate"),
    pytest.param(["chat"], id="chat"),
    pytest.param(["serve"], id="serve"),
    pytest.param(["pi", "Hi"], id="pi"),
]


@pytest.mark.parametrize("command", COMMANDS)
def test_qwen4_precision_reaches_every_command(launch, command):
    family, checkpoint, options = launch(["--model", "qwen4", "--precision", "bf16", *command])
    assert family is qwen4_chat and checkpoint == "Qwen/Qwen4-35B-A3B"
    assert options.sampling == driver.Sampling(0.8, 9, 0.9)
    assert options.thinking == (command[0] == "pi")


@pytest.mark.parametrize(
    "args, backend",
    [
        (["generate", "Hi"], "dflash2"),
        (["chat"], "dflash2"),
        (["serve"], "dflash2"),
        (["pi"], "megakernel-spec"),
        (["pi", "--sessions", "2"], "dflash2"),
        (["serve", "--batch-size", "2"], "megakernel"),
        (["--precision", "bf16", "chat"], "megakernel-spec"),
    ],
)
def test_qwen4_spark_defaults(launch, fake_gpu, monkeypatch, args, backend):
    fake_gpu((12, 1))
    monkeypatch.setattr(qwen4_chat, "download_assistant", lambda: None)
    _, _, options = launch(["--model", "qwen4", *args])
    assert options.backend == backend
    assert options.sampling.temperature > 0


@pytest.mark.parametrize(
    "capability, sms, args, backend",
    [
        ((10, 0), 148, ["chat"], "dflash2"),
        ((10, 3), 152, ["serve"], "dflash2"),
        ((10, 3), 152, ["pi"], "megakernel-spec"),
        ((10, 3), 152, ["pi", "--sessions", "2"], "megakernel-spec"),
        ((10, 3), 152, ["--precision", "bf16", "chat"], "megakernel-spec"),
        ((10, 0), 132, ["chat"], "megakernel-spec"),
    ],
)
def test_qwen4_datacenter_defaults(launch, gpus, monkeypatch, capability, sms, args, backend):
    gpus({0: capability}, sms=sms)
    monkeypatch.setattr(qwen4_chat, "download_assistant", lambda: None)
    assert launch(["--model", "qwen4", *args])[2].backend == backend


def missing_assistant():
    raise LocalEntryNotFoundError("offline [and not cached]")


def test_qwen4_partly_downloaded_assistant_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(qwen4_ref, "checkpoint_dir", lambda *_, **__: tmp_path)
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(LocalEntryNotFoundError, match="no model.safetensors"):
        qwen4_chat.download_assistant()
    (tmp_path / "model.safetensors").touch()
    assert qwen4_chat.download_assistant() == tmp_path


def test_qwen4_spark_checks_options_before_downloading(fake_gpu, monkeypatch):
    fake_gpu((12, 1))
    monkeypatch.setattr(qwen4_chat, "download_assistant", lambda: pytest.fail("downloaded"))
    with pytest.raises(typer.BadParameter, match="2, 3, 4 or 8"):
        profile("qwen4", verify_tokens=5)


@pytest.mark.parametrize(
    "error",
    [LocalEntryNotFoundError("offline [and not cached]"), ConnectionError("reset [by peer]")],
)
def test_qwen4_spark_falls_back_to_mtp_without_the_assistant(launch, fake_gpu, monkeypatch, error):
    fake_gpu((12, 1))
    monkeypatch.setattr(qwen4_chat, "download_assistant", Mock(side_effect=error))
    warnings = []
    monkeypatch.setattr(driver.console, "print", lambda text, **_: warnings.append(text))
    _, _, options = launch(["--model", "qwen4", "chat"])
    assert options.backend == "megakernel-spec"
    assert "DFlash-2" in warnings[0] and str(error) in warnings[0]


def test_qwen4_requested_assistant_is_fetched_before_the_target(monkeypatch):
    monkeypatch.setattr(qwen4_chat, "download_assistant", missing_assistant)
    monkeypatch.setattr(qwen4_ref, "checkpoint_dir", lambda *_, **__: pytest.fail("target first"))
    options = SimpleNamespace(backend="dflash2")
    with pytest.raises(LocalEntryNotFoundError):
        qwen4_chat.checkpoint_dir(qwen4_ref.FP8_MODEL, options=options)


def test_qwen4_spark_local_snapshot_keeps_mtp(launch, fake_gpu, tmp_path):
    fake_gpu((12, 1))
    (tmp_path / "config.json").write_text("{}")
    _, _, options = launch(["--model", "qwen4", "--checkpoint", str(tmp_path), "chat"])
    assert options.backend == "megakernel-spec"


def test_inkling_launches_with_sampled_speculation_and_parallel_prefill(launch):
    family, checkpoint, options = launch(["--temperature", "0.7", "generate", "Hi"])
    assert family is chat and checkpoint == ref.MODEL
    assert options.sampling == driver.Sampling(0.7)
    assert options.parallel_prefill and options.verify_tokens == 4


@pytest.mark.parametrize("command", COMMANDS)
def test_inkling_launch_overrides_reach_resident_chat(launch, tmp_path, command):
    terminal = command[0] in {"generate", "chat"}
    _, _, options = launch(
        [
            "--adapter",
            str(tmp_path),
            "--no-parallel-prefill",
            "--top-k",
            "11",
            "--top-p",
            "0.72",
            "--reasoning-effort",
            "none",
            *command,
            "--max-len",
            "4096",
            "--verify-tokens",
            "2",
            *(["--show-thinking"] if terminal else []),
        ],
    )
    assert options.sampling == driver.Sampling(1.0, 11, 0.72)
    assert options.verify_tokens == 2 and options.max_len == 4096
    assert options.adapter == str(tmp_path) and options.reasoning_effort == "none"
    assert options.parallel_prefill is False and options.show_thinking == terminal


@pytest.mark.parametrize(
    "effort, level", [("none", "off"), ("0", "off"), ("0.0", "off"), ("max", "xhigh")]
)
def test_pi_preserves_named_levels_at_effort_extremes(effort, level):
    config, selected = pi.pi_config(profile("inkling", reasoning_effort=effort), 8765)
    levels = config["providers"]["inkling"]["models"][0]["thinkingLevelMap"]
    assert selected == level and levels["high"] == "high"
    assert chat.parse_effort(levels[level]) == chat.parse_effort(effort)


def test_glimmer_launch(launch):
    family, checkpoint, options = launch(["--model", "glimmer", "generate", "Hi"])
    assert family.__name__ == "mega_decode.glimmer.chat"
    assert checkpoint == "meta-models/Muse-Glimmer-1.5-30B"
    assert options.backend == "megakernel-spec" and options.verify_tokens == 16
    assert options.max_len == 131072
    assert options.sampling == driver.Sampling(1.0)
    assert options.reasoning_effort == "high"


@pytest.mark.parametrize(
    "args, context",
    [
        (["pi"], 524288),
        (["--backend", "megakernel-spec", "pi", "--paged-kv"], 524288),
        (["--backend", "megakernel", "pi"], 131072),
        (["pi", "--sessions", "1"], 131072),
        (["pi", "--no-paged-kv"], 131072),
        (["--backend", "megakernel-spec", "pi", "--batch-size", "2", "--paged-kv"], 131072),
        (["pi", "--max-len", "131072"], 131072),
    ],
)
def test_glimmer_pi_context(launch, args, context):
    _, _, options = launch(["--model", "glimmer", *args])
    assert options.max_len == context


@pytest.mark.parametrize("command", COMMANDS)
def test_glimmer_nvfp4_reaches_every_command(launch, command):
    family, checkpoint, options = launch(["--model", "glimmer", "--precision", "nvfp4", *command])
    assert family.__name__ == "mega_decode.glimmer.chat"
    assert checkpoint == "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
    assert options.backend == "megakernel-spec" and options.verify_tokens == 16
    assert options.kv_cache == "auto"


REAL_CHECKPOINTS = {
    "qwen4": "Qwen/Qwen4-35B-A3B-FP8",
    "qwen4-dflash2": "Qwen/Qwen4-35B-A3B-FP8",
    "inkling": ref.MODEL,
    "glimmer": "meta-models/Muse-Glimmer-1.5-30B",
    "glimmer-nvfp4": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
    "glimmer-nvfp4-kv": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
}


@pytest.mark.parametrize("model", REAL_CHECKPOINTS)
def test_real_serves_each_model_it_offers(launch, model):
    """Each verifier preset starts the intended checkpoint and cache format."""
    args = [*real.MODELS[model], "--temperature", "0", "serve", "--port", "0"]
    _, checkpoint, options = launch(args)
    assert REAL_CHECKPOINTS.keys() == set(get_args(real.RealModel)) == real.MODELS.keys()
    assert checkpoint == REAL_CHECKPOINTS[model]
    if model.startswith("qwen4"):
        assert options.backend == ("dflash2" if model == "qwen4-dflash2" else "megakernel-spec")
    if model.startswith("glimmer"):
        assert options.kv_cache == ("nvfp4" if model == "glimmer-nvfp4-kv" else "auto")


@pytest.mark.parametrize("command", COMMANDS)
def test_glimmer_nvfp4_kv_cache_reaches_every_command(launch, command):
    args = ["--model", "glimmer", "--precision", "nvfp4", "--kv-cache", "nvfp4", *command]
    assert launch(args)[2].kv_cache == "nvfp4"


@pytest.mark.parametrize(
    "model, precision",
    [("inkling", None), ("qwen4", None), ("glimmer", None), ("glimmer", "nvfp4")],
)
@pytest.mark.parametrize("kv_cache", ["auto", "bf16"])
def test_every_model_accepts_a_bf16_kv_cache(launch, model, precision, kv_cache):
    args = ["--model", model, "--kv-cache", kv_cache]
    if precision:
        args.extend(["--precision", precision])
    _, _, options = launch([*args, "serve"])
    assert options.kv_cache == (kv_cache if model == "glimmer" else "bf16")


GLIMMER_KV_SPEC = {
    "format": "nvfp4",
    "bits": 4,
    "element_format": "fp4_e2m1",
    "block_size": 16,
    "block_scale_format": "fp8_e4m3fn",
    "global_scale": "unit (1.0 fixed; no dynamic global scale)",
    "axis": "head_dim (per token, per KV head)",
    "layer_scope": "global_nope_only (1 layer: 1; 1 SWA layer stays BF16)",
    "placement": "post qk_norm for K; post v_proj for V",
}


def glimmer_kv_checkpoint(path, *, config=None, layers=(1,), **kv) -> list[str]:
    """Write a two-layer NVFP4 package whose QAT spec declares an NVFP4 KV cache on its one
    full-attention layer, changed by ``config``, ``layers`` and ``kv``; the CLI arguments
    that select it, up to the --kv-cache value."""
    text = {
        "num_hidden_layers": 2,
        "layer_types": ["sliding_attention", "full_attention"],
        "layer_rope_theta": [500000.0, 0],
    }
    metadata = {**modelopt_config(), "text_config": text}
    (path / "config.json").write_text(json.dumps(metadata if config is None else config(metadata)))
    spec = {"global_nope_layer_indices": list(layers), "kv_cache": {**GLIMMER_KV_SPEC, **kv}}
    (path / "qat_quantization_spec.json").write_text(json.dumps(spec))
    return ["--model", "glimmer", "--checkpoint", str(path), "--kv-cache"]


def test_local_glimmer_checkpoint_must_declare_its_nvfp4_kv_cache(launch, tmp_path):
    """A local NVFP4 package's own QAT spec decides --kv-cache nvfp4 before anything loads;
    bf16 and auto need no spec."""
    args = glimmer_kv_checkpoint(tmp_path)
    assert launch([*args, "nvfp4", "serve"])[2].kv_cache == "nvfp4"
    (tmp_path / "qat_quantization_spec.json").unlink()
    for kv_cache in ("auto", "bf16"):
        assert launch([*args, kv_cache, "serve"])[2].kv_cache == kv_cache
    result = CliRunner().invoke(cli.app, [*args, "nvfp4", "serve"])
    assert result.exit_code == 2 and "qat_quantization_spec.json" in result.output
    assert "--kv-cache" in result.output


def bf16_weights(metadata: dict) -> dict:
    return {"text_config": metadata["text_config"]}


def rotated_full_layer(metadata: dict) -> dict:
    text = {**metadata["text_config"], "layer_rope_theta": [500000.0, 500000.0]}
    return {**metadata, "text_config": text}


@pytest.mark.parametrize(
    "changes, error",
    [
        ({"config": bf16_weights}, "text projections are bf16"),
        ({"config": rotated_full_layer}, "layer_rope_theta is not 0 on layers [1]"),
        ({"layers": (0, 1)}, "full-attention layers [1]"),
        ({"layers": ()}, "must list the NVFP4 layers"),
        ({"bits": 8}, "bits must be 4, not 8"),
        ({"axis": "sequence"}, "axis must start with 'head_dim'"),
        ({"placement": "pre qk_norm for K"}, "placement must be"),
        ({"global_scale": True}, "global_scale must start with 'unit'"),
        ({"layer_scope": "global_nope_only_and_sliding"}, "layer_scope must start with"),
    ],
    ids=[
        "bf16-weights",
        "rope",
        "other-layers",
        "no-layers",
        "bits",
        "axis",
        "placement",
        "true-scale",
        "scope-prefix",
    ],
)
def test_local_glimmer_checkpoint_with_another_kv_recipe_is_refused(tmp_path, changes, error):
    """--kv-cache nvfp4 fails closed: a spec copied beside BF16 weights, a layer that rotates
    its keys, or any field stating another format or placement stops the command."""
    args = glimmer_kv_checkpoint(tmp_path, **changes)
    result = CliRunner().invoke(cli.app, [*args, "nvfp4", "serve"])
    output = " ".join(result.output.replace("│", " ").split())
    assert result.exit_code == 2 and error in output and "--kv-cache" in output


def modelopt_config(**quantization) -> dict:
    layer = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    return {
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"lm_head": layer, "x.q_proj": {"quant_algo": "FP8"}},
            **quantization,
        }
    }


@pytest.mark.parametrize("command", ["chat", "pi"])
def test_glimmer_loads_a_local_modelopt_checkpoint(launch, tmp_path, command):
    (tmp_path / "config.json").write_text(json.dumps({**modelopt_config(), "text_config": {}}))
    _, checkpoint, options = launch(["--model", "glimmer", "--checkpoint", str(tmp_path), command])
    assert checkpoint == str(tmp_path) and options.verify_tokens == 16
    assert options.max_len == 131072


@pytest.mark.parametrize(
    "config, error",
    [
        (modelopt_config(quant_method="fp8", quant_algo=None), "not fp8"),
        (modelopt_config(quant_algo="NVFP4"), "MIXED_PRECISION"),
        (
            modelopt_config(
                quantized_layers={"lm_head": {"quant_algo": "W4A8_AWQ", "group_size": 128}}
            ),
            "lm_head",
        ),
        (modelopt_config(quantized_layers={}), "per-layer recipes"),
        (modelopt_config(kv_cache_scheme={"num_bits": 8}), "BF16 KV cache"),
        ({"text_config": modelopt_config(quant_algo="NVFP4")}, "MIXED_PRECISION"),
        ({"quantization_config": "x"}, "quantization_config"),
        ([], "JSON object"),
        ("{", "Expecting"),
        (None, "Permission denied"),
    ],
    ids=[
        "fp8",
        "nvfp4-activations",
        "unsupported-recipe",
        "no-recipes",
        "kv-cache",
        "nested",
        "string",
        "list",
        "malformed",
        "unreadable",
    ],
)
def test_glimmer_rejects_unsupported_quantization_before_loading(
    monkeypatch, sm100_host, tmp_path, config, error
):
    """A bad local config.json is a usage error, never a traceback. A string is the file's raw
    text; None leaves the file unreadable."""
    path = tmp_path / "config.json"
    path.write_text(config if isinstance(config, str) else json.dumps(config))
    if config is None:
        path.chmod(0)
        if os.access(path, os.R_OK):
            pytest.skip("the superuser reads any file")
    monkeypatch.setattr(driver, "load_chat", lambda *_, **__: pytest.fail("loaded"))
    args = ["--model", "glimmer", "--checkpoint", str(tmp_path), "serve"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 2 and error in result.output, (result.output, result.exception)
    assert "None" not in result.output


@pytest.mark.parametrize(
    "files, max_len, error",
    [
        ({"chat_template.jinja": "{{ reasoning_strength }}"}, "4096", "Muse Glimmer 1.0"),
        ({}, "1048576", "holds up to 131072 positions"),
        (
            {"assistant/config.json": '{"architectures": ["MuseGlimmerAssistantModel"]}'},
            "4096",
            "Muse Glimmer 1.0",
        ),
    ],
    ids=["1.0-target", "capacity", "1.0-assistant"],
)
def test_local_glimmer_1_0_or_capacity_is_a_usage_error_before_loading(
    monkeypatch, sm100_host, tmp_path, files, max_len, error
):
    """Glimmer 1.0 declares 131,072 positions and a template without reasoning_effort, and
    drafts with another assistant: the command stops before downloading or loading."""
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {}}))
    for name, content in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(content)
    monkeypatch.setattr(driver, "load_chat", lambda *_, **__: pytest.fail("loaded"))
    args = ["--model", "glimmer", "--checkpoint", str(tmp_path), "serve", "--max-len", max_len]
    result = CliRunner().invoke(cli.app, args)
    output = " ".join(result.output.replace("│", " ").split())
    assert result.exit_code == 2 and error in output, (result.output, result.exception)


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh"])
def test_glimmer_pi_named_effort(sm100_host, effort):
    _, level = pi.pi_config(profile("glimmer", reasoning_effort=effort), 8765)
    assert level == effort


def test_pi_offers_images_only_with_a_usable_tower(sm100_host, monkeypatch, tmp_path):
    def offered(*args, **options) -> bool:
        selected = profile(*args, **options)
        config, _ = pi.pi_config(selected, 8765)
        (entry,) = config["providers"][selected.provider]["models"]
        return "image" in entry.get("input", ["text"])  # Pi's own default

    assert offered("glimmer") and offered("glimmer", precision="nvfp4")
    assert offered("inkling") and offered("qwen4") and offered("qwen4", precision="bf16")
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {}}))
    assert not offered("glimmer", checkpoint=tmp_path)
    monkeypatch.setattr("mega_decode.glimmer.vision.unsupported", lambda _: None)
    assert offered("glimmer", checkpoint=tmp_path)


def test_glimmer_local_target_only(launch, tmp_path):
    text = {"max_position_embeddings": 1048576}  # Glimmer 1.5's
    (tmp_path / "config.json").write_text(json.dumps({"text_config": text}))
    _, checkpoint, options = launch(
        [
            "--model",
            "glimmer",
            "--checkpoint",
            str(tmp_path),
            "--backend",
            "megakernel",
            "--temperature",
            "0",
            "--reasoning-effort",
            "medium",
            "serve",
            "--max-len",
            "1048576",
        ]
    )
    assert checkpoint == str(tmp_path)
    assert options.backend == "megakernel" and options.verify_tokens is None
    assert options.max_len == 1048576 and options.sampling == driver.Sampling()
    assert options.reasoning_effort == "medium"


def test_target_only_inkling_disables_drafter_and_can_override_loops(launch):
    _, _, options = launch(
        ["--backend", "megakernel", "--loops", "2", "--adapter", "", "generate", "Hi"]
    )
    assert options.backend == "megakernel" and options.verify_tokens is None
    assert options.loops == 2 and options.adapter is None


@pytest.mark.parametrize("command", COMMANDS)
def test_qwen4_launch_overrides_reach_resident_chat(launch, command):
    _, _, options = launch(
        [
            "--model",
            "qwen4",
            "--top-k",
            "0",
            "--top-p",
            "0.75",
            *command,
            "--max-len",
            "128",
            "--verify-tokens",
            "4",
            "--thinking",
        ]
    )
    assert options.sampling == driver.Sampling(0.65, 0, 0.75)
    assert options.max_len == 128 and options.thinking and options.verify_tokens == 4


@pytest.mark.parametrize(
    "args, error",
    [
        (["generate", "Hi", "--verify-tokens", "3"], "[2, 4, 8]"),
        (["--backend", "megakernel", "generate", "Hi", "--verify-tokens", "2"], "speculative"),
        (["--backend", "megakernel", "--loops", "0", "serve"], "positive"),
        (["--loops", "2", "pi"], "target-only"),
        (
            ["--backend", "megakernel", "--parallel-prefill", "chat"],
            "requires --backend megakernel-spec",
        ),
        (["--backend", "megakernel", "--no-parallel-prefill", "pi"], "megakernel-spec"),
        (["serve", "--max-len", "0"], "cannot hold"),
        (["serve", "--max-len", "65"], "multiple of 64"),
        (["--reasoning-effort", "1.2", "chat"], "0-0.99"),
        (["--model", "qwen4", "chat", "--show-thinking"], "--model inkling"),
        (["--model", "qwen4", "--no-parallel-prefill", "pi"], "--model inkling"),
        (["--model", "qwen4", "--adapter", "", "serve"], "--model inkling"),
        (["--model", "qwen4", "--loops", "1", "generate", "Hi"], "--model inkling"),
        (["--model", "qwen4", "--reasoning-effort", "low", "serve"], "--model inkling"),
        (["pi", "--thinking"], "--model qwen4"),
        (["--model", "glimmer", "pi", "--verify-tokens", "17"], "2 .. 16"),
        (["--model", "glimmer", "pi", "--max-len", "16"], "block width"),
        (["--model", "glimmer", "serve", "--max-len", "1048640"], "up to 1048576"),
        (["--model", "glimmer", "--backend", "spark", "chat"], "qwen4"),
        (["--model", "glimmer", "--loops", "2", "chat"], "--model inkling"),
        (["--model", "glimmer", "--reasoning-effort", "max", "chat"], "xhigh"),
        (["--model", "glimmer", "--precision", "fp8", "chat"], "bf16 or nvfp4"),
        (["--model", "qwen4", "--precision", "nvfp4", "chat"], "fp8 or bf16"),
        (["--kv-cache", "nvfp4", "chat"], "--model glimmer"),
        (["--model", "qwen4", "--kv-cache", "nvfp4", "serve"], "--model glimmer"),
        (["--model", "glimmer", "--kv-cache", "nvfp4", "chat"], "--precision nvfp4"),
        (["--model", "glimmer", "--precision", "bf16", "--kv-cache", "nvfp4", "pi"], "nvfp4 or"),
        (["--model", "glimmer", "--kv-cache", "fp8", "chat"], "'auto', 'bf16', 'nvfp4'"),
        (["serve", "--show-thinking"], "No such option"),
    ],
)
def test_invalid_launch_settings_do_not_load(monkeypatch, sm100_host, args, error):
    monkeypatch.setattr(driver, "download", lambda *_: pytest.fail("downloaded invalid model"))
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 2 and error in result.output, (result.output, result.exception)


def test_spark_rejects_oversize_verify_block(monkeypatch, fake_gpu):
    fake_gpu((12, 1))
    monkeypatch.setattr(
        pi, "pi_command", lambda: pytest.fail("looked for Pi before checking width")
    )
    result = CliRunner().invoke(cli.app, ["pi", "--verify-tokens", "8"])
    assert result.exit_code == 2 and "DGX Spark" in result.output


@pytest.mark.parametrize(
    "packed, missing", [(False, "hf_quant_config.json"), (True, "mtp.safetensors")]
)
def test_explicit_inkling_backend_requires_its_checkpoint_files(tmp_path, packed, missing):
    (tmp_path / "config.json").touch()
    if packed:
        (tmp_path / "hf_quant_config.json").touch()
    result = CliRunner().invoke(
        cli.app, ["--checkpoint", str(tmp_path), "--backend", "megakernel-spec", "serve"]
    )
    assert result.exit_code == 2 and missing in result.output


@pytest.mark.parametrize("model, cap", [("inkling", None), ("qwen4", 3)])
def test_chat_keeps_one_conversation_and_recovers_when_full(monkeypatch, sm100_host, model, cap):
    def load(*_, **__):
        messages = []

        def reply(prompt, max_tokens, sampling, on_token):
            assert sampling == (
                driver.Sampling(1.0) if model == "inkling" else driver.Sampling(0.65, 4, 0.75)
            )
            assert max_tokens == cap and prompt != "after exit"
            if len(messages) == 2:
                raise driver.CacheFull("too many turns")
            messages.append(prompt)
            return driver.Reply([len(messages)], 1, 0.0, 0.0, True)

        return SimpleNamespace(
            model=SimpleNamespace(
                max_len=128,
                label=model,
                reply_decoder=lambda: lambda ids, _: f"turn {ids[0]}" if ids else "",
            ),
            reply=reply,
            restart=messages.clear,
        )

    monkeypatch.setattr(driver, "load_chat", load)
    args = ["--model", model, "chat"] + ([] if cap is None else ["--max-tokens", str(cap)])
    end = "\nafter exit\n" if cap is None else ""
    result = CliRunner().invoke(cli.app, args, input="Hi\nAgain\nNext\n" + end)
    assert result.exit_code == 0, (result.output, result.exception)
    assert result.output.count("turn 1") == 2 and "turn 2" in result.output


@pytest.mark.parametrize(
    "document, error",
    [
        ("[", "Expecting value"),
        ("{}", "array"),
        ("[]", "nonempty"),
        ("[false]", "integer"),
        ("[1.0]", "integer"),
        ("[-1]", "integer"),
        ("[248320]", "248320"),
        ("[3, 3]", "distinct"),
    ],
)
def test_bad_draft_ids_are_cli_errors_before_any_hub_access(
    tmp_path, monkeypatch, document, error
):
    vocab = tmp_path / "draft.json"
    vocab.write_text(document)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", lambda *_, **__: pytest.fail("accessed Hub")
    )
    monkeypatch.setattr(driver, "download", lambda *_: pytest.fail("downloaded invalid model"))
    result = CliRunner().invoke(
        cli.app, ["--model", "qwen4", "--draft-vocab", str(vocab), "generate", "Hi"]
    )
    assert result.exit_code == 2, (result.output, result.exception)
    assert "--draft-vocab" in result.output and error in result.output


def test_shortlist_must_fit_local_checkpoint_vocab(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 12}}))
    vocab = tmp_path / "draft.json"
    vocab.write_text("[12]")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(driver, "download", lambda *_: pytest.fail("downloaded invalid model"))
    result = CliRunner().invoke(
        cli.app,
        ["--model", "qwen4", "--checkpoint", str(tmp_path), "--draft-vocab", str(vocab), "serve"],
    )
    assert result.exit_code == 2, (result.output, result.exception)
    assert "--draft-vocab" in result.output and "[0, 12)" in result.output


@pytest.mark.parametrize("backend", [None, "megakernel-spec", "megakernel", "dflash2"])
def test_qwen4_generate_selects_profile(tmp_path, monkeypatch, sm100_host, backend):
    # Replace only the GPU/chat load. Exercise CLI parsing and the real streaming turn.
    (tmp_path / "config.json").write_text(json.dumps({"vocab_size": 3}))
    vocab = tmp_path / "ids.json"
    vocab.write_text("[1, 2]")
    args = ["--model", "qwen4"]
    if backend is not None:
        args += ["--backend", backend, "--checkpoint", str(tmp_path)]
    if backend == "megakernel-spec":
        args += ["--draft-vocab", str(vocab), "--temperature", "0"]
    elif backend == "megakernel":
        args += ["--temperature", "0.7"]

    expected = {
        None: driver.Sampling(0.65, 4, 0.75),
        "megakernel-spec": driver.Sampling(),
        "dflash2": driver.Sampling(),
        "megakernel": driver.Sampling(0.7),
    }[backend]

    def reply(prompt, max_new_tokens, sampling, on_token):
        assert prompt == "Hi" and max_new_tokens == 1
        assert sampling == expected
        on_token([1], 0.1)
        return driver.Reply([1], 5, 0.1, 0.1, False)

    def load(family, checkpoint, settings, *, device, revision):
        assert family is qwen4_chat
        assert checkpoint == (str(tmp_path) if backend else "Qwen/Qwen4-35B-A3B-FP8")
        assert settings.backend == (backend or "megakernel-spec")
        assert settings.sampling == expected
        assert settings.verify_tokens is None  # the Qwen4 backend selects its own width
        assert settings.draft_token_ids == ((1, 2) if backend == "megakernel-spec" else None)
        return SimpleNamespace(
            model=SimpleNamespace(reply_decoder=lambda: lambda ids, final: "Hello" if ids else ""),
            reply=reply,
        )

    monkeypatch.setattr(driver, "load_chat", load)
    result = CliRunner().invoke(cli.app, [*args, "generate", "Hi", "--max-tokens", "1"])
    assert result.exit_code == 0, (result.output, result.exception)
    assert "Hello" in result.output and "prefill 5 tokens" in result.output


def test_qwen4_draft_vocab_reaches_the_mtp_drafter(tmp_path, monkeypatch, sm100_host):
    # Run the real load from the CLI to the drafter's construction, which needs the GPU.
    (tmp_path / "config.json").write_text(json.dumps({"vocab_size": 10}))
    vocab = tmp_path / "ids.json"
    vocab.write_text("[1, 9, 4]")
    weights = SimpleNamespace(config=qwen4_ref.Qwen4Config(), embed=torch.zeros(1))

    class ReachedDrafter(Exception):
        pass

    def drafter(weights, target_tokens, num_drafts, *, draft_token_ids=None):
        raise ReachedDrafter(draft_token_ids)

    monkeypatch.setattr(driver, "download", lambda *_: tmp_path)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *_: None)
    monkeypatch.setattr(qwen4_ref, "load_qwen4_weights", lambda *_, device: weights)
    monkeypatch.setattr(mtp, "load_mtp_weights", lambda *_: None)
    monkeypatch.setattr(block, "BlockTarget", lambda *_: None)
    monkeypatch.setattr(mtp_kernel, "MTPMegakernel", drafter)
    args = ["--model", "qwen4", "--checkpoint", str(tmp_path), "--draft-vocab", str(vocab)]
    result = CliRunner().invoke(cli.app, [*args, "--temperature", "0", "chat", "--max-len", "128"])
    assert isinstance(result.exception, ReachedDrafter), (result.output, result.exception)
    assert result.exception.args == ((1, 9, 4),)


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("temperature", [0.0, 0.7], ids=["greedy", "sampled"])
def test_public_commands_use_and_display_loaded_sampling(
    tmp_path, monkeypatch, sm100_host, command, temperature
):
    expected = driver.Sampling(temperature, 7, 0.85)
    session = ScriptedChat([ord("x")])
    model = session.model
    model.label = "CPU scripted backend"
    model.reply_decoder = lambda: (
        lambda ids, final: model.tokenizer.decode(ids, skip_special_tokens=False)
    )
    session.reply = lambda prompt, cap, sampling, on_token: session.generate(
        [1], cap or 1, sampling, on_token
    )
    prepared = []
    monkeypatch.setattr(driver, "download", lambda *_: tmp_path)
    monkeypatch.setattr(qwen4_chat, "load_chat_model", lambda *_, device: model)
    monkeypatch.setattr(driver, "Chat", lambda _: session)
    monkeypatch.setattr(driver, "prepare", lambda _, sampling: prepared.append(sampling))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)

    # Exercise the actual endpoint with an in-process request whose sampling fields disagree.
    async def serve(httpd, sockets):
        chunks = []

        async def send(chunk):
            chunks.append(chunk)

        await asgi_post(
            httpd.config.app,
            send,
            max_tokens=1,
            temperature=0.25,
            top_k=1,
            top_p=0.1,
            tools=[{"type": "function", "function": {"name": "lookup"}}],
        )
        assert b"data: [DONE]" in b"".join(chunks)

    monkeypatch.setattr(cli.uvicorn.Server, "serve", serve)
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "isolated-pi-agent"))
    monkeypatch.setattr(pi, "pi_command", lambda: ["unused-pi"])
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda *_, **__: nullcontext(SimpleNamespace(poll=lambda: 0, returncode=0)),
    )
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    args = [
        "--model",
        "qwen4",
        "--temperature",
        str(temperature),
        "--top-k",
        "7",
        "--top-p",
        "0.85",
        *command,
    ]
    if command[0] in {"serve", "pi"}:
        args.extend(["--sessions", "2"])
    if command[0] == "serve":
        args.extend(["--port", "0"])
    result = CliRunner().invoke(cli.app, args, input="Hi\n\n")
    assert result.exit_code == 0, (result.output, result.exception)
    assert prepared == [expected] and model.policies == [expected]
    display = "greedy" if temperature == 0 else "T=0.7, top-k=7, top-p=0.85"
    assert result.output.count(f"Sampling: {display}") == 1


@pytest.mark.parametrize(
    "args, message",
    [
        (["--top-k", "-1"], "--top-k"),
        (["--top-p", "0"], "--top-p"),
        (["--temperature", "-1"], "--temperature"),
        (["--temperature", "inf"], "--temperature"),
        (["--model", "qwen4", "--backend", "megakernel", "--draft-vocab"], "--draft-vocab"),
        (["--draft-vocab"], "--model qwen4"),
        (["--model", "qwen4"], "SM100"),
        (["--backend", "spark"], "--model qwen4"),
        (["--precision", "bf16"], "--model qwen4"),
        (["--model", "qwen4", "--precision", "fp8", "--checkpoint"], "--precision"),
        (["--model", "glimmer", "--precision", "nvfp4", "--checkpoint"], "--precision"),
        (["--model", "glimmer", "--precision", "nvfp4"], "SM100, SM103 or SM121"),
    ],
)
def test_cli_rejects_before_downloading_weights(fake_gpu, tmp_path, monkeypatch, args, message):
    fake_gpu((12, 0))
    monkeypatch.setattr(driver, "download", lambda *_: pytest.fail("unexpected download"))
    if "--draft-vocab" in args:
        vocab = tmp_path / "ids.json"
        vocab.write_text("[10]")
        args = [*args, str(vocab)]
    if args[-1] == "--checkpoint":
        (tmp_path / "config.json").write_text("{}")
        args = [*args, str(tmp_path)]
    result = CliRunner().invoke(cli.app, [*args, "generate", "Hi"])
    assert result.exit_code == 2, (result.output, result.exception)
    assert message in result.output


@pytest.mark.parametrize(
    "args, shown, error",
    [
        (["--model", "glimmer", "pi", "--bogus"], "--no-tools", "No such option: --bogus"),
        (["--bogus", "pi"], "--precision", "No such option: --bogus"),
        (["--model", "nope", "pi"], "--precision", "'nope' is not one of"),
        (["pi", "--max-len", "many"], "--no-tools", "Invalid value for '--max-len'"),
        (["generate"], "--max-tokens", "Missing argument"),
        (["generate", "--max-tokens"], "--max-tokens", "requires an argument"),
        (["--model", "qwen4"], "--precision", "Missing command"),
        (["generat"], "--precision", "No such command 'generat'"),
        (["pi", "--precision", "nvfp4"], "--no-tools", "--precision goes before 'pi'"),
        (["--model", "glimmer", "--precision", "fp8", "pi"], "--kv-cache", "bf16 or nvfp4"),
        (["--model", "glimmer", "chat", "--thinking"], "--precision", "only to --model qwen4"),
        (["serve", "--sessions", "2", "--batch-size", "2"], "--port", "multiple --sessions"),
    ],
)
def test_usage_error_shows_help_then_the_error(args, shown, error):
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 2
    options, _, message = result.stderr.rpartition("Error: ")
    assert "Options:" in options and shown in options
    assert error in message


@pytest.mark.parametrize(
    "args",
    [
        ["pi", "--bogus"],
        ["pi", "--help"],
        ["--help"],
        ["--model", "glimmer", "--precision", "fp8", "pi"],
        ["pi", "--sessions", "1", "--paged-kv"],
    ],
)
def test_parsing_does_not_import_torch(args):
    code = (
        "import sys\nfrom mega_decode.cli import app\n"
        "try: app(sys.argv[1:])\n"
        "finally: assert 'torch' not in sys.modules, 'imported torch'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, *args], capture_output=True, text=True, check=False
    )
    assert result.returncode == (0 if "--help" in args else 2), result.stderr
    assert "Options:" in result.stdout + result.stderr
    assert "imported torch" not in result.stderr

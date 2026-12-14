import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from typer.testing import CliRunner

from mega_decode import cli
from mega_decode.inkling import chat, serve
from mega_decode.megakernel import chat as driver
from mega_decode.qwen4 import chat as qwen4_chat
from mega_decode.qwen4.serve import EFFORTS
from mega_decode.runtime import profile


@pytest.fixture
def sm100_host(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (10, 0))


def test_default_profile():
    settings = profile("inkling").settings
    chat.check_options(settings)
    assert settings.adapter == serve.PI_ADAPTER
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
    assert settings.adapter is None and settings.temperature == 0.0
    assert settings.parallel_prefill == (backend == "megakernel-spec")
    provider = cli.pi_config(selected, 9876)["providers"]["inkling"]
    assert provider["baseUrl"] == "http://127.0.0.1:9876/v1"
    model = provider["models"][0]
    assert model["maxTokens"] <= model["contextWindow"] == settings.max_len


@pytest.mark.parametrize(
    "args, model, thinking, context, temperature",
    [
        ([], "inkling/inkling-2-mini", "high", 131072, 1.0),
        (["--model", "qwen4"], "qwen4/qwen4-35b-a3b", "off", 524288, 0.0),
    ],
)
def test_pi_serves_only_its_own_endpoint(
    tmp_path, monkeypatch, sm100_host, args, model, thinking, context, temperature
):
    # Exercise the real client launch, request and teardown without loading weights.
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"connected")

    def endpoint(selected, port):
        assert selected.settings.temperature == temperature and port == 0
        return HTTPServer(("127.0.0.1", port), Handler)

    binary = tmp_path / "pi"
    shebang = "#!/usr/bin/env python3"
    if args:  # Exercise PI_NODE for an npm-style launcher without requiring Node in CI.
        shebang = "#!/usr/bin/env node"
        node = tmp_path / "node-22"
        node.write_text('#!/bin/sh\n[ "$1" = -e ] && exit 0\nexec python3 "$@"\n')
        node.chmod(0o755)
        monkeypatch.setenv("PI_NODE", str(node))
    binary.write_text(
        shebang
        + """
import json, os, sys
from pathlib import Path
from urllib.request import urlopen
args = sys.argv
# Pi releases predating --agent-dir still honor the config directory environment variable.
assert "--agent-dir" not in args
cfg = Path(os.environ["PI_CODING_AGENT_DIR"]) / "models.json"
providers = json.loads(cfg.read_text())["providers"]
provider, = providers.values()
url = provider["baseUrl"]
assert "--no-tools" in args and "--no-session" in args and args[-1] == "Hi"
assert Path(args[args.index("-e") + 1]).is_file()
with urlopen(url, timeout=5) as response:
    assert response.read() == b"connected"
Path("client.json").write_text(json.dumps({"config": str(cfg), "url": url,
    "model": args[args.index("--model")+1], "thinking": args[args.index("--thinking")+1],
    "providers": providers}))
"""
    )
    binary.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "endpoint", endpoint)
    result = CliRunner().invoke(cli.app, [*args, "pi", "--no-tools", "Hi"])
    assert result.exit_code == 0, result.output
    client = json.loads(Path("client.json").read_text())
    assert client["model"] == model and client["thinking"] == thinking
    provider, model_id = model.split("/")
    (entry,) = client["providers"][provider]["models"]
    assert entry["id"] == model_id and entry["contextWindow"] == context
    if provider == "qwen4":
        efforts = {EFFORTS.get(e, e) for e in entry["thinkingLevelMap"].values()}
        assert efforts == {"off", "low", "high", "xhigh"}
    assert not Path(client["config"]).exists()
    assert (tmp_path / "mega-decode").stat().st_mode & 0o077 == 0
    assert client["url"].startswith("http://127.0.0.1:")


@pytest.mark.parametrize("command", [["generate", "Hi"], ["serve"]])
def test_inkling_launches_with_sampled_speculation_and_parallel_prefill(
    monkeypatch, sm100_host, command
):
    class ReachedLoad(Exception):
        pass

    def load(family, checkpoint, options):
        assert family is chat and checkpoint == serve.MODEL
        assert (
            options.temperature == 0.7 and options.parallel_prefill and options.verify_tokens == 4
        )
        raise ReachedLoad

    monkeypatch.setattr(driver, "load_chat", load)
    result = CliRunner().invoke(cli.app, ["--temperature", "0.7", *command])
    assert isinstance(result.exception, ReachedLoad), (result.output, result.exception)


@pytest.mark.parametrize("command", [["generate", "Hi"], ["serve"]])
def test_qwen4_capacity_thinking_and_verify_width_reach_the_backend(
    monkeypatch, sm100_host, command
):
    class ReachedLoad(Exception):
        pass

    def load(family, checkpoint, options, *, revision):
        assert options.max_len == 128 and options.thinking and options.verify_tokens == 4
        raise ReachedLoad

    monkeypatch.setattr(driver, "load_chat", load)
    result = CliRunner().invoke(
        cli.app,
        ["--model", "qwen4", *command, "--max-len", "128", "--verify-tokens", "4", "--thinking"],
    )
    assert isinstance(result.exception, ReachedLoad), (result.output, result.exception)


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
    assert result.exit_code == 2 and "12" in result.output, (result.output, result.exception)


@pytest.mark.parametrize("backend", [None, "megakernel-spec", "megakernel"])
def test_qwen4_generate_selects_profile(tmp_path, monkeypatch, sm100_host, backend):
    # Replace only the GPU/chat load. Exercise CLI parsing and the real streaming turn.
    (tmp_path / "config.json").write_text(json.dumps({"vocab_size": 3}))
    vocab = tmp_path / "ids.json"
    vocab.write_text("[1, 2]")
    args = ["--model", "qwen4"]
    if backend is not None:
        args += ["--backend", backend, "--checkpoint", str(tmp_path)]
    if backend == "megakernel-spec":
        args += ["--draft-vocab", str(vocab)]
    elif backend == "megakernel":
        args += ["--temperature", "0.7"]

    def reply(prompt, max_new_tokens, temperature, on_token):
        assert prompt == "Hi" and max_new_tokens == 1
        assert temperature == (0.7 if backend == "megakernel" else 0.0)
        on_token([1], 0.1)
        return driver.Reply([1], 5, 0.1, 0.1, False)

    def load(family, checkpoint, settings, *, revision):
        assert family is qwen4_chat
        assert checkpoint == (str(tmp_path) if backend else "Qwen/Qwen4-35B-A3B")
        assert settings.backend == (backend or "megakernel-spec")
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


@pytest.mark.parametrize(
    "args, message",
    [
        (["--model", "qwen4", "--temperature", "0.5"], "greedily only"),
        (["--model", "qwen4", "--backend", "megakernel", "--draft-vocab"], "--draft-vocab"),
        (["--draft-vocab"], "--model qwen4"),
        (["--model", "qwen4"], "SM100"),
    ],
)
def test_cli_rejects_before_downloading_weights(tmp_path, monkeypatch, args, message):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (12, 1))
    monkeypatch.setattr(driver, "download", lambda *_: pytest.fail("unexpected download"))
    if "--draft-vocab" in args:
        vocab = tmp_path / "ids.json"
        vocab.write_text("[10]")
        args = [*args, str(vocab)]
    result = CliRunner().invoke(cli.app, [*args, "generate", "Hi"])
    assert result.exit_code == 2, (result.output, result.exception)
    assert message in result.output

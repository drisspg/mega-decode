import json
from pathlib import Path

import pytest
from attn_gym.warpdrive.examples.inkling_megakernel import chat, serve
from typer.testing import CliRunner

from mega_decode import cli
from mega_decode.runtime import options


def test_default_profile():
    settings = options(None, 1.0)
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
    settings = options(tmp_path, 0.0)
    chat.check_options(settings)
    assert settings.backend == backend
    assert settings.adapter is None and settings.temperature == 0.0
    assert settings.parallel_prefill == (backend == "megakernel-spec")
    provider = cli.pi_config(9876, settings.max_len)["providers"]["inkling"]
    assert provider["baseUrl"] == "http://127.0.0.1:9876/v1"
    model = provider["models"][0]
    assert model["maxTokens"] <= model["contextWindow"] == settings.max_len


def test_pi_serves_only_its_own_endpoint(tmp_path, monkeypatch):
    # Exercise the real client launch, request and teardown without loading weights.
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"connected")

    def endpoint(checkpoint, settings, port):
        assert checkpoint is None and settings.temperature == 1.0 and port == 0
        return HTTPServer(("127.0.0.1", port), Handler)

    binary = tmp_path / "pi"
    binary.write_text("""#!/usr/bin/env python3
import json, sys
from pathlib import Path
from urllib.request import urlopen
args = sys.argv
cfg = Path(args[args.index("--agent-dir") + 1]) / "models.json"
url = json.loads(cfg.read_text())["providers"]["inkling"]["baseUrl"]
assert "--no-tools" in args and "--no-session" in args and args[-1] == "Hi"
assert Path(args[args.index("-e") + 1]).is_file()
with urlopen(url, timeout=5) as response:
    assert response.read() == b"connected"
Path("client.json").write_text(json.dumps([str(cfg), url]))
""")
    binary.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "endpoint", endpoint)
    result = CliRunner().invoke(cli.app, ["pi", "--no-tools", "Hi"])
    assert result.exit_code == 0, result.output
    cfg, url = json.loads(Path("client.json").read_text())
    assert not Path(cfg).exists()
    assert (tmp_path / "mega-decode").stat().st_mode & 0o077 == 0
    assert url.startswith("http://127.0.0.1:")

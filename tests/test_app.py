import json
import os
import socket
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import typer
from huggingface_hub.errors import RemoteEntryNotFoundError
from transformers import AutoTokenizer
from typer.testing import CliRunner

from mega_decode import cli
from mega_decode.inkling import chat, ref
from mega_decode.megakernel import chat as driver
from mega_decode.qwen4 import block, geometry, head_kernel, mixer_kernel, mtp, mtp_kernel, prefill
from mega_decode.qwen4 import chat as qwen4_chat
from mega_decode.qwen4 import ref as qwen4_ref
from mega_decode.qwen4.serve import EFFORTS
from mega_decode.runtime import profile
from tools.verify import real

from .test_megakernel_serve import ScriptedChat, post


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
    "backend, current, other, named",
    [
        ("megakernel", 1, (12, 1), "sm_100a and sm_121a"),
        ("spark", 0, (12, 1), "sm_100a and sm_121a"),
        ("reference", 0, (12, 1), "sm_100a and sm_121a"),
        ("torch", 1, (12, 1), "sm_100a and sm_121a"),
        ("megakernel", 1, (8, 0), "sm_100a and sm_80"),  # no arch-specific variant before SM90
    ],
)
def test_qwen4_refuses_gpus_of_two_architectures(
    monkeypatch, gpus, backend, current, other, named
):
    """Qwen4's kernels and its prefill compile for one architecture, whichever
    GPU runs them: every backend refuses a mix before any download."""
    gpus({0: other, 1: (10, 0)}, current)
    with pytest.raises(typer.BadParameter, match=f"visible GPUs are {named};"):
        profile("qwen4", backend=backend, temperature=0.0)


def compile_embed() -> None:
    """Build Embed on GPU 1 and compile its kernel cold."""
    stage = mixer_kernel.Embed(qwen4_ref.KERNEL_TEST_CONFIG, device=torch.device("cuda", 1))
    ((compile_fn, op),) = stage.kernels()
    compile_fn.__wrapped__(op)


BOUNDARIES = {
    "decoder": lambda: geometry.check_device(torch.device("cuda", 1)),
    "embed": compile_embed,  # a stage
    "gemv": lambda: head_kernel.compile_rows.__wrapped__(
        head_kernel.RowKernel.get_or_build(256, 1, False, checked=False, alias_check="strict")
    ),  # a kernel
    "prefill": lambda: prefill.prefill_prompt(None, None, [1], 0),  # Attention Gym's kernels
}


@pytest.mark.parametrize("boundary", BOUNDARIES.values(), ids=BOUNDARIES.keys())
@pytest.mark.usefixtures("cuda_on_cpu")
def test_qwen4_compiles_refuse_gpus_of_two_architectures_without_a_profile(gpus, boundary):
    """Benchmarks, examples and tests build decoders, stages and prefill directly."""
    gpus({0: (12, 1), 1: (10, 0)})
    with pytest.raises(ValueError, match="visible GPUs are sm_100a and sm_121a;"):
        boundary()


@pytest.mark.parametrize("boundary", BOUNDARIES.values(), ids=BOUNDARIES.keys())
@pytest.mark.usefixtures("cuda_on_cpu")
def test_qwen4_compiles_refuse_a_stale_target_without_a_profile(monkeypatch, gpus, boundary):
    """CuTeDSL, imported for SM100, would compile a stage built on GPU 1 for it."""
    from cutlass.cutlass_dsl import CuTeDSL

    gpus({0: (12, 1), 1: (12, 1)})
    monkeypatch.setattr(CuTeDSL._get_dsl().envar, "_arch", "sm_100a")
    with pytest.raises(ValueError, match="CuTeDSL compiles for sm_100a, but the visible GPUs"):
        boundary()


@pytest.mark.usefixtures("no_hub")
@pytest.mark.parametrize(
    "gpu, cute_dsl, cute_dsl_arch, warpdrive, named",
    [
        # CuTeDSL reads CUTE_DSL_ARCH once, as it is imported; a later one changes nothing.
        ((10, 0), "sm_121a", "sm_100a", None, "CuTeDSL compiles for sm_121a"),
        # Warpdrive reads it once, when first asked for its target.
        ((10, 0), None, "sm_121a", None, "Warpdrive compiles for sm_121a"),
        # Warpdrive keeps the target it first detected, here before the GPUs changed.
        ((12, 1), None, None, (10, 0), "Warpdrive compiles for sm_100a"),
    ],
    ids=["cute-dsl", "cute-dsl-arch", "warpdrive"],
)
def test_qwen4_refuses_a_compile_target_other_than_its_gpus(
    monkeypatch, gpus, gpu, cute_dsl, cute_dsl_arch, warpdrive, named
):
    from attn_gym.warpdrive.cache import target
    from cutlass.cutlass_dsl import CuTeDSL

    gpus({0: gpu, 1: gpu}, current=1)
    if cute_dsl is not None:
        monkeypatch.setattr(CuTeDSL._get_dsl().envar, "_arch", cute_dsl)
    if cute_dsl_arch is not None:
        monkeypatch.setenv("CUTE_DSL_ARCH", cute_dsl_arch)
    if warpdrive is not None:
        monkeypatch.setattr(target, "_target", target.CompileTarget("cuda", capability=warpdrive))
    with pytest.raises(typer.BadParameter, match=f"{named}, but the visible GPUs are"):
        profile("qwen4", temperature=0.0)


# A process that imports CuTeDSL under CUTE_DSL_ARCH=argv[1], or without it if empty, then sets
# CUTE_DSL_ARCH=argv[2] unless empty, sees the GPUs of capabilities argv[3] with argv[4] current,
# profiles Qwen4 and compiles one of its kernels cold, unchecked: it prints the profile's
# refusal, empty if admitted, and the compiled PTX's target.
COLD_COMPILE = """
import json, os, re, sys, tempfile
from types import SimpleNamespace

import torch
import typer
from attn_gym.warpdrive.ptx_check import capture_ptx, read_ptx
from cutlass.base_dsl import env_manager

from mega_decode.qwen4 import compile_check
from mega_decode.qwen4.head_kernel import RowKernel, compile_rows
from mega_decode.runtime import profile

later, capabilities, current = sys.argv[2], json.loads(sys.argv[3]), int(sys.argv[4])
if later:
    os.environ["CUTE_DSL_ARCH"] = later
torch.cuda.is_available = lambda: True
torch.cuda.device_count = lambda: len(capabilities)
torch.cuda.current_device = lambda: current


def capability(device=None):
    if device is None:
        return tuple(capabilities[current])
    return tuple(capabilities[device if isinstance(device, int) else torch.device(device).index])


torch.cuda.get_device_capability = capability
torch.cuda.get_device_properties = lambda device=None: SimpleNamespace(
    major=capability(device)[0], minor=capability(device)[1], name="GPU", multi_processor_count=1,
    shared_memory_per_block_optin=232448,
)
env_manager.get_compute_capability_major_minor = lambda device_id=0: tuple(capabilities[device_id])
try:
    profile("qwen4", temperature=0.0)
    refusal = ""
except typer.BadParameter as error:
    refusal = str(error)
compile_check.check_compile_target = lambda: None  # the compile refuses as the profile does
op = RowKernel.get_or_build(256, 1, False, checked=False, alias_check="strict")
with tempfile.TemporaryDirectory() as tmp, capture_ptx(tmp) as out:
    compile_rows.__wrapped__(op)
    (ptx,) = out.glob("*.ptx")
    print(json.dumps([refusal, re.search(r"^\\.target\\s+(\\S+)", read_ptx(ptx), re.M)[1]]))
"""


@pytest.mark.parametrize(
    "imported, later, capabilities, current",
    [
        ("sm_121a", "sm_100a", [(10, 0), (10, 0)], 1),
        ("", "", [(10, 0), (10, 0)], 1),
        ("", "", [(12, 1)], 0),
    ],
    ids=["imported-for-another", "sm100", "gb10"],
)
def test_qwen4_admits_only_gpus_its_cold_compiles_target(imported, later, capabilities, current):
    """A kernel compiled in the process, as the first of a profile is when no compiler process
    is warm, targets what CuTeDSL read on import: Qwen4 runs only on GPUs of that architecture
    and refuses others by the target its kernels would get."""
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "CUTE_DSL_ARCH": imported,
    }
    if not imported:
        del env["CUTE_DSL_ARCH"]
    run = subprocess.run(
        [
            sys.executable, "-c", COLD_COMPILE, imported, later, json.dumps(capabilities),
            str(current),
        ],
        env=env, capture_output=True, text=True, check=False, timeout=300,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    refusal, compiled = json.loads(run.stdout.splitlines()[-1])
    arch = "sm_{}{}a".format(*capabilities[current])
    assert (refusal, compiled) in {
        ("", arch),
        (f"CuTeDSL compiles for {compiled}, but the visible GPUs are {arch}", compiled),
    }
    assert bool(refusal) == (compiled != arch)


class ColdKernel:
    """A disk-cached Warpdrive compile function with no call on disk yet."""

    def __init__(self):
        self.__qualname__ = "COLD_KERNEL"

    def precompile(self):
        pass

    def disk_cache_enabled(self):
        return True

    def is_cached(self, *_):
        return False


COLD_KERNEL = ColdKernel()


def test_qwen4_kernels_compile_for_the_architecture_of_its_gpus(monkeypatch, gpus):
    """Warpdrive's compiler processes compile for its process target, detected from the GPU
    first current: with one architecture visible, that is the profile's."""
    from attn_gym.warpdrive.cache import compile as warpdrive_compile

    gpus({0: (12, 1), 1: (12, 1)}, current=1)
    selected = profile("qwen4", temperature=0.0)
    requests = []

    def run_driver(command, timeout, poll):
        requests.append(json.loads(Path(command[2]).read_text()))
        return 0, "", ""

    monkeypatch.setattr(warpdrive_compile, "_run_driver", run_driver)
    driver.compile_kernels([(COLD_KERNEL, 1), (COLD_KERNEL, 2)])
    assert selected.device == torch.device("cuda", 1)
    assert [request["gpu_arch"] for request in requests] == ["sm_121a"]


@pytest.mark.parametrize("model", ["inkling", "qwen4", "glimmer"])
def test_profile_loads_on_the_gpu_it_chose_its_settings_for(monkeypatch, gpus, model):
    """A later change of the current GPU does not move the load away from the GPU the profile
    validated."""
    gpus({0: (10, 0), 1: (10, 0), 2: (10, 0)}, current=1)
    selected = profile(model, temperature=0.0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(driver, "load_chat", lambda *_, device, **__: device)
    assert selected.load() == torch.device("cuda", 1)


def test_qwen4_spark_profile(fake_gpu, monkeypatch, tmp_path):
    fake_gpu((12, 1))
    monkeypatch.setattr(
        driver, "model_config", lambda *a, **kw: pytest.fail("unexpected Hub lookup")
    )
    vocab = tmp_path / "ids.json"
    vocab.write_text("[1, 2]")
    selected = profile("qwen4", draft_vocab=vocab)
    assert selected.settings.draft_token_ids == (1, 2)
    assert selected.settings.backend == "megakernel-spec"
    assert selected.checkpoint == "Qwen/Qwen4-35B-A3B-FP8"
    assert selected.settings.sampling == driver.Sampling(0.65, 4, 0.75)
    config, _ = cli.pi_config(selected, 9876)
    provider = config["providers"]["qwen4"]
    assert provider["models"][0]["contextWindow"] == selected.settings.max_len == 32768

    def load(family, checkpoint, settings, *, device, revision):
        assert checkpoint == selected.checkpoint
        assert revision == "96ea0a8503cae69ab63ba4710bce595e50d2998e"
        assert os.environ["CUTE_DSL_ARCH"] == "sm_121a"

    monkeypatch.setattr(driver, "load_chat", load)
    selected.load()


@pytest.mark.parametrize("capability", [(10, 0), (12, 1)], ids=["gb200", "gb10"])
def test_qwen4_profile_is_greedy_for_missing_policy_or_explicit_zero(
    fake_gpu, monkeypatch, capability
):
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
    config, _ = cli.pi_config(selected, 9876)
    provider = config["providers"]["inkling"]
    assert provider["baseUrl"] == "http://127.0.0.1:9876/v1"
    model = provider["models"][0]
    assert model["maxTokens"] <= model["contextWindow"] == settings.max_len


@pytest.mark.parametrize(
    "args, options, model, thinking, wire_effort, context",
    [
        ([], ["--no-tools"], "inkling/inkling-2-mini", "high", "high", 131072),
        (["--model", "glimmer"], [], "glimmer/muse-glimmer-30b", "high", "high", 131072),
        (
            ["--reasoning-effort", "0.25"],
            ["--max-len", "4096", "--no-tools"],
            "inkling/inkling-2-mini",
            "high",
            "0.25",
            4096,
        ),
        (["--model", "qwen4"], ["--no-tools"], "qwen4/qwen4-35b-a3b", "high", "high", 131072),
        (
            ["--model", "qwen4"],
            ["--no-thinking", "--no-tools"],
            "qwen4/qwen4-35b-a3b",
            "off",
            "off",
            131072,
        ),
        (
            ["--model", "qwen4"],
            ["--thinking", "--no-tools"],
            "qwen4/qwen4-35b-a3b",
            "high",
            "high",
            131072,
        ),
    ],
)
def test_pi_serves_only_its_own_endpoint(
    tmp_path,
    monkeypatch,
    sm100_host,
    args,
    options,
    model,
    thinking,
    wire_effort,
    context,
):
    # Exercise the real client launch, request and teardown without loading weights.
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"connected")

    def endpoint(selected, port):
        assert port == 0 and selected.settings.max_len == context
        assert selected.settings.sampling == (
            driver.Sampling(0.65, 4, 0.75)
            if selected.provider == "qwen4"
            else driver.Sampling(1.0)
        )
        return HTTPServer(("127.0.0.1", port), Handler)

    binary = tmp_path / "pi"
    shebang = "#!/usr/bin/env python3"
    if args:  # Exercise PI_NODE for an npm-style launcher without requiring Node in CI.
        shebang = "#!/usr/bin/env node"
        node = tmp_path / "node-22"
        node.write_text('#!/bin/sh\n[ "$1" = -e ] && exit 0\nexec python3 "$@"\n')
        node.chmod(0o755)
        monkeypatch.setenv("PI_NODE", str(node))
    pi_home = tmp_path / "pi-home"
    user_agent_dir = pi_home / "agent"
    user_agent_dir.mkdir(parents=True)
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
args = sys.argv
# Pi releases predating --agent-dir still honor the config directory environment variable.
assert "--agent-dir" not in args
for disabled in (
    "--no-extensions",
    "--no-skills",
    "--no-context-files",
    "--no-themes",
    "--no-prompt-templates",
):
    assert disabled not in args, f"unexpected {disabled}"
agent_dir = Path(os.environ["PI_CODING_AGENT_DIR"])
cfg = agent_dir / "models.json"
providers = json.loads(cfg.read_text())["providers"]
provider, = providers.values()
url = provider["baseUrl"]
# Print mode answers once; "--" keeps a prompt that starts with "-" from parsing as a flag.
assert args[-4:] == ["--no-session", "--print", "--", "Hi"]
assert Path(args[args.index("-e") + 1]).name == "tok_s.ts"
assert Path(args[args.index("-e") + 1]).is_file()
# Parent-relative paths resolve against the user agent dir's parent, not /tmp.
assert (agent_dir / ".." / "shared.ts").resolve().read_text() == "// parent-relative extension"
assert not (agent_dir / "settings.json.lock").exists()
assert not (agent_dir / "settings.json").is_symlink()
settings = json.loads((agent_dir / "settings.json").read_text())
assert settings["theme"] == "herdr"
assert "enabledModels" not in settings and "codemode" not in settings
assert "defaultTools" not in settings  # stripping +codemode must not leave []
(agent_dir / "settings.json").write_text('{"mutated": true}')
assert (agent_dir / "extensions" / "custom.ts").read_text() == "// user extension"
with urlopen(url, timeout=5) as response:
    assert response.read() == b"connected"
Path("client.json").write_text(json.dumps({"config": str(cfg), "url": url,
    "model": args[args.index("--model")+1], "thinking": args[args.index("--thinking")+1],
    "providers": providers, "no_tools": "--no-tools" in args, "settings": settings}))
"""
    )
    binary.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(user_agent_dir))
    monkeypatch.setattr(cli, "endpoint", endpoint)
    result = CliRunner().invoke(cli.app, [*args, "pi", *options, "Hi"])
    assert result.exit_code == 0, result.output
    # User's own files stay untouched while the overlay exposed only our ephemeral server.
    assert json.loads((user_agent_dir / "models.json").read_text()) == {
        "providers": {"stale": {"baseUrl": "http://stale"}}
    }
    assert json.loads((user_agent_dir / "settings.json").read_text()) == original_settings
    client = json.loads(Path("client.json").read_text())
    assert client["no_tools"] == ("--no-tools" in options)
    assert client["model"] == model and client["thinking"] == thinking
    provider, model_id = model.split("/")
    (entry,) = client["providers"][provider]["models"]
    assert entry["id"] == model_id and entry["contextWindow"] == context
    assert entry["thinkingLevelMap"][thinking] == wire_effort
    if provider == "qwen4":
        efforts = {EFFORTS.get(e, e) for e in entry["thinkingLevelMap"].values()}
        assert efforts == {"off", "low", "high", "xhigh"}
    assert not Path(client["config"]).exists()
    assert (tmp_path / "mega-decode").stat().st_mode & 0o077 == 0
    assert client["url"].startswith("http://127.0.0.1:")
    compaction = client["settings"]["compaction"]
    assert compaction["reserveTokens"] == context // 4
    assert compaction["keepRecentTokens"] == min(20000, context // 4)
    override = compaction["modelOverrides"]["inkling/inkling-2-mini"]
    assert override["reserveTokens"] == context // 4
    assert override["keepRecentTokens"] == context // 4


def test_pi_overlay_handles_small_context_missing_source_codemode_and_unwritable_parent(
    tmp_path, monkeypatch, sm100_host
):
    # Small context without user settings synthesizes safe compaction below Pi defaults.
    overlay_small = tmp_path / "overlay-small"
    overlay_small.mkdir()
    cli.stage_pi_agent_dir(tmp_path / "missing", overlay_small, {"providers": {}}, context=4096)
    small = json.loads((overlay_small / "settings.json").read_text())
    assert small["compaction"] == {"reserveTokens": 1024, "keepRecentTokens": 1024}

    # Large context without user settings needs no synthetic settings.json.
    overlay_large = tmp_path / "overlay-large"
    overlay_large.mkdir()
    cli.stage_pi_agent_dir(tmp_path / "missing", overlay_large, {"providers": {}}, context=131072)
    assert not (overlay_large / "settings.json").exists()

    # Unwritable parent fails closed instead of falling back to /tmp.
    locked = tmp_path / "locked"
    locked_agent = locked / "agent"
    locked_agent.mkdir(parents=True)
    with monkeypatch.context() as mp:
        mp.setattr(cli.os, "access", lambda p, m: p != locked)
        with pytest.raises(typer.BadParameter, match="not writable"):
            cli.pi_overlay_parent(locked_agent)

    # Symlinked agent directory preserves its lexical parent, not the symlink target's parent.
    real_target = tmp_path / "dotfiles-pi" / "agent"
    real_target.mkdir(parents=True)
    logical_home = tmp_path / "logical-pi"
    logical_home.mkdir()
    linked_agent = logical_home / "agent"
    linked_agent.symlink_to(real_target)
    with monkeypatch.context() as mp:
        mp.setenv("PI_CODING_AGENT_DIR", str(linked_agent))
        source = cli.pi_agent_source()
        assert source == linked_agent and cli.pi_overlay_parent(source) == logical_home

    # Explicit empty defaultTools, allowlists, and UTF-8 BOM settings preserve Pi semantics.
    for raw_tools, expected in [
        ([], []),
        (["+codemode"], None),
        (["+codemode", "+tool_search"], ["+tool_search"]),
        (["read", "codemode"], ["read"]),
        (["codemode", "+grep"], []),
    ]:
        case_src = tmp_path / f"case-{len(expected or ())}-{raw_tools}"
        case_src.mkdir()
        (case_src / "settings.json").write_text(
            json.dumps({"defaultTools": raw_tools}), encoding="utf-8-sig"
        )
        case_out = tmp_path / f"out-{case_src.name}"
        case_out.mkdir()
        cli.stage_pi_agent_dir(case_src, case_out, {"providers": {}}, context=131072)
        adapted = json.loads((case_out / "settings.json").read_text())
        assert adapted.get("defaultTools") == expected

    # --codemode through the CLI launcher preserves codemode settings.
    pi_home = tmp_path / "codemode-home"
    source = pi_home / "agent"
    source.mkdir(parents=True)
    (source / "settings.json").write_text(
        json.dumps({"defaultTools": ["+codemode"], "codemode": {"mode": "only"}})
    )
    seen = {}

    @contextmanager
    def fake_endpoint(*_args):
        yield SimpleNamespace(server_port=12345, timeout=0)

    @contextmanager
    def fake_popen(_args, *, env):
        seen["settings"] = json.loads(
            (Path(env["PI_CODING_AGENT_DIR"]) / "settings.json").read_text()
        )
        yield SimpleNamespace(poll=lambda: 0, returncode=0, terminate=lambda: None)

    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(source))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "endpoint", fake_endpoint)
    monkeypatch.setattr(cli, "pi_command", lambda: ["unused-pi"])
    monkeypatch.setattr(cli.subprocess, "Popen", fake_popen)
    result = CliRunner().invoke(cli.app, ["pi", "--codemode", "Hi"])
    assert result.exit_code == 0, result.output
    assert seen["settings"]["defaultTools"] == ["+codemode"]
    assert seen["settings"]["codemode"] == {"mode": "only"}


@pytest.mark.parametrize("pick", ["requested", "free"])
def test_serve_listens_on_the_port_it_reports(monkeypatch, pick):
    """``--port 0`` must report the port it bound, in the line ``tools.verify real`` reads to
    connect."""
    from http.server import BaseHTTPRequestHandler

    from mega_decode.runtime import Profile

    bound = []
    monkeypatch.setattr(Profile, "handler", lambda self: BaseHTTPRequestHandler)
    monkeypatch.setattr(
        cli.HTTPServer, "serve_forever", lambda self: bound.append(self.server_port)
    )
    port = 0
    if pick == "requested":
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
    result = CliRunner().invoke(cli.app, ["serve", "--port", str(port)])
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
        (["serve"], ("serve", 8765)),
        (["generate", "Hi", "--max-tokens", "0"], "--max-tokens"),
        (["chat", "--max-tokens", "0"], "--max-tokens"),
        (["serve", "--port", "65536"], "--port"),
    ],
)
def test_command_defaults_and_bounds(monkeypatch, args, called):
    from mega_decode.runtime import Profile

    calls = []
    monkeypatch.setattr(Profile, "generate", lambda self, *args: calls.append(("generate", *args)))
    monkeypatch.setattr(Profile, "chat", lambda self, *args: calls.append(("chat", *args)))
    monkeypatch.setattr(cli, "endpoint", lambda selected, port: calls.append(("serve", port)))
    result = CliRunner().invoke(cli.app, args)
    if isinstance(called, str):
        assert result.exit_code == 2 and called in result.output and not calls, result.output
    else:
        assert calls == [called], (result.output, result.exception)


@pytest.fixture
def launch(tmp_path, monkeypatch, sm100_host):
    """Invoke the CLI up to the point where it would load real weights."""

    class ReachedLoad(Exception):
        pass

    def load(family, checkpoint, options, **_):
        raise ReachedLoad(family, checkpoint, options)

    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "isolated-launch-pi"))
    monkeypatch.setattr(driver, "load_chat", load)
    monkeypatch.setattr(cli, "pi_command", lambda: ["pi"])

    def invoke(args):
        result = CliRunner().invoke(cli.app, args)
        assert isinstance(result.exception, ReachedLoad), (result.output, result.exception)
        return result.exception.args

    return invoke


@pytest.mark.parametrize("command", [["generate", "Hi"], ["chat"], ["serve"], ["pi", "Hi"]])
def test_qwen4_precision_reaches_every_command(launch, command):
    family, checkpoint, options = launch(["--model", "qwen4", "--precision", "bf16", *command])
    assert family is qwen4_chat and checkpoint == "Qwen/Qwen4-35B-A3B"
    assert options.sampling == driver.Sampling(0.8, 9, 0.9)


@pytest.mark.parametrize("command", [["generate", "Hi"], ["serve"], ["pi"]])
def test_inkling_launches_with_sampled_speculation_and_parallel_prefill(launch, command):
    family, checkpoint, options = launch(["--temperature", "0.7", *command])
    assert family is chat and checkpoint == ref.MODEL
    assert options.sampling == driver.Sampling(0.7)
    assert options.parallel_prefill and options.verify_tokens == 4


@pytest.mark.parametrize("command", [["generate", "Hi"], ["chat"], ["serve"], ["pi", "Hi"]])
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
    config, selected = cli.pi_config(profile("inkling", reasoning_effort=effort), 8765)
    levels = config["providers"]["inkling"]["models"][0]["thinkingLevelMap"]
    assert selected == level and levels["high"] == "high"
    assert chat.parse_effort(levels[level]) == chat.parse_effort(effort)


@pytest.mark.parametrize("command", [["generate", "Hi"], ["chat"], ["serve"], ["pi"]])
def test_glimmer_launch(launch, command):
    family, checkpoint, options = launch(["--model", "glimmer", *command])
    assert family.__name__ == "mega_decode.glimmer.chat"
    assert checkpoint == "meta-models/Muse-Glimmer-30B"
    assert options.backend == "megakernel-spec" and options.verify_tokens == 16
    assert options.max_len == 131072 and options.sampling == driver.Sampling(1.0)
    assert options.reasoning_effort == "high"


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh"])
def test_glimmer_pi_named_effort(sm100_host, effort):
    _, level = cli.pi_config(profile("glimmer", reasoning_effort=effort), 8765)
    assert level == effort


def test_glimmer_local_target_only(launch, tmp_path):
    (tmp_path / "config.json").write_text("{}")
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
            "1024",
        ]
    )
    assert checkpoint == str(tmp_path)
    assert options.backend == "megakernel" and options.verify_tokens is None
    assert options.max_len == 1024 and options.sampling == driver.Sampling()
    assert options.reasoning_effort == "medium"


def test_target_only_inkling_disables_drafter_and_can_override_loops(launch):
    _, _, options = launch(
        ["--backend", "megakernel", "--loops", "2", "--adapter", "", "generate", "Hi"]
    )
    assert options.backend == "megakernel" and options.verify_tokens is None
    assert options.loops == 2 and options.adapter is None


@pytest.mark.parametrize("command", [["generate", "Hi"], ["chat"], ["serve"], ["pi", "Hi"]])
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
        (["--model", "glimmer", "serve", "--max-len", "131136"], "up to 131072"),
        (["--model", "glimmer", "--backend", "spark", "chat"], "qwen4"),
        (["--model", "glimmer", "--loops", "2", "chat"], "--model inkling"),
        (["--model", "glimmer", "--reasoning-effort", "max", "chat"], "xhigh"),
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
        cli, "pi_command", lambda: pytest.fail("looked for Pi before checking width")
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
        args += ["--draft-vocab", str(vocab), "--temperature", "0"]
    elif backend == "megakernel":
        args += ["--temperature", "0.7"]

    expected = {
        None: driver.Sampling(0.65, 4, 0.75),
        "megakernel-spec": driver.Sampling(),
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


@pytest.mark.parametrize("command", ["generate", "chat", "serve", "pi"])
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

    # Keep profile/loading and HTTP routing real, with scripted GPU output and no socket
    # or Pi process. Request sampling fields deliberately disagree.
    @contextmanager
    def endpoint(selected, port):
        handler = selected.handler()
        chunks = []

        def request():
            post(
                handler,
                chunks.append,
                max_tokens=1,
                temperature=0.25,
                top_k=1,
                top_p=0.1,
                tools=[{"type": "function", "function": {"name": "lookup"}}],
            )
            assert b"data: [DONE]" in b"".join(chunks)

        if command == "pi":
            request()
        yield SimpleNamespace(server_port=12345, serve_forever=request)

    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "isolated-pi-agent"))
    monkeypatch.setattr(cli, "endpoint", endpoint)
    monkeypatch.setattr(cli, "pi_command", lambda: ["unused-pi"])
    monkeypatch.setattr(
        cli.subprocess,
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
        command,
    ]
    if command in {"generate", "pi"}:
        args.append("Hi")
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

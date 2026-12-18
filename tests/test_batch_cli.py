from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from typer.testing import CliRunner

from mega_decode import cli, runtime
from mega_decode.glimmer import batch as glimmer_batch
from mega_decode.inkling import batch as inkling_batch
from mega_decode.megakernel import chat as driver
from mega_decode.qwen4 import batch as qwen4_batch


@pytest.fixture
def cache(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1024, 2048))

    class Cache(SimpleNamespace):
        max_len = 512

    return Cache(
        k=torch.empty(40, dtype=torch.uint8),
        v=torch.empty(40, dtype=torch.uint8),
        conv_k=torch.empty(0),
        conv_v=torch.empty(0),
        conv_attn=torch.empty(0),
        conv_mlp=torch.empty(0),
    )


@pytest.mark.parametrize(
    "args, error",
    [
        (["serve", "--batch-size", "0"], "positive integer"),
        (["serve", "--batch-size", "9"], "at most 8"),
        (["--model", "qwen4", "serve", "--batch-size", "5"], "2 .. 4"),
        (
            [
                "--model",
                "qwen4",
                "--backend",
                "megakernel-spec",
                "serve",
                "--batch-size",
                "3",
                "--verify-tokens",
                "3",
            ],
            "--verify-tokens 2",
        ),
        (
            ["--model", "qwen4", "--backend", "spark", "serve", "--batch-size", "4"],
            "--backend megakernel",
        ),
        (["serve", "--batch-size", "2", "--sessions", "2"], "--sessions"),
        (["pi", "--batch-size", "4", "--paged-kv"], "--paged-kv"),
    ],
)
def test_invalid_batch_options_do_not_load(monkeypatch, tmp_path, args, error):
    monkeypatch.setattr(driver, "load_chat", lambda *a, **kw: pytest.fail("loaded weights"))
    monkeypatch.setattr(cli, "pi_command", lambda: ["unused-pi"])
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "agent"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 2 and error in result.output, (result.output, result.exception)


@pytest.mark.parametrize(
    "model, family, command, width, options",
    [
        ("inkling", inkling_batch, "serve", 2, []),
        ("qwen4", qwen4_batch, "pi", 3, []),
        ("glimmer", glimmer_batch, "serve", 4, ["--backend", "megakernel"]),
    ],
)
def test_batch_launch(
    monkeypatch, fake_gpu, cache, tmp_path, model, family, command, width, options
):
    fake_gpu((10, 0))
    weights = object()
    loaded = SimpleNamespace(stops={42}, tokenizer=None, cache=cache)
    if model == "qwen4":
        loaded.backend = SimpleNamespace(weights=weights, cache=cache)
    else:
        loaded.weights = weights
    chat = SimpleNamespace(model=loaded)
    load = Mock(return_value=chat)
    batch, scheduler = Mock(), Mock()
    handler = Mock(return_value=BaseHTTPRequestHandler)
    monkeypatch.setattr(driver, "load_chat", load)
    monkeypatch.setattr(family, "DecodeBatch", batch)
    monkeypatch.setattr(runtime, "Scheduler", scheduler)
    monkeypatch.setattr(cli, "make_handler", handler)

    bound = []
    monkeypatch.setattr(HTTPServer, "serve_forever", lambda server: bound.append(server))
    monkeypatch.setattr(HTTPServer, "handle_request", lambda server: bound.append(server))
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "agent"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "pi_command", lambda: ["unused-pi"])
    client = SimpleNamespace(poll=lambda: 0 if bound else None, returncode=0)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: nullcontext(client))
    args = ["--model", model, *options, "--temperature", "0.7", "--top-k", "7", "--top-p", "0.9"]
    args += [command, "--batch-size", str(width), "--max-len", "1024"]
    args += ["--port", "0"] if command == "serve" else ["Hi"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    (httpd,) = bound
    assert isinstance(httpd, ThreadingHTTPServer)
    assert load.call_args.args[2].backend == "megakernel"
    sampling = driver.Sampling(0.7, 7, 0.9)
    batch.assert_called_once_with(weights, width, 1024, sampling=sampling)
    scheduler.assert_called_once_with(batch.return_value, loaded.stops, sampling)
    assert handler.call_args.args[0].chat is chat
    assert handler.call_args.kwargs["scheduler"] is scheduler.return_value
    scheduler.return_value.close.assert_called_once_with()


@pytest.mark.parametrize("model", ["qwen4", "inkling", "glimmer"])
def test_paired_batch_reuses_the_loaded_draft(monkeypatch, fake_gpu, cache, model):
    fake_gpu((12, 1))
    monkeypatch.setattr(
        runtime, "available_hardware", lambda device: SimpleNamespace(gb10=True, sms=48)
    )
    draft = SimpleNamespace(cache=cache, context=SimpleNamespace(cache=cache))
    weights = object()
    backend = SimpleNamespace(weights=weights, cache=cache, drafter=draft)
    loaded = SimpleNamespace(
        stops={42}, tokenizer=None, cache=cache, backend=backend, weights=weights
    )
    chat = SimpleNamespace(model=loaded)
    batch = Mock()
    monkeypatch.setattr(driver, "load_chat", Mock(return_value=chat))
    monkeypatch.setattr(runtime, "batch_driver", lambda _: batch)
    monkeypatch.setattr(runtime, "Scheduler", Mock())
    selected = runtime.profile(model, backend="megakernel-spec", batch_size=2, max_len=1024)
    assert selected.settings.verify_tokens == 2
    selected.batch_server()
    batch.assert_called_once_with(
        weights,
        2,
        1024,
        sampling=selected.settings.sampling,
        draft=loaded.backend.drafter,
        **({"prompt": loaded.backend} if model == "inkling" else {}),
    )


@pytest.mark.parametrize("model, width", [("glimmer", 4), ("inkling", 2)])
def test_auto_uses_draft_with_resident_grid_and_memory_budget(
    monkeypatch, fake_gpu, cache, model, width
):
    fake_gpu((12, 1))
    monkeypatch.setattr(
        runtime, "available_hardware", lambda _: SimpleNamespace(sms=48, gb10=True)
    )
    draft = SimpleNamespace(
        cache=cache, model=SimpleNamespace(config=SimpleNamespace(block_size=16))
    )
    backend = SimpleNamespace(drafter=draft)
    loaded = SimpleNamespace(
        stops=set(), tokenizer=None, cache=cache, weights=object(), backend=backend
    )
    factory = Mock()
    monkeypatch.setattr(driver, "load_chat", Mock(return_value=SimpleNamespace(model=loaded)))
    monkeypatch.setattr(runtime, "batch_driver", lambda _: factory)
    monkeypatch.setattr(runtime, "Scheduler", lambda build, *a, **kw: build)
    _, build = runtime.profile(model).batch_server()
    build(510)
    assert factory.call_args.args[1] == width
    assert factory.call_args.kwargs["draft"] is draft
    if model == "inkling":
        assert factory.call_args.kwargs["verify_tokens"] == 4
        assert factory.call_args.kwargs["wider"] is factory.return_value
        wide, pair = factory.call_args_list
        assert wide.args[1] == 4 and pair.args[1] == 2
        assert wide.kwargs["verify_tokens"] == 2 and wide.kwargs["draft"] is draft


@pytest.mark.parametrize("width", [2, 3, 4, 5])
def test_auto_respects_post_load_budget_before_allocating(monkeypatch, fake_gpu, cache, width):
    fake_gpu((12, 1))
    loaded = SimpleNamespace(
        stops=set(),
        tokenizer=None,
        cache=cache,
        weights=object(),
        backend=SimpleNamespace(drafter=SimpleNamespace(cache=cache)),
    )
    factory = Mock()
    monkeypatch.setattr(driver, "load_chat", Mock(return_value=SimpleNamespace(model=loaded)))
    monkeypatch.setattr(runtime, "batch_driver", lambda _: factory)
    monkeypatch.setattr(runtime, "Scheduler", lambda build, *a, **kw: build)
    _, build = runtime.profile("inkling").batch_server()
    assert not factory.called
    # The free memory measurement belongs at overlap, not at startup.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (width * 107, 2048))
    build(512)
    assert factory.call_args_list[0].args[1] == min(4, width)
    assert "draft" not in factory.call_args.kwargs


@pytest.mark.parametrize("budget, draft_slots", [(294, 2), (360, 4)])
@pytest.mark.parametrize("needed, steps", [(254, 4), (255, 2), (256, 2)])
def test_inkling_width_before_drafts_and_verify_tail(
    monkeypatch, fake_gpu, cache, budget, draft_slots, needed, steps
):
    """Four 256-token targets fit. At 294 bytes, only three histories could fit with drafts."""
    fake_gpu((12, 1))
    draft = SimpleNamespace(cache=cache)
    loaded = SimpleNamespace(
        stops=set(),
        tokenizer=None,
        cache=cache,
        weights=object(),
        backend=SimpleNamespace(drafter=draft),
    )
    factory = Mock()
    monkeypatch.setattr(driver, "load_chat", Mock(return_value=SimpleNamespace(model=loaded)))
    monkeypatch.setattr(runtime, "batch_driver", lambda _: factory)
    monkeypatch.setattr(runtime, "Scheduler", lambda build, *a, **kw: build)
    _, build = runtime.profile("inkling").batch_server()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (budget * 4 // 3, 2048))
    build(needed)
    calls = factory.call_args_list
    assert calls[0].args[1:] == (4, 256)
    assert [c.args[1] for c in calls if c.kwargs.get("draft") is draft] == (
        [4, 2] if draft_slots == 4 else [2]
    )
    assert calls[-1].kwargs["verify_tokens"] == steps


def test_inkling_tight_budget_fits_whole_blocks_without_shortening_requests():
    block = runtime.inkling_chat.BLOCK
    lengths = 8 * block
    kv = torch.empty(1, 1, lengths, 1, device="meta", dtype=torch.uint8)
    ring = torch.empty(block, device="meta", dtype=torch.uint8)
    empty = torch.empty(0, device="meta")
    cache = runtime.inkling_ref.InklingCache(kv, kv.clone(), ring, empty, empty, empty)
    # Each slot needs one block's worth of fixed ring space plus two per KV block.
    budget = 18 * block
    assert runtime.inkling_slots(cache, budget, block) == (4, block, 0)
    assert runtime.inkling_slots(cache, budget, 2 * block) == (3, 2 * block, 0)
    assert runtime.inkling_slots(cache, budget, 4 * block) == (2, 4 * block, 0)
    assert runtime.inkling_slots(cache, budget, 4 * block + 1) is None


@pytest.mark.parametrize("slots, speculative", [(4, []), (6, [2]), (8, [4, 2])])
def test_auto_qwen_fits_draft_histories(monkeypatch, fake_gpu, cache, slots, speculative):
    fake_gpu((12, 1))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (slots * 107, 2048))
    weights = object()
    draft = SimpleNamespace(context=SimpleNamespace(cache=cache))
    backend = SimpleNamespace(weights=weights, cache=cache, drafter=draft)
    loaded = SimpleNamespace(stops=set(), tokenizer=None, backend=backend)
    factory = Mock()
    monkeypatch.setattr(driver, "load_chat", Mock(return_value=SimpleNamespace(model=loaded)))
    monkeypatch.setattr(runtime, "batch_driver", lambda _: factory)
    monkeypatch.setattr(runtime, "Scheduler", lambda build, *a, **kw: build)
    _, build = runtime.profile("qwen4").batch_server()
    build(512)
    calls = factory.call_args_list
    assert calls[0].args[1] == 4
    assert [c.args[1] for c in calls if c.kwargs.get("draft") is draft] == speculative


def test_default_endpoint_stays_serial(monkeypatch):
    monkeypatch.setattr(runtime.Profile, "handler", lambda self, sessions: BaseHTTPRequestHandler)
    with cli.endpoint(runtime.profile("inkling"), 0) as httpd:
        assert type(httpd) is HTTPServer


def test_failed_bind_closes_scheduler(monkeypatch):
    scheduler = Mock()
    selected = SimpleNamespace(batch_size=2, batch_server=lambda: (object(), scheduler))
    monkeypatch.setattr(cli, "make_handler", lambda *a, **kw: BaseHTTPRequestHandler)
    with (
        HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as occupied,
        pytest.raises(OSError),
    ):
        cli.endpoint(selected, occupied.server_port)
    scheduler.close.assert_called_once_with()

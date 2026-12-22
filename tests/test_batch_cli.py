from contextlib import nullcontext
from socket import create_server
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref

import pytest
import torch
from typer.testing import CliRunner

from mega_decode import cli, runtime
from mega_decode.glimmer import batch as glimmer_batch
from mega_decode.inkling import batch as inkling_batch
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.dynamic import dynamic_kv
from mega_decode.qwen4 import batch as qwen4_batch


@pytest.fixture
def cache(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1024, 2048))

    class Cache(SimpleNamespace):
        max_len = 512
        kv_format = "bf16"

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
    handler = Mock()
    monkeypatch.setattr(driver, "load_chat", load)
    monkeypatch.setattr(family, "DecodeBatch", batch)
    monkeypatch.setattr(runtime, "Scheduler", scheduler)
    monkeypatch.setattr("mega_decode.megakernel.serve.make_app", handler)
    bound = []

    async def serve(httpd, sockets):
        bound.append((httpd.config.app, sockets[0].getsockname()))

    monkeypatch.setattr(cli.uvicorn.Server, "serve", serve)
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
    ((api, address),) = bound
    assert api is handler.return_value and address[0] == "127.0.0.1" and address[1]
    assert load.call_args.args[2].backend == "megakernel"
    sampling = driver.Sampling(0.7, 7, 0.9)
    glimmer = {"kv": "bf16"} if model == "glimmer" else {}
    batch.assert_called_once_with(weights, width, 1024, sampling=sampling, **glimmer)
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
        **({"kv": "bf16"} if model == "glimmer" else {}),
    )


@pytest.mark.parametrize("temperature", [None, 0.0])
@pytest.mark.parametrize("model", ["glimmer", "inkling"])
def test_auto_uses_draft_with_resident_grid_and_memory_budget(
    monkeypatch, fake_gpu, cache, capsys, model, temperature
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
    monkeypatch.setattr(runtime, "Scheduler", Mock())
    runtime.profile(model, temperature=temperature).batch_server()
    assert [call.args[1] for call in factory.call_args_list] == [4, 3, 2]
    assert all(call.kwargs["draft"] is draft for call in factory.call_args_list)
    assert "Concurrent decode: drafts for 2, 3, 4 agents\n" in capsys.readouterr().err
    if model == "inkling":
        assert factory.call_args.kwargs["verify_tokens"] == 4
        assert factory.call_args.kwargs["wider"] is factory.return_value
        wide, triple, _ = factory.call_args_list
        assert triple.kwargs["verify_tokens"] == 2
        assert wide.kwargs["verify_tokens"] == 2 and wide.kwargs["draft"] is draft


@pytest.mark.parametrize("budget", [160, 240, 294, 320, 400])
def test_auto_respects_post_load_budget_before_allocating(
    monkeypatch, fake_gpu, cache, capsys, budget
):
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
    monkeypatch.setattr(runtime, "Scheduler", Mock())
    # Size at startup, leaving a quarter free. Four shorter histories are preferred.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: ((budget * 4 + 2) // 3, 2048))
    runtime.profile("inkling").batch_server()
    assert factory.call_args_list[0].args[1] == 4
    assert 256 <= factory.call_args_list[0].args[2] <= 512
    if budget == 294:
        assert factory.call_args_list[0].kwargs["draft"] is None
        assert factory.call_args.kwargs["draft"] is loaded.backend.drafter
        report = "Concurrent decode: drafts for 2 agents; target-only for 3, 4 agents\n"
        assert report in capsys.readouterr().err


@pytest.mark.parametrize("budget, draft_slots", [(294, 2), (360, 4)])
def test_inkling_width_before_drafts(cache, budget, draft_slots):
    """Four 256-token targets fit. At 294 bytes, only three could fit with drafts."""
    assert runtime.inkling_slots(cache, budget, 256, cache) == (4, 256, draft_slots)


def test_shortened_draft_prices_its_own_page_padding():
    page = 8192
    length = 2 * page - runtime.inkling_chat.BLOCK

    def history(n):
        k = torch.empty((1, 1, n, 128), dtype=torch.bfloat16, device="meta")
        return SimpleNamespace(k=k, v=k.clone(), nbytes=2 * k.nbytes, max_len=n)

    pool = runtime.DynamicPool.__new__(runtime.DynamicPool)
    pool.size = 2**21
    token = runtime.current_pool.set(pool)
    try:
        # Four targets fit, but even two drafts would each need a second page per head.
        plan = runtime.inkling_slots(
            history(length), 6 * 2 * pool.size + pool.size, page, history(2 * page)
        )
    finally:
        runtime.current_pool.reset(token)
    assert plan[0] == 4 and plan[2] == 0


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


@pytest.mark.parametrize("packed", [False, True])
def test_auto_glimmer_draft_oom(monkeypatch, fake_gpu, cache, capsys, packed):
    fake_gpu((10, 3))
    backend = SimpleNamespace(drafter=SimpleNamespace(cache=cache))
    model = SimpleNamespace(
        stops=set(),
        tokenizer=None,
        cache=cache,
        weights=SimpleNamespace(packed=packed),
        backend=backend,
    )
    chat = SimpleNamespace(model=model)

    def capture(weights, width, length, *, draft, **kwargs):
        if draft is not None:
            raise torch.OutOfMemoryError
        return width

    factory = Mock(side_effect=capture)
    scheduler = Mock()
    monkeypatch.setattr(driver, "load_chat", Mock(return_value=chat))
    monkeypatch.setattr(runtime, "batch_driver", lambda _: factory)
    monkeypatch.setattr(runtime, "Scheduler", scheduler)
    runtime.profile("glimmer").batch_server()
    if not packed:
        assert [(c.args[1], c.kwargs["draft"]) for c in factory.call_args_list] == [
            (4, backend.drafter),
            (4, None),
            (3, None),
            (2, None),
        ]
        assert scheduler.call_args.args[0] == 2
        assert "Concurrent decode: target-only for 2, 3, 4 agents\n" in capsys.readouterr().err
        return
    assert factory.called and all(
        c.kwargs["draft"] is backend.drafter for c in factory.call_args_list
    )
    assert scheduler.call_args.args[0] is None and scheduler.call_args.kwargs["solo"] is chat
    assert "Not enough free memory" in capsys.readouterr().err


@pytest.mark.parametrize("paged", [False, True])
def test_speculative_capture_releases_allocations_before_retry(
    monkeypatch, fake_gpu, cache, capsys, paged
):
    fake_gpu((12, 1))
    draft = SimpleNamespace(context=SimpleNamespace(cache=cache))
    backend = SimpleNamespace(weights=object(), cache=cache, drafter=draft)
    loaded = SimpleNamespace(stops=set(), tokenizer=None, backend=backend)
    allocations = []
    monkeypatch.setattr(runtime.Qwen4.server, "session_tensors", Mock(return_value=()))

    def capture(weights, width, length, **kwargs):
        if paged:
            assert kwargs["draft"] is draft
        if kwargs["draft"] is draft and (not paged or width == 4):
            scratch = torch.empty(1)
            allocations.append(ref(scratch))
            raise torch.OutOfMemoryError
        assert allocations and allocations[-1]() is None
        return width

    scheduler = Mock()
    monkeypatch.setattr(driver, "load_chat", Mock(return_value=SimpleNamespace(model=loaded)))
    monkeypatch.setattr(runtime, "batch_driver", lambda _: capture)
    monkeypatch.setattr(runtime, "Scheduler", scheduler)
    selected = runtime.profile("qwen4")
    pool = Mock(spec=runtime.DynamicPool)
    monkeypatch.setattr("mega_decode.megakernel.dynamic.DynamicPool", lambda _: pool)
    with dynamic_kv(selected.device) if paged else nullcontext():
        selected.batch_server()
    assert scheduler.call_args.args[0] == (2 if paged else 3)
    # Without a pair graph, two agents decode on the 3-wide one. Past the widest graph,
    # requests queue.
    report = "drafts for 2, 3 agents" if paged else "target-only for 2, 3, 4 agents"
    assert f"Concurrent decode: {report}\n" in capsys.readouterr().err


def test_auto_capture_oom_leaves_solo_available(monkeypatch, fake_gpu, cache, capsys):
    fake_gpu((12, 1))
    backend = SimpleNamespace(weights=object(), cache=cache, drafter=None)
    loaded = SimpleNamespace(stops=set(), tokenizer=None, backend=backend)
    chat = SimpleNamespace(model=loaded)
    factory = Mock(side_effect=torch.OutOfMemoryError)
    scheduler = Mock()
    monkeypatch.setattr(driver, "load_chat", Mock(return_value=chat))
    monkeypatch.setattr(runtime, "batch_driver", lambda _: factory)
    monkeypatch.setattr(runtime, "Scheduler", scheduler)
    runtime.profile("qwen4", backend="megakernel").batch_server()
    assert "continuing serially" in capsys.readouterr().err
    assert scheduler.call_args.args[0] is None
    assert scheduler.call_args.kwargs["solo"] is chat


@pytest.mark.parametrize("budget,width,drafts", [(200, 2, 0), (410, 3, 3), (440, 4, 4)])
def test_paged_qwen_keeps_worker_histories_resumable(fake_gpu, monkeypatch, budget, width, drafts):
    fake_gpu((12, 1))
    pool = Mock(spec=runtime.DynamicPool)
    monkeypatch.setattr("mega_decode.megakernel.dynamic.DynamicPool", lambda _: pool)
    selected = runtime.profile("qwen4")
    with dynamic_kv(selected.device):
        plan = selected.auto_plan(SimpleNamespace(nbytes=100), SimpleNamespace(nbytes=10), budget)
    assert plan == (width, selected.settings.max_len, drafts)


@pytest.mark.parametrize("slots, speculative", [(4, []), (6, [2]), (8, [4, 3, 2])])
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
    monkeypatch.setattr(runtime, "Scheduler", Mock())
    runtime.profile("qwen4").batch_server()
    calls = factory.call_args_list
    assert calls[0].args[1] == 4
    assert [c.args[1] for c in calls if c.kwargs.get("draft") is draft] == speculative


@pytest.mark.parametrize(
    "width,paged,enabled",
    [
        (None, None, True),
        (None, False, False),
        (None, True, True),
        (2, None, False),
        (2, True, True),
    ],
)
def test_batch_paging_policy(monkeypatch, fake_gpu, width, paged, enabled):
    fake_gpu((12, 1))
    pool = object()
    monkeypatch.setattr("mega_decode.megakernel.dynamic.DynamicPool", lambda _: pool)
    selected = runtime.profile("qwen4", batch_size=width)
    scheduler = Mock()

    def capture(self):
        assert runtime.current_pool.get() is (pool if enabled else None)
        return object(), scheduler

    monkeypatch.setattr(runtime.Profile, "batch_server", capture)
    monkeypatch.setattr("mega_decode.megakernel.serve.make_app", Mock())
    with cli.endpoint(selected, 0, sessions=None, paged=paged):
        assert runtime.current_pool.get() is None
    scheduler.close.assert_called_once_with()


def test_default_endpoint_stays_serial(monkeypatch):
    selected = runtime.profile("inkling")
    server = Mock()
    monkeypatch.setattr(runtime.Profile, "load", Mock(return_value=server.chat))
    monkeypatch.setattr(type(selected), "server", Mock(return_value=server))
    make_app = Mock()
    monkeypatch.setattr("mega_decode.megakernel.serve.make_app", make_app)
    with cli.endpoint(selected, 0):
        make_app.assert_called_once_with(server, 1, scheduler=None)


def test_failed_bind_closes_scheduler():
    scheduler = Mock()
    selected = SimpleNamespace(batch_size=2, batch_server=lambda: (object(), scheduler))
    with (
        create_server(("127.0.0.1", 0)) as occupied,
        pytest.raises(OSError),
        cli.endpoint(selected, occupied.getsockname()[1]),
    ):
        pytest.fail("bound an occupied port")
    scheduler.close.assert_called_once_with()

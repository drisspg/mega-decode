import subprocess
from contextlib import nullcontext
from socket import create_server
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref

import pytest
import torch
from typer.testing import CliRunner

from mega_decode import batching, cli, pi, runtime
from mega_decode.glimmer import batch as glimmer_batch
from mega_decode.glimmer.vision import RESERVE
from mega_decode.inkling import batch as inkling_batch
from mega_decode.inkling.chat import BLOCK
from mega_decode.inkling.ref import InklingCache
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.dynamic import DynamicPool, dynamic_kv
from mega_decode.megakernel.paging import current_pool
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
    monkeypatch.setattr(pi, "pi_command", lambda: ["unused-pi"])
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
    weights = SimpleNamespace(packed=False, images=None)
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
    monkeypatch.setattr(pi, "pi_command", lambda: ["unused-pi"])
    client = SimpleNamespace(poll=lambda: 0 if bound else None, returncode=0)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: nullcontext(client))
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
    batch.assert_called_once_with(weights, width, 1024, sampling=sampling, draft=None, **glimmer)
    scheduler.assert_called_once_with(batch.return_value, loaded.stops, sampling, reserve=0)
    assert handler.call_args.args[0].chat is chat
    assert handler.call_args.kwargs["scheduler"] is scheduler.return_value
    scheduler.return_value.close.assert_called_once_with()


@pytest.fixture
def resident(monkeypatch, gpus, cache):
    """Keep the real profile and memory planner; stand in for loaded weights and graphs."""
    gpus({0: (12, 1)}, sms=48)
    batch, scheduler = Mock(), Mock()
    monkeypatch.setattr(runtime, "Scheduler", scheduler)

    def load(family, *, packed=False):
        weights = SimpleNamespace(packed=packed, images=None)
        if family == "qwen4":
            draft = SimpleNamespace(context=SimpleNamespace(cache=cache))
            backend = SimpleNamespace(weights=weights, cache=cache, drafter=draft)
            model = SimpleNamespace(stops=set(), tokenizer=None, backend=backend)
        else:
            draft = SimpleNamespace(cache=cache)
            model = SimpleNamespace(
                stops=set(),
                tokenizer=None,
                cache=cache,
                weights=weights,
                backend=SimpleNamespace(drafter=draft),
            )
        chat = SimpleNamespace(model=model)
        monkeypatch.setattr(driver, "load_chat", Mock(return_value=chat))
        monkeypatch.setattr(f"mega_decode.{family}.batch.DecodeBatch", batch)
        return chat, batch, scheduler

    return load


@pytest.mark.parametrize("model", ["qwen4", "inkling", "glimmer"])
def test_paired_batch_reuses_the_loaded_draft(resident, model):
    chat, batch, _ = resident(model)
    loaded = chat.model
    weights = loaded.backend.weights if model == "qwen4" else loaded.weights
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
    resident, capsys, model, temperature
):
    chat, factory, _ = resident(model)
    draft = chat.model.backend.drafter
    runtime.profile(model, temperature=temperature).batch_server()
    assert [call.args[1] for call in factory.call_args_list] == [4, 3, 2]
    assert all(call.kwargs["draft"] is draft for call in factory.call_args_list)
    assert "Concurrent decode: drafts for 2, 3, 4 agents\n" in capsys.readouterr().err
    if model == "inkling":
        assert [c.kwargs["verify_tokens"] for c in factory.call_args_list] == [2, 2, 4]
        assert factory.call_args.kwargs["wider"] is factory.return_value


@pytest.mark.parametrize("budget, drafts", [(160, []), (294, [2]), (360, [4, 3, 2])])
def test_auto_respects_post_load_budget_before_allocating(
    monkeypatch, resident, capsys, budget, drafts
):
    # Four short histories take priority. At 294, three pairs would also fit.
    chat, factory, _ = resident("inkling")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: ((budget * 4 + 2) // 3, 2048))
    runtime.profile("inkling").batch_server()
    calls = factory.call_args_list
    assert [c.args[1:] for c in calls] == [(4, 256), (3, 256), (2, 256)]
    assert [c.args[1] for c in calls if c.kwargs["draft"] is chat.model.backend.drafter] == drafts
    if drafts == [2]:
        assert "drafts for 2 agents; target-only for 3, 4 agents" in capsys.readouterr().err


def test_batch_slots_leave_room_for_the_first_image(monkeypatch, resident):
    """Automatic slots and saved histories are sized as if the tower were already loaded."""
    chat, _, scheduler = resident("glimmer")
    free = 20 << 30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, 2 * free))
    budgets = []
    monkeypatch.setattr(batching.Batches, "automatic", lambda self, n: budgets.append(n))
    images = SimpleNamespace(tower=None, reserve_bytes=RESERVE)
    for chat.model.weights.images in (None, images):
        runtime.profile("glimmer").batch_server()
    images.tower = object()
    runtime.profile("glimmer").batch_server()
    assert budgets == [free * 3 // 4, (free - RESERVE) * 3 // 4, free * 3 // 4]
    assert [c.kwargs["reserve"] for c in scheduler.call_args_list] == [0, RESERVE, 0]


def test_shortened_draft_prices_its_own_page_padding():
    page = 8192
    length = 2 * page - BLOCK

    def history(n):
        k = torch.empty((1, 1, n, 128), dtype=torch.bfloat16, device="meta")
        return SimpleNamespace(k=k, v=k.clone(), nbytes=2 * k.nbytes, max_len=n)

    pool = Mock(spec=DynamicPool, size=2**21, sliding=False)
    token = current_pool.set(pool)
    try:
        # Four targets fit, but even two drafts would each need a second page per head.
        plan = batching.inkling_slots(
            history(length), 6 * 2 * pool.size + pool.size, page, history(2 * page)
        )
    finally:
        current_pool.reset(token)
    assert plan[0] == 4 and plan[2] == 0


def test_inkling_tight_budget_fits_whole_blocks_without_shortening_requests():
    block = BLOCK
    lengths = 8 * block
    kv = torch.empty(1, 1, lengths, 1, device="meta", dtype=torch.uint8)
    ring = torch.empty(block, device="meta", dtype=torch.uint8)
    empty = torch.empty(0, device="meta")
    cache = InklingCache(kv, kv.clone(), ring, empty, empty, empty)
    # Each slot needs one block's worth of fixed ring space plus two per KV block.
    budget = 18 * block
    assert batching.inkling_slots(cache, budget, block) == (4, block, 0)
    assert batching.inkling_slots(cache, budget, 2 * block) == (3, 2 * block, 0)
    assert batching.inkling_slots(cache, budget, 4 * block) == (2, 4 * block, 0)
    assert batching.inkling_slots(cache, budget, 4 * block + 1) is None


@pytest.mark.parametrize("packed", [False, True])
def test_auto_glimmer_draft_oom(resident, fake_gpu, capsys, packed):
    fake_gpu((10, 3))
    chat, factory, scheduler = resident("glimmer", packed=packed)
    backend = chat.model.backend

    def capture(weights, width, length, *, draft, **kwargs):
        if draft is not None:
            raise torch.OutOfMemoryError
        return width

    factory.side_effect = capture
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
    monkeypatch, resident, capsys, paged
):
    chat, factory, scheduler = resident("qwen4")
    draft = chat.model.backend.drafter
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

    factory.side_effect = capture
    selected = runtime.profile("qwen4", auto_batch=True)
    pool = Mock(spec=DynamicPool)
    monkeypatch.setattr("mega_decode.megakernel.dynamic.DynamicPool", lambda _: pool)
    with dynamic_kv(selected.device) if paged else nullcontext():
        selected.batch_server()
    assert scheduler.call_args.args[0] == (2 if paged else 3)
    # Without a pair graph, two agents decode on the 3-wide one. Past the widest graph,
    # requests queue.
    report = "drafts for 2, 3 agents" if paged else "target-only for 2, 3, 4 agents"
    assert f"Concurrent decode: {report}\n" in capsys.readouterr().err


def test_auto_capture_oom_leaves_solo_available(resident, capsys):
    chat, factory, scheduler = resident("qwen4")
    factory.side_effect = torch.OutOfMemoryError
    runtime.profile("qwen4", backend="megakernel").batch_server()
    assert "continuing serially" in capsys.readouterr().err
    assert scheduler.call_args.args[0] is None
    assert scheduler.call_args.kwargs["solo"] is chat


@pytest.mark.parametrize("budget,width,drafts", [(200, 2, 0), (410, 3, 3), (440, 4, 4)])
def test_paged_qwen_keeps_worker_histories_resumable(monkeypatch, budget, width, drafts):
    pool = Mock(spec=DynamicPool)
    monkeypatch.setattr("mega_decode.megakernel.dynamic.DynamicPool", lambda _: pool)
    cache = SimpleNamespace(nbytes=100, max_len=32768)
    with dynamic_kv(torch.device("meta")):
        plan = batching.qwen_plan(cache, SimpleNamespace(nbytes=10), budget)
    assert plan == (width, cache.max_len, drafts)


@pytest.mark.parametrize("slots, speculative", [(4, []), (6, [2]), (8, [4, 3, 2])])
def test_auto_qwen_fits_draft_histories(monkeypatch, resident, slots, speculative):
    chat, factory, _ = resident("qwen4")
    draft = chat.model.backend.drafter
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (slots * 107, 2048))
    runtime.profile("qwen4", auto_batch=True).batch_server()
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
    selected = runtime.profile("qwen4", batch_size=width, auto_batch=width is None)
    scheduler = Mock()

    def capture(self):
        assert current_pool.get() is (pool if enabled else None)
        return object(), scheduler

    monkeypatch.setattr(runtime.Profile, "batch_server", capture)
    monkeypatch.setattr("mega_decode.megakernel.serve.make_app", Mock())
    with cli.endpoint(selected, 0, sessions=None, paged=paged):
        assert current_pool.get() is None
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

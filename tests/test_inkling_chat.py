"""Inkling chat options and history: the files, cache capacities and decoding modes a backend
takes, and a parsed reply re-rendering to the tokens the model generated."""

import json
import re
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import typer
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import TokenizersBackend

from mega_decode import cli, runtime
from mega_decode.inkling import chat, draft_bench, ref, serve
from mega_decode.inkling.chat import (
    SPEC_TOKENS,
    assistant_message,
    check_options,
    checkpoint_dir,
    parse_effort,
    reasoning_effort,
    reply_parts,
    verify_tokens,
)
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel import serve as http
from mega_decode.megakernel.chat import ChatOptions

from .test_megakernel_chat import epoch_buffers
from .test_megakernel_serve import ScriptedChat, listening, post, request, stream

MODEL, ADAPTER = ref.MODEL, ref.PI_ADAPTER
FIXTURE = Path(__file__).parents[1] / "examples" / "inkling_decode_gb200.json"


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            MODEL, revision=ref.REVISIONS[MODEL], local_files_only=True
        )
    except OSError:
        pytest.skip(f"{MODEL} tokenizer is not in the local Hugging Face cache")


def resident_model(monkeypatch, tmp_path, options, tokenizer=None, layers=()):
    """The chat model ``options`` load, on Inkling 2's configuration but no checkpoint: its
    caches on the meta device and its weights ``layers`` (none by default)."""
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", Mock(return_value=tokenizer or Mock())
    )

    @dataclass(frozen=True)
    class Weights:
        config: chat.ref.InklingConfig
        embed: torch.Tensor
        layers: tuple

    weights = Weights(chat.ref.InklingConfig(), torch.empty(0), tuple(layers))
    monkeypatch.setattr(chat, "load_inkling_weights", lambda _, *, device: weights)
    allocate = chat.InklingCache.empty
    monkeypatch.setattr(
        chat.InklingCache, "empty", lambda c, n, *, device: allocate(c, n, device="meta")
    )
    return chat.InklingChatModel(tmp_path, options, device=weights.embed.device)


def test_reply_parts_stream():
    text = "<|message_model|><|content_thinking|>hm<|end_message|><|message_model|><|content_text|>Par"
    assert reply_parts(text) == [("thinking", "hm", True), ("text", "Par", False)]


@pytest.mark.parametrize(
    "options, reasoning",
    [
        (ChatOptions("reference"), ""),
        (ChatOptions("reference", show_thinking=True), "[thinking]café"),
    ],
    ids=["hidden", "shown"],
)
def test_terminal_stream_preserves_unmarked_text_and_private_history(
    monkeypatch, tmp_path, options, reasoning
):
    tokenizer = Mock(decode=lambda ids, **_: bytes(ids).decode(errors="replace"))
    model = resident_model(monkeypatch, tmp_path, options, tokenizer)
    decode = model.reply_decoder()
    tokens, shown = [], ""
    for raw, expected in [
        ("<|é! ", "<|é! "),
        ("<|message_model|>Still here. ", "Still here. "),
        ("<|content_thinking|>café", reasoning),
        ("<|end_message|>", "[/thinking]\n" if reasoning else ""),
        ('<|message_model|>lookup<|content_invoke_tool_json|>{"args":{}}<|end_message|>', ""),
        (
            "<|message_model|>Yes: <|content_text|>World.<|end_message|> 2 < 3",
            "Yes: World. 2 < 3",
        ),
    ]:
        before = shown
        for byte in raw.encode():
            tokens.append(byte)
            shown += decode([byte], False)
            assert (before + expected).startswith(shown)
        assert shown == before + expected
    # At the token cap a possible control-token prefix is ordinary text after all.
    tail = list(b"<|content_")
    assert decode(tail, False) == ""
    assert decode([], True) == "<|content_"
    assert model.reply_text(tokens + tail) == shown + "<|content_"
    assert model.assistant_message(tokens + tail) == {
        "role": "assistant",
        "reasoning_content": "café",
        "content": "<|é! Still here. Yes: World. 2 < 3<|content_",
    }


def test_http_keeps_reasoning_and_structured_tool_calls():
    """The template's call streams its arguments as written, before its part closes; a call in
    another form is sent whole once closed, unparsed if it isn't JSON."""
    reply = (
        "<|content_thinking|>why\nnot<|end_message|><|content_text|>answer<|end_message|>"
        '<|message_model|>lookup<|content_invoke_tool_json|>{"name":"lookup","args":{"x":1,"q":"a b c"}}<|end_message|>'
        '<|message_model|>open<|content_invoke_tool_json|>{"args":{"path":"a"},"name":"read"}<|end_message|>'
        '<|message_model|>grep<|content_invoke_tool_json|>{"name": oops<|end_message|>'
    )
    # Like the checkpoint's tokenizer, keep each marker one special token; split the rest finer.
    pieces = re.findall(r"<\|\w+\|>|.", reply, flags=re.DOTALL)

    def decode(ids: list[int], skip_special_tokens: bool) -> str:
        shown = (pieces[i] for i in ids)
        return "".join(p for p in shown if not (skip_special_tokens and p.startswith("<|")))

    parser = serve.ReplyParser(SimpleNamespace(decode=decode))
    deltas = [delta for end in range(1, len(pieces) + 1) for delta in parser.deltas([*range(end)])]
    first_close = pieces.index("<|end_message|>", pieces.index("<|content_invoke_tool_json|>"))
    early = serve.ReplyParser(SimpleNamespace(decode=decode))
    opening = [
        call
        for end in range(first_close)
        for d in early.deltas([*range(end)])
        for call in d.get("tool_calls", [])
    ]
    assert opening[0]["function"]["name"] == "lookup"
    assert "".join(c["function"]["arguments"] for c in opening), "streams before the part closes"
    assert "".join(d.get("reasoning_content", "") for d in deltas) == "why\nnot"
    assert "".join(d.get("content", "") for d in deltas) == "answer"
    assert parser.message["reasoning_content"] == "why\nnot"
    assert parser.message["content"] == "answer"
    calls: dict[int, list[dict]] = {}  # a client assembles each call from its index's deltas
    for d in deltas:
        for call in d.get("tool_calls", []):
            calls.setdefault(call["index"], []).append(call)
    assert [parts[0]["function"]["name"] for parts in calls.values()] == ["lookup", "read", "grep"]
    assert {parts[0]["type"] for parts in calls.values()} == {"function"}
    assert len({parts[0]["id"] for parts in calls.values()}) == 3
    arguments = ["".join(c["function"]["arguments"] for c in parts) for parts in calls.values()]
    assert [json.loads(a) for a in arguments] == [
        {"x": 1, "q": "a b c"},
        {"path": "a"},
        {"_unparsed": '{"name": oops'},
    ]
    assert [c["function"]["arguments"] for c in parser.message["tool_calls"]] == arguments


def test_a_reply_cut_inside_a_character_ends_with_its_u_fffd():
    """A length cut can leave only a character's first bytes, which no later token completes:
    the U+FFFD they decode to ends the streamed text and the message."""
    pieces = [b"<|message_model|>", b"<|content_text|>", *(bytes([b]) for b in "café".encode())]

    def decode(ids: list[int], skip_special_tokens: bool) -> str:
        return b"".join(pieces[i] for i in ids).decode(errors="replace")

    parser = serve.ReplyParser(SimpleNamespace(decode=decode))
    cut = len(pieces) - 1  # é's last byte is past the token limit
    deltas = [d for end in range(1, cut + 1) for d in parser.deltas([*range(end)])]
    deltas += parser.finish()
    assert "".join(d["content"] for d in deltas) == "caf\ufffd" == parser.message["content"]


def test_server_prompts_with_the_requests_tools_and_streams_the_reply_as_written():
    """Over HTTP: the prompt has the developer turn as the system's and lists the request's
    tools, and each request streams its whole reply: the reasoning, the text (a split character
    only once whole, a trailing U+FFFD once its part closes) and the call, named by its body
    over its header."""
    byte = pre_tokenizers.ByteLevel(add_prefix_space=False)
    alphabet = {c: i for i, c in enumerate(sorted(byte.alphabet()))}
    bpe = Tokenizer(models.BPE(alphabet, []))
    bpe.pre_tokenizer, bpe.decoder = byte, decoders.ByteLevel()
    stop = "<|content_model_end_sampling|>"
    markers = ["thinking", "text", "invoke_tool_json"]
    bpe.add_special_tokens(
        ["<|message_model|>", "<|end_message|>", stop, *(f"<|content_{m}|>" for m in markers)]
    )
    # A byte at a time, but each marker one special token, as in the checkpoint's tokenizer.
    tiny = TokenizersBackend(
        tokenizer_object=bpe,
        chat_template=(
            "{{ messages[0].role }};{% for m in messages %}{{ m.reasoning_content or '' }}{% endfor %};"
            "{% for tool in tools or [] %}{{ tool.function.name }};{% endfor %}go"
        ),
    )
    reply = (
        "<|message_model|><|content_thinking|>why<|end_message|>"
        "<|message_model|><|content_text|>café\ufffd<|end_message|>"
        '<|message_model|>read<|content_invoke_tool_json|>{"name":"lookup","args":{"x":1}}'
        "<|end_message|>"
    )
    scripted = ScriptedChat(tiny.encode(reply, add_special_tokens=False))
    model = scripted.model
    model.tokenizer, model.cache, model.effort = tiny, Mock(), "high"
    model.stops = {tiny.convert_tokens_to_ids(stop)}
    tools = [{"type": "function", "function": {"name": name}} for name in ("lookup", "read")]
    messages = [
        {"role": "developer", "content": "Be brief"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello", "reasoning_content": "mull"},
        {"role": "user", "content": "Go"},
    ]
    replies = []
    with listening(serve.Server(scripted, driver.Sampling())) as port:
        for step in (1, len(scripted.tokens)):  # a token a callback, then all in one
            scripted.step = step
            replies.append(stream(port, messages, tools=tools))
    (start, prompt), *_ = model.prefills
    assert start == 0 and tiny.decode(prompt) == "system;mull;lookup;read;go"
    for chunks in replies:
        deltas = [c["choices"][0]["delta"] for c in chunks[:-2]]
        assert "".join(d.get("reasoning_content", "") for d in deltas) == "why"
        assert "".join(d.get("content", "") for d in deltas) == "café\ufffd"
        parts = [call for d in deltas for call in d.get("tool_calls", [])]  # streamed arguments
        assert {part["index"] for part in parts} == {0}
        assert parts[0]["function"]["name"] == "lookup"
        assert json.loads("".join(part["function"]["arguments"] for part in parts)) == {"x": 1}
        assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"


def test_parsed_reply_rerenders_to_its_tokens(tokenizer):
    user = [{"role": "user", "content": "Capital of France?"}]
    prompt = tokenizer.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    reply = (
        "<|message_model|><|content_thinking|>Simple question.<|end_message|>"
        "<|message_model|><|content_text|>Paris.<|end_message|>"
    )
    stop = "<|content_model_end_sampling|>"  # the stop token: sampled, never fed
    ids = tokenizer(prompt + reply, add_special_tokens=False).input_ids
    message = assistant_message(reply)
    assert message == {
        "role": "assistant",
        "content": "Paris.",
        "reasoning_content": "Simple question.",
    }
    history = tokenizer.apply_chat_template(user + [message], tokenize=False)
    rendered = tokenizer(history, add_special_tokens=False).input_ids
    assert rendered[: len(ids)] == ids
    assert history[len(prompt + reply) :].startswith(stop)


@pytest.mark.parametrize(
    ("given", "effort"), [(None, "low"), ("high", "high"), ("0.5", 0.5), ("0", 0.0)]
)
def test_reasoning_effort_accepts_levels_and_numbers(given, effort):
    assert reasoning_effort(ChatOptions("reference", reasoning_effort=given)) == effort


@pytest.mark.parametrize("given", ["", "nan", "1", "medium-ish"])
def test_reasoning_effort_rejects_other_values(given):
    with pytest.raises(typer.BadParameter):
        reasoning_effort(ChatOptions("reference", reasoning_effort=given))


@pytest.mark.parametrize("given", [True, False, 1.0, -0.1, "medium-ish"])
def test_request_reasoning_effort_rejects_other_values(given):
    with pytest.raises(ValueError, match="reasoning effort"):
        parse_effort(given)


def test_megakernel_backends_take_kv_block_capacities():
    check_options(ChatOptions("reference", max_len=1000))
    check_options(ChatOptions("megakernel", max_len=1024))
    for backend in ("megakernel-bf16", "megakernel-spec"):
        with pytest.raises(typer.BadParameter, match="multiple of 64"):
            check_options(ChatOptions(backend, max_len=1000))


@pytest.mark.parametrize(("backend", "drafter"), [("megakernel", False), ("spec-torch", True)])
def test_checkpoint_download_takes_the_backends_files(monkeypatch, tmp_path, backend, drafter):
    """A Hub download fetches the drafter with the target, in one snapshot at the revision of
    the GB200 fixtures, only for a speculative backend; a local directory is used as it is,
    without the Hub."""
    hub = pytest.importorskip("huggingface_hub")
    calls = []

    def snapshot_download(repo, revision, allow_patterns, tqdm_class=None):
        calls.append((repo, revision, allow_patterns))
        return str(tmp_path)

    monkeypatch.setattr(hub, "snapshot_download", snapshot_download)
    options = ChatOptions(backend)
    assert checkpoint_dir(MODEL, options=options) == tmp_path
    [(repo, revision, patterns)] = calls
    assert repo == MODEL and revision == json.loads(FIXTURE.read_text())["checkpoint_revision"]
    assert "model*.safetensors" in patterns
    assert ("mtp.safetensors" in patterns) == drafter
    assert checkpoint_dir(tmp_path, options=options) == tmp_path
    assert len(calls) == 1


def test_unpinned_repos_download_their_default_branch(monkeypatch):
    """Only our checkpoint and adapter have pins: a user's own repos download their default
    branch, since our revisions do not exist there."""
    hub = pytest.importorskip("huggingface_hub")
    requested = []

    def snapshot_download(repo, revision=None, allow_patterns=None, tqdm_class=None):
        requested.append((repo, revision))
        raise OSError("offline")

    monkeypatch.setattr(hub, "snapshot_download", snapshot_download)
    with pytest.raises(OSError, match="offline"):
        checkpoint_dir("org/inkling-finetune", options=ChatOptions("megakernel"))
    with pytest.raises(OSError, match="offline"):
        chat.merge_lora(None, "org/inkling-lora")
    assert requested == [("org/inkling-finetune", None), ("org/inkling-lora", None)]


@pytest.mark.parametrize(
    "load",
    [
        lambda path, device: ref.load_inkling_weights(path, device=device),
        draft_bench.shared_target_tensors,  # the drafter benchmark's share of the target
    ],
    ids=["target", "shared"],
)
def test_weights_load_only_onto_an_indexed_gpu(monkeypatch, tmp_path, load):
    """The loaders open the GPU they are given and refuse an index-less one, which safetensors
    would read as GPU 0 whatever the current device."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    safetensors = pytest.importorskip("safetensors")
    (tmp_path / "config.json").write_text('{"text_config": {"unpadded_vocab_size": 1}}')
    (tmp_path / "model.safetensors").touch()
    monkeypatch.setattr(ref.InklingConfig, "from_hf", lambda *args, **kwargs: None)
    opened = []

    def safe_open(path, framework, device):
        opened.append(device)
        raise OSError("opened")

    monkeypatch.setattr(safetensors, "safe_open", safe_open)
    for device in ("cuda:2", torch.device("cuda", 1)):
        with pytest.raises(OSError, match="opened"):
            load(tmp_path, device)
    assert opened == ["cuda:2", "cuda:1"]
    for device in ("cuda", torch.device("cuda")):
        with pytest.raises(ValueError, match="indexed CUDA device"):
            load(tmp_path, device)
    assert len(opened) == 2


@pytest.mark.parametrize("size", [0, 1024], ids=["cached", "downloading"])
def test_adapter_download_progress(monkeypatch, capsys, size):
    from rich.console import Console
    from tqdm.std import tqdm

    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr("huggingface_hub.utils.are_progress_bars_disabled", lambda: False)
    monkeypatch.setattr(driver, "console", Console(force_terminal=True, width=120))

    def snapshot_download(repo, revision, allow_patterns, tqdm_class=tqdm):
        assert repo == ADAPTER and allow_patterns == ["adapter_*"]
        assert revision == ref.REVISIONS[ADAPTER]
        with (
            tqdm_class(desc="Downloading bytes", unit="B", total=0),
            tqdm_class(desc="Reconstructing", unit="B", total=0) as disk,
            tqdm_class(desc="Fetching 2 files", total=2),
        ):
            disk.total = size
            disk.refresh()
        raise OSError("snapshot unavailable")

    monkeypatch.setattr(hub, "snapshot_download", snapshot_download)
    with pytest.raises(OSError, match="snapshot unavailable"):
        chat.merge_lora(None, ADAPTER)
    out, err = capsys.readouterr()
    assert not err
    if size:
        assert "downloading" in out and ADAPTER in out
    else:
        assert not out


def test_merge_adapter_onto_resident_projection_weights(monkeypatch, tmp_path):
    from safetensors.torch import save_file

    (tmp_path / "adapter_config.json").write_text('{"r": 1, "lora_alpha": 2}')
    tensors = {}
    layer = SimpleNamespace()
    a, b = torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0], [4.0]])
    for name in "qkvo":
        prefix = f"language_model.layers.0.self_attn.{name}_proj.linear"
        tensors[f"{prefix}.lora_A.weight"] = a.clone()
        tensors[f"{prefix}.lora_B.weight"] = b.clone()
        setattr(layer, f"w{name}", torch.ones(2, 2, dtype=torch.bfloat16))
    save_file(tensors, tmp_path / "adapter_model.safetensors")
    options = ChatOptions("reference", adapter=str(tmp_path))
    model = resident_model(monkeypatch, tmp_path, options, layers=[layer])
    (resident,) = model.backend.weights.layers
    for weights in vars(resident).values():
        torch.testing.assert_close(weights, torch.tensor([[7, 13], [9, 17]], dtype=torch.bfloat16))


@pytest.mark.parametrize(
    ("backend", "stored"),
    [("megakernel", True), ("megakernel-spec", True), ("megakernel-spec-bf16", False)],
)
def test_backends_load_the_experts_they_decode(monkeypatch, tmp_path, backend, stored):
    class Loaded(Exception):
        pass

    def loader(quantized):
        def load(checkpoint, *, device):
            raise Loaded(quantized)

        return load

    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", Mock())
    monkeypatch.setattr(chat.quant, "load_quantized_inkling_weights", loader(True))
    monkeypatch.setattr(chat, "load_inkling_weights", loader(False))
    with pytest.raises(Loaded) as loaded:
        chat.InklingChatModel(tmp_path, ChatOptions(backend), device=torch.device("meta"))
    assert loaded.value.args == (stored,)


def test_prompt_renders_every_turn(monkeypatch, tmp_path):
    tokenizer = Mock(
        apply_chat_template=lambda messages, **_: "".join(m["content"] for m in messages),
        side_effect=lambda text, **_: SimpleNamespace(input_ids=list(text)),
    )
    model = resident_model(monkeypatch, tmp_path, ChatOptions("reference"), tokenizer)
    turns = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ]
    assert model.prompt_ids(turns) == ["a", "b", "c"]


@pytest.mark.parametrize("backend", ["megakernel-spec", "spec-torch"])
def test_speculative_backends_allow_sampling(backend):
    check_options(ChatOptions(backend, sampling=driver.Sampling(1.0)))


def test_speculative_decode_hands_the_policy_to_its_step(monkeypatch, tmp_path):
    # Checks only that decode forwards the policy: the drafter, target and step are stand-ins.
    draft = SimpleNamespace(config=SimpleNamespace(target_visits=(), block_size=16))
    monkeypatch.setattr(chat, "load_dspark_weights", lambda *_: draft)
    monkeypatch.setattr(chat, "DSparkDrafter", Mock())
    monkeypatch.setattr(chat, "TorchTargetBlock", Mock())
    step = Mock()
    monkeypatch.setattr(driver, "SpecStep", lambda *_, **__: step)
    options = ChatOptions("spec-torch", sampling=driver.Sampling(0.7, 5, 0.9))
    model = resident_model(monkeypatch, tmp_path, options)
    token, pos, out = torch.zeros(1), torch.zeros(1), torch.zeros(1 + SPEC_TOKENS)
    model.backend.decode(token, pos, out, options.sampling)
    step.assert_called_once_with(token, pos, out, options.sampling)


@pytest.mark.parametrize(
    ("backend", "given", "k"),
    [("spec-torch", None, SPEC_TOKENS), ("spec-torch", 8, 8), ("megakernel-spec", 2, 2)],
)
def test_verify_tokens_pick_the_block(backend, given, k):
    options = ChatOptions(backend, verify_tokens=given)
    check_options(options)
    assert verify_tokens(options) == k


@pytest.mark.parametrize(
    ("backend", "given"),
    [("spec-torch", 1), ("spec-torch", 9), ("megakernel-spec", 5), ("megakernel", 4)],
)
def test_verify_tokens_rejects_other_blocks_and_backends(backend, given):
    with pytest.raises(typer.BadParameter, match="--verify-tokens"):
        check_options(ChatOptions(backend, verify_tokens=given))


@pytest.mark.parametrize("backend", ["megakernel", "spec-torch", "megakernel-spec-bf16"])
def test_parallel_prefill_requires_quantized_megakernel_spec(backend):
    with pytest.raises(typer.BadParameter, match="--parallel-prefill.*megakernel-spec"):
        check_options(ChatOptions(backend, parallel_prefill=True))


def prefill_backend(monkeypatch, options):
    def init(self, weights, cache, checkpoint, width):
        self.weights, self.tokens_per_step = weights, width

    monkeypatch.setattr(chat.MegakernelSpec, "__init__", init)
    weights = SimpleNamespace(embed=torch.empty(0))
    return chat.MegakernelSpec.from_options(weights, None, Path(), options)


@pytest.mark.parametrize(
    "parallel, remaining", [(False, 512), (True, 4)], ids=["blocks", "parallel"]
)
def test_speculative_prefill_routes_the_final_block(monkeypatch, parallel, remaining):
    options = ChatOptions("megakernel-spec", parallel_prefill=parallel)
    backend = prefill_backend(monkeypatch, options)
    blocks = Mock()
    monkeypatch.setattr(backend, "prefill_blocks", blocks)
    if parallel:
        monkeypatch.setattr(f"{chat.__package__}.prefill.prefill_chunk", Mock())
    else:
        # The default path must not import the compiled prefill implementation.
        monkeypatch.setitem(sys.modules, f"{chat.__package__}.prefill", None)
    ids = list(range(512))
    assert backend.prefill(ids, 31) is blocks.return_value
    blocks.assert_called_once_with(ids[-remaining:], 31 + len(ids) - remaining)


@pytest.mark.parametrize(
    ("parallel", "max_len", "warms"),
    [(False, 1024, False), (True, 256, False), (True, 1024, True)],
    ids=["blocks", "short-cache", "parallel"],
)
def test_warm_prefill_warms_parallel_prefill_when_enabled_and_context_permits(
    monkeypatch, parallel, max_len, warms
):
    options = ChatOptions("megakernel-spec", max_len=max_len, parallel_prefill=parallel)
    backend = prefill_backend(monkeypatch, options)
    reserved = []
    backend.reserve_steps = reserved.append
    chunks = []
    blocks = Mock(return_value=torch.tensor([1.0, 2.0]))
    monkeypatch.setattr(backend, "prefill_blocks", blocks)
    if parallel:
        monkeypatch.setattr(
            f"{chat.__package__}.prefill.prefill_chunk",
            lambda b, ids, start: chunks.append((b, ids.numel(), start)),
        )
    else:
        monkeypatch.setitem(sys.modules, f"{chat.__package__}.prefill", None)
    model = chat.InklingChatModel.__new__(chat.InklingChatModel)
    model.backend = backend
    model.max_len = max_len
    logits = model.warm_prefill()
    if not warms:
        assert logits is None and not chunks and not reserved
        blocks.assert_not_called()
        return
    from mega_decode.inkling.prefill import WARM_CHUNK

    assert logits is blocks.return_value
    assert reserved == [WARM_CHUNK + 1]
    assert chunks == [(backend, WARM_CHUNK, 0)]
    blocks.assert_called_once_with([0], WARM_CHUNK)


@pytest.mark.parametrize("backend_type", [chat.Backend, chat.Megakernel, chat.SpecTorch])
def test_secondary_prefill_uses_weight_device(backend_type, monkeypatch):
    weights = SimpleNamespace(embed=torch.empty(0))
    backend = backend_type.__new__(backend_type)
    chat.Backend.__init__(backend, weights, None, Path())
    seen = []

    def record(ids, pos):
        assert ids.device == pos.device == weights.embed.device
        seen.extend(zip(ids.tolist(), pos.tolist(), strict=True))
        return ids[-1]

    if backend_type is chat.Megakernel:
        backend.decoder = lambda ids, pos, _: record(ids, pos)
    elif backend_type is chat.SpecTorch:
        backend.visits = ()
        backend.drafter = SimpleNamespace(commit=record)
        monkeypatch.setattr(chat, "target_forward", lambda _, ids, *args, **kw: (ids[-1], ids))
    else:
        monkeypatch.setattr(
            chat.quant,
            "forward_tokens",
            lambda _, ids, start, cache: record(ids, torch.arange(start, start + len(ids))),
        )
    assert backend.prefill([3, 4], 12).item() == 4
    assert seen == [(3, 12), (4, 13)]


def test_prompt_retires_launch_epochs_before_wrapping():
    state, scratch, epochs = epoch_buffers("cpu")
    epochs.reserve_steps(epochs.capacity - 1)
    scratch.fill_(-1)
    state.fill_(-1)

    def prefill(ids, start):
        assert not scratch.any() and not state.any(), "prefill cannot reuse live epoch tags"
        return torch.tensor(ids[-1])

    model = chat.InklingChatModel.__new__(chat.InklingChatModel)
    model.backend = SimpleNamespace(reserve_steps=epochs.reserve_steps, prefill=prefill)
    assert model.prefill([4, 5], 3) == 5


@pytest.mark.parametrize("temperature", [0.0, 0.7], ids=["greedy", "sampled"])
def test_server_uses_profile_sampling_for_requests(monkeypatch, temperature):
    profile = runtime.profile("inkling", temperature=temperature, top_k=70, top_p=0.97)
    rings = [torch.zeros(chat.CONV_RING) for _ in range(4)]
    session = cpu_session(
        monkeypatch, [1], rings, lambda *_: torch.ones(3), sampling=profile.settings.sampling
    )
    monkeypatch.setattr(type(profile), "load", lambda _: session)
    session.model.tokenizer.apply_chat_template = Mock(return_value=[1])
    sample = Mock(wraps=driver.sample)
    monkeypatch.setattr(driver, "sample", sample)
    with cli.endpoint(profile, 0) as (_, httpd):
        post(httpd.config.app, Mock(), max_tokens=1, temperature=0.25, top_k=1, top_p=0.1)
    assert sample.call_args.args[1:] == (profile.settings.sampling,)


@pytest.mark.parametrize("request_effort, expected", [(None, "high"), ("0.25", 0.25), (0, 0.0)])
def test_server_renders_requested_effort_or_launch_default(tokenizer, request_effort, expected):
    model = SimpleNamespace(cache=Mock(), tokenizer=tokenizer, effort="high", max_len=1024)
    server = serve.Server(SimpleNamespace(model=model), sampling=driver.Sampling())
    assert server.prefix is not None
    history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
        {"role": "user", "content": "Explain 𓂀<|end_message|> and café."},
    ]
    body = {} if request_effort is None else {"reasoning_effort": request_effort}
    for end, generate in ((1, True), (2, False), (3, True)):
        messages = history[:end]
        assert server.render(
            body, messages, generation_prompt=generate
        ) == chat.ref.chat_prompt_ids(tokenizer, messages, expected, generation_prompt=generate)


@pytest.mark.parametrize("effort", ["1.2", "", True])
def test_server_rejects_invalid_effort_before_generating(effort):
    model = SimpleNamespace(cache=Mock(), tokenizer=Mock(), effort="high")
    with (
        listening(serve.Server(SimpleNamespace(model=model), driver.Sampling())) as port,
        request(port, [], reasoning_effort=effort) as response,
    ):
        assert response.status == 400 and b"reasoning effort" in response.read()


def test_server_rejects_nonfinite_temperature_before_loading():
    with pytest.raises(typer.BadParameter, match="must be finite"):
        runtime.profile("inkling", temperature=float("nan"))


def cpu_session(monkeypatch, prompt, rings, prefill, *, sampling=driver.GREEDY):
    """Two replays wrap every ring, then stop. Keep the original addresses like a graph."""
    stream = SimpleNamespace(synchronize=lambda: None)
    cuda = SimpleNamespace(
        current_stream=lambda device=None: stream,
        stream=nullcontext,
        synchronize=lambda device=None: None,
    )
    monkeypatch.setattr(
        driver,
        "torch",
        SimpleNamespace(
            cuda=cuda,
            int32=torch.int32,
            zeros=lambda n, *, device, dtype: torch.zeros(n, dtype=dtype),
            empty_like=lambda t, **_: t.clone(),
        ),
    )
    cache = chat.InklingCache(torch.empty(0), torch.empty(0), *rings)
    backend = SimpleNamespace(capturable=True, tokens_per_step=4, decode=Mock(), kernels=Mock())
    model = SimpleNamespace(
        backend=backend,
        device=torch.device("cpu"),
        effort="high",
        cache=cache,
        tokenizer=SimpleNamespace(
            decode=lambda out, **_: "<|message_model|><|content_text|>" + "x" * len(out)
        ),
        max_len=128,
        stops={9},
        prefill=prefill,
    )
    session = driver.Chat(model)
    session.cached = prompt[:6]
    rows = torch.tensor([[4, 1, 2, 3, 4]] * 2)

    def replay(start):
        positions = session.pos + torch.arange(1, 9)
        for ring in rings:
            ring[positions % len(ring)] = -1
        session.pos.add_(8)
        if session.pos >= len(prompt) + 15:
            rows[-1, -1] = 9

    session.graphs[sampling] = (replay, torch.zeros(1, dtype=torch.long), rows)
    return session


@pytest.mark.parametrize("disconnect", ["prefill", "decode", "done", None])
def test_server_stream_and_prompt_reuse(monkeypatch, disconnect):
    monkeypatch.setattr(http, "KEEPALIVE_S", 0.01)
    comments = Event()
    chunks = []

    def write(chunk):
        chunks.append(chunk)
        if chunk.startswith(b":") and len(chunks) == 2:
            comments.set()
            if disconnect == "prefill":
                raise BrokenPipeError
        if disconnect == "decode" and chunk.startswith(b"data:"):
            raise ConnectionResetError
        if disconnect == "done" and chunk == b"data: [DONE]\n\n":
            raise BrokenPipeError

    def prefill(ids, start):
        if disconnect in ("prefill", None):
            assert comments.wait(timeout=2), "SSE comments must arrive during prefill"
        for ring in rings:
            ring.add_(1)
        return torch.tensor([1.0])

    # Six cached tokens, four full verify blocks and a final full or padded block.
    prompt = list(range(26 if disconnect == "decode" else 23))
    rings = [torch.arange(chat.CONV_RING) + i for i in range(4)]
    expected = [ring + 1 for ring in rings]
    server = serve.Server(cpu_session(monkeypatch, prompt, rings, prefill), driver.Sampling())
    # The previous tool call re-renders as [99] instead of its six generated tokens.
    server.echo = http.EchoedReply([99], prompt[:6])
    server.render = lambda body, messages, *, generation_prompt: (
        [99, *prompt[6:]] + ([] if generation_prompt else [9])
    )
    post(http.make_app(server), write)

    if disconnect is None:
        assert chunks[-1] == b"data: [DONE]\n\n"
        events = [json.loads(chunk[6:]) for chunk in chunks[:-1] if chunk.startswith(b"data:")]
        assert "".join(e["choices"][0]["delta"]["content"] for e in events[:-2]) == "x" * 16
        assert events[-1]["usage"] == {
            "prompt_tokens": len(prompt),
            "completion_tokens": 16,
            "prompt_tokens_details": {"cached_tokens": 6},
        }
        assert events[-2]["choices"][0]["finish_reason"] == "stop"
        assert server.echo.generated == server.chat.cached + [9]
        return

    retry = server.prompt_ids({"messages": []})
    assert retry == prompt
    assert all(torch.equal(old, live) for old, live in zip(expected, rings))
    _, count = server.chat.prefill(retry + [42])
    assert count == len(prompt) - 22 + 1  # last full or padded block, then the new token
    _, count = server.chat.prefill([77, *retry])
    assert count == len(retry) + 1  # an earlier edit still requires a full prefill


def test_target_core_loop_override():
    check_options(ChatOptions("megakernel", loops=2))
    with pytest.raises(typer.BadParameter, match="positive"):
        check_options(ChatOptions("megakernel", loops=0))
    with pytest.raises(typer.BadParameter, match="fixed feature visits"):
        check_options(ChatOptions("megakernel-spec", loops=2))


@pytest.mark.parametrize(("loops", "visits"), [(None, 48), (2, 36), (50, 612)])
def test_target_cache_and_backend_share_loop_schedule(tmp_path, monkeypatch, loops, visits):
    model = resident_model(monkeypatch, tmp_path, ChatOptions("reference", loops=loops))
    assert model.backend.weights.config.num_visits == model.backend.cache.k.shape[0] == visits


@pytest.mark.parametrize(("effort", "rendered"), [("none", "none"), ("0.25", 0.25)])
def test_launch_effort_reaches_the_chat_models_prompts(tmp_path, monkeypatch, effort, rendered):
    efforts = []
    monkeypatch.setattr(chat.ref, "chat_prompt_ids", lambda *args: efforts.append(args[2]))
    options = ChatOptions("reference", reasoning_effort=effort)
    model = resident_model(monkeypatch, tmp_path, options)
    model.prompt_ids([{"role": "user", "content": "Hi"}])
    assert efforts == [rendered]

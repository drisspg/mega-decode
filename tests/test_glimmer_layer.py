"""Check layer fusion on the production CUDA graph, not just its compile inventory."""

import copy
from dataclasses import replace
from graphlib import TopologicalSorter
from types import SimpleNamespace

import pytest
import torch
from transformers import MuseGlimmerForConditionalGeneration, MuseGlimmerTextModel

from mega_decode.glimmer import chat, layer, layer_quant, mlp, ref, runner
from mega_decode.glimmer.dflash import ReferenceDFlash
from mega_decode.megakernel import chat as driver

from .test_glimmer_chat import checkpoint  # noqa: F401
from .test_glimmer_modelopt import save_mixed
from .test_glimmer_ref import assert_bf16_accuracy


@pytest.fixture
def mixed_weights(checkpoint):  # noqa: F811
    config = ref.MuseGlimmerTextConfig.from_pretrained(checkpoint)
    config.intermediate_size = 1536  # W4 Down spans a full and a partial 1024-column stage.
    target = MuseGlimmerTextModel._from_config(config, dtype=torch.bfloat16)
    state = target.state_dict(prefix=ref.TEXT_PREFIX)
    state["lm_head.weight"] = target.embed_tokens.weight.clone()
    mixed = checkpoint / "mixed"
    mixed.mkdir()
    save_mixed(mixed, config, state)
    return ref.load_weights(mixed, device="cuda", mixed=True)


@pytest.mark.parametrize("capability", [(10, 3), (12, 1)], ids=["SM103", "GB10"])
def test_b200_kernels_stay_off_other_architectures_with_enough_sms(monkeypatch, capability):
    """test_device_placement covers SM100 SM counts; another architecture never gets the B200
    kernels, however many SMs it has."""
    major, minor = capability
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(major=major, minor=minor, multi_processor_count=152),
    )
    assert not layer.b200_block(ref.MuseGlimmerTextConfig(), 16, "cuda")


def capture_layer_graph(stack: layer.Layers, x: torch.Tensor, pos: torch.Tensor):
    """Inspect the actual graph nodes, independent of process-wide CUPTI sessions."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(stream):
        stack(x, pos)
        with torch.cuda.graph(graph, stream=stream):
            features = stack(x, pos)
    torch.cuda.current_stream().wait_stream(stream)
    graph.instantiate()
    if not torch.cuda.graph_annotations.is_available():
        # Older drivers lack grid metadata. Count the actual launches via CUPTI.
        names = _graph_names(graph)
        assert len(names) == len(stack.layers)
        assert all(stack.op.get_name() in name for name in names)
        return graph, features
    nodes = graph.get_graph_data()["nodes"]
    assert len(nodes) == len(stack.layers)
    for node in nodes:
        assert node["node_type"] == "kernel"
        if node["kernel_name"] is not None:  # Driver lookup is best effort.
            assert stack.op.get_name() in node["kernel_name"]
        assert node["grid_dim"] == (stack.ctas, 1, 1)
    return graph, features


def _graph_names(graph: torch.cuda.CUDAGraph) -> list[str]:
    # Single-stream capture. Follow the dependencies, not driver enumeration
    # order. A second CUPTI session in the same process can return no events.
    if torch.cuda.graph_annotations.is_available():
        nodes = graph.get_graph_data()["nodes"]
        if all(node["node_type"] != "kernel" or node["kernel_name"] for node in nodes):
            order = TopologicalSorter({n["index"]: n["dependencies"] for n in nodes})
            return [nodes[i]["kernel_name"] or nodes[i]["node_type"] for i in order.static_order()]

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as snapshot:
        graph.replay()
        torch.cuda.synchronize()
    return [e.name for e in snapshot.events() if e.device_type == torch.autograd.DeviceType.CUDA]


@pytest.mark.parametrize("mismatch", ["scale", "partial", "format"])
def test_incompatible_groups_require_unfused_verification(mixed_weights, mismatch):
    first, second, *dense = mixed_weights.layers
    if mismatch == "scale":
        second.k.input_scale.mul_(2)
    elif mismatch == "partial":
        second = replace(second, k=first.k)
    else:
        second = replace(second, up_proj=first.up_proj)
    weights = replace(mixed_weights, layers=(first, second, *dense))
    cache = ref.Cache.empty(weights.config, 16, device=weights.embed.device)
    with pytest.raises(layer_quant.UnsupportedRecipe):
        runner.Target(weights, cache, 16)


@torch.no_grad()
def test_fp8_value_projection(mixed_weights):
    check_fp8_values(mixed_weights.config, mixed_weights.layers[1])


def check_fp8_values(config, block: ref.Layer):
    cache = ref.Cache.empty(config, 16, device=block.input_norm.device)
    rows, width = block.v.weight.shape
    for projection in (block.q, block.k, block.v, block.gate):
        projection.input_scale.fill_(1 / 256)
    block.v.weight_scale.fill_(0.5)
    # Unit RMS keeps the BF16 norm exact. Include E4M3 ties and saturation;
    # different signs across tokens and stripes expose misplaced bytes.
    levels = torch.tensor([0, 1, 17, 33, 272, 304, 448, 512], device="cuda")
    levels = levels.repeat(width // len(levels))
    block.input_norm.copy_(levels / 256 - 1)
    x = torch.randint(2, (16, width)).cuda().bfloat16() * 2 - 1
    # Each V column probes two K positions. The dot and both scales are
    # exact in FP32, so we can check the actual cache, not just similarity.
    v = torch.eye(rows, device="cuda")
    block.v.weight.zero_()
    block.v.weight[:, :rows].copy_(v)
    block.v.weight[:, -rows:].copy_(v.roll(3, dims=1))
    values = x.float() * levels
    codes = values.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    expected = (codes[:, :rows] + codes[:, -rows:].roll(-3, dims=1)) / 512
    stack = layer.Layers(config, (block,), cache, 16)
    stack(x, torch.zeros(1, dtype=torch.long, device="cuda"))
    torch.testing.assert_close(cache.v[0].flatten(1), expected.bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("width", [7, 16])
@torch.no_grad()
def test_mixed_layer_replay(mixed_weights, width, record_compiles):
    cache, oracle = (
        ref.Cache.empty(mixed_weights.config, 64, device=mixed_weights.embed.device)
        for _ in range(2)
    )
    target = runner.Target(mixed_weights, cache, width, (0, 2))
    listed = set(target.kernels())
    calls = record_compiles(layer)
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    ids = torch.arange(width, device="cuda")
    target(ids, pos)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        logits, features = target(ids, pos)
    graph.instantiate()
    assert calls == listed
    names = _graph_names(graph)
    layers = [name for name in names if "glimmer_layer_target" in name]
    assert len(layers) == len(mixed_weights.layers)
    assert sum("mixed" in name for name in layers) == 2

    # The second replay rejects a suffix. Poison everything outside the
    # accepted prefix, including rows that were valid on the last replay.
    for start in (0, width, width + 1, 2):
        ids.add_(width)
        pos.fill_(start)
        for kv in (oracle, cache):
            kv.k[:, start:].fill_(torch.nan)
            kv.v[:, start:].fill_(torch.nan)
        graph.replay()
        expected, taps = ref.forward_tokens(mixed_weights, oracle, ids, start, taps=target.taps)
        # FP8 thresholds amplify small differences in BF16 inputs. Check
        # both direction and magnitude against the unfused block. A 0.99
        # cosine allows a unit-vector distance of sqrt(0.02); cap relative
        # row error on the same scale so a rescaling alone cannot pass.
        rows = slice(start, start + width)
        for actual, want in (
            (logits, expected),
            (features, taps),
            (cache.k[:, rows], oracle.k[:, rows]),
            (cache.v[:, rows], oracle.v[:, rows]),
        ):
            actual, want = actual.float(), want.float()
            assert torch.nn.functional.cosine_similarity(actual, want, dim=-1).min() > 0.99
            error = (actual - want).norm(dim=-1)
            assert (error <= 0.02**0.5 * want.norm(dim=-1)).all()
        for now in (cache.k, cache.v):
            assert now[:, start + width :].isnan().all()


@pytest.mark.parametrize("width", [1, 16])
@torch.no_grad()
def test_layer_replay(checkpoint, width, record_compiles):  # noqa: F811
    spec = width > 1
    options = driver.ChatOptions(
        "megakernel-spec" if spec else "megakernel",
        max_len=128,
        verify_tokens=width if spec else None,
        reasoning_effort="high",
    )
    model = chat.load_chat_model(checkpoint, options, device=torch.device("cuda"))
    target = model.backend.decode.target if spec else model.backend
    sm100 = torch.cuda.get_device_capability() == (10, 0)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    assert target.layers.op.split_kv == sm100
    assert target.layers.ctas == (136 if sm100 and sms >= 148 else sms)
    if spec:
        assert not model.drafter.layers.op.split_kv
        assert model.drafter.layers.ctas == sms
    hf = (
        MuseGlimmerForConditionalGeneration.from_pretrained(
            checkpoint, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .cuda()
        .eval()
    )
    precise = copy.deepcopy(hf).double()
    ids = torch.arange(width, device="cuda") + 5
    pos = torch.zeros(1, dtype=torch.long, device="cuda")
    if spec:
        oracle = ReferenceDFlash(checkpoint / "assistant", model.weights, 128, width)
        positions = torch.arange(width, device="cuda")

    # Within each group of eight MMA rows the token count is dynamic.
    for other_width in [9, 12] if spec else [2, 8]:
        stack = layer.Layers(
            model.weights.config, model.weights.layers, model.cache, other_width, target.taps
        )
        assert stack.kernels() == target.kernels()
    listed = set(model.backend.kernels())
    calls = record_compiles(layer, mlp)
    cursor = pos.int()

    def step():
        logits, taps = target(ids, cursor)
        proposal = model.drafter.logits(ids[:1], pos) if spec else None
        if spec:
            model.drafter.commit(taps, positions, last=pos)
        return logits, taps, proposal

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    assert calls == listed
    g = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g):
        logits, taps, proposal = step()
    g.instantiate()
    for offset in [12, 39]:
        ids.add_(offset)
        model.cache.k.fill_(torch.nan)
        model.cache.v.fill_(torch.nan)
        g.replay()
        eager = hf(ids[None], output_hidden_states=True)
        high = precise(ids[None], output_hidden_states=True)
        assert_bf16_accuracy(logits, eager.logits[0], high.logits[0])
        for j, i in enumerate(target.taps):
            assert_bf16_accuracy(
                taps[:, j], eager.hidden_states[i + 1][0], high.hidden_states[i + 1][0]
            )
        if spec:
            expected = oracle.logits(ids[:1], pos)
            assert torch.isfinite(proposal).all()
            assert torch.nn.functional.cosine_similarity(proposal, expected).min() > 0.999
    names = _graph_names(g)
    if spec:
        assert "glimmer_commit_context" in names[-2] and "commit_kv" in names[-1]
    for kind, count in [("target", len(model.weights.layers)), ("draft", 1 if spec else 0)]:
        hits = [i for i, name in enumerate(names) if "glimmer_layer_" + kind in name]
        assert len(hits) == count
        if hits:
            assert hits[-1] - hits[0] + 1 == count


@torch.no_grad()
def test_fused_draft_replays_with_rejection_and_window_rewind(checkpoint):  # noqa: F811
    width = 16
    options = driver.ChatOptions("megakernel-spec", max_len=128, verify_tokens=width)
    model = chat.load_chat_model(checkpoint, options, device=torch.device("cuda"))
    draft = model.drafter
    oracle = ReferenceDFlash(checkpoint / "assistant", model.weights, 128, width)
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    anchor = torch.tensor([17], device="cuda")
    features = model.weights.embed.new_empty(
        (width, len(draft.taps), model.weights.config.hidden_size)
    )
    offsets = torch.arange(width, device="cuda")

    def step():
        logits = draft.logits(anchor, pos)
        draft.commit(features, pos + offsets, last=pos)
        return logits

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        features.zero_()
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits = step()
    # Reject partial blocks, cross the 24-token window, then rewind into the prefix.
    for start in (0, 16, 19, 33, 45, 21):
        pos.fill_(start)
        anchor.add_(1)
        features.normal_()
        for cache in (draft.cache, oracle.cache):
            cache.k[:, start:].fill_(torch.nan)
            cache.v[:, start:].fill_(torch.nan)
        graph.replay()
        expected = oracle.logits(anchor, pos)
        assert torch.nn.functional.cosine_similarity(logits, expected).min() > 0.999
        oracle.commit(features, pos + offsets)

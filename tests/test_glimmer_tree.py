"""The verifier sees a linear history for each root-to-node path, not its siblings."""

from dataclasses import replace

import pytest
import torch

from mega_decode.glimmer import chat, layer, ref
from mega_decode.glimmer.commit_kv import CommitKV
from mega_decode.glimmer.dflash import dflash2_weights_from_state_dict
from mega_decode.glimmer.dflash_config import DFlash2Config
from mega_decode.glimmer.runner import GlimmerTreeStep
from mega_decode.megakernel.bench_support import capture
from mega_decode.megakernel.chat import ChatOptions
from mega_decode.megakernel.device import current_device
from mega_decode.megakernel.sampling import Sampling, probabilities

from .test_glimmer_chat import checkpoint  # noqa: F401
from .test_glimmer_commit_kv import single_head  # noqa: F401
from .test_glimmer_dflash import make_dflash2_state, save_dflash2_checkpoint
from .test_glimmer_layer import _graph_names, hybrid


def paths_for(*branches: list[int]) -> torch.Tensor:
    paths = torch.zeros(16, 17, dtype=torch.int32)
    for branch in branches:
        for depth, node in enumerate(branch):
            paths[node, : depth + 1] = torch.tensor(branch[: depth + 1])
            paths[node, 16] = depth
    return paths


@torch.no_grad()
def test_tree_attention(checkpoint):  # noqa: F811
    device = current_device()
    weights = hybrid(ref.load_weights(checkpoint, device=device))
    config = weights.config
    cache = ref.Cache.empty(config, 80, device=device)
    taps = (0, 1, 2, 3)
    tree = layer.Layers(config, weights.layers, cache, 16, taps, tree=True)
    chain = layer.Layers(config, weights.layers, cache, 16, taps)
    x = torch.randn(16, config.hidden_size, device=device, dtype=torch.bfloat16)
    pos = torch.tensor([37], device=device)
    paths = paths_for(list(range(16))).to(device)
    for plane in (cache.k, cache.v):
        plane.normal_()

    graph = capture(lambda: tree(x.clone(), pos, _paths=paths), 1, device=device)
    trunk = [0, 1, 2, 5]
    branches = [[0, 3, 4, 6, 8, 15], trunk + [7, 10, 12, 14], trunk + [9, 11, 13]]
    for start, paths_now in [(0, [list(range(16))]), (37, branches), (64, branches)]:
        paths.copy_(paths_for(*paths_now))
        pos.fill_(start)
        graph.graph.replay()
        assert graph.output.isfinite().all()
        for branch in paths_now:
            # Keep the width, reduction order and unrelated history identical.
            order = branch + [0] * (16 - len(branch))
            expected = chain(x[order], pos)
            assert torch.equal(graph.output[branch], expected[: len(branch)])

    # A rejected sibling is physically *before* some accepted keys. Clamping
    # just the suffix or masking just the scores lets its NaN reach their V dot.
    expected = graph.output.clone()
    x[1].fill_(torch.nan)
    graph.graph.replay()
    assert torch.equal(graph.output[branches[0]], expected[branches[0]])


def test_tree_commit_requires_writable_views(single_head):  # noqa: F811
    device = current_device()
    draft = ref.Cache.empty(single_head.config, 16, device=device)
    layers = torch.empty(2, 2, 16, 2, 128, dtype=torch.bfloat16, device=device)
    k, v = layers.unbind(1)
    commit = CommitKV(single_head, draft, 16, target=ref.Cache(k, v))
    # A slot view leaves whole layers strided, which must not turn into copies.
    for view, original in zip(commit.target, (k, v), strict=True):
        assert view.data_ptr() == original.data_ptr()
    padded = layers.new_empty(2, 16, 2, 144)[..., :128]
    unaligned = layers.new_empty(k.numel() + 1)[1:].view_as(k)
    for target in (ref.Cache(padded, v), ref.Cache(k, padded), ref.Cache(k, unaligned)):
        with pytest.raises(ValueError, match="compact, aligned"):
            CommitKV(single_head, draft, 16, target=target)


@pytest.mark.parametrize("quantized", [False, True])
@torch.no_grad()
def test_tree_commit(single_head, quantized):  # noqa: F811
    device = current_device()
    page = 4096
    config = ref.MuseGlimmerTextConfig(num_hidden_layers=5, num_key_value_heads=2)
    cache = ref.Cache.empty(config, 2 * page, device=device)
    weights = single_head
    if quantized:
        cfg = replace(
            single_head.config,
            hidden_size=6656,
            num_hidden_layers=5,
            layer_types=None,
            num_attention_heads=8,
            num_key_value_heads=8,
        )
        state = make_dflash2_state(cfg, quantized=True, device=device)
        weights = dflash2_weights_from_state_dict(cfg, state, quantized=True)
    # Dynamic paging can round only the assistant up to a page boundary.
    draft = ref.Cache.empty(weights.config, cache.max_len + 128, device=device)
    reference = ref.Cache.empty(weights.config, draft.max_len, device=device)
    linear = CommitKV(weights, reference, 16)
    commit = CommitKV(weights, draft, 16, target=cache)
    context = torch.randn(16, weights.config.hidden_size, device=device, dtype=torch.bfloat16)
    chain = list(range(16))
    paths = paths_for(chain).to(device)
    drafts = torch.arange(101, 116, device=device)
    verified = torch.arange(101, 117, device=device)
    positions = torch.arange(16, device=device)
    token = drafts.new_zeros(1)
    pos = drafts.new_zeros(1, dtype=torch.int32)
    out = drafts.new_empty(17)

    def step() -> None:
        commit(context, positions, _tree=(paths, drafts, verified, token, pos, out))

    graph = capture(step, 1, device=device)

    def check(first: int, path: list[int], emitted: list[int]) -> None:
        positions.copy_(torch.arange(first, first + 16))
        pos.fill_(first - 1)
        token.fill_(-1)
        out.fill_(-1)
        for t in (cache.k, cache.v, draft.k, draft.v):
            t.normal_()
        reference.k.copy_(draft.k)
        reference.v.copy_(draft.v)
        expected = [t.clone() for t in (cache.k, cache.v)]
        rows = torch.tensor(path, device=device) + first
        for before in expected:
            before[:, first : first + len(path)] = before.index_select(1, rows)
        destinations = positions.clone()
        destinations[len(path) :] = -1
        linear(context[path + [0] * (16 - len(path))], destinations)

        graph.graph.replay()
        assert out[: 1 + len(path)].tolist() == [len(path), *emitted]
        assert token.item() == emitted[-1]
        assert pos.item() == first - 1 + len(path)
        assert torch.equal(cache.k, expected[0])
        assert torch.equal(cache.v, expected[1])
        assert torch.equal(draft.k, reference.k)
        assert torch.equal(draft.v, reference.v)

    check(cache.max_len - 16, chain, list(range(101, 117)))

    # Both branches match every edge below the root, even sharing token 103.
    # Follow the shorter one across the page boundary, with overlapping moves
    # 2 -> 1, 3 -> 2, 4 -> 3. Zero is a real token, not a missing edge.
    left = [0, 1, 5, 7, 8, 11, 12, 13, 15]
    right = [0, 2, 3, 4, 6, 9, 10, 14]
    paths.copy_(paths_for(left, right))
    drafts[1] = 0
    drafts[4] = 103
    winners = [0, 103, 103, 104, 106, 107, 109, 108, 111, 110, 114, 112, 113, 115, 901, 902]
    verified.copy_(torch.tensor(winners))
    check(page - 3, right, [0, 103, 104, 106, 109, 110, 114, 901])
    verified[0] = 101
    check(1, left, [101, 103, 107, 108, 111, 112, 113, 115, 902])
    verified[7] = 903
    check(page - 1, left[:4], [101, 103, 107, 903])
    verified[0] = 904
    check(0, [0], [904])


@torch.no_grad()
def test_tree_step(checkpoint):  # noqa: F811
    assistant = checkpoint / "assistant"
    config = DFlash2Config.from_pretrained(assistant)
    save_dflash2_checkpoint(assistant, replace(config, selector_top_k=16))
    options = ChatOptions("megakernel-spec", max_len=128, verify_tokens=16, tree=True)
    model = chat.load_chat_model(checkpoint, options, device=current_device())
    decode = model.backend.decode
    step = decode.tree
    assert isinstance(step, GlimmerTreeStep)
    assert set(step.kernels()) <= set(model.backend.kernels())
    ids = list(range(29))
    token = model.prefill(ids, 0).argmax().reshape(1)
    pos = token.new_full((1,), len(ids) - 1, dtype=torch.int32)
    out = token.new_empty(17)
    decode(token, pos, out)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        decode(token, pos, out)
    graph.instantiate()
    names = _graph_names(graph)
    assert sum("glimmer_draft_selector_tree" in name for name in names) == 1
    assert sum(step.target.layers.op.get_name() in name for name in names) == 4
    assert sum(step.commit.op.get_name() in name for name in names) == 1

    # The tiny target has no split kernel, but selects the same chain fallback
    # as a long-prefix graph. Replay it directly after a tree commit.
    model.use_long(True)
    chain = capture(lambda: decode(token, pos, out), 1, device=token.device)
    model.use_long(False)
    token.copy_(model.prefill(ids, 0).argmax())
    pos.fill_(len(ids) - 1)
    for replay in (graph, graph, graph, chain.graph):
        start = int(pos.item()) + 1
        anchor = token.item()
        replay.replay()
        count, *words = out.tolist()
        assert 1 <= count <= 16
        assert token.item() == words[count - 1] and pos.item() == start + count - 1
        # Re-feed just the winning path at the same width and check the
        # real linear verifier, including both models' committed cache rows.
        planes = (model.cache.k, model.cache.v, model.drafter.cache.k, model.drafter.cache.v)
        rows = slice(start, start + count)
        committed = [plane[:, rows].clone() for plane in planes]
        block = token.new_tensor([anchor, *words[: count - 1]] + [0] * (16 - count))
        positions = torch.arange(start, start + 16, device=token.device)
        scores, features = model.target(block, positions[:1])
        assert scores[:count].argmax(-1).tolist() == words[:count]
        model.drafter.kv(model.drafter.context(features), positions)
        for actual, expected in zip(planes, committed, strict=True):
            assert torch.equal(actual[:, rows], expected)


@torch.no_grad()
@pytest.mark.parametrize("sampling", [Sampling(0.03), Sampling(0.05, top_k=12, top_p=0.9)])
def test_tree_samples_the_target_distribution(checkpoint, sampling, monkeypatch):  # noqa: F811
    """The first two tokens after a prompt follow the target's exact joint distribution,
    whether the second came from an accepted branch or from the next step."""
    assistant = checkpoint / "assistant"
    config = DFlash2Config.from_pretrained(assistant)
    save_dflash2_checkpoint(assistant, replace(config, selector_top_k=16))
    options = ChatOptions("megakernel-spec", max_len=128, verify_tokens=16, tree=True)
    model = chat.load_chat_model(checkpoint, options, device=current_device())
    decode = model.backend.decode
    ids = list(range(29))
    anchor = model.prefill(ids, 0).argmax().reshape(1)
    token, start = anchor.clone(), anchor.new_full((1,), len(ids) - 1, dtype=torch.int32)
    pos, out = start.clone(), anchor.new_empty(17)

    block = anchor.new_zeros(16)
    block[0] = anchor[0]
    joint = []
    for first in range(256):
        block[1] = first
        logits, _ = model.target(block, start + 1)
        p = probabilities(logits[:2], *sampling).double()
        joint.append(p[0, first] * p[1])
    joint = torch.stack(joint).flatten().cpu()

    # The random drafter seldom guesses well. Give the root and its likeliest child the
    # target's own likely successors, so that many draws follow a branch.
    first = joint.view(256, 256).sum(1).topk(7).indices
    second = joint.view(256, 256)[first[0]].topk(8).indices
    drafts = torch.cat((first, second)).to(anchor.device)
    paths = paths_for(*([0, i] for i in range(1, 8)), *([0, 1, i] for i in range(8, 16)))
    paths = paths.to(anchor.device)
    monkeypatch.setattr(decode.tree.head, "tree", lambda h, anchor: (drafts, paths))

    torch.manual_seed(11)
    captured = capture(lambda: decode(token, pos, out, sampling), 1, device=token.device)
    draws, observed, accepted = 20_000, torch.zeros(256 * 256, dtype=torch.double), 0
    for _ in range(draws):
        token.copy_(anchor)
        pos.copy_(start)
        words = []
        while len(words) < 2:
            captured.graph.replay()
            count, *block_words = out.tolist()
            words += block_words[:count]
            accepted += len(words) == count and count > 1
        observed[words[0] * 256 + words[1]] += 1
    assert accepted > draws // 20  # Otherwise no branch was exercised.

    expected = joint * draws
    assert observed[joint == 0].sum() == 0
    common = expected >= 8
    observed = torch.cat((observed[common], observed[~common].sum().reshape(1)))
    expected = torch.cat((expected[common], expected[~common].sum().reshape(1)))
    keep = expected > 0
    chi2 = ((observed - expected)[keep] ** 2 / expected[keep]).sum().item()
    freedom = int(keep.sum()) - 1
    assert freedom > 20
    assert abs(chi2 - freedom) < 4 * (2 * freedom) ** 0.5

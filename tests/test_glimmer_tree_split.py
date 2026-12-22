"""Split tree verification on Spark and B200, with the split chain as reference."""

from dataclasses import replace
from math import ceil

import pytest
import torch

from mega_decode.glimmer import chat, layer, ref
from mega_decode.glimmer.layer_attention import SPLIT_TILE, UNIT_TOKENS
from mega_decode.glimmer.target_sm100 import SPLIT_MIN_KEYS, SPLITS
from mega_decode.megakernel import chat as driver
from mega_decode.megakernel.formats import NVFP4
from mega_decode.megakernel.sampling import GREEDY, Sampling

from .test_glimmer_batch_lifecycle import FORMATS, VOCAB, chat_options, models  # noqa: F401
from .test_glimmer_layer import _graph_names
from .test_glimmer_ref import assert_bf16_accuracy
from .test_glimmer_target_batch import WINDOW, spark_grid, spark_model  # noqa: F401
from .test_glimmer_target_sm100 import oracle, reject_full_grid
from .test_glimmer_tree import paths_for

pytestmark = pytest.mark.usefixtures("fp32_bf16_matmul_reductions", "release_cuda_memory")

LINEAR = [list(range(16))]
BRANCHES = [[0, 3, 4, 6, 8, 15], [0, 1, 2, 5, 7, 10, 12, 14], [0, 1, 2, 5, 9, 11, 13]]
DEEP = [[0, *range(2, 16)], [0, 1]]
STAR = [[0, node] for node in range(1, 16)]


def tiles_per_split(start: int, depth: int, splits: int) -> int:
    """What the chain's split of the keys gives the four-token unit of row ``depth``."""
    keys = start + depth // UNIT_TOKENS * UNIT_TOKENS + UNIT_TOKENS
    return ceil(ceil(keys / SPLIT_TILE) / splits)


# Block starts and the trees to check there. The first block starts just before the switch, so
# its split kernel runs unsplit. From 4,340 and 4,345 the chain's later rows use one more tile
# per split; 4,597 puts the split boundary at 4,608 inside the block.
STARTS = {
    SPLIT_MIN_KEYS - 1: [LINEAR, BRANCHES],
    SPLIT_MIN_KEYS: [LINEAR, BRANCHES, DEEP, STAR],
    SPLIT_MIN_KEYS + 5: [LINEAR, BRANCHES],
    SPLIT_MIN_KEYS + 23: [BRANCHES, DEEP],
    4340: [LINEAR, BRANCHES],
    4345: [LINEAR, BRANCHES],
    4597: [LINEAR, BRANCHES, DEEP],
    2 * SPLIT_MIN_KEYS - 16: [LINEAR, BRANCHES],
}


@pytest.mark.parametrize("fmt", ["bf16", "nvfp4"])
@pytest.mark.parametrize("oversized", [False, True])
@torch.no_grad()
def test_split_tree_matches_split_chains(models, fmt, oversized, monkeypatch):  # noqa: F811
    """Each branch's rows equal the split chain's over the same linear history bit for bit,
    except past the depth where the chain's own block changes its tiles per split."""
    weights = models.weights(FORMATS[fmt])
    config, taps = weights.config, (0, 1)
    cache = ref.Cache.empty(config, 2 * SPLIT_MIN_KEYS, device=models.device)
    tree = layer.Layers(config, weights.layers, cache, 16, taps, tree=True)
    chain = layer.Layers(config, weights.layers, cache, 16, taps)
    assert [(op.tree, op.full) for op in tree.split_ops] == [(True, False), (True, True)]
    assert tree.split_from == chain.split_from == SPLIT_MIN_KEYS
    ids = torch.randint(3, config.vocab_size - 1, (16,), device=models.device)
    x = ref.rms_norm(weights.embed[ids], config.rms_norm_eps)
    pos = torch.zeros(1, device=models.device, dtype=torch.long)
    paths = paths_for(*LINEAR).to(models.device)
    with monkeypatch.context() as patch:
        if oversized:
            reject_full_grid(tree, patch)
        tree(x.clone(), pos, _paths=paths)
    with monkeypatch.context() as patch:
        if oversized:
            reject_full_grid(chain, patch)
        chain(x.clone(), pos)
    assert tree.ctas == chain.ctas == (136 if oversized else 148)
    _, hf = models.recipe(fmt)
    check_branches(tree, chain, weights, hf, cache, ids, pos, paths, STARTS, SPLITS)


@pytest.mark.parametrize("weight_format", ["bf16", "w4a4"])
@torch.no_grad()
def test_spark_split_tree(weight_format, spark_grid):  # noqa: F811
    c, hf, weights = spark_model(weight_format)
    cache = ref.Cache.empty(c, 8448, device="cuda")
    tree = layer.Layers(c, weights.layers, cache, 16, (0, 1), tree=True)
    chain = layer.Layers(c, weights.layers, cache, 16, (0, 1))
    ids = torch.randint(3, c.vocab_size - 1, (16,), device="cuda")
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    paths = paths_for(*LINEAR).cuda()
    # With six 32-key ranges, the block at 8,245 straddles a multiple of 192.
    starts = {
        0: [LINEAR],
        37: [BRANCHES],
        8192: [LINEAR, STAR],
        8213: [BRANCHES, DEEP],
        8245: [LINEAR, BRANCHES],
    }
    check_branches(tree, chain, weights, hf, cache, ids, pos, paths, starts, 6)


def check_branches(tree, chain, weights, hf, cache, ids, pos, paths, starts, splits):
    tree.split = chain.split = True
    x = ref.rms_norm(weights.embed[ids], weights.config.rms_norm_eps)
    rows = x.clone()
    graph, actual = record(lambda: tree(x.clone(), pos, _paths=paths))
    linear, expected = record(lambda: chain(rows.clone(), pos))
    names = [n for n in _graph_names(graph) if "glimmer_layer_target" in n]
    suffix = "_full" if splits == SPLITS else "_spark_split"
    assert [("_tree" in n, suffix in n) for n in names] == [(True, False), (True, True)]

    # Only the B200 split kernel switches back to unsplit at short prefixes.
    threshold = SPLIT_MIN_KEYS if splits == SPLITS else 0
    seen = {True: 0, False: 0}
    for start, trees in starts.items():
        for plane in (cache.k, cache.v):
            plane[:, :start].normal_()
            # The sliding layer must not read keys that left every window.
            plane[0, : max(0, start + 1 - WINDOW)] = torch.nan
        pos.fill_(start)
        for branches in trees:
            paths.copy_(paths_for(*branches))
            cache.k[:, start:] = cache.v[:, start:] = torch.nan
            tree.scratch[-1].fill_(torch.nan)
            graph.replay()
            assert tree.scratch[-1].isnan().all() == (start < threshold)
            result = actual.clone()
            stored = [plane[:, start : start + 16].clone() for plane in (cache.k, cache.v)]
            for branch in branches:
                rows.copy_(x[branch + [0] * (16 - len(branch))])
                cache.k[:, start:] = cache.v[:, start:] = torch.nan
                linear.replay()
                # Depths only grow along a branch, and so do the chain's tiles per split.
                same = sum(
                    start < threshold
                    or tiles_per_split(start, d, splits) == tiles_per_split(start, 0, splits)
                    for d in range(len(branch))
                )
                seen[True] += same
                seen[False] += len(branch) - same
                assert torch.equal(result[branch[:same]], expected[:same]), (start, branch)
                # The sliding layer never splits, and neither K nor V depends on attention.
                assert torch.equal(result[branch, 0], expected[: len(branch), 0])
                for packed, plane in zip(stored, (cache.k, cache.v), strict=True):
                    assert torch.equal(packed[:, branch], plane[:, start : start + len(branch)])
            if branches == LINEAR:
                twin = ref.Cache(cache.k.clone(), cache.v.clone())
                high, _, _ = oracle(hf, x, twin, start)
                _, low = ref.ReferenceTarget(weights, twin, 16, (0, 1))(ids, pos)
                assert_bf16_accuracy(result, low, high.flip(1))

        # A rejected sibling's NaN must not reach a branch through a zero probability.
        paths.copy_(paths_for(*BRANCHES))
        graph.replay()
        result = actual.clone()
        for branch in BRANCHES:
            siblings = [node for node in range(16) if node not in branch]
            clean = x[siblings].clone()
            x[siblings] = torch.nan
            graph.replay()
            assert torch.equal(actual[branch], result[branch])
            x[siblings] = clean
    assert all(seen.values())


def record(step):
    """A graph of ``step`` that keeps its nodes for ``_graph_names``, and its output."""
    step()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        output = step()
    graph.instantiate()
    return graph, output


@pytest.mark.parametrize("sampling", [GREEDY, Sampling(0.05)], ids=["greedy", "sampled"])
@pytest.mark.parametrize("fmt", ["bf16", "nvfp4"])
@torch.no_grad()
def test_chat_keeps_the_tree_past_the_split(
    models,  # noqa: F811
    fmt,
    sampling,
    tmp_path,
    monkeypatch,
):
    """A reply that starts before 4,096 keys and ends after them decodes with the tree in both
    of the chat's graphs. After each step the split or unsplit chain, fed the emitted tokens
    from the same block start, gives the same tokens and leaves the same K/V in both caches."""
    options = replace(chat_options(models, FORMATS[fmt], tmp_path, monkeypatch), tree=True)
    model = chat.load_chat_model(tmp_path, options, device=models.device)
    conversation = driver.Chat(model)
    assert model.long_prefix == SPLIT_MIN_KEYS
    step = model.backend.decode.tree
    assert set(step.kernels()) <= set(model.backend.kernels())  # compiled before a request
    # The random assistant rarely guesses a token, so script the drafts: the target's own
    # continuation down one branch, with other children of the root between its nodes.
    branch = [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15]
    siblings = [node for node in range(16) if node not in branch]
    paths = paths_for(branch, *([0, node] for node in siblings)).to(models.device)
    drafts = torch.zeros(15, device=models.device, dtype=torch.long)
    monkeypatch.setattr(step.head, "tree", lambda h, anchor: (drafts, paths))
    planes = (model.cache.k, model.cache.v, model.drafter.cache.k, model.drafter.cache.v)
    counts = {False: [], True: []}
    decoder = conversation.decoder

    def checked(sampling):
        run, token, out = decoder(sampling)

        def replay(position: int):
            split = position >= SPLIT_MIN_KEYS
            start = conversation.pos.long() + 1
            assert start.item() == position
            model.target.layers.split = split
            block = token.new_zeros(16)
            block[0] = anchor = token.item()
            for depth in range(1, len(branch)):
                logits, _ = model.target(block, start)
                block[depth] = logits[depth - 1].argmax()
            for node in siblings:
                drafts[node - 1] = (block[1] + node) % VOCAB
            drafts[torch.tensor(branch[1:]) - 1] = block[1 : len(branch)]

            step.target.layers.scratch[-1].fill_(torch.nan)
            run(position)
            assert step.target.layers.scratch[-1].isnan().all() == (not split)
            count, *words = out[0].tolist()
            counts[split].append(count)
            assert conversation.pos.item() == position + count - 1
            assert token.item() == words[count - 1]

            committed = slice(position, position + count)
            stored = [plane[:, committed].clone() for plane in planes]
            block.zero_()
            block[:count] = block.new_tensor([anchor, *words[: count - 1]])
            logits, features = model.target(block, start)
            if sampling.temperature <= 0:
                assert logits[:count].argmax(-1).tolist() == words[:count]
            positions = torch.arange(position, position + 16, device=models.device)
            model.drafter.kv(model.drafter.context(features), positions)
            for plane, expected in zip(planes, stored, strict=True):
                assert torch.equal(plane[:, committed], expected)
            model.target.layers.split = False

        return replay, token, out

    monkeypatch.setattr(conversation, "decoder", checked)
    torch.manual_seed(5)
    prompt = torch.randint(3, VOCAB - 1, (SPLIT_MIN_KEYS - 40,)).tolist()
    reply = conversation.generate(prompt, 120, sampling, lambda *_: True)
    assert len(reply.tokens) == 120
    for split, accepted in counts.items():
        assert max(accepted) > 1, (split, accepted)


@torch.no_grad()
def test_nvfp4_kv_trees_do_not_split(models):  # noqa: F811
    weights = models.weights(FORMATS["nvfp4"])
    device = models.device
    cache = ref.Cache.empty(weights.config, 2 * SPLIT_MIN_KEYS, device=device, kv=NVFP4)
    assert layer.Layers(weights.config, weights.layers, cache, 16, tree=True).split_from is None

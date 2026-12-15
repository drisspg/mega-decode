"""Device-side MTP correction, including prefix-ring wrap and rejected provisional index rows."""

from dataclasses import replace

import pytest
import torch

from mega_decode.megakernel.bench_support import capture
from mega_decode.qwen4 import mtp, ref
from mega_decode.qwen4.mtp_kernel import MTPMegakernel
from mega_decode.qwen4.mtp_repair import MTPRepair

from . import test_qwen4_mtp_kernel as mtp_cases
from .qwen4_tiny import fp32_copy

draft = mtp_cases.draft
pytestmark = pytest.mark.usefixtures("requires_qwen4_gpu", "fp32_bf16_matmul_reductions")


def check_rows(actual, low, high):
    # Each individual KV head/row or QSA row gets its own FP32 max and RMS budget.
    a, b, h = (x.double().flatten(end_dim=-2) for x in (actual, low, high))
    slack = torch.finfo(torch.float32).eps * h.abs().amax(-1).clamp_min(1)
    for metric in (lambda x: x.abs().amax(-1), lambda x: x.square().mean(-1).sqrt()):
        error, baseline = metric(a - h), metric(b - h)
        assert (error <= 2 * baseline + slack).all(), (error, baseline)


@torch.no_grad()
def test_prefill_commit_restores_wrapped_prefix_and_successor(draft):
    ids, hidden, rows = mtp_cases.target_history(draft, 48)
    actual, low = (mtp.MTPDrafter(draft, ids, 1) for _ in range(2))
    high = mtp.MTPDrafter(fp32_copy(draft), ids, 1)
    high.cache = fp32_copy(high.cache)
    for chunk in (slice(0, 36), slice(36, 37)):
        actual.prefill_commit(hidden[chunk], rows[chunk])
        low.commit(hidden[chunk], rows[chunk])
        high.commit(hidden[chunk].float(), rows[chunk])
        torch.testing.assert_close(actual.features, low.features, atol=0, rtol=0)
        for name in ("k", "v", "index_k", "index_groups"):
            check_rows(*(getattr(x.cache, name) for x in (actual, low, high)))


@torch.no_grad()
@pytest.mark.parametrize("tokens", [2, 3, 4])
def test_repair_graphed_rows_against_fp32_and_eager(draft, tokens):
    length = 48
    ids, hidden, rows = mtp_cases.target_history(draft, length)
    actual, low = (mtp.MTPDrafter(draft, ids, tokens - 1) for _ in range(2))
    high = mtp.MTPDrafter(fp32_copy(draft), ids, tokens - 1)
    high.cache = fp32_copy(high.cache)
    features, positions = hidden[:tokens].clone(), rows[:tokens].clone()
    repair = MTPRepair(actual)
    graph = capture(lambda: repair(features, positions), reps=1, device=positions.device)
    # Capture-time writes must not survive resetting the state before replay.
    actual.features.zero_()
    for name in ("k", "v", "index_k", "index_groups"):
        getattr(actual.cache, name).zero_()
    # Row zero and the dummy last slot, both sides of group/ring wrap, full capacity, rewind.
    for start in (0, 1, 4, ref.CONV_RING - 1, length - tokens, ref.CONV_RING - 2):
        positions.copy_(rows[start : start + tokens])
        features.copy_(hidden[start : start + tokens]).neg_()
        ids[start : start + tokens].add_(1).remainder_(draft.decoder.config.vocab_size)
        graph.graph.replay()
        low.commit(features, positions)
        high.commit(features.float(), positions)
        torch.testing.assert_close(actual.features, low.features, atol=0, rtol=0)
        for name in ("k", "v", "index_k", "index_groups"):
            check_rows(*(getattr(x.cache, name) for x in (actual, low, high)))


@pytest.mark.parametrize(
    "history",
    [
        pytest.param(lambda ids: ids[::2], id="nonunit-stride"),
        pytest.param(lambda ids: ids.view(2, -1), id="not-vector"),
        pytest.param(lambda ids: ids.float(), id="not-token-ids"),
        pytest.param(lambda ids: ids.to("meta"), id="wrong-device"),
    ],
)
def test_repair_rejects_invalid_target_history(draft, history):
    ids = torch.arange(8, device=draft.decoder.embed.device)
    context = mtp.MTPDrafter(draft, history(ids), 1)
    with pytest.raises(ValueError, match="target_tokens"):
        MTPRepair(context)


@pytest.mark.parametrize(
    "name,invalid_norm",
    [
        pytest.param("pre_fc_norm_hidden", lambda t: t[:-1], id="shape"),
        pytest.param("pre_fc_norm_embedding", lambda t: t.float(), id="dtype"),
        pytest.param("pre_fc_norm_hidden", lambda t: t.to("meta"), id="device"),
        pytest.param(
            "pre_fc_norm_embedding", lambda t: t.new_empty(2 * t.numel())[::2], id="stride"
        ),
        pytest.param(
            "pre_fc_norm_hidden", lambda t: t.new_empty(t.numel() + 1)[1:], id="alignment"
        ),
    ],
)
def test_repair_rejects_invalid_norm_operand(draft, name, invalid_norm):
    weights = replace(draft, **{name: invalid_norm(getattr(draft, name))})
    ids = torch.zeros(4, dtype=torch.long, device=draft.decoder.embed.device)
    context = mtp.MTPDrafter(weights, ids, 1)
    with pytest.raises(ValueError, match=name):
        MTPRepair(context)


@torch.no_grad()
def test_repair_reuses_kernels_across_block_sizes_and_capacities(draft, triton_compiles):
    # One QSA group (all T rows wrap into it), multiple groups, and a non-16-aligned length.
    high_weights = fp32_copy(draft)
    for tokens, length in ((3, 4), (2, 32), (4, 44)):
        ids, features, _ = mtp_cases.target_history(draft, length)
        actual, low = (mtp.MTPDrafter(draft, ids, tokens - 1) for _ in range(2))
        positions = torch.arange(2 * tokens, device=ids.device)[::2].floor_divide_(2)
        features = features[:tokens].T.contiguous().T
        high = mtp.MTPDrafter(high_weights, ids, tokens - 1)
        high.cache = fp32_copy(high.cache)
        MTPRepair(actual)(features, positions)
        low.commit(features, positions)
        high.commit(features.float(), positions)
        torch.testing.assert_close(actual.features, low.features, atol=0, rtol=0)
        for name in ("index_k", "index_groups"):
            check_rows(*(getattr(x.cache, name) for x in (actual, low, high)))
        if length == 4:
            first = triton_compiles.copy()
            assert first["_write_cache"] == 1
        else:
            assert triton_compiles == first


@torch.no_grad()
def test_proposals_after_partial_accept_and_resumed_prefix(draft):
    tokens, start, length = 3, ref.CONV_RING + 1, 48
    ids, hidden, rows = mtp_cases.target_history(draft, length)
    decoder = MTPMegakernel(draft, ids, tokens - 1)
    repair = MTPRepair(decoder.context)
    decoder.context.commit(hidden[:start], rows[:start])
    positions, features = (
        rows[start : start + tokens].clone(),
        hidden[start : start + tokens].clone(),
    )
    pos, anchor = rows[start : start + 1].clone(), ids[start : start + 1].clone()
    commit = capture(lambda: repair(features, positions), reps=1, device=positions.device)
    propose = capture(lambda: decoder.propose(anchor, pos), reps=1, device=positions.device)
    # Script zero, partial and full acceptance, then resume a rewritten earlier prompt.
    for first, accepted in ((start, 0), (start + 1, 1), (start + 3, 2), (start - 3, 1)):
        block = slice(first, first + tokens)
        ids[block] = (ids[block] + 7) % draft.decoder.config.vocab_size
        hidden[block].neg_()
        positions.copy_(rows[block])
        features.copy_(hidden[block])
        commit.graph.replay()
        now = first + accepted + 1
        pos.fill_(now)
        anchor.copy_(ids[now : now + 1])
        propose.graph.replay()
        oracle = mtp.MTPDrafter(draft, ids, tokens - 1)
        oracle.commit(hidden[:now], rows[:now])
        expected = oracle.propose(anchor, pos)
        torch.testing.assert_close(propose.output, expected, atol=0, rtol=0)

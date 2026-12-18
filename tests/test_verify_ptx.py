"""The offline PTX gate's inventory and verdict, without running a compiler."""

from typing import get_args

import pytest
import torch

from mega_decode.glimmer import layer
from mega_decode.glimmer.head_sm100 import HeadKernel
from mega_decode.glimmer.target_sm100 import TargetKernel
from mega_decode.inkling.draft_backbone_kernel import DraftBackboneKernel
from mega_decode.inkling.draft_head_kernel import DraftHeadKernel
from mega_decode.inkling.head_kernel import InklingHeadKernel, compile_head_kernel
from mega_decode.inkling.multi_tc_kernel import InklingMultiTcVisitKernel
from mega_decode.inkling.visit_kernel import InklingVisitKernel
from mega_decode.megakernel.constants import SMEM_BYTES
from mega_decode.qwen4.tma_mlp import TmaMlpKernel
from mega_decode.qwen4.visit_kernel import IndexedVisitKernel
from mega_decode.runtime import Model
from tools.verify.ptx import Arch, Family, diff
from tools.verify.ptx_cases import identity, kernels
from tools.verify.ptx_triton import TritonBuild


def test_diff_pairs_by_identity_not_digest_or_position():
    before = {"gone": "a", "same": "b", "edit": "b"}
    after = {"edit": "c", "new": "a", "same": "b"}
    assert diff(before, after) == {
        "identical": ["same"],
        "changed": ["edit"],
        "added": ["new"],
        "removed": ["gone"],
    }


def test_same_symbol_preserves_both_production_precisions_but_rejects_checked_builds():
    head = InklingHeadKernel(2304, 200058, 1e-6, 30.0, smem_bytes=SMEM_BYTES)
    fp32 = head.with_settings(fp32_lm_head=True)
    assert head.get_name() == fp32.get_name()

    def key(op):
        return identity((compile_head_kernel, op, "sm_100a", op.final_norm))

    assert key(head) != key(fp32)
    with pytest.raises(ValueError, match="checked=True"):
        key(head.with_settings(checked=True))


@pytest.mark.parametrize("arch", get_args(Arch))
def test_compile_inventory_has_the_shipped_specializations(arch, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setenv("TRITON_DEFAULT_FP_FUSION", "1")
    sm100 = arch in ("sm_100a", "sm_103a")
    calls = kernels(arch, list(get_args(Family)))
    assert {key.rsplit("/", 1)[0] for key in calls} == {f"{arch}/{m}" for m in get_args(Model)}
    triton = [call for call in calls.values() if isinstance(call, TritonBuild)]
    # Both phases of MTP input normalization specialize for aligned and 8-byte-offset tokens.
    assert sum(call.source.name == "_norm_rows" for call in triton) == 4
    # Solo MTP repair uses int64 positions. The second batched int32 pair starts 8 bytes in.
    for name in ("_prepare", "_write_cache"):
        assert {
            (src.signature["Positions"], ["tt.divisibility", 16] in src.attrs.get((1,), ()))
            for src in (call.source for call in triton)
            if src.name == name
        } == {("*i64", True), ("*i32", True), ("*i32", False)}
    assert {call.options["num_stages"] for call in triton if call.source.name == "_commit_kv"} == (
        {2, 6} if sm100 else {2}
    )
    ops = [call[1] for call in calls.values() if isinstance(call, tuple)]
    for op in ops:
        if isinstance(
            op, (IndexedVisitKernel, TmaMlpKernel, layer.LayerKernel, TargetKernel, HeadKernel)
        ):
            assert op.alias_check == op.liveness_check == "strict", op.get_name()
    visits = [op for op in ops if isinstance(op, InklingVisitKernel)]
    assert {op.tokens for op in visits if getattr(op, "sequences", 1) == 1} == (
        {1, 2, 4, 8} if sm100 else {1, 2, 4}
    )
    batched = [op for op in visits if getattr(op, "sequences", 1) > 1]
    assert {(op.sequences, op.tokens) for op in batched} == {
        (2, 2),
        (3, 3),
        (4, 4),
        (2, 4),
        (3, 6),
        (4, 8),
        (2, 8),
    }
    assert all(op.compact == (not sm100 and op.tokens > 4) for op in batched)
    assert any(call.source.name == "_commit_kv_batch" for call in triton)
    assert any(isinstance(op, InklingMultiTcVisitKernel) for op in visits) == sm100
    assert {op.blocks for op in ops if isinstance(op, DraftBackboneKernel)} == {1, 2}
    assert {op.slots for op in ops if isinstance(op, DraftHeadKernel)} == (
        {42, 43, 48} if sm100 else {131}
    )
    assert any(isinstance(op, IndexedVisitKernel) for op in ops)
    assert {(op.tokens, op.fp8, op.stream_fp8) for op in ops if isinstance(op, TmaMlpKernel)} == {
        (t, fp8, fp8 and sm100) for t in (2, 3, 4, 6, 8) for fp8 in (True, False)
    }
    portable = [op for op in ops if isinstance(op, layer.LayerKernel)]
    assert {op.groups for op in portable if not op.draft and not op.independent} == {1, 2}
    rows = {"sm_100a": 152, "sm_103a": 148, "sm_121a": 64}[arch]
    assert {op.groups for op in portable if not op.draft and op.independent} == set(
        range(1, (rows + 7) // 8 + 1)
    )
    assert {op.groups for op in portable if op.draft and op.independent} == set(
        range(2, 2 * (rows // 16) + 1, 2)
    )
    assert {(op.greedy, op.ctas) for op in ops if isinstance(op, HeadKernel)} == (
        {(greedy, ctas) for greedy in (False, True) for ctas in (148, 152)} if sm100 else set()
    )
    targets = [op for op in ops if isinstance(op, TargetKernel)]
    if sm100:
        for ctas in (136, 148):
            grid = [op for op in targets if op.ctas == ctas]
            assert any(not op.mixed for op in grid)
            # Every layer recipe in nvidia/Muse-Glimmer-30B-NVFP4 @ 47818374.
            assert {
                "22222444",
                "44442444",
                "44444444",
                "11112222",
                "22222442",
                "22222222",
                "11112442",
                "22224444",
            } <= {"".join(map(str, op.factors)) for op in grid if op.mixed}
    else:
        assert not targets

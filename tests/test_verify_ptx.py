"""The offline PTX gate's inventory and verdict, without running a compiler."""

from typing import get_args

import pytest
import torch

from mega_decode.glimmer import layer
from mega_decode.glimmer.block import BlockKernel
from mega_decode.glimmer.commit_kv import CommitKVKernel
from mega_decode.glimmer.draft_sm100 import ContextKernel, DraftKernel
from mega_decode.glimmer.draft_sm100_quant import W4DraftKernel
from mega_decode.glimmer.draft_sm100_tmem import BatchDraftKernel
from mega_decode.glimmer.head_sm100 import DenseKeys, HeadKernel, WinnerKernel
from mega_decode.glimmer.mlp import Projection
from mega_decode.glimmer.target_sm100 import TargetKernel
from mega_decode.glimmer.target_sm100_quant import W4OnlyTarget
from mega_decode.inkling.draft_backbone_kernel import DraftBackboneKernel
from mega_decode.inkling.draft_head_kernel import DraftHeadKernel
from mega_decode.inkling.head_kernel import InklingHeadKernel, compile_head_kernel
from mega_decode.inkling.multi_tc_kernel import InklingMultiTcVisitKernel
from mega_decode.inkling.visit_kernel import InklingVisitKernel
from mega_decode.megakernel.constants import SMEM_BYTES
from mega_decode.megakernel.draft_selector import SelectorKernel
from mega_decode.megakernel.formats import BF16, NVFP4
from mega_decode.qwen4.tma_mlp import TmaMlpKernel
from mega_decode.qwen4.visit_kernel import IndexedVisitKernel
from mega_decode.runtime import Model
from tools.verify.ptx import Arch, Family, diff
from tools.verify.ptx_cases import GLIMMER_KV_RECIPES, GLIMMER_RECIPES, identity, kernels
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
    # Spark prefill consumes dense or FP8 gate-up and down weights directly.
    assert {key.split("/")[-1] for key in calls if "/qwen4_expert_256_" in key} == (
        set()
        if sm100
        else {
            f"qwen4_expert_256_{n}_{k}_{fmt}{suffix}"
            for n, k, suffix in ((1024, 2048, "_gather"), (2048, 512, ""))
            for fmt in ("bf16", "fp8", "fp8_long")
        }
    )
    # Both phases of MTP input normalization specialize for aligned and 8-byte-offset tokens.
    assert sum(call.source.name == "_norm_rows" for call in triton) == 4
    # Solo MTP repair uses int64 positions. The second batched int32 pair starts 8 bytes in.
    for name in ("_prepare", "_write_cache"):
        assert {
            (src.signature["Positions"], ["tt.divisibility", 16] in src.attrs.get((1,), ()))
            for src in (call.source for call in triton)
            if src.name == name
        } == {("*i64", True), ("*i32", True), ("*i32", False)}
    assert not any(call.source.name.startswith("_commit_") for call in triton)
    ops = [call[1] for call in calls.values() if isinstance(call, tuple)]
    checked = (
        IndexedVisitKernel,
        TmaMlpKernel,
        layer.LayerKernel,
        TargetKernel,
        HeadKernel,
        BlockKernel,
        DenseKeys,
        WinnerKernel,
        CommitKVKernel,
        Projection,
        ContextKernel,
        SelectorKernel,
    )
    for op in ops:
        if isinstance(op, checked):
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
    assert {
        "_quantize_nvfp4",
        "_nvfp4_embedding",
        "_grouped_conv",
        "_selector_walk",
        "_bidirectional_sliding_attn",
    } <= {call.source.name for call in triton}
    # W4A16 projections take no input scale. W4A4 ones load theirs.
    assert {
        call.source.signature["InputScale"] for call in triton if call.source.name == "_w4a16"
    } == {"constexpr", "*fp32"}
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
    assert {
        "44444555",
        "22222444",
        "44442444",
        "44444444",
        "11112222",
        "22222442",
        "22222222",
        "11112442",
        "22224444",
    } <= set(GLIMMER_RECIPES)
    for independent in (False, True):
        assert set(GLIMMER_RECIPES) <= {
            "".join(map(str, op.factors)) for op in portable if op.independent == independent
        }

    def recipe(op) -> str:
        return "".join(map(str, op.factors)) if op.mixed else ""

    # An NVFP4 KV cache: every row-major schedule for BF16 weights and Meta's NVFP4 recipe.
    kv = [op for op in portable if op.kv == NVFP4]
    assert not any(op.draft for op in kv)
    assert {(recipe(op), op.groups) for op in kv if not op.independent} == {
        (name, groups) for name in ("", *GLIMMER_KV_RECIPES) for groups in (1, 2)
    }
    assert {(recipe(op), op.groups) for op in kv if op.independent} == {
        (name, groups)
        for name in ("", GLIMMER_KV_RECIPES[0])
        for groups in range(1, (rows + 7) // 8 + 1)
    }
    # DFlash-2's noise layers: the portable schedule for one block and for one to four slots,
    # which SM100 and SM103 run below the B200 grid, and that grid's fixed schedules.
    drafts = [op for op in portable if op.draft]
    assert {(op.independent, op.groups, recipe(op)) for op in drafts} == {
        (slots > 0, 2 * max(slots, 1), name) for slots in range(5) for name in ("", "4444444")
    }
    assert {op.packed_draft for op in drafts if not op.independent and recipe(op)} == (
        {False} if sm100 else {False, True}
    )
    assert any(isinstance(op, DraftKernel) for op in ops) == sm100
    assert {op.fixed_tokens for op in ops if isinstance(op, BatchDraftKernel)} == (
        {16, 32, 48, 64} if sm100 else set()
    )
    assert {op.batch for op in ops if isinstance(op, W4DraftKernel)} == (
        set(range(5)) if sm100 else set()
    )
    commits = [op for op in ops if isinstance(op, CommitKVKernel)]
    contexts = [op for op in ops if isinstance(op, Projection) and op.norm_eps is not None]
    for factor in (1, 4):
        # One CTA per head, and on SM100 clusters that split the heads of short batches:
        # BF16 into 2 or 4 stripes, NVFP4 into 2 stripes over one or two blocks of rows.
        split = {
            1: {*((groups, 6, 2) for groups in (1, 2, 3)), *((g, 6, 4) for g in range(4, 9))},
            4: {*((groups, 6, 2) for groups in (1, 2, 3, 4)), (3, 6, 4), (4, 6, 4)},
        }[factor]
        assert {(op.groups, op.w.n, op.cluster.size) for op in commits if op.factor == factor} == (
            {(1, 2, 1), (2, 2, 1), (2, 6, 1), *split} if sm100 else {(1, 2, 1), (2, 2, 1)}
        )
        # As many slots as the widest group count that compiles without spills.
        widest = (9 if factor == 1 else 5) if sm100 else 3
        assert {op.groups for op in contexts if op.factor == factor} == set(range(1, widest + 1))
    assert any(isinstance(op, ContextKernel) for op in ops) == sm100
    assert {(op.sampling, op.tree) for op in ops if isinstance(op, SelectorKernel)} == {
        (False, False),
        (True, False),
        (False, True),
    }
    assert {(op.factor, op.tree_width) for op in commits if op.tree_width} == {(1, 256), (4, 256)}
    tree = [op for op in ops if isinstance(op, (TargetKernel, layer.LayerKernel)) and op.tree]
    assert {recipe(op) for op in tree} == {"", "44444555"}
    assert all(not op.independent and op.kv != NVFP4 for op in tree)
    split = {(recipe(op), op.ctas) for op in tree if isinstance(op, TargetKernel) and op.full}
    grids = {(factors, ctas) for factors in ("", "44444555") for ctas in (148, 136)}
    assert split == (grids if sm100 else set())
    spark = {(recipe(op), op.split_ctas) for op in tree if isinstance(op, layer.LayerKernel)}
    assert spark == (set() if sm100 else {(r, n) for r in ("", "44444555") for n in (0, 48)})
    assert any(isinstance(op, WinnerKernel) for op in ops)
    assert any(isinstance(op, DenseKeys) for op in ops)
    assert {(op.draft, op.source) for op in ops if isinstance(op, BlockKernel)} == {
        (draft, source) for draft in (False, True) for source in ("bf16", "nvfp4", "norm")
    }
    # Target logits and argmax cover 16, 32 and 64 rows (48 pads to 64). Draft top-16
    # covers 15, 30 and, in two waves of CTAs, 60 rows. Test B200 and GB300 grids.
    assert {
        (op.greedy, op.topk, op.rows, op.ctas) for op in ops if isinstance(op, HeadKernel)
    } == (
        {
            (greedy, topk, rows, waves * sms)
            for sms in (148, 152)
            for greedy, topk, rows, waves in (
                (False, False, 16, 1),
                (True, False, 16, 1),
                (False, False, 32, 1),
                (True, False, 32, 1),
                (False, False, 64, 1),
                (True, False, 64, 1),
                (False, True, 16, 1),
                (False, True, 32, 1),
                (False, True, 64, 2),
            )
        }
        if sm100
        else set()
    )
    targets = [op for op in ops if isinstance(op, TargetKernel)]
    if sm100:
        for ctas in (136, 148):
            assert {
                (op.batch, recipe(op), op.kv, op.full)
                for op in targets
                if op.ctas == ctas and op.independent
            } == {
                (slots, name, kv, full)
                for slots in range(1, 5)
                for name, kv in (("", BF16), ("44444555", BF16), ("44444555", NVFP4))
                for full in (False, True)
            }
            grid = [op for op in targets if op.ctas == ctas and not op.independent]
            assert {op.full for op in grid if not op.mixed and op.kv == BF16} == {False, True}
            assert {(recipe(op), op.full) for op in grid if op.kv == NVFP4} == {
                ("", False),
                *((name, full) for name in GLIMMER_KV_RECIPES for full in (False, True)),
            }
            assert {
                op.full
                for op in grid
                if isinstance(op, W4OnlyTarget) and op.factors == (4,) * 5 + (5,) * 3
            } == {False, True}
            assert set(GLIMMER_RECIPES) <= {
                "".join(map(str, op.factors)) for op in grid if op.mixed
            }
    else:
        assert not targets

"""A real Warpdrive compile key tracks device helpers, not unrelated model entry points."""

import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from typing import get_args

import pytest
import torch
from attn_gym.warpdrive.cache import CompileTarget, precompile_calls
from attn_gym.warpdrive.cache._key import make_key

import mega_decode
from mega_decode.qwen4.head_kernel import RowGemv
from tools.verify.ptx import Family
from tools.verify.ptx_cases import kernels


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (12, 1)])
def test_precompile_and_launch_share_disk_keys(capability, monkeypatch):
    """Warpdrive pickles the pending arguments as one batch for its compiler workers."""
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    target = CompileTarget("cuda", capability=capability)
    calls = kernels(target.gpu_arch, list(get_args(Family)), triton=False)
    batch = [call[1:] for call in calls.values()]
    workers = pickle.loads(pickle.dumps(batch, protocol=pickle.HIGHEST_PROTOCOL))
    for (name, call), worker in zip(calls.items(), workers, strict=True):
        fn = call[0]
        assert make_key(fn, call[1:], {}, target) == make_key(fn, worker, {}, target), name


def test_cold_worker_builds_are_visible_to_launcher(gpus, tmp_path, monkeypatch):
    """A fresh compiler process publishes both row kernels without running them."""
    gpus({0: (12, 1)})
    monkeypatch.setenv("WARPDRIVE_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("CUTE_DSL_NO_CACHE", raising=False)
    device = torch.device("cuda", 0)
    calls = RowGemv(256, device=device).kernels() + RowGemv(512, device=device).kernels()
    assert not any(fn.is_cached(*args) for fn, *args in calls)
    precompile_calls(calls, workers=1, timeout=60)
    assert all(fn.is_cached(*args) for fn, *args in calls)


def test_transitive_model_edit_changes_compile_key(tmp_path: Path):
    package = tmp_path / "mega_decode"
    shutil.copytree(
        Path(mega_decode.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__")
    )

    def namespaces() -> list[str]:
        # Fingerprints are memoized per process; inspect a fresh launch, without compiling.
        return subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "from mega_decode.qwen4.visit_kernel import compile_visit; "
                    "from mega_decode.inkling.visit_kernel import compile_visit_kernel; "
                    "from mega_decode.inkling.draft_ctx_kernel import compile_draft_ctx_kernel; "
                    "from mega_decode.inkling.draft_backbone_kernel import compile_draft_backbone_kernel; "
                    "from mega_decode.inkling.draft_head_kernel import compile_draft_head_kernel; "
                    "from mega_decode.inkling.prefill_act_quant_kernel import compile_act_quant; "
                    "from mega_decode.glimmer.layer import compile_layer; "
                    "from mega_decode.glimmer.mlp import compile_projection; "
                    "from mega_decode.glimmer.prefill_gemm import compile_gemm; "
                    "print(compile_visit.cache_namespace(), compile_visit_kernel.cache_namespace(), "
                    "compile_layer.cache_namespace(), compile_projection.cache_namespace(), "
                    "compile_draft_ctx_kernel.cache_namespace(), "
                    "compile_draft_backbone_kernel.cache_namespace(), "
                    "compile_draft_head_kernel.cache_namespace(), "
                    "compile_act_quant.cache_namespace(), compile_gemm.cache_namespace())"
                ),
            ],
            cwd=tmp_path,
            text=True,
            timeout=90,
        ).split()

    before = namespaces()
    for unrelated in (package / "cli.py", package / "qwen4/bench.py"):
        with unrelated.open("a") as source:
            source.write("\n# Unrelated presentation change.\n")
    assert namespaces() == before
    # The Glimmer context projection imports the shared DFlash-2 weight layout, not the target.
    with (package / "megakernel/dflash.py").open("a") as helper:
        helper.write("\n# New revision of the shared assistant weights.\n")
    after_dflash = namespaces()
    assert after_dflash[:3] == before[:3] and after_dflash[3] != before[3]
    before = after_dflash
    # Inkling and Glimmer both patch instruction prefetch tables in native objects.
    with (package / "megakernel/_prefetch_cubin.py").open("a") as patcher:
        patcher.write("\n# New revision of the native export format.\n")
    qwen, inkling, glimmer, projection, *drafts, _, _ = namespaces()
    assert qwen == before[0] and inkling != before[1]
    assert glimmer != before[2] and projection == before[3]
    # Inkling's visit and all three DSpark launches read the same register budgets.
    with (package / "inkling/registers.py").open("a") as budgets:
        budgets.write("\n# New warpgroup budgets.\n")
    after_budgets = namespaces()
    assert after_budgets[1] != inkling
    assert all(a != b for a, b in zip(drafts, after_budgets[4:7], strict=True))
    assert after_budgets[0] == qwen and after_budgets[2:4] == [glimmer, projection]
    # visit_kernel -> qwen4.common -> megakernel.gemv
    with (package / "megakernel/gemv.py").open("a") as helper:
        helper.write("\n# New revision of the transitive device code.\n")
    assert namespaces()[0] != qwen
    with (package / "megakernel/multi_gemv.py").open("a") as helper:
        helper.write("\n# New revision of the block MMA helper.\n")
    before_attention = namespaces()
    assert before_attention[2] != glimmer
    with (package / "glimmer/layer_attention.py").open("a") as helper:
        helper.write("\n# New revision of the in-layer attention helper.\n")
    after_attention = namespaces()
    assert after_attention[:2] == before_attention[:2]
    assert after_attention[2] != before_attention[2]
    after_target = after_attention
    for source in ("target_sm100.py", "target_sm100_quant.py"):
        with (package / "glimmer" / source).open("a") as target:
            target.write("\n# New revision of the tensor-core target.\n")
        previous = after_target
        after_target = namespaces()
        assert after_target[2] != previous[2]
        assert after_target[3] == previous[3]
        assert after_target[-1] == previous[-1]
    # LayerKernel and the context projection both import layer_quant.
    with (package / "glimmer/draft_packing.py").open("a") as helper:
        helper.write("\n# New revision of the packed draft layout.\n")
    after_packing = namespaces()
    assert after_packing[:2] == after_target[:2]
    assert after_packing[2] != after_target[2] and after_packing[3] != after_target[3]
    # The B200 draft and context share projection device helpers.
    with (package / "glimmer/draft_sm100.py").open("a") as draft:
        draft.write("\n# New revision of the 48-row tiles.\n")
    after_draft = namespaces()
    assert after_draft[2] != after_packing[2]
    assert after_draft[3] != after_packing[3]
    assert after_draft[:2] == after_attention[:2]
    # Qwen4's indexed visit, Glimmer layers and both DSpark rotations, not Inkling's target.
    with (package / "megakernel/rope.py").open("a") as helper:
        helper.write("\n# New revision of the rotary rounding rules.\n")
    after_rope = namespaces()
    qwen, inkling, glimmer, _, ctx, backbone, head, _, _ = after_rope
    assert qwen != after_draft[0] and inkling == after_draft[1]
    assert glimmer != after_draft[2]
    assert ctx != after_draft[4] and backbone != after_draft[5] and head == after_draft[6]
    # The one-token visits, Glimmer layer and Inkling prefill activations all decode pairs.
    with (package / "megakernel/quant_gemv.py").open("a") as helper:
        helper.write("\n# New revision of the packed-code decoder.\n")
    after_decode = namespaces()
    for i in (0, 1, 2, 7):
        assert after_decode[i] != after_rope[i]
    # Inkling visit, Glimmer layer and projection (via draft_sm100), and DSpark backbone
    # depend on the shared window bounds.
    with (package / "megakernel/attention.py").open("a") as helper:
        helper.write("\n# New revision of the shared window bounds.\n")
    after_shared = namespaces()
    changed = {i for i, key in enumerate(after_shared) if key != after_decode[i]}
    assert changed == {1, 2, 3, 5}
    # Both prefill and decode trace the same MMA constructor and activation rounding.
    previous = after_shared
    for source in ("megakernel/tc_mma.py", "glimmer/nvfp4_quant.py"):
        with (package / source).open("a") as helper:
            helper.write("\n# New revision of the shared device helper.\n")
        current = namespaces()
        assert current[2] != previous[2] and current[-1] != previous[-1]
        previous = current
    with (package / "glimmer/prefill_launch.py").open("a") as helper:
        helper.write("\n# New revision of the prefill launch.\n")
    after_launch = namespaces()
    assert after_launch[:-1] == previous[:-1] and after_launch[-1] != previous[-1]

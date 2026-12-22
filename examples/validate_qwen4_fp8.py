"""Compare short-prompt logits to Transformers cff9901's native Qwen4 FP8 model.

Run ``hf`` and ``compare`` in separate processes: neither needs two model copies. ``hf``
requires cff9901 on PYTHONPATH and its optional accelerate and kernels packages. Plain ``compare``
needs neither; ``compare --native-experts`` additionally checks the loader and non-expert path
with HF's actual expert kernel. Use the same local checkpoint and trajectories in both commands.
The standalone W8A8 oracle models SM100 decode. Batched prefill uses W8A16 on both
architectures. Native HF uses W8A8.
No BF16 model is substituted for missing HF kernels.
"""

import hashlib
import inspect
import json
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import typer

from mega_decode.command_line import Command, Group, check_arguments

app = typer.Typer(cls=Group, rich_markup_mode=None)

TRAJECTORIES = Path(__file__).with_name("qwen4_trajectories.json")


@app.command(cls=Command)
def hf(checkpoint: Path, output: Path, trajectories: Path = TRAJECTORIES):
    model = load_hf_fp8(checkpoint, current_device())
    logits = {}
    for name, ids in prompts(trajectories).items():
        x = torch.tensor([ids], device=model.device)
        y = model(x, use_cache=True).logits[0].cpu().contiguous()
        if not y.isfinite().all():
            raise ValueError(f"HF produced nonfinite logits for {name}")
        logits[name] = y
        print(f"{name}: {len(ids)} rows, last top1={y[-1].argmax().item()}", flush=True)
    save_file(logits, output, metadata=source_hashes(checkpoint, trajectories))


@app.command(cls=Command)
def compare(
    checkpoint: Path,
    hf_logits: Path,
    trajectories: Path = TRAJECTORIES,
    native_experts: bool = False,
):
    """Compare eager oracle (every row) and production prefill (last logits) to native HF."""
    cases = prompts(trajectories)
    with safe_open(hf_logits, framework="pt") as scores:
        if scores.metadata() != source_hashes(checkpoint, trajectories):
            raise ValueError("checkpoint or trajectory fixture differs from HF recording")
        if set(scores.keys()) != cases.keys():
            raise ValueError("HF logits and trajectory case names must match")
        expected = {name: scores.get_tensor(name) for name in cases}
    kernels = native_expert_kernels() if native_experts else None
    weights = ref.load_qwen4_weights(checkpoint, device=current_device())
    if not weights.fp8:
        raise ValueError("expected an FP8 checkpoint")
    for name, ids in cases.items():
        group = weights.config.index_group
        capacity = (len(ids) + group - 1) // group * group
        tokens = torch.tensor(ids, device=weights.embed.device)
        empty_cache = partial(ref.Qwen4Cache.empty, weights.config, capacity, device=tokens.device)
        eager = ref.forward_tokens(
            weights, tokens, 0, empty_cache(), all_logits=True,
            kernels=fp8_experts.KERNELS,
        ).cpu()  # fmt: skip
        batch = prefill.prefill_prompt(weights, empty_cache(), ids, 0)[None].cpu()
        target = expected[name].float()
        if kernels is not None:
            native = ref.forward_tokens(
                weights, tokens, 0, empty_cache(), all_logits=True, kernels=kernels
            )
            torch.testing.assert_close(native.cpu(), target, atol=0, rtol=0)
            print(f"{name}: native experts with standalone loader and oracle matched HF bitwise")
        for mode, y, want in (("oracle", eager, target), ("prefill", batch, target[-1:])):
            if y.shape != want.shape or not y.isfinite().all() or not want.isfinite().all():
                raise ValueError(f"invalid {mode} comparison for {name}")
            ref_logp, logp = want.double().log_softmax(-1), y.double().log_softmax(-1)
            print(json.dumps({
                "case": name, "path": mode, "rows": len(y),
                "top1_matches": int((y.argmax(-1) == want.argmax(-1)).sum()),
                "mean_kl_hf_to_model": (ref_logp.exp() * (ref_logp - logp)).sum(-1).mean().item(),
                "max_abs": (y - want).abs().max().item(),
            }), flush=True)  # fmt: skip


if __name__ == "__main__":
    check_arguments(app)  # --help and mistyped options exit here, before the slow imports

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from mega_decode.megakernel.device import current_device
from mega_decode.qwen4 import fp8_experts, prefill, ref


def prompts(path: Path) -> dict[str, list[int]]:
    cases = json.loads(path.read_text())["cases"]
    if not cases or not all(case["prompt_ids"] for case in cases.values()):
        raise ValueError("need nonempty trajectory prompts")
    return {name: case["prompt_ids"] for name, case in cases.items()}


def source_hashes(checkpoint: Path, trajectories: Path) -> dict[str, str]:
    return {
        "checkpoint": checkpoint.name,
        "config_sha256": hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest(),
        "trajectories_sha256": hashlib.sha256(trajectories.read_bytes()).hexdigest(),
    }


def load_hf_expert_kernel() -> None:
    from transformers.integrations.finegrained_fp8 import load_finegrained_fp8_kernel

    # Cache the native FP8 kernel, but use HF's torch GDN/conv fallback as in the BF16 oracle.
    os.environ["USE_HUB_KERNELS"] = "1"
    try:
        kernel = load_finegrained_fp8_kernel()
    finally:
        os.environ["USE_HUB_KERNELS"] = "0"
    source = Path(inspect.getfile(kernel.grouped_matmul))
    print(
        f"HF grouped FP8: {source} (sha256={hashlib.sha256(source.read_bytes()).hexdigest()})",
        flush=True,
    )


def load_hf_fp8(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    """Load HF's native FP8 model onto ``device``, rejecting missing weights and silent
    dequantization."""
    from transformers import Qwen4MoeForConditionalGeneration
    from transformers.integrations.finegrained_fp8 import FP8Embedding, FP8Experts

    # Transformers checks the FP8 kernels against the current GPU's capability.
    with torch.cuda.device(device):
        load_hf_expert_kernel()
        model, info = Qwen4MoeForConditionalGeneration.from_pretrained(
            checkpoint, device_map=device, dtype=torch.bfloat16, attn_implementation="eager",
            experts_implementation="grouped_mm", output_loading_info=True,
        )  # fmt: skip
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"HF did not load the complete model: {key}={info[key]}")
    layers = model.model.language_model.layers
    for layer in layers:
        experts = layer.mlp.experts
        if (
            not isinstance(experts, FP8Experts)
            or experts.gate_up_proj.dtype != torch.float8_e4m3fn
            or experts.down_proj.dtype != torch.float8_e4m3fn
            or experts.gate_up_proj_scale_inv.dtype != torch.float32
            or experts.down_proj_scale_inv.dtype != torch.float32
        ):
            raise ValueError("HF did not retain E4M3 expert weights and FP32 scales")
    if not any(
        isinstance(m, FP8Embedding) and m.weight.dtype == torch.float8_e4m3fn
        for m in model.modules()
    ):
        raise ValueError("HF did not retain the FP8 n-gram embedding")
    return model


def native_expert_kernels() -> ref.Kernels:
    """Replace only the routed projections/combine in our loaded model with native HF FP8."""
    from transformers.integrations.finegrained_fp8 import fp8_grouped_mm_experts_forward

    load_hf_expert_kernel()

    def swiglu(x: torch.Tensor) -> torch.Tensor:
        gate, up = x.chunk(2, -1)
        return F.silu(gate) * up

    def moe(config: ref.Qwen4Config, w: ref.Moe, x: torch.Tensor) -> torch.Tensor:
        weights, ids = ref.route(config, w, x)
        experts = SimpleNamespace(
            num_experts=config.num_experts, activation_scheme="dynamic", block_size=[128, 128],
            has_gate=True, has_post_expert_norm=False, _is_expert_parallel=False, _apply_gate=swiglu,
            gate_up_proj=w.gate_up, gate_up_proj_scale_inv=w.gate_up_scale,
            down_proj=w.down, down_proj_scale_inv=w.down_scale,
        )  # fmt: skip
        return fp8_grouped_mm_experts_forward(experts, x, ids, weights) + ref.shared_expert(w, x)

    return ref.Kernels(moe=moe)


if __name__ == "__main__":
    with torch.no_grad():
        app()

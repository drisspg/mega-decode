"""The random tiny Inkling 2 Mini of the oracle's HF parity tests, saved in the checkpoint
naming. Building it needs transformers' Inkling2Loop: ``tiny_models`` skips the calling test
otherwise, so modules that only sometimes need it still collect without it.
It also writes the tiny target's random DSpark drafter; ``conftest.py`` serves both as fixtures.

The tiny shape keeps every structural feature: sliding and full layers, block boundaries inside
and outside the loop, three passes with messages, a sliding window and relative extent a
24-token prompt outgrows, and enough tokens to wrap the convolution rings.
"""

import json
import shutil
from pathlib import Path

import pytest
import torch

from mega_decode.inkling.act_quant import DECLARATIONS
from mega_decode.inkling.quant import random_checkpoint_experts
from mega_decode.inkling.ref import load_inkling_weights
from mega_decode.megakernel.formats import MXFP8, NVFP4


def assert_relative_rms_within(
    actual: torch.Tensor, expected: torch.Tensor, name: str, *, max_eps: float
) -> None:
    """Bound relative RMS error in bf16 epsilon units, including exact zero references."""
    expected = expected.double()
    error = (actual.double() - expected).norm()
    budget = max_eps * torch.finfo(torch.bfloat16).eps * expected.norm()
    assert actual.isfinite().all() and error <= budget, (name, error.item(), budget.item())


def transformers_loop():
    """transformers' Inkling2Loop modeling module; skips the calling test without it."""
    return pytest.importorskip(
        "transformers.models.inkling2_loop.modeling_inkling2_loop",
        reason="needs transformers with Inkling2Loop (huggingface/transformers add-inkling2-mini)",
    )


def tiny_config():
    """Two layers per block, so the four-layer core spans two blocks as in the real model (12
    layers of 6): passes after the first then read messages from a completed block."""
    from transformers import Inkling2LoopTextConfig

    return Inkling2LoopTextConfig(
        hidden_size=256, num_hidden_layers=8, layer_types=["hybrid_sliding", "hybrid"] * 4,
        num_attention_heads=6, num_key_value_heads=2, head_dim=64,
        swa_num_attention_heads=6, swa_num_key_value_heads=2, swa_head_dim=64,
        sliding_window_size=8, rel_extent=16, d_rel=16, log_scaling_n_floor=16,
        vocab_size=512, unpadded_vocab_size=500, eos_token_id=1,
        moe_intermediate_size=128, n_routed_experts=16, num_experts_per_tok=4,
        n_layers_per_attn_res_block=2, loop_layer_index_start=2, loop_layer_index_end=6,
        loop_num_passes=3, loop_gate_rank=16,
    )  # fmt: skip


def tiny_models(path: Path):
    """``(hf, weights)``: the random tiny model saved under ``path``, as HF's eager
    ``Inkling2LoopForCausalLM`` and as the oracle's weights."""
    model_class = transformers_loop().Inkling2LoopForCausalLM
    torch.manual_seed(0)
    model = model_class(tiny_config())
    with torch.no_grad():  # zero-initialized or tiny parameters would hide their wiring
        for name, param in model.named_parameters():
            if "message_gate" in name:  # gates near 0 would barely mix in the messages
                param.normal_(0, 2 * param.shape[-1] ** -0.5)
            elif param.abs().max() == 0:
                param.normal_(0, 0.5)
            elif "norm" in name or name.endswith("scale"):
                param.add_(torch.randn_like(param) * 0.2)
    model.to(torch.bfloat16).save_pretrained(path)
    hf = model_class.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="eager", experts_implementation="eager"
    )
    hf = hf.cuda().eval()
    return hf, load_inkling_weights(path, device=hf.device)


HIDDEN, PADDED_VOCAB, VOCAB = 256, 512, 500  # the tiny target's
TINY_VISITS = (1, 5, 9, 16)  # of the tiny target's 16 visits; 16 is its final state
TINY_MTP = {
    "hidden_size": HIDDEN, "num_hidden_layers": 3, "num_attention_heads": 4,
    "num_key_value_heads": 2, "head_dim": 64, "intermediate_size": 512, "rms_norm_eps": 1e-6,
    "rope_theta": 1e6, "local_layer_ids": [0, 2], "sliding_window_size": 4, "block_size": 8,
    "markov_rank": 32, "markov_head_type": "rnn_hidden", "target_layer_ids": list(TINY_VISITS),
    "q_bias": False, "o_bias": False,
}  # fmt: skip
PROMPT = 24


def write_tiny_drafter(path: Path, mtp: dict, padded_vocab: int):
    """A random drafter in ``mtp.safetensors``' naming, and its ``config.json``; skips the
    test without safetensors."""
    save_file = pytest.importorskip("safetensors.torch").save_file

    hidden, rank = mtp["hidden_size"], mtp["markov_rank"]
    q_dim = mtp["num_attention_heads"] * mtp["head_dim"]
    kv_dim = mtp["num_key_value_heads"] * mtp["head_dim"]
    ffn, layers = mtp["intermediate_size"], mtp["num_hidden_layers"]
    generator = torch.Generator().manual_seed(0)

    def matrix(rows, cols):
        return torch.randn(rows, cols, generator=generator) * cols**-0.5

    def norm(dim):
        return 1 + 0.2 * torch.randn(dim, generator=generator)

    tensors = {
        "fuse_weight": torch.randn(layers + 1, len(mtp["target_layer_ids"]), generator=generator),
        "mask_embed": torch.randn(hidden, generator=generator),
        "norm.weight": norm(hidden),
        "markov_head.dflare_norm.weight": norm(hidden),
        "markov_head.hidden_out.weight": matrix(hidden, rank),
        "markov_head.hidden_out.bias": 0.1 * torch.randn(hidden, generator=generator),
        "markov_head.markov_w1.weight": torch.randn(padded_vocab, rank, generator=generator),
        "markov_head.rnn_proj.weight": matrix(3 * rank, 2 * rank + 2 * hidden),
        "markov_head.rnn_proj.bias": 0.1 * torch.randn(3 * rank, generator=generator),
    }
    for i in range(layers):
        p, a = f"layers.{i}.", f"layers.{i}.self_attn."
        tensors |= {
            p + "input_layernorm.weight": norm(hidden),
            p + "post_attention_layernorm.weight": norm(hidden),
            p + "dflare_norm.weight": norm(hidden),
            p + "mlp.gate_proj.weight": matrix(ffn, hidden),
            p + "mlp.up_proj.weight": matrix(ffn, hidden),
            p + "mlp.down_proj.weight": matrix(hidden, ffn),
            a + "q_proj.weight": matrix(q_dim, hidden),
            a + "k_proj.weight": matrix(kv_dim, hidden),
            a + "v_proj.weight": matrix(kv_dim, hidden),
            a + "k_proj_ctx.weight": matrix(kv_dim, hidden),
            a + "v_proj_ctx.weight": matrix(kv_dim, hidden),
            a + "o_proj.weight": matrix(hidden, q_dim),
            a + "q_norm.weight": norm(mtp["head_dim"]),
            a + "k_norm.weight": norm(mtp["head_dim"]),
            a + "k_norm_ctx.weight": norm(mtp["head_dim"]),
        }
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in tensors.items()},
              str(path / "mtp.safetensors"))  # fmt: skip
    config = {"mtp_config": mtp, "text_config": {"final_logit_softcapping": 30.0}}
    (path / "config.json").write_text(json.dumps(config))


def quantized_tiny_checkpoint(source: Path, path: Path, nvfp4_layers: int) -> Path:
    """A copy of the tiny checkpoint ``source`` in ``path`` with random quantized experts as
    the real checkpoint stores them, NVFP4 in the first ``nvfp4_layers`` layers and MXFP8 in
    the others, and an ``hf_quant_config.json`` declaring their activation quantization."""
    from safetensors.torch import load_file, save_file

    shutil.copytree(source, path)
    tensors = load_file(str(path / "model.safetensors"))
    groups = {NVFP4: [], MXFP8: []}
    layers = json.loads((path / "config.json").read_text())["num_hidden_layers"]
    for layer in range(layers):
        fmt = NVFP4 if layer < nvfp4_layers else MXFP8
        for seed, name in enumerate(("w13_weight", "w2_weight")):
            prefix = f"model.llm.layers.{layer}.mlp.experts.{name}"
            experts, rows, columns = tensors[prefix].shape
            weight, scale, amax, denominator = random_checkpoint_experts(
                fmt, experts, rows, columns, seed=2 * layer + seed, mx_scales=(110, 116),
                device="cpu",
            )  # fmt: skip
            parts = {"": weight, "_scale": scale}
            if fmt == NVFP4:
                parts |= {"_amax": amax, "_outer_scale_denominator": denominator}
            tensors |= {prefix + suffix: t.contiguous() for suffix, t in parts.items()}
            groups[fmt].append(prefix)
    save_file(tensors, str(path / "model.safetensors"), metadata={"format": "pt"})
    config = {
        "model": {
            "parameter_groups": [
                {"tensors": names, "required_activation_quantization": DECLARATIONS[fmt]}
                for fmt, names in groups.items()
            ]
        }
    }
    (path / "hf_quant_config.json").write_text(json.dumps(config))
    return path

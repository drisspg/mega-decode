"""Shared oracle comparisons and a random Qwen4 checkpoint for HF eager-decoder parity."""

import inspect
import json
from dataclasses import fields, is_dataclass, replace
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

import pytest
import torch

from mega_decode.qwen4 import mtp, ref


def transformers_qwen4() -> ModuleType:
    if find_spec("transformers.models.qwen4_moe") is None:
        pytest.skip("needs the Qwen4 modeling source from transformers cff9901b on PYTHONPATH")
    return import_module("transformers.models.qwen4_moe.modeling_qwen4_moe")


def tiny_hf_model():
    modeling = transformers_qwen4()
    from transformers import AutoModelForCausalLM

    config = modeling.Qwen4MoeTextConfig(
        hidden_size=256, num_hidden_layers=8,
        layer_types=(["linear_attention"] * 3 + ["indexed_attention"]) * 2,
        hc_count=4, hc_lowrank=32,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000_000,
                         "partial_rotary_factor": 0.25, "mrope_section": [3, 3, 2]},
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32,
        indexer_budget=8, indexer_compress_ratio=4,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=32, linear_value_head_dim=32,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64,
        shared_expert_intermediate_size=64, output_gate_type="sigmoid",
        ple_layer_ids=[2], ple_embed_dim=256, heads_per_ngram=8,
        ngram_vocab_size_base=128, split_ngram_parts=16,
        vocab_size=512, eos_token_id=1,
    )  # fmt: skip
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(0)
        model = AutoModelForCausalLM.from_config(
            config,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            experts_implementation="eager",
        )
        # HF initializes the RMSNorm offsets and the PLE convolution to zero.
        for param in model.parameters():
            if param.abs().max() == 0:
                param.normal_(0, 0.5)
    return model.cuda().eval()


def force_torch_gdn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bypass HF's dispatch to installed FLA/causal-conv1d for the duration of the test."""
    monkeypatch.setenv("USE_HUB_KERNELS", "0")
    modeling = transformers_qwen4()
    for name in (
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
        "causal_conv1d_fn",
        "causal_conv1d_update",
    ):
        monkeypatch.setattr(modeling, name, inspect.unwrap(getattr(modeling, name)))


def tiny_models(monkeypatch: pytest.MonkeyPatch):
    """The same bf16 weights as HF's eager text decoder and as the torch oracle."""
    force_torch_gdn(monkeypatch)
    hf = tiny_hf_model()
    return hf, ref.weights_from_hf(hf)


def save_tiny_checkpoint(hf, path: Path) -> Path:
    """Save in the published multimodal checkpoint's naming, including row-sharded PLE."""
    from safetensors.torch import load_file, save_file

    # HF's default save splits both PLE and the experts; the released experts stay packed.
    hf.save_pretrained(path, save_original_format=False)
    filename = path / "model.safetensors"
    state = {}
    for name, tensor in load_file(filename).items():
        if name.startswith("model."):
            name = "model.language_model." + name.removeprefix("model.")
        if name.endswith("ngram_embedding.weight"):
            for part, shard in enumerate(tensor.chunk(hf.config.split_ngram_parts)):
                state[f"{name.removesuffix('.weight')}.shard_{part}.weight"] = shard
        else:
            state[name] = tensor
    save_file(state, filename, metadata={"format": "pt"})
    text_config = hf.config.to_dict()
    text_config["layer_types"] = [
        "full_attention" if kind == "indexed_attention" else kind for kind in hf.config.layer_types
    ]
    (path / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "text_config": text_config})
    )
    return path


def tiny_weights() -> ref.Qwen4Weights:
    """Two layers: PLE + GDN, then indexed attention. No HF modeling or checkpoint needed."""
    config = ref.Qwen4Config(
        hidden_size=64, vocab_size=96, eos_token_id=1, layer_types=(ref.LINEAR, ref.INDEXED),
        hc_count=2, hc_lowrank=8, num_q_heads=4, num_kv_heads=2, head_dim=16, rotary_dim=8,
        linear_k_heads=1, linear_v_heads=2, linear_k_dim=16, linear_v_dim=16,
        index_heads=2, index_head_dim=8, index_budget=8, num_experts=4, experts_per_token=2,
        moe_intermediate_size=32, shared_intermediate_size=32, ple_layers=(0,),
        ple_embed_dim=64, heads_per_ngram=1,
    )  # fmt: skip
    return ref.random_weights(config, seed=123)


def fp8_layer(layer: ref.LayerWeights) -> ref.LayerWeights:
    def pack(weight):
        e, m, k = weight.shape
        scale = torch.linspace(0.5, 1.5, m * k // ref.FP8_BLOCK**2, device=weight.device)
        scale = scale.view(1, m // ref.FP8_BLOCK, k // ref.FP8_BLOCK).repeat(e, 1, 1) / 256
        return (weight * 256).to(torch.float8_e4m3fn), scale

    w, ple = layer.moe, layer.ple
    gate, gs = pack(w.gate_up)
    down, ds = pack(w.down)
    moe = replace(w, gate_up=gate, gate_up_scale=gs, down=down, down_scale=ds)
    if ple is not None:
        ple = replace(
            ple,
            table=(ple.table * 16).to(torch.float8_e4m3fn),
            table_scale=ple.table.new_full((1,), 1 / 16),
        )
    return replace(layer, moe=moe, ple=ple)


def sparse_fp8_projection(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One signed E4M3 code per output row plus nonuniform 128×128 scales. Every dot is
    exact in any summation order, exposing weight/scale address errors in both decode shapes."""
    experts, rows, cols = w.shape
    row = torch.arange(rows, device=w.device)[None, :]
    expert = torch.arange(experts, device=w.device)[:, None]
    col = (37 * row + 173 * expert) % cols
    codes = torch.zeros_like(w, dtype=torch.bfloat16)
    codes.scatter_(2, col[..., None], ((3 * row + expert) % 11 - 5).bfloat16()[..., None])
    scales = torch.rand((experts, rows // ref.FP8_BLOCK, cols // ref.FP8_BLOCK), device=w.device)
    return codes.to(torch.float8_e4m3fn), scales + 0.25


def poison_unselected_experts(moe: ref.Moe, indices: torch.Tensor) -> None:
    unused = torch.ones(moe.gate_up.shape[0], device=indices.device, dtype=torch.bool)
    unused[indices.long()] = False
    for t in (moe.gate_up, moe.down):
        t.view(torch.uint8).masked_fill_(unused[:, None, None], 0x7F)  # E4M3 NaN
    for t in (moe.gate_up_scale, moe.down_scale):
        t.masked_fill_(unused[:, None, None], float("nan"))


def prefill_mtp_oracle(
    weights: ref.Qwen4Weights,
    tokens: torch.Tensor,
    start: int,
    cache: ref.Qwen4Cache,
    drafter: mtp.MTPDrafter,
    *,
    kernels: ref.Kernels | None = None,
) -> None:
    rows = start + torch.arange(tokens.numel(), device=tokens.device)
    ref.forward_tokens(
        weights, tokens, start, cache, kernels=kernels,
        observe=lambda features: drafter.commit(features, rows),
    )  # fmt: skip


def assert_mtp_prefix_close(actual: mtp.MTPDrafter, oracle: mtp.MTPDrafter, end: int) -> None:
    # KV has one fewer row than target features: the last token's successor is still pending.
    pairs = end - 1
    groups = pairs // oracle.weights.decoder.config.index_group
    for name, got, want in (
        ("k", actual.cache.k[:, :, :pairs], oracle.cache.k[:, :, :pairs]),
        ("v", actual.cache.v[:, :, :pairs], oracle.cache.v[:, :, :pairs]),
        ("raw index", actual.cache.index_k[:, :pairs], oracle.cache.index_k[:, :pairs]),
        (
            "pooled index",
            actual.cache.index_groups[:, :groups],
            oracle.cache.index_groups[:, :groups],
        ),
        ("features", actual.features[:end], oracle.features[:end]),
    ):
        # Batched target sublayers and the MTP projections round differently. Allow a few
        # bf16 ulps of each oracle row's scale, so a missing or shifted row cannot hide.
        scale = want.float().abs().amax(-1)
        delta = (got.float() - want.float()).abs().amax(-1)
        assert (delta <= 4 * torch.finfo(torch.bfloat16).eps * scale).all(), (name, delta, scale)


def fp32_copy(value):
    """Promote the oracle's quantized inputs, keeping integer IDs and independent cache storage."""
    if isinstance(value, torch.Tensor):
        return value.to(torch.float32 if value.is_floating_point() else value.dtype, copy=True)
    if isinstance(value, tuple):
        return tuple(fp32_copy(x) for x in value)
    if is_dataclass(value):
        return replace(value, **{f.name: fp32_copy(getattr(value, f.name)) for f in fields(value)})
    return value


def compare_logits(
    test_logits: torch.Tensor,
    ref_bf16_logits: torch.Tensor,
    ref_fp32_logits: torch.Tensor,
    *,
    error_factor: float = 2.0,
) -> dict[str, float | bool]:
    """Error-budget gate against the fp32 oracle: finite, max and RMS error both within
    ``error_factor`` x eager bf16's plus an fp32 roundoff allowance, and a token the oracle
    scores within that max-error budget of eager's (``argmax_ok``). Eager's argmax itself
    (``argmax_match``) can differ at a near-tie: two bf16 implementations then pick either token.

    ``rel_err`` is max error over max reference magnitude, not a pointwise ratio. The fp32
    oracle must have run on the same token and cache inputs. An empirical gate, not a proof.
    """
    test, bf16, high = (x.double() for x in (test_logits, ref_bf16_logits, ref_fp32_logits))
    allowance = torch.finfo(torch.float32).eps * max(1.0, high.abs().max().item())
    delta = (test - bf16).abs().max().item()
    test_error, eager_error = test - high, bf16 - high
    test_max, eager_max = test_error.abs().max().item(), eager_error.abs().max().item()
    test_rms, eager_rms = (
        test_error.square().mean().sqrt().item(),
        eager_error.square().mean().sqrt().item(),
    )
    argmax_match = bool(test.argmax() == bf16.argmax())
    budget = error_factor * eager_max
    argmax_ok = bool(high[test.argmax()] >= high[bf16.argmax()] - budget)
    finite = bool(torch.isfinite(test).all())
    return {
        "max_abs_err": delta,
        "rel_err": delta / max(bf16.abs().max().item(), 1e-30),
        "argmax_match": argmax_match,
        "argmax_ok": argmax_ok,
        "test_fp32_max_err": test_max,
        "bf16_fp32_max_err": eager_max,
        "test_fp32_rms_err": test_rms,
        "bf16_fp32_rms_err": eager_rms,
        "max_error_ratio": test_max / max(eager_max, allowance),
        "rms_error_ratio": test_rms / max(eager_rms, allowance),
        "passed": finite
        and argmax_ok
        and test_max <= error_factor * eager_max + allowance
        and test_rms <= error_factor * eager_rms + allowance,
    }

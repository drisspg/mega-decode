"""Check DFlash-2 loader, grouped conv, candidate selector, forward math, and CUDA graph replay."""

import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from mega_decode.glimmer import commit_kv, head_sm100, mlp, modelopt, ref
from mega_decode.glimmer.dflash import (
    DFlash,
    DFlash2Config,
    DFlash2Weights,
    DraftHead,
    ReferenceDFlash,
    dflash2_weights_from_state_dict,
    grouped_conv,
    load_dflash2_weights,
)
from mega_decode.megakernel.bench_support import capture
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.dflash import CandidateSelector, grouped_conv_ref
from mega_decode.megakernel.sampling import GREEDY, Sampling, probabilities
from mega_decode.megakernel.spec import SamplingDrafter, SpecStep, rejection_sample

from .test_glimmer_ref import assert_bf16_accuracy, tiny_model  # noqa: F401

_E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def dequant_nvfp4(p: modelopt.NVFP4, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Exact dequantization of a W4A16 NVFP4 projection for oracle comparisons."""
    n, pairs = p.weight.shape
    k = pairs * 2
    lut = torch.tensor(_E2M1, dtype=torch.bfloat16, device=p.weight.device)
    codes = p.weight
    values = torch.stack((lut[(codes & 0xF).long()], lut[(codes >> 4).long()]), dim=-1)
    scaled = values.reshape(n, k // 16, 16) * p.weight_scale.to(torch.bfloat16).unsqueeze(-1)
    return scaled.reshape(n, k).to(dtype) * p.weight_scale_2.to(dtype)


def make_dflash2_state(
    config: DFlash2Config,
    *,
    quantized: bool = False,
    scale2_1d: bool = False,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Generate a random BF16 or W4A16_NVFP4 DFlash-2 checkpoint state dict."""
    h, m = config.hidden_size, config.intermediate_size
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    d = config.head_dim
    taps = len(config.target_layer_ids)
    conv_proj_rows = 2 * config.conv_kernel_size * (h // config.conv_group_size)

    state: dict[str, torch.Tensor] = {}

    def bf16(shape: tuple[int, ...], std: float = 0.05) -> torch.Tensor:
        return torch.randn(shape, device=device, dtype=torch.bfloat16) * std

    def add_proj(name: str, rows: int, cols: int) -> None:
        if not quantized:
            state[f"{name}.weight"] = bf16((rows, cols), std=cols**-0.5)
            return
        state[f"{name}.weight"] = torch.randint(
            256, (rows, cols // 2), dtype=torch.uint8, device=device
        )
        state[f"{name}.weight_scale"] = (
            torch.rand((rows, cols // 16), device=device) * 0.5 + 0.05
        ).to(torch.float8_e4m3fn)
        scale2 = torch.tensor(0.02, dtype=torch.float32, device=device)
        state[f"{name}.weight_scale_2"] = scale2.reshape(1) if scale2_1d else scale2

    add_proj("fc", h, taps * h)
    state["hidden_norm.weight"] = torch.empty(h, device=device, dtype=torch.bfloat16).uniform_(
        0.5, 1.5
    )
    state["norm.weight"] = torch.empty(h, device=device, dtype=torch.bfloat16).uniform_(0.5, 1.5)
    state["candidate_selector.hidden_projection.weight"] = bf16(
        (config.selector_rank, h), std=h**-0.5
    )
    state["candidate_selector.predecessor_codebook"] = bf16(
        (config.vocab_size, config.selector_rank), std=0.1
    )
    state["candidate_selector.successor_codebook"] = bf16(
        (config.vocab_size, config.selector_rank), std=0.1
    )

    for i in range(config.num_hidden_layers):
        p = f"layers.{i}."
        state[f"{p}input_layernorm.weight"] = torch.empty(
            h, device=device, dtype=torch.bfloat16
        ).uniform_(0.5, 1.5)
        state[f"{p}post_attention_layernorm.weight"] = torch.empty(
            h, device=device, dtype=torch.bfloat16
        ).uniform_(0.5, 1.5)
        state[f"{p}self_attn.q_norm.weight"] = torch.empty(
            d, device=device, dtype=torch.bfloat16
        ).uniform_(0.5, 1.5)
        state[f"{p}self_attn.k_norm.weight"] = torch.empty(
            d, device=device, dtype=torch.bfloat16
        ).uniform_(0.5, 1.5)
        add_proj(f"{p}self_attn.q_proj", q_dim, h)
        add_proj(f"{p}self_attn.k_proj", kv_dim, h)
        add_proj(f"{p}self_attn.v_proj", kv_dim, h)
        add_proj(f"{p}self_attn.o_proj", h, q_dim)
        add_proj(f"{p}mlp.gate_proj", m, h)
        add_proj(f"{p}mlp.up_proj", m, h)
        add_proj(f"{p}mlp.down_proj", h, m)
        for conv_name in ("attention_conv", "mlp_conv"):
            base = torch.zeros(
                (2, config.conv_kernel_size, h), device=device, dtype=torch.bfloat16
            )
            base[:, 0, :].uniform_(0.7, 1.3)
            base[:, 1, :].uniform_(-0.2, 0.2)
            state[f"{p}{conv_name}.base_kernel"] = base
            state[f"{p}{conv_name}.kernel_projection.weight"] = bf16((conv_proj_rows, h), std=0.02)

    return state


def save_dflash2_checkpoint(
    path: Path,
    config: DFlash2Config,
    *,
    quantized: bool = False,
    scale2_1d: bool = False,
) -> dict[str, torch.Tensor]:
    """Write a complete DFlash-2 ``config.json`` + ``model.safetensors`` checkpoint."""
    path.mkdir(parents=True, exist_ok=True)
    metadata = config.to_dict()
    if quantized:
        metadata["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
            "kv_cache_quant_algo": None,
            "exclude_modules": [
                "candidate_selector*",
                "*attention_conv*",
                "*mlp_conv*",
                "*embed_tokens*",
                "*lm_head*",
            ],
        }
    (path / "config.json").write_text(json.dumps(metadata))
    state = make_dflash2_state(config, quantized=quantized, scale2_1d=scale2_1d)
    save_file(state, path / "model.safetensors")
    return state


def oracle_dflash2(
    weights: DFlash2Weights,
    target_weights: ref.Weights,
    anchor: torch.Tensor,
    pos: int,
    context: torch.Tensor,
    tokens: int,
    *,
    dtype: torch.dtype = torch.float64,
    causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent pure-PyTorch DFlash-2 oracle (FP64 or BF16) returning (h_draft, logits, drafts)."""
    c = weights.config
    eps = c.rms_norm_eps

    def norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if dtype == torch.bfloat16:
            y = x.float()
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
            return w.to(dtype) * y.to(dtype)
        y = x.to(dtype)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
        return y * w.to(dtype)

    def lin(x: torch.Tensor, w: modelopt.Projection) -> torch.Tensor:
        mat = dequant_nvfp4(w, dtype) if isinstance(w, modelopt.NVFP4) else w.to(dtype)
        return F.linear(x.to(dtype), mat)

    def apply_conv(u: torch.Tensor, base: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        # Exact causal within-block conv for a single block [block_size, H].
        n = u.shape[0]
        g = c.conv_group_size
        u_f = u.float() if dtype == torch.bfloat16 else u.to(dtype)
        b_f = base.float() if dtype == torch.bfloat16 else base.to(dtype)
        d_f = delta.float() if dtype == torch.bfloat16 else delta.to(dtype)
        out = torch.empty_like(u_f)
        for p in range(n):
            a0 = b_f[0] + d_f[p, 0].repeat_interleave(g)
            val = a0 * u_f[p]
            if p >= 1:
                a1 = b_f[1] + d_f[p, 1].repeat_interleave(g)
                val = val + a1 * u_f[p - 1]
            out[p] = val
        return out.to(dtype)

    device = anchor.device
    ctx_len = len(context)
    pos_dtype = torch.float32 if dtype == torch.bfloat16 else dtype
    ctx_positions = torch.arange(pos - ctx_len, pos, device=device, dtype=pos_dtype)
    noise_positions = torch.arange(pos, pos + c.block_size, device=device, dtype=pos_dtype)
    all_positions = torch.cat((ctx_positions, noise_positions))
    inv = weights.inv_freq.to(pos_dtype)
    phase = all_positions[:, None] * inv
    phase = torch.cat((phase, phase), dim=-1)[:, None]
    cos_all = phase.cos().to(dtype)
    sin_all = phase.sin().to(dtype)
    cos_ctx, sin_ctx = cos_all[:ctx_len], sin_all[:ctx_len]
    cos_n, sin_n = cos_all[ctx_len:], sin_all[ctx_len:]

    ctx = norm(lin(context.flatten(1), weights.fc), weights.hidden_norm) if ctx_len else None
    noise_ids = torch.cat(
        (anchor.reshape(1), anchor.new_full((c.block_size - 1,), c.mask_token_id))
    )
    r = modelopt.embedding(noise_ids, target_weights.embed).to(dtype)

    nq, nkv, d = c.num_attention_heads, c.num_key_value_heads, c.head_dim
    groups = nq // nkv
    dist = noise_positions[:, None] - all_positions[None, :]
    mask = (dist >= 0) & (dist < c.sliding_window) if causal else dist.abs() <= c.sliding_window

    for layer in weights.layers:
        x = norm(r, layer.input_layernorm)
        m_groups = c.hidden_size // c.conv_group_size
        delta_a = lin(x, layer.attention_conv.kernel_projection).view(c.block_size, 2, 2, m_groups)
        x_in = apply_conv(x, layer.attention_conv.base_kernel[0], delta_a[:, 0])

        q = ref.rotate(
            norm(lin(x_in, layer.q_proj).view(c.block_size, nq, d), layer.q_norm), cos_n, sin_n
        )
        k_n = ref.rotate(
            norm(lin(x_in, layer.k_proj).view(c.block_size, nkv, d), layer.k_norm), cos_n, sin_n
        )
        v_n = lin(x_in, layer.v_proj).view(c.block_size, nkv, d)
        if ctx is not None:
            k_c = ref.rotate(
                norm(lin(ctx, layer.k_proj).view(ctx_len, nkv, d), layer.k_norm), cos_ctx, sin_ctx
            )
            v_c = lin(ctx, layer.v_proj).view(ctx_len, nkv, d)
            k_all = torch.cat((k_c, k_n), dim=0)
            v_all = torch.cat((v_c, v_n), dim=0)
        else:
            k_all, v_all = k_n, v_n

        if dtype == torch.bfloat16:
            sdpa_out = F.scaled_dot_product_attention(
                q.transpose(0, 1),
                k_all.transpose(0, 1),
                v_all.transpose(0, 1),
                attn_mask=mask,
                enable_gqa=True,
            ).transpose(0, 1)
        else:
            k_exp = k_all.repeat_interleave(groups, dim=1).transpose(0, 1)
            v_exp = v_all.repeat_interleave(groups, dim=1).transpose(0, 1)
            scores = (q.transpose(0, 1) @ k_exp.transpose(1, 2)) * (d**-0.5)
            scores = scores.masked_fill(~mask, -math.inf)
            probs = scores.softmax(dim=-1, dtype=torch.float64).to(dtype)
            sdpa_out = (probs @ v_exp).transpose(0, 1)
        attn_out = lin(sdpa_out.flatten(1), layer.o_proj)
        r = r + apply_conv(attn_out, layer.attention_conv.base_kernel[1], delta_a[:, 1])

        x = norm(r, layer.post_attention_layernorm)
        delta_m = lin(x, layer.mlp_conv.kernel_projection).view(c.block_size, 2, 2, m_groups)
        x_in = apply_conv(x, layer.mlp_conv.base_kernel[0], delta_m[:, 0])
        mlp_out = lin(
            F.silu(lin(x_in, layer.gate_proj)) * lin(x_in, layer.up_proj), layer.down_proj
        )
        r = r + apply_conv(mlp_out, layer.mlp_conv.base_kernel[1], delta_m[:, 1])

    h = norm(r, weights.norm)
    h_draft = h[1:tokens]
    raw_logits = lin(h_draft, target_weights.lm_head).float()
    drafts = oracle_walk(weights.candidate_selector, h_draft, raw_logits, anchor, dtype)
    return h_draft, raw_logits, drafts


def oracle_walk(
    sel: CandidateSelector,
    h_draft: torch.Tensor,
    raw_logits: torch.Tensor,
    anchor: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """The low-rank candidate selector's greedy walk, one draft at a time, projecting the
    hidden rows in ``dtype``."""
    k_top = min(sel.top_k, raw_logits.shape[-1])
    unary, cand_ids = raw_logits.float().topk(k_top, dim=-1)
    u = F.linear(h_draft.to(dtype), sel.hidden_projection.to(dtype)).float()
    prev_id = int(anchor.item())
    drafts = []
    for e in range(len(h_draft)):
        a_vec = sel.predecessor_codebook[prev_id].float()
        b_mat = sel.successor_codebook[cand_ids[e]].float()
        score = unary[e] + ((a_vec * u[e]) * b_mat).sum(-1)
        idx = int(score.argmax().item())
        prev_id = int(cand_ids[e, idx].item())
        drafts.append(prev_id)
    return torch.tensor(drafts, device=h_draft.device, dtype=torch.long)


@pytest.fixture
def dflash2_models(tmp_path, tiny_model):  # noqa: F811
    tc = tiny_model.config.text_config
    config = DFlash2Config(
        hidden_size=tc.hidden_size,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=tc.vocab_size,
        mask_token_id=117,
        sliding_window=19,
        target_layer_ids=(2, 0),
        block_size=16,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=32,
        selector_top_k=8,
    )
    save_dflash2_checkpoint(tmp_path, config, quantized=False)
    return tiny_model, config


@pytest.mark.parametrize("quantized,scale2_1d", [(False, False), (True, False), (True, True)])
def test_direct_loader_bf16_and_nvfp4(tmp_path, quantized, scale2_1d):
    config = DFlash2Config(
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=256,
        mask_token_id=255,
        sliding_window=32,
        target_layer_ids=(0, 1),
        block_size=16,
        conv_group_size=16,
        selector_rank=32,
        selector_top_k=8,
    )
    save_dflash2_checkpoint(tmp_path, config, quantized=quantized, scale2_1d=scale2_1d)
    weights = load_dflash2_weights(tmp_path, device="cpu")
    assert weights.config == config
    if quantized:
        assert isinstance(weights.fc, modelopt.NVFP4)
        assert weights.fc.weight_scale_2.ndim == 0
        for layer in weights.layers:
            for p in (
                layer.q_proj,
                layer.k_proj,
                layer.v_proj,
                layer.o_proj,
                layer.gate_proj,
                layer.up_proj,
                layer.down_proj,
            ):
                assert isinstance(p, modelopt.NVFP4)
                assert p.weight_scale_2.ndim == 0
            assert isinstance(layer.attention_conv.kernel_projection, torch.Tensor)
            assert isinstance(layer.mlp_conv.kernel_projection, torch.Tensor)
    else:
        assert isinstance(weights.fc, torch.Tensor)
        for layer in weights.layers:
            assert isinstance(layer.q_proj, torch.Tensor)


def test_real_hf_dflash2_configs_parse_when_cached():
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    for repo in (
        "models--meta-models--Muse-Glimmer-1.5-30B-assistant",
        "models--meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant",
    ):
        snaps = hub / repo / "snapshots"
        if not snaps.is_dir():
            continue
        for snap in snaps.iterdir():
            cfg = DFlash2Config.from_pretrained(snap)
            cfg.validate()
            assert cfg.block_size == 16
            assert cfg.mask_token_id == 201818
            assert cfg.target_layer_ids == (1, 13, 25, 37, 49)
            assert (cfg.conv_kernel_size, cfg.conv_group_size) == (2, 16)
            assert (cfg.selector_rank, cfg.selector_top_k) == (256, 16)


@pytest.mark.parametrize("tokens", [2, 7, 16])
@torch.no_grad()
def test_chunked_prefill_and_proposals_match_oracle_cpu(tmp_path, dflash2_models, tokens):
    target, config = dflash2_models
    weights = ref.weights_from_state_dict(target.config.text_config, target.state_dict())
    draft = ReferenceDFlash(tmp_path, weights, 64, tokens)
    ids = torch.randint(3, weights.config.vocab_size, (26,))
    cache = ref.Cache.empty(weights.config, 64, device="cpu")
    all_features = []
    for start, end in ((0, 12), (12, 25)):
        _, features = ref.forward_tokens(weights, cache, ids[start:end], start, taps=draft.taps)
        draft.commit(features, torch.arange(start, end))
        all_features.append(features)
    context = torch.cat(all_features, dim=0)
    anchor, pos = ids[-1:], torch.tensor([25])

    _, expected_logits, expected_drafts = oracle_dflash2(
        draft.weights, weights, anchor, 25, context, tokens, dtype=torch.bfloat16
    )
    _, precise_logits, _ = oracle_dflash2(
        draft.weights, weights, anchor, 25, context, tokens, dtype=torch.float64
    )
    got_logits = draft.logits(anchor, pos)
    assert_bf16_accuracy(got_logits, expected_logits, precise_logits)
    torch.testing.assert_close(got_logits, expected_logits, rtol=0, atol=0)
    assert torch.equal(draft.propose(anchor, pos), expected_drafts)

    assert isinstance(draft, SamplingDrafter)
    policy = Sampling(0.7, 8, 0.5)
    draws, q = draft.sample(anchor, pos, policy)
    assert draws.shape == (tokens - 1,)
    assert q.shape == (tokens - 1, weights.config.vocab_size)
    torch.testing.assert_close(q.sum(-1), torch.ones(tokens - 1), rtol=1e-5, atol=1e-5)
    assert (q.gather(1, draws[:, None]) > 0).all()
    assert ((q > 0).sum(-1) <= config.selector_top_k).all()
    # Verify compatibility with megakernel.spec.rejection_sample.
    fake_target_logits = torch.randn(tokens, weights.config.vocab_size)
    p = probabilities(fake_target_logits, *policy)
    accepted, emitted = rejection_sample(draws, q, p)
    assert 0 <= accepted.item() <= tokens - 1 and emitted.shape == (tokens,)


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"hidden_act": "gelu"}, "SiLU"),
        ({"dflash_config": {"target_layer_ids": [3, 0]}}, "taps"),
        ({"architectures": ["MuseGlimmerAssistantModel"]}, "DFlash2DraftModel"),
        ({"dflash_config": {"conv_kernel_size": 4}}, "conv_kernel_size"),
        (
            {"quantization_config": {"quant_method": "modelopt", "quant_algo": "FP8"}},
            "quantization",
        ),
    ],
)
def test_unsupported_assistant(tmp_path, dflash2_models, change, reason):
    target, _ = dflash2_models
    weights = ref.weights_from_state_dict(target.config.text_config, target.state_dict())
    cfg_path = tmp_path / "config.json"
    data = json.loads(cfg_path.read_text())
    for k, v in change.items():
        if k == "dflash_config":
            data["dflash_config"].update(v)
        else:
            data[k] = v
    cfg_path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=reason):
        ReferenceDFlash(tmp_path, weights, 64, 16)


def test_assistant_loads_on_the_targets_device_not_the_default(tmp_path, dflash2_models):
    """Default device is meta; the drafter's weights and buffers must follow the target weights."""
    from .test_device_placement import held_tensors  # It imports this module's importers.

    target, _ = dflash2_models
    weights = ref.weights_from_state_dict(target.config.text_config, target.state_dict())
    with torch.device("meta"):
        draft = ReferenceDFlash(tmp_path, weights, 64, 2)
    held = held_tensors(draft.weights).values()
    assert {t.device for t in held} == {weights.embed.device}
    buffers = draft.offsets, draft.masks, draft.cache.k, draft.slot_bases
    assert {t.device for t in buffers} == {weights.embed.device}
    elsewhere = replace(
        weights, embed=weights.embed.to("meta"), lm_head=weights.lm_head.to("meta")
    )
    draft = ReferenceDFlash(tmp_path, elsewhere, 64, 2)
    buffers = draft.offsets, draft.masks, draft.cache.k, draft.slot_bases
    held = (*held_tensors(draft.weights).values(), *buffers)
    assert {t.device for t in held} == {torch.device("meta")}


def test_assistant_names_the_targets_gpu_with_its_index(tmp_path, dflash2_models, cuda_on_cpu):
    """Moving the assistant and making its buffers request the target's GPU 1, not 'cuda'."""
    target, _ = dflash2_models
    weights = ref.weights_from_state_dict(target.config.text_config, target.state_dict())
    gpu = torch.device("cuda", 1)
    ReferenceDFlash(tmp_path, replace(weights, embed=SimpleNamespace(device=gpu)), 64, 2)
    assert cuda_on_cpu.requested and set(cuda_on_cpu.requested) == {gpu}


def test_invalid_verify_width(tmp_path, dflash2_models):
    target, _ = dflash2_models
    weights = ref.weights_from_state_dict(target.config.text_config, target.state_dict())
    for tokens in (1, 17):
        with pytest.raises(ValueError, match="verify tokens"):
            ReferenceDFlash(tmp_path, weights, 64, tokens)


@pytest.mark.parametrize(
    "blocks,block_size,h,g", [(1, 16, 6656, 16), (3, 16, 512, 16), (2, 8, 128, 8)]
)
@torch.no_grad()
def test_grouped_conv_triton_matches_ref_and_isolates_blocks(
    requires_cuda, blocks, block_size, h, g
):
    torch.manual_seed(7)
    n = blocks * block_size
    u = torch.randn(n, h, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(2, h, device="cuda", dtype=torch.bfloat16)
    # Non-contiguous slice matching prepare()/finish()'s delta[:, 0] / delta[:, 1].
    delta_full = torch.randn(n, 2, 2, h // g, device="cuda", dtype=torch.bfloat16)
    delta = delta_full[:, 1]
    assert not delta.is_contiguous()

    # Poison the last row of block 0 with NaN: block 1's p == 0 row must not touch it.
    if blocks > 1:
        u[block_size - 1] = float("nan")

    got = grouped_conv(u, base, delta, block_size, g)
    want = grouped_conv_ref(u, base, delta, block_size, g)
    if blocks > 1:
        assert got[block_size].isfinite().all()
        assert torch.equal(got[block_size:], want[block_size:])
        assert torch.equal(got[: block_size - 1], want[: block_size - 1])
    else:
        assert torch.equal(got, want)


@pytest.mark.parametrize("batch_size,num_drafts,top_k", [(1, 15, 16), (4, 15, 16), (2, 1, 8)])
@torch.no_grad()
def test_candidate_selector_triton_matches_cpu(requires_cuda, batch_size, num_drafts, top_k):
    torch.manual_seed(11)
    h, rank, vocab = 128, 32, 256
    config = DFlash2Config(
        hidden_size=h,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=vocab,
        mask_token_id=255,
        target_layer_ids=(0,),
        selector_rank=rank,
        selector_top_k=top_k,
    )
    state = make_dflash2_state(config)
    w_cpu = dflash2_weights_from_state_dict(config, state)
    w_gpu = dflash2_weights_from_state_dict(config, {k: v.cuda() for k, v in state.items()})

    shape = (num_drafts, h) if batch_size == 1 else (batch_size, num_drafts, h)
    h_draft = torch.randn(shape, dtype=torch.bfloat16)
    logits = torch.randn(*shape[:-1], vocab, dtype=torch.float32)
    anchor = torch.randint(0, vocab, () if batch_size == 1 else (batch_size,))

    got_greedy = w_gpu.candidate_selector.propose(h_draft.cuda(), logits.cuda(), anchor.cuda())
    want_greedy = w_cpu.candidate_selector.propose(h_draft, logits, anchor)
    assert torch.equal(got_greedy.cpu(), want_greedy)

    draws, q = w_gpu.candidate_selector.sample(
        h_draft.cuda(), logits.cuda(), anchor.cuda(), Sampling(0.8)
    )
    assert draws.shape == shape[:-1]
    assert q.shape == (*shape[:-1], vocab)
    torch.testing.assert_close(q.sum(-1), torch.ones_like(q.sum(-1)), rtol=1e-5, atol=1e-5)
    assert (q.gather(-1, draws.unsqueeze(-1)) > 0).all()
    assert ((q > 0).sum(-1) <= top_k).all()
    # Each draft's distribution is the score row of the previous draw (the anchor's first).
    from .test_glimmer_draft_selector import draw_rows  # It imports this module's importers.

    scores, ids = w_gpu.candidate_selector.scores(h_draft.cuda(), logits.cuda(), anchor.cuda())
    _, row = draw_rows(scores, ids, draws)
    torch.testing.assert_close(q.gather(-1, ids), (row / 0.8).softmax(-1))


@pytest.mark.parametrize("head_dim", [128, 64])
@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("tokens", [2, 16])
@torch.no_grad()
def test_graph_replays_commit_rejection_and_rewind(
    requires_cuda, tmp_path, record_compiles, quantized, tokens, head_dim
):
    """The fused commit, or PyTorch's for heads it does not take, across graph replays."""
    torch.manual_seed(23)
    h = 256
    vocab = 192
    target_cfg = ref.MuseGlimmerTextConfig(
        num_hidden_layers=4,
        hidden_size=h,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=vocab,
        sliding_window=19,
        layer_types=["sliding_attention"] * 4,
        layer_rope_theta=[500000.0] * 4,
    )
    with torch.device("cuda"):
        embed = torch.randn(vocab, h, dtype=torch.bfloat16) * 0.1
        lm_head = torch.randn(vocab, h, dtype=torch.bfloat16) * 0.1
        norm = torch.ones(h, dtype=torch.bfloat16)
        target_weights = ref.Weights(target_cfg, embed, lm_head, (), norm)

    draft_cfg = DFlash2Config(
        hidden_size=h,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=head_dim,
        vocab_size=vocab,
        mask_token_id=vocab - 1,
        sliding_window=19,
        target_layer_ids=(0, 2),
        block_size=16,
        conv_group_size=16,
        selector_rank=32,
        selector_top_k=8,
    )
    save_dflash2_checkpoint(tmp_path, draft_cfg, quantized=quantized)

    capacity = 4096
    draft = DFlash(tmp_path, target_weights, capacity, tokens)
    builders = (commit_kv.compile_commit_kv, mlp.compile_projection)
    commits = {call for call in draft.kernels() if call[0] in builders}
    assert bool(commits) == (head_dim == 128)
    compiled = record_compiles(commit_kv, mlp)
    window = draft_cfg.sliding_window
    anchor = torch.zeros(1, device="cuda", dtype=torch.long)
    positions = torch.arange(tokens, device="cuda")
    last = torch.zeros((), device="cuda", dtype=torch.long)
    block = embed.new_zeros((tokens, len(draft.taps), h))

    def step():
        draft.commit(block, positions, last)
        pos = positions[:1] + last + 1
        return (
            draft.logits(anchor, pos),
            draft.propose(anchor, pos),
            draft.sample(anchor, pos, Sampling(1.0)),
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits, proposals, (draws, q) = step()

    far = capacity - 2 * tokens
    context = torch.randn(window + tokens, *block.shape[1:], dtype=block.dtype, device="cuda")
    draft.cache.k.fill_(torch.nan)
    draft.cache.v.fill_(torch.nan)
    draft.commit(context[:window], torch.arange(far - window, far, device="cuda"))

    for start, accepted in ((0, 0), (far, tokens - 1), (1, 1)):
        pos = start + accepted + 1
        prefix = min(window, start)
        block.copy_(context[prefix : prefix + tokens])
        block[accepted + 1 :].fill_(torch.nan)
        positions.copy_(torch.arange(start, start + tokens, device="cuda"))
        last.fill_(accepted)
        anchor.fill_(pos % vocab)
        graph.replay()

        live_ctx = context[: prefix + accepted + 1]
        _, eager_logits, _ = oracle_dflash2(
            draft.weights, target_weights, anchor, pos, live_ctx, tokens, dtype=torch.bfloat16
        )
        _, precise_logits, _ = oracle_dflash2(
            draft.weights, target_weights, anchor, pos, live_ctx, tokens, dtype=torch.float64
        )
        assert_bf16_accuracy(logits, eager_logits, precise_logits)
        assert proposals.shape == (tokens - 1,)
        assert torch.isfinite(q).all()
        torch.testing.assert_close(
            q.sum(-1), torch.ones(tokens - 1, device="cuda"), rtol=1e-5, atol=1e-5
        )
        assert (q.gather(1, draws[:, None]) > 0).all()
        assert ((q > 0).sum(-1) <= draft_cfg.selector_top_k).all()
        # Greedy proposals walk the selector over the replayed hidden rows and logits, which
        # an eager projection of the same block reproduces.
        h, raw = draft._project(anchor, positions[:1] + accepted + 1)
        assert torch.equal(raw.float(), logits)
        walk = oracle_walk(draft.weights.candidate_selector, h, raw, anchor, torch.bfloat16)
        assert torch.equal(proposals, walk)
    # The commit kernels listed for precompilation are the ones that ran.
    assert compiled == commits


def full_head_draft(path: Path, max_len: int, tokens: int, *, quantized_head: bool) -> DFlash:
    """One assistant layer under the real hidden size and vocabulary, which the fused head needs.

    Only the head covers the vocabulary: anchors index a 17-row embedding table.
    """
    c = ref.MuseGlimmerTextConfig(num_hidden_layers=2)
    config = DFlash2Config(
        intermediate_size=1024,
        num_hidden_layers=1,
        target_layer_ids=(0,),
        mask_token_id=16,
        sliding_window=19,
    )
    save_dflash2_checkpoint(path, config)
    v, h = c.vocab_size, c.hidden_size
    with torch.device("cuda"):
        embed = torch.randn(17, h, dtype=torch.bfloat16)
        norm = torch.ones(h, dtype=torch.bfloat16)
        if quantized_head:
            lm_head = modelopt.NVFP4(
                torch.randint(256, (v, h // 2), dtype=torch.uint8),
                torch.rand(v, h // 16).to(torch.float8_e4m3fn),
                torch.tensor(0.015),
            )
        else:
            lm_head = torch.randn(v, h, dtype=torch.bfloat16)
    return DFlash(path, ref.Weights(c, embed, lm_head, (), norm), max_len, tokens)


def test_draft_head_rejects_a_head_of_another_vocabulary():
    with torch.device("meta"):
        codebook = torch.empty(32, 256, dtype=torch.bfloat16)
        projection = torch.empty(256, 6656, dtype=torch.bfloat16)
        lm_head = torch.empty(48, 6656, dtype=torch.bfloat16)
    selector = CandidateSelector(projection, codebook, codebook, 16)
    with pytest.raises(ValueError, match="one vocabulary"):
        DraftHead(selector, lm_head, None, (15,))


def assert_head_matches_selector(
    head: DraftHead,
    selector: CandidateSelector,
    h: torch.Tensor,
    logits: torch.Tensor,
    anchor: torch.Tensor,
    drafts: torch.Tensor,
    sampled: tuple[torch.Tensor, torch.Tensor],
    sampling: Sampling,
) -> None:
    """A ``DraftHead``'s greedy drafts and its sampled draws and q follow the reference
    selector over dense ``logits`` of the same ``h`` under the selector kernel's contract.

    Its reduction order is its own: each greedy winner agrees beyond the propagated score
    bound, q is within its tolerance of the reference softmax and has no mass outside the
    shortlist, and the draws race exactly that q against the head's noise.
    """
    from .test_glimmer_draft_selector import check_walk  # It imports this module's importers.

    draws, q = sampled
    # The NVFP4 head lists tied candidates by ascending ID; dense logits keep ``topk``'s order.
    ties_by_id = head.vocab is not None
    check_walk(selector, h, logits, anchor, drafts, ties_by_id=ties_by_id)
    assert q is head.q
    check_walk(
        selector,
        h,
        logits,
        anchor,
        draws,
        q=q,
        noise=head.noise,
        sampling=sampling,
        ties_by_id=ties_by_id,
    )


@pytest.mark.usefixtures("requires_b200", "release_cuda_memory")
@pytest.mark.parametrize("quantized_head", [True, False])
@pytest.mark.parametrize("tokens", [2, 7, 16])
@torch.no_grad()
def test_fused_head_replays_the_dense_selector(tmp_path, record_compiles, quantized_head, tokens):
    """Top-16 lists and one selector launch follow dense logits, ``topk`` and the reference
    walk within the selector's contract, across commit, rejection and rewind."""
    from .test_glimmer_layer import _graph_names  # Its fixtures import this module.

    torch.manual_seed(41)
    capacity = 128
    draft = full_head_draft(tmp_path, capacity, tokens, quantized_head=quantized_head)
    assert draft.head is not None and (draft.vocab is not None) == quantized_head
    listed = set(draft.kernels())
    assert set(draft.head.kernels()) <= listed
    from mega_decode.megakernel import draft_selector  # Absent from older verify ptx snapshots.

    compiled = record_compiles(head_sm100, draft_selector)
    selector, config = draft.weights.candidate_selector, draft.config
    sampling = Sampling(0.8)
    device, window = draft.embed.device, config.sliding_window
    anchor = torch.zeros(1, device=device, dtype=torch.long)
    positions = torch.arange(tokens, device=device)
    last = torch.zeros((), device=device, dtype=torch.long)
    block = draft.embed.new_zeros((tokens, len(draft.taps), config.hidden_size))

    def step():
        draft.commit(block, positions, last)
        pos = positions[:1] + last + 1
        return (
            draft._project(anchor, pos),
            draft.propose(anchor, pos),
            draft.sample(anchor, pos, sampling),
        )

    far = capacity - 2 * tokens
    context = torch.randn(window + tokens, *block.shape[1:], dtype=block.dtype, device=device)
    draft.cache.k.fill_(torch.nan)
    draft.cache.v.fill_(torch.nan)
    draft.commit(context[:window], torch.arange(far - window, far, device=device))
    step_graph = capture(step, reps=1, device=device)
    (h, raw), proposals, (draws, q) = step_graph.output
    assert h.shape == (tokens - 1, config.hidden_size)
    for start, accepted in ((0, 0), (far, tokens - 1), (1, 1)):
        prefix = min(window, start)
        block.copy_(context[prefix : prefix + tokens])
        block[accepted + 1 :].fill_(torch.nan)
        positions.copy_(torch.arange(start, start + tokens, device=device))
        last.fill_(accepted)
        anchor.fill_((start + accepted + 1) % 16)
        step_graph.graph.replay()
        assert torch.isfinite(h).all()
        assert_head_matches_selector(
            draft.head, selector, h, raw, anchor, proposals, (draws, q), sampling
        )

    # After the norm: the head and the selector, which clears q, with noise between them.
    sms = hardware(device).sms
    pos = positions[:1] + last + 1
    for sampled, tail in ((False, 2), (True, 3)):
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            if sampled:
                draft.sample(anchor, pos, sampling)
            else:
                draft.propose(anchor, pos)
        graph.instantiate()
        names = _graph_names(graph)
        mode = "sample" if sampled else "greedy"
        assert f"draft_selector_{mode}" in names[-1]
        assert sum("selector" in name for name in names) == 1
        if quantized_head:
            assert "rms_norm" in names[-tail - 1]
            assert names[-tail].startswith(f"glimmer_head_w4a16_top16_{sms}_kernel")
    # The dense oracle compiled the logits head too; only the target takes its argmax.
    assert len(compiled) == (4 if quantized_head else 2) and compiled <= listed


@pytest.mark.usefixtures("requires_b200", "release_cuda_memory")
@pytest.mark.parametrize("sampling", [GREEDY, Sampling(0.8, 16, 0.9)])
@torch.no_grad()
def test_spec_step_replays_the_fused_head(tmp_path, sampling):
    """A replayed step accepts the fused proposals the target agrees with, reading the
    sampled ones' q from the drafter's buffer."""
    torch.manual_seed(47)
    tokens, agree, start = 8, 3, 3
    draft = full_head_draft(tmp_path, 64, tokens, quantized_head=True)
    device, config = draft.embed.device, draft.config
    features = torch.randn(
        tokens, len(draft.taps), config.hidden_size, device=device, dtype=torch.bfloat16
    )
    draft.commit(features[: start + 1], torch.arange(start + 1, device=device))

    class StubTarget:
        def __init__(self):
            self.tokens = tokens
            self.logits = torch.zeros(tokens, config.vocab_size, device=device)

        def __call__(self, ids, pos):
            return self.logits, features

    target = StubTarget()
    step = SpecStep(target, draft)
    token = torch.empty(1, device=device, dtype=torch.long)
    pos = torch.empty(1, device=device, dtype=torch.long)
    out = torch.zeros(tokens + 1, device=device, dtype=torch.long)

    def run():
        token.fill_(5)
        pos.fill_(start)
        step(token, pos, out, sampling)

    captured = capture(run, reps=1, device=device)
    # Rejected rows are rewritten: every replay proposes from the same context.
    drafts = draft.propose(torch.full_like(token, 5), torch.full_like(pos, start + 1))
    target.logits[torch.arange(agree, device=device), drafts[:agree]] = 50.0
    target.logits[agree:, 3] = 50.0
    verified = target.logits.argmax(-1)
    captured.graph.replay()
    count = int(out[0])
    if sampling == GREEDY:
        assert count == agree + 1
    # A sampled draft survives only where it is the target's one token.
    assert 1 <= count <= tokens and torch.equal(out[1 : 1 + count], verified[:count])
    assert pos.item() == start + count and token.item() == verified[count - 1]


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("sampling", [GREEDY, Sampling(0.8, 16, 0.9)])
@torch.no_grad()
def test_spec_step_cuda_graph_end_to_end(requires_cuda, tmp_path, quantized, sampling):
    """Full SpecStep with DFlash-2 captures and replays cleanly for greedy and sampling."""
    torch.manual_seed(31)
    h, vocab, tokens = 256, 192, 8
    target_cfg = ref.MuseGlimmerTextConfig(
        num_hidden_layers=3,
        hidden_size=h,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=vocab,
        sliding_window=19,
        layer_types=["sliding_attention"] * 3,
        layer_rope_theta=[500000.0] * 3,
    )
    with torch.device("cuda"):
        embed = torch.randn(vocab, h, dtype=torch.bfloat16) * 0.1
        lm_head = torch.randn(vocab, h, dtype=torch.bfloat16) * 0.1
        norm = torch.ones(h, dtype=torch.bfloat16)
        target_weights = ref.Weights(target_cfg, embed, lm_head, (), norm)

    draft_cfg = DFlash2Config(
        hidden_size=h,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=vocab,
        mask_token_id=vocab - 1,
        sliding_window=19,
        target_layer_ids=(0, 1),
        block_size=16,
        conv_group_size=16,
        selector_rank=32,
        selector_top_k=8,
    )
    save_dflash2_checkpoint(tmp_path, draft_cfg, quantized=quantized)
    draft = DFlash(tmp_path, target_weights, 128, tokens)

    class StubTarget:
        def __init__(self):
            self.tokens = tokens
            self.logits = torch.randn(tokens, vocab, device="cuda", dtype=torch.float32)
            self.feats = torch.randn(
                tokens, len(draft.taps), h, device="cuda", dtype=torch.bfloat16
            )

        def __call__(self, ids, pos):
            return self.logits, self.feats

    step = SpecStep(StubTarget(), draft)
    token = torch.tensor([5], device="cuda", dtype=torch.long)
    pos = torch.tensor([3], device="cuda", dtype=torch.long)
    out = torch.zeros(tokens + 1, device="cuda", dtype=torch.long)

    # Warm up eagerly before CUDA graph capture, then capture and replay.
    step(token, pos, out, sampling)
    token.fill_(7)
    pos.fill_(10)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step(token, pos, out, sampling)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step(token, pos, out, sampling)

    token.fill_(9)
    pos.fill_(12)
    graph.replay()
    count = int(out[0].item())
    assert 1 <= count <= tokens
    assert pos.item() == 12 + count
    assert token.item() == out[count].item()
    assert all(0 <= int(t) < vocab for t in out[1 : 1 + count].tolist())

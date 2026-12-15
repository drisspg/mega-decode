"""The shipped Qwen4 MTP head: reference equations, indexed KV repair and chained drafts."""

import json
from dataclasses import replace

import pytest
import torch

from mega_decode.qwen4 import mtp, ref

from .qwen4_tiny import transformers_qwen4

pytestmark = pytest.mark.usefixtures("seed_cpu")


def small_config():
    return ref.Qwen4Config(
        hidden_size=32, vocab_size=64, eos_token_id=1, layer_types=(ref.INDEXED,),
        hc_count=4, hc_lowrank=8, num_q_heads=4, num_kv_heads=2, head_dim=16, rotary_dim=8,
        index_heads=2, index_head_dim=8, index_budget=8, num_experts=4, experts_per_token=2,
        moe_intermediate_size=16, shared_intermediate_size=16, ple_layers=(),
    )  # fmt: skip


@pytest.mark.parametrize("compact", [False, True])
def test_fp8_mtp_shards_expand_or_pack_routed_experts_without_loading_target(tmp_path, compact):
    from safetensors.torch import save_file

    cfg = replace(small_config(), hidden_size=128, moe_intermediate_size=128, num_experts=2)
    prefix = "layers.0.mlp.experts."
    index = {"model.language_model.embed_tokens.weight": "absent.safetensors"}
    for i in range(cfg.num_experts):
        tensors = {}
        for j, part in enumerate(("gate", "up", "down")):
            key = f"mtp.{prefix}{i}.{part}_proj.weight"
            tensors[key] = torch.full((128, 128), 1 + j).to(torch.float8_e4m3fn)
            tensors[key + "_scale_inv"] = torch.tensor([[0.25 * (i + 1)]])
        shard = f"expert-{i}.safetensors"
        save_file(tensors, tmp_path / shard)
        index.update(dict.fromkeys(tensors, shard))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    state = mtp._load_mtp_state(tmp_path, cfg, torch.device("cpu"), fp8=True, compact=compact)
    if compact:
        for key in (prefix + "gate_up_proj", prefix + "down_proj"):
            weight = state[key]
            scale = state.pop(key + "_scale_inv")
            assert weight.dtype == torch.float8_e4m3fn and scale.dtype == torch.float32
            state[key] = ref.expert_matrix(weight, scale)
    assert set(state) == {prefix + "gate_up_proj", prefix + "down_proj"}
    gate, up = state[prefix + "gate_up_proj"].chunk(2, dim=1)
    for factor, matrix in enumerate((gate, up, state[prefix + "down_proj"]), 1):
        expected = torch.tensor([0.25, 0.5], dtype=torch.bfloat16) * factor
        torch.testing.assert_close(
            matrix, expected[:, None, None].expand(2, 128, 128), atol=0, rtol=0
        )


def test_target_kv_replaces_recursive_draft_kv_on_rewind():
    cfg = small_config()
    h = cfg.hidden_size
    weights = mtp.MTPWeights(
        ref.random_weights(cfg, seed=123, device="cpu"),
        torch.randn(h).bfloat16(), torch.randn(cfg.hc_size).bfloat16(),
        (torch.randn(h, h) / h**0.5).bfloat16(), (torch.randn(h, h) / h**0.5).bfloat16(),
    )  # fmt: skip
    capacity, prefix = 64, 37  # Wrap the feature ring; start the proposal mid QSA group.
    tokens = torch.randint(cfg.vocab_size, (capacity,))
    hidden = torch.randn(capacity, cfg.hc_size).bfloat16()
    positions = torch.arange(capacity)
    drafter = mtp.MTPDrafter(weights, tokens, 3)
    drafter.commit(hidden[:prefix], positions[:prefix])
    drafter.propose(tokens[prefix : prefix + 1], positions[prefix : prefix + 1])
    # Verify a partly rejected block. Later target features differ from both the draft's
    # recursive outputs and these discarded target rows. Then rewind several positions, as
    # when the chat hits a stop in the middle of an already verified block.
    drafter.commit(
        hidden[prefix : prefix + 4], positions[prefix : prefix + 4], last=torch.tensor(1)
    )
    start, end = prefix - 3, prefix + 2
    hidden[start:end].normal_()
    tokens[start:end].random_(cfg.vocab_size)
    drafter.commit(hidden[start:end], positions[start:end])

    # Full MTP teacher forcing, on a fresh cache, sees no discarded token. It aligns prompt's
    # second token with the first target feature, at position zero.
    cache = ref.Qwen4Cache.empty(cfg, capacity, device="cpu")
    mtp.forward_tokens(weights, hidden[: end - 1], tokens[1:end], 0, cache)
    for actual, expected in (
        (drafter.cache.k[:, :, : end - 1], cache.k[:, :, : end - 1]),
        (drafter.cache.v[:, :, : end - 1], cache.v[:, :, : end - 1]),
        (drafter.cache.index_k[:, : end - 1], cache.index_k[:, : end - 1]),
        (
            drafter.cache.index_groups[:, : (end - 1) // cfg.index_group],
            cache.index_groups[:, : (end - 1) // cfg.index_group],
        ),
    ):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    row = hidden[end - 1 : end]
    anchor = token = tokens[end : end + 1]
    expected = []
    for i in range(3):
        logits, row = mtp.forward_tokens(weights, row, token, end - 1 + i, cache)
        token = logits.argmax(-1)
        expected.append(token)
    assert torch.equal(drafter.propose(anchor, positions[end : end + 1]), torch.cat(expected))


@torch.no_grad()
def test_checkpoint_forward_matches_sglang_fusion_and_hf_eager_decoder(tmp_path, monkeypatch):
    """SGLang qwen4_exp_mtp.py:78-120's HC fusion feeding actual upstream torch decoder
    modules. Exercise the released mtp.* checkpoint names, without storing/loading a target.
    """
    monkeypatch.setenv("USE_HUB_KERNELS", "0")
    modeling = transformers_qwen4()
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    cfg = small_config()
    h = cfg.hidden_size
    config = modeling.Qwen4MoeTextConfig(
        hidden_size=h, num_hidden_layers=1, layer_types=["indexed_attention"],
        hc_count=cfg.hc_count, hc_lowrank=cfg.hc_lowrank,
        num_attention_heads=cfg.num_q_heads, num_key_value_heads=cfg.num_kv_heads,
        head_dim=cfg.head_dim, rope_parameters={"rope_type": "default", "rope_theta": 1e7,
            "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1]},
        indexer_n_heads=cfg.index_heads, indexer_head_dim=cfg.index_head_dim,
        indexer_budget=cfg.index_budget, indexer_compress_ratio=cfg.index_group,
        num_experts=cfg.num_experts, num_experts_per_tok=cfg.experts_per_token,
        moe_intermediate_size=cfg.moe_intermediate_size,
        shared_expert_intermediate_size=cfg.shared_intermediate_size,
        vocab_size=cfg.vocab_size, eos_token_id=1,
    )  # fmt: skip
    hf = AutoModelForCausalLM.from_config(
        config,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        experts_implementation="eager",
    ).eval()
    # The two pre-FC norms, unlike HC mixer's grouped norm, each cover their full input row.
    embedding_norm = modeling.Qwen4MoeTextRMSNorm(h, eps=cfg.rms_eps).bfloat16()
    hidden_norm = modeling.Qwen4MoeTextRMSNorm(cfg.hc_size, eps=cfg.rms_eps).bfloat16()
    fc_embedding, fc_hidden = (torch.nn.Linear(h, h, bias=False).bfloat16() for _ in range(2))
    for norm in (embedding_norm, hidden_norm):
        norm.weight.normal_()
    params = {
        "pre_fc_norm_embedding.weight": embedding_norm.weight,
        "pre_fc_norm_hidden.weight": hidden_norm.weight,
        "fc_embedding.weight": fc_embedding.weight,
        "fc_hidden.weight": fc_hidden.weight,
        **{k: v for k, v in hf.model.state_dict().items() if k.startswith(("layers.", "hyper_"))},
    }
    save_file({f"mtp.{k}": v for k, v in params.items()}, tmp_path / "draft.safetensors")
    mtp_config = {
        "hybrid": True,
        "num_hidden_layers": 1,
        "layer_types": ["full_attention"],
        "rope_theta": 1e7,
    }
    text = {"mtp_num_hidden_layers": 1, "mtp": mtp_config}
    (tmp_path / "config.json").write_text(json.dumps({"text_config": text}))
    target = ref.weights_from_hf(hf)
    weights = mtp.load_mtp_weights(tmp_path, target)
    assert weights.decoder.embed is target.embed and weights.decoder.lm_head is target.lm_head

    length = 13  # QSA selects complete groups and a nonempty tail.
    next_ids = torch.randint(cfg.vocab_size, (length,))
    features = torch.randn(length, cfg.hc_size).bfloat16()
    fused = fc_embedding(embedding_norm(hf.model.embed_tokens(next_ids)))[:, None] + fc_hidden(
        hidden_norm(features).view(length, cfg.hc_count, h)
    )
    position_ids = torch.arange(length).view(1, 1, -1).expand(3, 1, -1)
    streams = hf.model.layers[0](
        fused.view(1, length, cfg.hc_size),
        position_embeddings=hf.model.rotary_emb(fused, position_ids),
        attention_mask=torch.arange(length + 1)[None],
    )
    expected = hf.lm_head(hf.model.hyper_connection_mixer(streams))[0].float()
    logits, rows = mtp.forward_tokens(
        weights, features, next_ids, 0, ref.Qwen4Cache.empty(cfg, 16, device="cpu")
    )
    torch.testing.assert_close(rows, streams[0], rtol=0, atol=0)
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)

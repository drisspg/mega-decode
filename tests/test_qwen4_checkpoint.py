"""CPU checkpoint assembly and Hub revision selection."""

from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from mega_decode.megakernel.device import current_device
from mega_decode.qwen4 import ref


@pytest.mark.parametrize(
    ("last_shard", "offset", "size", "valid"),
    [
        pytest.param(True, 2, 2, True, id="ends-at-last-row"),
        pytest.param(False, 2, 2, False, id="missing-final-shard"),
        pytest.param(True, 2, 0, False, id="empty-head"),
        pytest.param(True, -1, 2, False, id="negative-offset"),
        pytest.param(True, 2**63 - 1, 2, False, id="overflowing-end"),
    ],
)
def test_sharded_ple_head_bounds(tmp_path, last_shard, offset, size, valid):
    prefix = "layers.1.ple.ple_embedding."
    key = ref.TEXT_PREFIX + prefix
    table = torch.arange(8, dtype=torch.bfloat16).reshape(4, 2)
    save_file(
        {
            key + "ngram_embedding.shard_0.weight": table[:2],
            key + "ngram_heads_vocab_sizes": torch.tensor([2, size]),
            key + "ngram_heads_offsets": torch.tensor([0, offset]),
        },
        tmp_path / "first.safetensors",
    )
    if last_shard:
        save_file(
            {key + "ngram_embedding.shard_1.weight": table[2:]}, tmp_path / "last.safetensors"
        )
    cfg = ref.Qwen4Config(heads_per_ngram=1)
    if valid:
        loaded = ref._load_text_state(tmp_path, cfg, "cpu")
        torch.testing.assert_close(loaded[prefix + "ngram_embedding.weight"], table)
    else:
        with pytest.raises(ValueError, match=r"layers\.1\.ple.*head"):
            ref._load_text_state(tmp_path, cfg, "cpu")


def test_hub_checkpoint_revision_is_pinned_and_overridable(tmp_path):
    with patch("huggingface_hub.snapshot_download", return_value=str(tmp_path)) as download:
        assert ref.checkpoint_dir("Qwen/Qwen4-35B-A3B") == tmp_path
        assert download.call_args.kwargs["revision"] == "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
        assert set(download.call_args.kwargs["allow_patterns"]) == {
            "config.json",
            "generation_config.json",
            "*.safetensors*",
            "tokenizer-compat/*",
        }
        ref.checkpoint_dir(ref.FP8_MODEL)
        assert download.call_args.kwargs["revision"] == ref.FP8_REVISION
        ref.checkpoint_dir(ref.FP8_MODEL, revision="my-revision")
        assert download.call_args.kwargs["revision"] == "my-revision"


@pytest.mark.parametrize(
    "field, value",
    [
        ("quant_method", "mxfp8"),
        ("activation_scheme", "static"),
        ("weight_block_size", [1, 32]),
        ("scale_fmt", "ue8m0"),
        ("modules_to_convert", "ple.ple_embedding.ngram_embedding"),
        ("modules_to_convert", ["lm_head"]),
    ],
)
def test_reject_unsupported_fp8_metadata(field, value):
    metadata = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "activation_scheme": "dynamic",
    }
    with pytest.raises(ValueError, match="FP8"):
        ref.is_fp8_checkpoint({"text_config": {"quantization_config": {**metadata, field: value}}})


def test_fp8_nested_config_and_optional_conversions():
    quant = {
        "quant_method": "fp8", "weight_block_size": [128, 128], "activation_scheme": "dynamic",
        "modules_to_convert": None,
    }  # fmt: skip
    assert ref.is_fp8_checkpoint(
        {"quantization_config": None, "text_config": {"quantization_config": quant}}
    )
    assert not ref.is_fp8_checkpoint({"text_config": None})


@pytest.fixture(params=["cpu", "spark"])
def checkpoint_device(request):
    if request.param == "cpu":
        return torch.device("cpu")
    request.getfixturevalue("requires_gb10")
    return current_device()


@pytest.mark.parametrize(
    "issue", ["missing-scale", "scale-shape", "wrong-codes", "unexpected-fp8"]
)
def test_reject_malformed_fp8_expert(tmp_path, issue, checkpoint_device):
    cfg = ref.Qwen4Config(
        hidden_size=128,
        moe_intermediate_size=128,
        num_experts=1,
        layer_types=(ref.LINEAR,),
        ple_layers=(),
    )
    state = {}
    prefix = ref.TEXT_PREFIX + "layers.0.mlp.experts.0."
    for part in ("gate", "up", "down"):
        stem = prefix + part + "_proj.weight"
        state[stem] = torch.empty((128, 128), dtype=torch.float8_e4m3fn)
        state[stem + "_scale_inv"] = torch.ones(1, 1)
    stem = prefix + "gate_proj.weight"
    if issue == "missing-scale":
        del state[stem + "_scale_inv"]
    elif issue == "scale-shape":
        state[stem + "_scale_inv"] = torch.ones(2, 1)
    elif issue == "wrong-codes":
        state[stem] = torch.empty((128, 128), dtype=torch.float8_e5m2)
    else:
        state[ref.TEXT_PREFIX + "norm.weight"] = torch.empty(128, dtype=torch.float8_e8m0fnu)
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match=r"gate_proj.weight.*expected|norm.weight.*unexpected"):
        ref._load_text_state(tmp_path, cfg, checkpoint_device, fp8=True)


def test_fp8_expert_and_embedding_shards(tmp_path, checkpoint_device):
    cfg = ref.Qwen4Config(
        hidden_size=256,
        moe_intermediate_size=128,
        num_experts=2,
        layer_types=(ref.LINEAR,),
        ple_layers=(0,),
        heads_per_ngram=1,
    )
    prefix = "layers.0.mlp.experts."
    table = "layers.0.ple.ple_embedding."
    data = {
        table + "ngram_heads_offsets": torch.tensor([0, 2]),
        table + "ngram_heads_vocab_sizes": torch.tensor([2, 2]),
        table + "ngram_embedding.weight_scale": torch.tensor(0.25, dtype=torch.bfloat16),
    }
    fp8 = torch.float8_e4m3fn
    rows = torch.arange(16).view(4, 4).to(fp8)
    for i in range(2):
        data[table + f"ngram_embedding.shard_{i:02}.weight"] = rows[2 * i : 2 * i + 2]
        for j, part in enumerate(("gate", "up", "down")):
            key = prefix + f"{i}.{part}_proj.weight"
            shape = (256, 128) if part == "down" else (128, 256)
            data[key] = torch.full(shape, 1 + i + j).to(fp8)
            data[key + "_scale_inv"] = torch.tensor([0.25, 0.5]).view(shape[0] // 128, -1)
    # Split projections and scales across files, not at layer boundaries.
    for shard in range(2):
        items = list(data.items())[shard::2]
        save_file({ref.TEXT_PREFIX + k: v for k, v in items}, tmp_path / f"{shard}.safetensors")
    loaded = ref._load_text_state(tmp_path, cfg, checkpoint_device, fp8=True)
    assert all(t.device == checkpoint_device for t in loaded.values())
    loaded = {name: t.cpu() for name, t in loaded.items()}
    assert loaded[table + "ngram_embedding.weight_scale"].shape == (1,)
    actual = loaded[table + "ngram_embedding.weight"]
    assert actual.dtype == fp8
    torch.testing.assert_close(actual.float(), rows.float())
    for name, parts in (("gate_up_proj", ["gate", "up"]), ("down_proj", ["down"])):
        matrices = []
        for i in (1, 0):
            projections = []
            for part in parts:
                key = prefix + f"{i}.{part}_proj.weight"
                scale = (
                    data[key + "_scale_inv"].repeat_interleave(128, 0).repeat_interleave(128, 1)
                )
                projections.append(data[key].float() * scale)
            matrices.append(torch.cat(projections))
        weight = loaded[prefix + name]
        assert weight.dtype == fp8
        got = ref.expert_matrix(weight, loaded[prefix + name + "_scale_inv"], torch.tensor([1, 0]))
        torch.testing.assert_close(got, torch.stack(matrices).bfloat16(), atol=0, rtol=0)

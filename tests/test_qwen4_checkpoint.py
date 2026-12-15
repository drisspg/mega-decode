"""CPU checkpoint assembly and Hub revision selection."""

from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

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
        ref.checkpoint_dir(ref.FP8_MODEL)
        assert download.call_args.kwargs["revision"] == ref.FP8_REVISION
        ref.checkpoint_dir(ref.FP8_MODEL, revision="my-revision")
        assert download.call_args.kwargs["revision"] == "my-revision"


def test_fp8_expert_and_embedding_shards(tmp_path):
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
        data[table + f"ngram_embedding.shard_{i}.weight"] = rows[2 * i : 2 * i + 2]
        for j, part in enumerate(("gate", "up", "down")):
            key = prefix + f"{i}.{part}_proj.weight"
            shape = (256, 128) if part == "down" else (128, 256)
            data[key] = torch.full(shape, 1 + i + j).to(fp8)
            data[key + "_scale_inv"] = torch.tensor([0.25, 0.5]).view(shape[0] // 128, -1)
    # Split projections and scales across files, not at layer boundaries.
    for shard in range(2):
        items = list(data.items())[shard::2]
        save_file({ref.TEXT_PREFIX + k: v for k, v in items}, tmp_path / f"{shard}.safetensors")
    loaded = ref._load_text_state(tmp_path, cfg, "cpu", fp8=True)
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

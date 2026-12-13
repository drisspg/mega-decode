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
        ref.checkpoint_dir("Qwen/Qwen4-35B-A3B", revision="my-revision")
        assert download.call_args.kwargs["revision"] == "my-revision"

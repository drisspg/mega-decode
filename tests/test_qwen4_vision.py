"""Qwen4's patch grid, BF16 vision tower and projected prompt rows."""

import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpVisionConfig,
    Qwen4ExpVisionModel,
)

from mega_decode.qwen4 import vision

from .image_support import data_url, gradient

CPU = torch.device("cpu")
PROCESSOR = {
    "image_processor_type": "Qwen2VLImageProcessorFast",
    "size": {"shortest_edge": 65536, "longest_edge": 16777216},
    "patch_size": 16,
    "merge_size": 2,
    "temporal_patch_size": 2,
    "image_mean": [0.5] * 3,
    "image_std": [0.5] * 3,
}


def test_small_image_matches_the_fast_processor(tmp_path):
    # Transformers 5.24.1 Qwen2VLImageProcessor with torchvision 0.29.2, pinned settings.
    image = vision.Images(tmp_path, CPU).open(data_url(gradient(20, 33)))
    assert image.shape == (3, 224, 352) and image.tokens == 77
    points = ((28, 44), (84, 220), (112, 176), (196, 88))
    actual = torch.stack([image.pixels[:, row, col] for row, col in points])
    expected = [[30, 38, 189], [94, 161, 61], [203, 207, 126], [224, 64, 163]]
    torch.testing.assert_close(actual.int(), torch.tensor(expected).int(), atol=1, rtol=0)


def test_large_images_fit_the_grid_but_extreme_aspect_ratios_are_rejected(tmp_path):
    images = vision.Images(tmp_path, CPU)
    image = images.open(data_url(Image.new("L", (4128, 4128))))
    assert image.shape == (3, 4096, 4096) and image.tokens == 16384
    with pytest.raises(ValueError, match="aspect ratio"):
        images.open(data_url(Image.new("L", (201, 1))))


@pytest.fixture
def tower(seed_cpu) -> Qwen4ExpVisionModel:
    config = Qwen4ExpVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        depth=1,
        num_position_embeddings=64,
        out_hidden_size=48,
    )
    return Qwen4ExpVisionModel._from_config(
        config, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()


@pytest.fixture
def checkpoint(tmp_path, tower) -> Path:
    config = {
        "vision_config": dict(tower.config.to_dict(), model_type="qwen4_moe_vision"),
        "text_config": {
            "hidden_size": 48,
            "rope_parameters": {"mrope_section": [11, 11, 10], "mrope_interleaved": True},
        },
        "image_token_id": 248056,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))
    # The FP8 checkpoint distributes BF16 vision weights among its language shards.
    weights = tower.state_dict(prefix="model.visual.")
    merger = {key: weights.pop(key) for key in list(weights) if ".merger." in key}
    merger["model.language_model.embed_tokens.weight"] = torch.zeros(3, 48)
    save_file(merger, tmp_path / "model-0.safetensors")
    save_file(weights, tmp_path / "model-1.safetensors")
    return tmp_path


@torch.no_grad()
def test_first_image_matches_transformers_through_the_merger(checkpoint, tower):
    assert vision.unsupported(checkpoint) is None
    images = vision.Images(checkpoint, CPU)
    # Already on the patch grid: PIL and torchvision agree without a resample.
    picture = gradient(224, 320)
    image = images.open(data_url(picture))
    assert image.tokens == 70 and images.tower is None
    inputs = Qwen2VLImageProcessorPil(**PROCESSOR)(images=[picture], return_tensors="pt")
    expected = tower(inputs.pixel_values.bfloat16(), grid_thw=inputs.image_grid_thw).pooler_output
    torch.testing.assert_close(images.encode(image), expected, rtol=0, atol=0)


def test_older_text_downloads_use_the_pinned_processor_defaults(checkpoint):
    (checkpoint / "preprocessor_config.json").unlink()
    assert vision.unsupported(checkpoint) is None


@pytest.mark.parametrize(
    "field,value",
    [("image_mean", [0.0] * 3), ("max_pixels", 65536), ("do_resize", False)],
)
def test_incompatible_image_processor_is_rejected(checkpoint, field, value):
    processor = {**PROCESSOR, field: value}
    (checkpoint / "preprocessor_config.json").write_text(json.dumps(processor))
    assert field in vision.unsupported(checkpoint)


@pytest.mark.parametrize("case", ["image_token_id", "patch_size", "out_hidden_size", "M-RoPE"])
def test_incompatible_decoder_or_tower_is_rejected(checkpoint, case):
    file = checkpoint / "config.json"
    config = json.loads(file.read_text())
    if case == "M-RoPE":
        config["text_config"]["rope_parameters"]["mrope_interleaved"] = False
    elif case == "image_token_id":
        config[case] += 1
    else:
        config["vision_config"][case] += 1
    file.write_text(json.dumps(config))
    assert case in vision.unsupported(checkpoint)


@pytest.mark.parametrize("case", ["incomplete", "BF16", "projection"])
def test_incompatible_vision_weights_are_rejected(checkpoint, case):
    shard = checkpoint / "model-0.safetensors"
    weights = load_file(shard)
    key = "model.visual.merger.linear_fc2.weight"
    if case == "incomplete":
        del weights[key]
    elif case == "BF16":
        weights[key] = weights[key].float()
    else:
        weights[key] = weights[key][:-1]
    save_file(weights, shard)
    assert case in vision.unsupported(checkpoint)

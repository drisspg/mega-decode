"""Inkling 2 Mini's image processor, checkpoint naming and projected prompt rows."""

import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import (
    Inkling2LoopConfig,
    Inkling2LoopForConditionalGeneration,
    Inkling2VisionConfig,
)

from mega_decode.inkling import vision

from .image_support import data_url, encoded, gradient
from .inkling_tiny import tiny_config

CPU = torch.device("cpu")


def test_alpha_is_composited_on_the_inkling_checkerboard(tmp_path):
    image = Image.new("RGBA", (41, 13), (78, 123, 230, 126))
    pixels = vision.Images(tmp_path, CPU).preprocess(encoded(image))
    # Inkling2ImageProcessor (Transformers 5.24.1): alternating light and dark 8px squares.
    assert pixels[:, 0, 0].tolist() == [142, 164, 217]
    assert pixels[:, 0, 8].tolist() == [116, 138, 191]
    assert pixels[:, 8, 0].tolist() == [116, 138, 191]
    assert pixels[:, 8, 8].tolist() == [142, 164, 217]


def test_inkling_limits_the_padded_grid_not_the_pixel_count(tmp_path):
    images = vision.Images(tmp_path, CPU)
    assert images.open(data_url(Image.new("L", (1, 4096 * 40)))).tokens == 4096
    with pytest.raises(ValueError, match="4096 Inkling image tokens"):
        images.open(data_url(Image.new("L", (1, 4096 * 40 + 1))))


@pytest.fixture
def model(seed_cpu) -> Inkling2LoopForConditionalGeneration:
    text = tiny_config()
    config = Inkling2LoopConfig(
        text_config=text,
        vision_config=Inkling2VisionConfig(
            num_hidden_layers=1,
            num_attention_heads=2,
            hidden_size=32,
            projection_hidden_dim=48,
            text_hidden_size=text.hidden_size,
        ),
    )
    return Inkling2LoopForConditionalGeneration._from_config(config, dtype=torch.bfloat16).eval()


@pytest.fixture
def checkpoint(model, tmp_path) -> Path:
    # save_pretrained writes the release's model.visual.* names, not the in-memory names.
    model.save_pretrained(
        tmp_path, state_dict=model.model.vision_tower.state_dict(prefix="model.vision_tower.")
    )
    processor = {
        "processor_class": "Inkling2Processor",
        "image_token": "<|unused_200054|>",
        "image_processor": {
            "image_processor_type": "Inkling2ImageProcessor",
            "size": {"height": 40, "width": 40},
            "do_convert_rgb": True,
            "do_normalize": True,
            "do_rescale": True,
            "rescale_factor": 1 / 255,
            "image_mean": [0.5] * 3,
            "image_std": [0.5] * 3,
        },
    }
    (tmp_path / "processor_config.json").write_text(json.dumps(processor))
    return tmp_path


@torch.no_grad()
def test_first_image_matches_transformers_including_padding_and_projection(model, checkpoint):
    assert vision.unsupported(checkpoint) is None
    images = vision.Images(checkpoint, CPU)
    picture = gradient(43, 81)
    image = images.open(data_url(picture))
    assert image.tokens == 6 and images.tower is None

    # Inkling pads the right and bottom with -1 on the byte scale, then normalizes.
    canvas = torch.full((80, 120, 3), -1.0)
    canvas[:43, :81] = torch.tensor(list(picture.get_flattened_data())).view(43, 81, 3)
    patches = torch.stack([tile for row in canvas.split(40) for tile in row.split(40, dim=1)])
    inputs = (patches - 127.5) / 127.5
    expected = model.get_image_features(inputs, torch.tensor([[1, 2, 3]])).pooler_output[0]
    torch.testing.assert_close(images.encode(image), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("file", "section", "field", "value"),
    [
        ("processor_config", "image_processor", "do_normalize", False),
        ("processor_config", "image_processor", "do_convert_rgb", 1),
        ("config", "vision_config", "patch_size", 16),
        ("config", "vision_config", "num_attention_heads", 3),
        ("config", "vision_config", "text_hidden_size", 128),
    ],
)
def test_incompatible_metadata_disables_images(checkpoint, file, section, field, value):
    path = checkpoint / f"{file}.json"
    config = json.loads(path.read_text())
    config[section][field] = value
    path.write_text(json.dumps(config))
    reason = vision.unsupported(checkpoint)
    assert reason and section in reason


@pytest.mark.parametrize(
    ("key", "error"),
    [
        ("model.visual.proj_out.weight", "projection"),
        ("model.visual.backbone.layers.0.ln_1.weight", "incomplete"),
    ],
)
def test_missing_vision_weights_disable_images(checkpoint, key, error):
    file = checkpoint / "model.safetensors"
    weights = load_file(file)
    del weights[key]
    save_file(weights, file)
    reason = vision.unsupported(checkpoint)
    assert reason and error in reason


def test_vision_weights_must_be_bf16(checkpoint):
    file = checkpoint / "model.safetensors"
    weights = load_file(file)
    key = "model.visual.proj_in.weight"
    weights[key] = weights[key].float()
    save_file(weights, file)
    reason = vision.unsupported(checkpoint)
    assert reason and "BF16" in reason


def test_multiple_shards_cannot_redefine_a_vision_weight(checkpoint):
    key = "model.visual.backbone.ln_pre.bias"
    weights = load_file(checkpoint / "model.safetensors")
    save_file({key: weights[key]}, checkpoint / "second.safetensors")
    reason = vision.unsupported(checkpoint)
    assert reason and "duplicate" in reason

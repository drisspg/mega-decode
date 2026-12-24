"""Glimmer's image grid, vision tower and post-normalization embedding injection."""

import itertools
import json
import math
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor

from mega_decode.megakernel import vision

from . import modelopt

if TYPE_CHECKING:
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerModel

    from . import ref

PREFIX = "model.vision_"
PATCH, MERGE, FRAMES = 14, 2, 2  # a still image fills both frames of a temporal patch
MAX_TOKENS = 4096  # per image
# GPU memory that startup leaves for the first image. The tower takes 3.87 GB. It peaked at
# 4.29 GB while loading the NVFP4 checkpoint's and at 4.87 GB while encoding 4,080 tokens.
RESERVE = 6 << 30
# What preprocess implements, by the names of processor_config.json.
PROCESSOR = {
    "image_processor_type": "MuseGlimmerImageProcessor",
    "patch_size": PATCH,
    "merge_size": MERGE,
    "temporal_patch_size": FRAMES,
    "max_image_tokens": MAX_TOKENS,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "resample": 1,  # Lanczos
    "do_convert_rgb": True,
    "do_resize": True,
    "do_rescale": True,
    "rescale_factor": 1 / 255,
    "do_normalize": True,
}
MXFP8 = {"quant_algo": "MXFP8", "group_size": 32}


def target_size(height: int, width: int) -> tuple[int, int]:
    """Transformers' ``smart_resize`` for this checkpoint: whole 28-pixel tokens, at most
    MAX_TOKENS of them, in the grid closest to the image's aspect ratio."""
    unit = PATCH * MERGE
    rows, cols = height / unit, width / unit
    ratio = cols / rows
    if rows * cols > MAX_TOKENS:
        rows = (MAX_TOKENS / ratio) ** 0.5
        cols = rows * ratio
    sizes = itertools.product(
        (math.floor(rows), math.ceil(rows)), (math.floor(cols), math.ceil(cols))
    )
    fits = [(r, c) for r, c in set(sizes) if r >= 1 and c >= 1 and r * c <= MAX_TOKENS]
    if not fits:  # Transformers would exceed its own limit
        raise ValueError(f"a {width} x {height} image is too narrow to fit {MAX_TOKENS} tokens")
    rows, cols = min(fits, key=lambda grid: abs(grid[0] / grid[1] - height / width))
    return rows * unit, cols * unit


def preprocess(data: bytes) -> Tensor:
    """The first frame of an encoded image as uint8 RGB [3, height, width], at the tower's
    resolution. Raise ValueError for anything but a complete image of a supported format."""
    pixels = vision.decode_rgb(data)
    height, width = pixels.shape[1:]
    size = target_size(height, width)
    if size == (height, width):
        return pixels.contiguous()
    return F.interpolate(pixels[None], size, mode="lanczos", antialias=True)[0]


def patchify(pixels: Tensor) -> Tensor:
    """FP32 [patches, frames * channels * height * width] in raster order, scaled to [-1, 1]."""
    channels, height, width = pixels.shape
    half = torch.tensor(127.5, device=pixels.device)
    x = (pixels.float() - half) / half
    x = x.view(channels, height // PATCH, PATCH, width // PATCH, PATCH).permute(1, 3, 0, 2, 4)
    return x[:, :, None].expand(-1, -1, FRAMES, -1, -1, -1).flatten(2).flatten(0, 1)


def _recipes(metadata: dict) -> dict[str, dict]:
    layers = (metadata.get("quantization_config") or {}).get("quantized_layers") or {}
    return {name: recipe for name, recipe in layers.items() if name.startswith(PREFIX)}


def unsupported(checkpoint: Path) -> str | None:
    """Why this checkpoint cannot take images, or None. Reads metadata only."""
    metadata = json.loads((checkpoint / "config.json").read_text())
    if not isinstance(metadata.get("vision_config"), dict):
        return "config.json has no vision_config"
    if odd := [r for r in _recipes(metadata).values() if r not in (MXFP8, modelopt.W4A16_RECIPE)]:
        return f"unsupported vision quantization {odd[0]}"
    processor = checkpoint / "processor_config.json"
    if processor.is_file():
        found = json.loads(processor.read_text()).get("image_processor") or {}
        for key, value in PROCESSOR.items():
            if found.get(key, value) != value:
                return f"unsupported image processor {key} {found[key]}"
    for shard in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as source:
            if any(key.startswith(PREFIX) for key in source.offset_keys()):
                return None
    return "the checkpoint has no vision tensors"


def _dequantize(state: dict[str, Tensor], recipes: dict[str, dict]) -> dict[str, Tensor]:
    """BF16 weights. The formats only compress a tower trained in BF16, and at 1.8B parameters
    expanding them once is simpler than quantized kernels for a few calls per conversation."""
    out = {}
    for key in [key for key in state if key.endswith((".weight", ".bias"))]:
        name = key.removesuffix(".weight")
        recipe = recipes.get(name)
        weight = state[key]
        if recipe == MXFP8:
            # One power of two per 32 weights: E8M0 stores its exponent with a bias of 127.
            scale = torch.exp2(state[name + ".weight_scale_inv"].float() - 127)
            weight = weight.float() * scale.repeat_interleave(32, dim=1)
        elif recipe is not None:
            packed = modelopt.projection(state, name, weight.shape[0], 2 * weight.shape[1], recipe)
            weight = packed.block_values().float() * packed.weight_scale_2
        out[key.removeprefix("model.")] = weight.bfloat16()
        del state[key]
    return out


def load_tower(checkpoint: Path, device: torch.device) -> "MuseGlimmerModel":
    """Transformers' vision tower, adapter and projection, without its language model."""
    from transformers import MuseGlimmerConfig
    from transformers.models.muse_glimmer import modeling_muse_glimmer as modeling

    metadata = json.loads((checkpoint / "config.json").read_text())
    recipes = _recipes(metadata)
    metadata.pop("quantization_config", None)
    config = MuseGlimmerConfig.from_dict(metadata)
    config.text_config.num_hidden_layers = 0

    state = vision.load_state(checkpoint, PREFIX, device)
    with torch.device("meta"):
        model = modeling.MuseGlimmerModel(config)
    model.language_model = None
    tower = model.vision_tower
    # Its frequencies are not in the checkpoint.
    tower.rotary_emb = modeling.MuseGlimmerVisionRotaryEmbedding(tower.config).to(device)
    model.load_state_dict(_dequantize(state, recipes), assign=True)
    return model.eval()


class Images(vision.Images):
    reserve_bytes = RESERVE
    preprocess = staticmethod(preprocess)

    def tokens(self, pixels: Tensor) -> int:
        height, width = pixels.shape[1:]
        return height * width // (PATCH * MERGE) ** 2

    def load_tower(self) -> "MuseGlimmerModel":
        return load_tower(self.checkpoint, self.device)

    def project(self, pixels: Tensor) -> Tensor:
        grid = [[1, pixels.shape[1] // PATCH, pixels.shape[2] // PATCH]]
        output = self.tower.get_image_features(
            patchify(pixels.to(self.device)), torch.tensor(grid, device=self.device)
        )
        return output.pooler_output[0]

    def bind(self, ids: list[int], kernels: "ref.Kernels") -> "ref.Kernels":
        """``kernels`` for a chunk of these IDs: its image rows enter the first layer as encoded,
        after the norm that applies to token embeddings only."""
        return replace(kernels, rms_norm=partial(_scatter, kernels.rms_norm, self.spans(ids)))


def _scatter(norm, spans: list[tuple[slice, Tensor]], x: Tensor, eps: float) -> Tensor:
    x = norm(x, eps)
    for rows, features in spans:
        x[rows] = features.to(x.device)
    return x

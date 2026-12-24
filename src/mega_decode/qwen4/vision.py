"""Qwen4 still images: resize on the host, then feed merge-ordered patches through the
checkpoint's BF16 vision transformer and its learned projection into text embeddings.
"""

import json
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import SafetensorError
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from mega_decode.megakernel import vision

VISION_START_TOKEN_ID, VISION_END_TOKEN_ID, IMAGE_TOKEN_ID = 248053, 248054, 248056
PREFIX = "model.visual."
PATCH, MERGE, FRAMES = 16, 2, 2
MIN_PIXELS, MAX_PIXELS = 65536, 16777216  # bounds on resized area, not edge lengths

# Both pinned releases use these settings. Older text-only downloads omitted this file.
PROCESSOR = {
    "image_processor_type": "Qwen2VLImageProcessorFast",
    "size": {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS},
    "patch_size": PATCH,
    "temporal_patch_size": FRAMES,
    "merge_size": MERGE,
    "image_mean": [0.5] * 3,
    "image_std": [0.5] * 3,
}
PROCESSOR_DEFAULTS = {
    "resample": 3,  # bicubic
    "do_convert_rgb": True,
    "do_resize": True,
    "do_rescale": True,
    "rescale_factor": 1 / 255,
    "do_normalize": True,
    "min_pixels": MIN_PIXELS,
    "max_pixels": MAX_PIXELS,
}


def unsupported(checkpoint: Path) -> str | None:
    """Check metadata and shard headers only. An unusable tower needn't prevent text chat."""
    try:
        config = json.loads((checkpoint / "config.json").read_text())
        tower = config.get("vision_config")
        if not isinstance(tower, dict):
            return "config.json has no vision_config"
        text = config["text_config"]
        rope = text["rope_parameters"]
        if rope.get("mrope_section") != [11, 11, 10] or rope.get("mrope_interleaved") is not True:
            return "expected interleaved Qwen4 M-RoPE with sections [11, 11, 10]"
        if (
            config.get("language_model_only", False) is not False
            or tower.get("deepstack_visual_indexes", []) != []
        ):
            return "expected a multimodal Qwen4 checkpoint without DeepStack"
        required = {
            "model_type": "qwen4_moe_vision",
            "in_channels": 3,
            "patch_size": PATCH,
            "temporal_patch_size": FRAMES,
            "spatial_merge_size": MERGE,
            "out_hidden_size": text["hidden_size"],
        }
        tokens = {
            "vision_start_token_id": VISION_START_TOKEN_ID,
            "vision_end_token_id": VISION_END_TOKEN_ID,
            "image_token_id": IMAGE_TOKEN_ID,
        }
        checks = [(tower, required), (config, tokens)]
        processor = checkpoint / "preprocessor_config.json"
        if processor.is_file():
            found = json.loads(processor.read_text())
            checks.append((PROCESSOR_DEFAULTS | found, PROCESSOR_DEFAULTS | PROCESSOR))
        for found, expected in checks:
            for key, value in expected.items():
                actual = found.get(key)
                if type(actual) is not type(value) or actual != value:
                    return f"expected Qwen4 {key}={value}, got {actual}"
        shapes = vision.bf16_shapes(checkpoint, PREFIX)
        if not shapes:
            return "the checkpoint has no vision tensors"
        # Patch conv, position table, merger norm + two linears, then six affine
        # modules per block. Strict state loading checks every name and shape on use.
        if len(shapes) != 9 + 12 * tower["depth"]:
            return "incomplete or unsupported Qwen4 vision tower"
        width = tower["hidden_size"] * MERGE**2
        if shapes.get("merger.linear_fc2.weight") != [text["hidden_size"], width]:
            return "missing or incompatible Qwen4 vision projection"
    except (OSError, ValueError, KeyError, TypeError, AttributeError, SafetensorError) as error:
        return f"invalid Qwen4 vision checkpoint: {error}"
    return None


def patchify(pixels: Tensor) -> Tensor:
    """Each 2x2 group of patches is consecutive. A still fills both frames of every channel."""
    channels, height, width = pixels.shape
    rows, cols = height // (PATCH * MERGE), width // (PATCH * MERGE)
    x = ((pixels.float() - 127.5) / 127.5).bfloat16()
    x = x.view(channels, rows, MERGE, PATCH, cols, MERGE, PATCH).permute(1, 4, 2, 5, 0, 3, 6)
    x = x.unsqueeze(5).expand(-1, -1, -1, -1, -1, FRAMES, -1, -1)
    return x.reshape(-1, channels * FRAMES * PATCH * PATCH)


class Images(vision.Images):
    # Encoding 4,096 x 4,096 (65,536 patches) on GB10 with the pinned FP8 checkpoint
    # peaked at 4.01 GB allocated and 4.72 GB reserved, including the BF16 tower.
    reserve_bytes = 5 << 30

    def preprocess(self, data: bytes) -> Tensor:
        # Transformers shares smart_resize between PIL and torchvision. The latter uses
        # PyTorch's antialiased uint8 bicubic interpolation, not PIL's resize.
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import smart_resize

        pixels = vision.decode_rgb(data)
        size = smart_resize(*pixels.shape[1:], PATCH * MERGE, MIN_PIXELS, MAX_PIXELS)
        if size == pixels.shape[1:]:
            return pixels
        return F.interpolate(pixels[None], size, mode="bicubic", antialias=True)[0]

    def tokens(self, pixels: Tensor) -> int:
        height, width = pixels.shape[1:]
        return height * width // (PATCH * MERGE) ** 2

    def load_tower(self) -> torch.nn.Module:
        # Qwen4MoeVisionModel inherits this tower unchanged, with out_hidden_size
        # supplied by the checkpoint. The pinned Transformers wheel predates Qwen4Moe.
        from transformers.models.qwen4_exp import modeling_qwen4_exp as modeling

        config = json.loads((self.checkpoint / "config.json").read_text())["vision_config"]
        cfg = modeling.Qwen4ExpVisionConfig(**config, attn_implementation="sdpa")
        with torch.device("meta"):
            tower = modeling.Qwen4ExpVisionModel(cfg)
        # Axial frequencies are non-persistent. Their module changed names between
        # Transformers 5.24.1 and the Qwen4Moe parity revision.
        for name, module in tower.named_children():
            if isinstance(module, modeling.Qwen4ExpVisionRotaryEmbedding):
                tower.set_submodule(
                    name, modeling.Qwen4ExpVisionRotaryEmbedding(cfg).to(self.device)
                )
        state = vision.load_state(self.checkpoint, PREFIX, self.device)
        tower.load_state_dict(
            {key.removeprefix(PREFIX): t for key, t in state.items()}, assign=True
        )
        return tower.eval()

    def project(self, pixels: Tensor) -> Tensor:
        assert self.tower is not None
        height, width = pixels.shape[1:]
        grid = torch.tensor([[1, height // PATCH, width // PATCH]], device=self.device)
        patches = patchify(pixels.to(self.device))
        # Never materialize a quadratic attention matrix for a large image on the GPU.
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION) if patches.is_cuda else nullcontext():
            return self.tower(patches, grid_thw=grid).pooler_output

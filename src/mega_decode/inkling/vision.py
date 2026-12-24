"""Inkling 2 Mini images: one prompt row per 40 x 40 square, including partial squares.

Keep uint8 RGB until the GPU needs an image. Transformers' Inkling2VisionModel includes
both the patch encoder and the two projections into the language model's embedding space.
"""

import json
import math
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import SafetensorError
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from mega_decode.megakernel import vision

IMAGE_TOKEN_ID = 200054
IMAGE_TOKEN = f"<|unused_{IMAGE_TOKEN_ID}|>"
PREFIX = "model.visual."
PATCH, MERGE = 20, 2
SIDE = PATCH * MERGE
MAX_TOKENS = 4096
PROCESSOR = {
    "image_processor_type": "Inkling2ImageProcessor",
    "size": {"height": SIDE, "width": SIDE},
    "do_convert_rgb": True,
    "do_normalize": True,
    "do_rescale": True,
    "rescale_factor": 1 / 255,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
}


def unsupported(checkpoint: Path) -> str | None:
    """Check the processor and BF16 tower headers, without loading weights or Transformers."""
    try:
        config = json.loads((checkpoint / "config.json").read_text())
        tower = config.get("vision_config")
        if not isinstance(tower, dict):
            return "config.json has no vision_config"
        if (
            config.get("model_type") != "inkling2_loop"
            or tower.get("model_type") != "inkling2_vision"
        ):
            return "unsupported Inkling model_type or vision_config"
        # The release uses the first spelling, Transformers saves the second.
        for release, hf, expected in (
            ("native_patch_size", "patch_size", PATCH),
            ("adapter_merge_size", "spatial_merge_size", MERGE),
        ):
            values = [tower[key] for key in (release, hf) if key in tower]
            if not values or any(type(v) is not int or v != expected for v in values):
                return f"unsupported vision_config {release} or {hf}"
        for key in (
            "hidden_size",
            "num_attention_heads",
            "num_hidden_layers",
            "projection_hidden_dim",
            "text_hidden_size",
        ):
            if type(tower.get(key)) is not int or tower[key] < 1:
                return f"invalid vision_config {key}"
        # Axial RoPE needs one pair per spatial axis in each head.
        if tower.get("num_channels", 3) != 3 or tower["hidden_size"] % (
            4 * tower["num_attention_heads"]
        ):
            return "unsupported Inkling vision_config channels or head dimensions"
        hidden = config["text_config"]["hidden_size"]
        if tower.get("text_hidden_size") != hidden:
            return "vision_config.text_hidden_size does not match the text decoder"
        processor = json.loads((checkpoint / "processor_config.json").read_text())
        if (
            config.get("image_token_id", IMAGE_TOKEN_ID) != IMAGE_TOKEN_ID
            or processor.get("image_token") != IMAGE_TOKEN
            or processor.get("processor_class") != "Inkling2Processor"
        ):
            return "unsupported Inkling processor or image token"
        settings = processor.get("image_processor")
        if not isinstance(settings, dict) or settings.keys() != PROCESSOR.keys():
            return "unsupported Inkling image_processor in processor_config.json"
        for key, value in PROCESSOR.items():
            if type(settings[key]) is not type(value) or settings[key] != value:
                return f"unsupported Inkling image_processor {key}={settings[key]}"

        shapes = vision.bf16_shapes(checkpoint, PREFIX)
        if not shapes:
            return "the checkpoint has no vision tensors"
        projection = tower["projection_hidden_dim"]
        merged = MERGE**2 * tower["hidden_size"]
        if shapes.get("proj_in.weight") != [projection, merged] or shapes.get(
            "proj_out.weight"
        ) != [hidden, projection]:
            return "missing or incompatible Inkling vision projection"
        # Four embedding tensors, two pre-norm, two projections, and 18 per encoder layer.
        if len(shapes) != 8 + 18 * tower["num_hidden_layers"]:
            return "incomplete or unsupported Inkling vision tower"
    except (OSError, ValueError, KeyError, TypeError, AttributeError, SafetensorError) as error:
        return f"invalid Inkling vision checkpoint: {error}"
    return None


def grid(height: int, width: int) -> tuple[int, int]:
    return math.ceil(height / SIDE), math.ceil(width / SIDE)


def patchify(pixels: Tensor) -> Tensor:
    """Inkling2ImageProcessor pads with -1 *before* normalizing, not black after."""
    channels, height, width = pixels.shape
    rows, cols = grid(height, width)
    x = F.pad(pixels.float(), (0, cols * SIDE - width, 0, rows * SIDE - height), value=-1)
    half = torch.tensor(127.5, device=pixels.device)
    x = (x - half) / half
    return x.view(channels, rows, SIDE, cols, SIDE).permute(1, 3, 2, 4, 0).flatten(0, 1)


class Images(vision.Images):
    # 636,512,256 bytes of BF16 weights plus SDPA and MLP scratch for 16,385 positions.
    reserve_bytes = 3 << 30

    def preprocess(self, data: bytes) -> Tensor:
        image = vision.decode_image(data)
        width, height = image.size
        if math.prod(grid(height, width)) > MAX_TOKENS:
            raise ValueError(f"{width} x {height} exceeds {MAX_TOKENS} Inkling image tokens")
        image = image.convert("RGBA" if image.has_transparency_data else "RGB")
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        pixels = pixels.view(height, width, -1).permute(2, 0, 1)
        if pixels.shape[0] == 3:
            return pixels
        # Inkling composites alpha on alternating 8-pixel squares, not on white.
        rows = torch.arange(height, device=pixels.device)[:, None] // 8
        cols = torch.arange(width, device=pixels.device)[None, :] // 8
        background = torch.where((rows + cols) % 2 == 0, 204, 153).int()
        rgb, alpha = pixels.int().split((3, 1))
        return ((rgb * alpha + background * (255 - alpha) + 127) // 255).to(torch.uint8)

    def tokens(self, pixels: Tensor) -> int:
        return math.prod(grid(*pixels.shape[1:]))

    def load_tower(self) -> torch.nn.Module:
        from transformers import Inkling2VisionConfig, Inkling2VisionModel
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.core_model_loading import WeightRenaming, apply_renamings
        from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionRotaryEmbedding

        metadata = json.loads((self.checkpoint / "config.json").read_text())
        config = Inkling2VisionConfig.from_dict(
            metadata["vision_config"], attn_implementation="sdpa"
        )
        with torch.device("meta"):
            tower = Inkling2VisionModel(config)
        # Axial RoPE frequencies are FP32 buffers, not checkpoint tensors.
        tower.rotary_emb = Inkling2VisionRotaryEmbedding(config).to(self.device)
        mapping = get_checkpoint_conversion_mapping("inkling2_loop")
        renames = [rule for rule in mapping if isinstance(rule, WeightRenaming)]
        state = {
            apply_renamings(key, renames).removeprefix("model.vision_tower."): weight
            for key, weight in vision.load_state(self.checkpoint, PREFIX, self.device).items()
        }
        tower.load_state_dict(state, assign=True)
        return tower.eval()

    def project(self, pixels: Tensor) -> Tensor:
        assert self.tower is not None
        # The tower builds the patch indices and interpolates the position grid on the CPU.
        grid_thw = torch.tensor([[1, *grid(*pixels.shape[1:])]], device="cpu")
        patches = patchify(pixels.to(self.device))
        # A math fallback at the image limit would allocate a 16 GiB attention matrix.
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION) if patches.is_cuda else nullcontext():
            return self.tower(patches, grid_thw).pooler_output

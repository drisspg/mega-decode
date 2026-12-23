"""Image input: check and resize a client's image, name its prompt rows and encode it.

Every cache decision (resume, histories, forks, shared pages, handoffs) compares token IDs. The
checkpoint gives all images the same placeholder ID, so here each image row gets a negative ID of
its own instead. Equal IDs then mean equal image bytes, and no cache needs to know about images.
Prefill looks the IDs up again (``Images.bind``); decode only ever feeds vocabulary tokens.

The tower is Transformers' own, loaded in BF16 by the first image that needs it. It runs before a
prompt's prefill, so the captured prefill and decode graphs of text do not change.
"""

import base64
import binascii
import io
import itertools
import json
import math
import re
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor

from mega_decode.megakernel.checkpoint import can_parallel_h2d, load_safetensors_cuda

from . import modelopt

if TYPE_CHECKING:
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerModel

    from . import ref

PREFIX = "model.vision_"
PATCH, MERGE, FRAMES = 14, 2, 2  # a still image fills both frames of a temporal patch
MAX_TOKENS = 4096  # per image, and the stride of the images' ID ranges
MAX_PIXELS = 64_000_000  # per image as sent: 192 MB once decoded
MAX_IMAGES = 128  # per request: this many full-size images fill Pi's 524,288-token context
FORMATS = ("PNG", "JPEG", "WEBP", "GIF")
DATA_URL = re.compile(r"data:image/[\w.+-]+;base64,", re.IGNORECASE)
# GPU memory that startup leaves for the first image. The tower takes 3.87 GB. It peaked at
# 4.29 GB while loading the NVFP4 checkpoint's and at 4.87 GB while encoding 4,080 tokens.
RESERVE = 6 << 30
RETAINED = 1 << 30  # host bytes of encoded images kept for prompts whose K/V is gone
KNOWN = 1 << 16  # image digests remembered; forgetting one costs a prefill, never a wrong match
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
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as image:
            width, height = image.size  # from the header, before any pixel is decoded
            if width * height > MAX_PIXELS:
                raise ValueError(f"{width} x {height} exceeds {MAX_PIXELS:,} pixels")
            target_size(height, width)
            image = ImageOps.exif_transpose(image)
            if image.mode.startswith("I"):  # 16-bit gray, which converting to RGB would clip
                samples = torch.frombuffer(
                    bytearray(image.convert("I").tobytes()), dtype=torch.int32
                )
                levels = (samples >> 8).to(torch.uint8)
                if (transparent := image.info.get("transparency")) is not None:
                    levels[samples == transparent] = 255
                image = Image.frombytes("L", image.size, levels.numpy().tobytes())
            if image.has_transparency_data:  # white, as Transformers' processor does
                image = image.convert("RGBA")
                white = Image.new("RGBA", image.size, "white")
                image = Image.alpha_composite(white, image)
            pixels = torch.frombuffer(bytearray(image.convert("RGB").tobytes()), dtype=torch.uint8)
            width, height = image.size
    except Exception as error:
        kind = "" if isinstance(error, ValueError) else f"{type(error).__name__}: "
        raise ValueError(f"unusable image: {kind}{error}") from error
    pixels = pixels.view(height, width, 3).permute(2, 0, 1)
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

    def keys(source: Any) -> list[str]:
        return [key for key in source.offset_keys() if key.startswith(PREFIX)]

    shards = sorted(checkpoint.glob("*.safetensors"))
    if can_parallel_h2d(device):
        state = load_safetensors_cuda(shards, keys, device)
    else:
        state = {}
        for shard in shards:
            with safe_open(shard, framework="pt") as source:
                state.update((key, source.get_tensor(key).to(device)) for key in keys(source))
    with torch.device("meta"):
        model = modeling.MuseGlimmerModel(config)
    model.language_model = None
    tower = model.vision_tower
    # Its frequencies are not in the checkpoint.
    tower.rotary_emb = modeling.MuseGlimmerVisionRotaryEmbedding(tower.config).to(device)
    model.load_state_dict(_dequantize(state, recipes), assign=True)
    return model.eval()


@dataclass(eq=False)
class Image:
    """One image of a live request. Requests that carry the same bytes share it."""

    number: int
    tokens: int
    data: bytes | None  # as sent; released with the pixels once encoded
    pixels: Tensor | None  # ``preprocess``
    features: Tensor | None = None  # BF16 [tokens, hidden] on the host

    @property
    def ids(self) -> range:
        """A distinct negative ID per row, never given to other bytes."""
        first = -1 - self.number * MAX_TOKENS
        return range(first, first - self.tokens, -1)


class Images:
    """The images of one server's conversations and the tower that encodes them.

    HTTP threads open images; only the thread that owns the GPU encodes them."""

    def __init__(self, checkpoint: Path, device: torch.device):
        self.checkpoint, self.device = checkpoint, device
        self.tower: MuseGlimmerModel | None = None
        self.encoded = 0  # tower runs
        self._lock = Lock()
        self._decoding = Lock()  # bounds host memory to one image as sent
        self._numbers = itertools.count()
        self._known: OrderedDict[bytes, tuple[int, int]] = OrderedDict()  # number and tokens
        self._live: WeakValueDictionary[int, Image] = WeakValueDictionary()
        self._recent: OrderedDict[int, Image] = OrderedDict()  # encoded, latest last

    def open(self, url: object) -> Image:
        """The image in a data URL. A new one is decoded here, where an error still belongs to its
        request; one already seen is only hashed."""
        if not isinstance(url, str):
            raise TypeError("image_url needs a url string")
        header = DATA_URL.match(url)
        if header is None:
            raise ValueError(
                "image_url must be a base64 data URL (data:image/png;base64,...): "
                "remote images are not fetched"
            )
        try:
            data = base64.b64decode(url[header.end() :], validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError(f"unusable image: invalid base64: {error}") from error
        digest = sha256(data).digest()
        with self._lock:
            known = self._known.get(digest)
        pixels = None
        if known is None:
            with self._decoding:
                pixels = preprocess(data)
        with self._lock:
            known = self._known.get(digest)
            if known is None:
                height, width = pixels.shape[1:]
                known = next(self._numbers), height * width // (PATCH * MERGE) ** 2
            self._known[digest] = known
            self._known.move_to_end(digest)
            if len(self._known) > KNOWN:
                self._known.popitem(last=False)
            image = self._live.get(known[0])
            if image is None:
                image = self._live[known[0]] = Image(*known, data, pixels)
            return image

    def missing(self, ids: list[int]) -> list[Image]:
        """The images with rows in ``ids`` that are not encoded yet, in order."""
        numbers = dict.fromkeys((-1 - i) // MAX_TOKENS for i in ids if i < 0)
        with self._lock:
            images = [self._live[number] for number in numbers]
        return [image for image in images if image.features is None]

    @torch.no_grad()
    def encode(self, image: Image) -> Tensor:
        """The image's prompt rows, which replace its placeholders' normalized embeddings."""
        if image.features is None:
            if self.tower is None:
                self.tower = load_tower(self.checkpoint, self.device)
            pixels = image.pixels if image.pixels is not None else preprocess(image.data)
            grid = [[1, pixels.shape[1] // PATCH, pixels.shape[2] // PATCH]]
            output = self.tower.get_image_features(
                patchify(pixels.to(self.device)), torch.tensor(grid, device=self.device)
            )
            image.features = output.pooler_output[0].cpu()
            image.data = image.pixels = None
            self.encoded += 1
        with self._lock:
            self._recent[image.number] = image
            self._recent.move_to_end(image.number)
            while sum(i.features.nbytes for i in self._recent.values()) > RETAINED:
                self._recent.popitem(last=False)
        return image.features

    def bind(self, ids: list[int], kernels: "ref.Kernels") -> "ref.Kernels":
        """``kernels`` for a chunk of these IDs: its image rows enter the first layer as encoded,
        after the norm that applies to token embeddings only."""
        spans = []
        row = 0
        for number, group in itertools.groupby(
            ids, lambda i: (-1 - i) // MAX_TOKENS if i < 0 else -1
        ):
            count = sum(1 for _ in group)
            if number >= 0:
                with self._lock:
                    image = self._live[number]
                first = (-1 - ids[row]) % MAX_TOKENS
                spans.append((slice(row, row + count), self.encode(image)[first : first + count]))
            row += count
        return replace(kernels, rms_norm=partial(_scatter, kernels.rms_norm, spans))


def _scatter(norm, spans: list[tuple[slice, Tensor]], x: Tensor, eps: float) -> Tensor:
    x = norm(x, eps)
    for rows, features in spans:
        x[rows] = features.to(x.device)
    return x


def has_images(ids: list[int]) -> bool:
    return min(ids) < 0


def vocabulary_ids(ids: list[int]) -> list[int]:
    """A valid token for every row: ``bind`` replaces the embedding of an image's."""
    return [max(i, 0) for i in ids]

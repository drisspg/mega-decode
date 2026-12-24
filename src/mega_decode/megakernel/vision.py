"""Request-scoped image inputs. Each row has a stable negative ID so all text cache
operations (resume, fork, paging and handoff) compare the image content too. Only
prefill sees these IDs; decode feeds vocabulary tokens as usual.
"""

import base64
import binascii
import io
import itertools
import re
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

import torch
from safetensors import safe_open
from torch import Tensor

from .checkpoint import can_parallel_h2d, load_safetensors_cuda
from .messages import content_parts

if TYPE_CHECKING:
    from PIL import Image as PILImage

MAX_PIXELS = 64_000_000  # per image as sent: 192 MB once decoded
MAX_IMAGES = 128  # per request
FORMATS = ("PNG", "JPEG", "WEBP", "GIF")
DATA_URL = re.compile(r"data:image/[\w.+-]+;base64,", re.IGNORECASE)
RETAINED = 1 << 30  # host bytes of encoded images kept for prompts whose K/V is gone
KNOWN = 1 << 16  # image digests remembered; forgetting one costs a prefill, never a wrong match

STRIDE = 16384  # upper bound on the rows of an image, including Qwen4's largest grid


def bf16_shapes(checkpoint: Path, prefix: str) -> dict[str, list[int]]:
    """Inspect tower headers without loading weights. Strip the tower's namespace."""
    shapes = {}
    for shard in checkpoint.glob("*.safetensors"):
        with safe_open(shard, framework="pt") as source:
            for key in source.offset_keys():
                if not key.startswith(prefix):
                    continue
                name = key.removeprefix(prefix)
                tensor = source.get_slice(key)
                if name in shapes:
                    raise ValueError(f"duplicate vision tensor {key}")
                if tensor.get_dtype() != "BF16":
                    raise ValueError(f"expected BF16 vision tensor {key}")
                shapes[name] = tensor.get_shape()
    return shapes


def load_state(checkpoint: Path, prefix: str, device: torch.device) -> dict[str, Tensor]:
    """Read only the vision weights, retaining the checkpoint's full tensor names."""

    def keys(source: Any) -> list[str]:
        return [key for key in source.offset_keys() if key.startswith(prefix)]

    shards = sorted(checkpoint.glob("*.safetensors"))
    if can_parallel_h2d(device):
        state = load_safetensors_cuda(shards, keys, device)
    else:
        state = {}
        for shard in shards:
            with safe_open(shard, framework="pt") as source:
                state.update((key, source.get_tensor(key).to(device)) for key in keys(source))
    return state


def decode_image(data: bytes) -> "PILImage.Image":
    """Validate before decompressing. Return an oriented first frame owned by the caller."""
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as image:
            width, height = image.size
            if width * height > MAX_PIXELS:
                raise ValueError(f"{width} x {height} exceeds {MAX_PIXELS:,} pixels")
            return ImageOps.exif_transpose(image)
    except Exception as error:
        kind = "" if isinstance(error, ValueError) else f"{type(error).__name__}: "
        raise ValueError(f"unusable image: {kind}{error}") from error


def decode_rgb(data: bytes) -> Tensor:
    """RGB uint8 [3,H,W], composited on white."""
    from PIL import Image

    image = decode_image(data)
    try:
        if image.mode.startswith("I"):  # 16-bit gray, which converting to RGB would clip
            samples = torch.frombuffer(bytearray(image.convert("I").tobytes()), dtype=torch.int32)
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
    return pixels.view(height, width, 3).permute(2, 0, 1)


@dataclass(eq=False)
class Image:
    """One image of a live request. Requests that carry the same bytes share it."""

    number: int
    tokens: int
    shape: tuple[int, ...]  # survives encoding for spatial position calculations
    data: bytes | None  # as sent; released with the pixels once encoded
    pixels: Tensor | None  # ``preprocess``
    features: Tensor | None = None  # BF16 [tokens, hidden] on the host

    @property
    def ids(self) -> range:
        """A distinct negative ID per row, never given to other bytes."""
        first = -1 - self.number * STRIDE
        return range(first, first - self.tokens, -1)


class Images(ABC):
    """The images of one server's conversations and the tower that encodes them.

    HTTP threads open images; only the thread that owns the GPU encodes them."""

    def __init__(self, checkpoint: Path, device: torch.device):
        self.checkpoint, self.device = checkpoint, device
        self.tower: torch.nn.Module | None = None
        self.encoded = 0  # tower runs
        self._lock = Lock()
        self._decoding = Lock()  # bounds host memory to one image as sent
        self._numbers = itertools.count()
        self._known: OrderedDict[bytes, tuple[int, int, tuple[int, ...]]] = OrderedDict()
        self._live: WeakValueDictionary[int, Image] = WeakValueDictionary()
        self._recent: OrderedDict[int, Image] = OrderedDict()  # encoded, latest last

    reserve_bytes: int

    @abstractmethod
    def preprocess(self, data: bytes) -> Tensor:
        """Validate and prepare the image on the CPU, before accepting its request."""

    @abstractmethod
    def tokens(self, pixels: Tensor) -> int:
        """Number of projected rows for these pixels."""

    @abstractmethod
    def load_tower(self) -> torch.nn.Module:
        """Load just the image encoder and projector, on first use."""

    @abstractmethod
    def project(self, pixels: Tensor) -> Tensor:
        """Return [tokens, hidden] in the text decoder's embedding space."""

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
        pixels = None
        with self._decoding:
            known = self._known.get(digest)
            if known is None:
                pixels = self.preprocess(data)
                tokens = self.tokens(pixels)
                if not 0 < tokens <= STRIDE:
                    raise ValueError(f"unsupported image size: {tokens} tokens")
                known = next(self._numbers), tokens, tuple(pixels.shape)
            self._known[digest] = known
            self._known.move_to_end(digest)
            if len(self._known) > KNOWN:
                self._known.popitem(last=False)
        with self._lock:
            image = self._live.get(known[0])
            if image is None:
                image = self._live[known[0]] = Image(*known, data, pixels)
            return image

    def missing(self, ids: list[int]) -> list[Image]:
        """The images with rows in ``ids`` that are not encoded yet, in order."""
        numbers = dict.fromkeys((-1 - i) // STRIDE for i in ids if i < 0)
        with self._lock:
            images = [self._live[number] for number in numbers]
        return [image for image in images if image.features is None]

    @torch.no_grad()
    def encode(self, image: Image) -> Tensor:
        """The image's prompt rows, which replace its placeholders' normalized embeddings."""
        if image.features is None:
            if self.tower is None:
                self.tower = self.load_tower()
            pixels = image.pixels if image.pixels is not None else self.preprocess(image.data)
            features = self.project(pixels)
            if features.ndim != 2 or features.shape[0] != image.tokens:
                raise ValueError("vision tower returned the wrong number of image rows")
            image.features = features.cpu()
            image.data = image.pixels = None
            self.encoded += 1
        with self._lock:
            self._recent[image.number] = image
            self._recent.move_to_end(image.number)
            while sum(i.features.nbytes for i in self._recent.values()) > RETAINED:
                self._recent.popitem(last=False)
        return image.features

    def locate(self, ids: list[int]) -> Iterator[tuple[slice, Image, int]]:
        """Chunk rows, source image and first source row, even for repeated adjacent images."""
        row = 0
        while row < len(ids):
            if ids[row] >= 0:
                row += 1
                continue
            number, first = divmod(-1 - ids[row], STRIDE)
            with self._lock:
                image = self._live[number]
            end = row + 1
            while (
                end < len(ids)
                and end - row < image.tokens - first
                and ids[end] == ids[end - 1] - 1
            ):
                end += 1
            yield slice(row, end), image, first
            row = end

    def spans(self, ids: list[int]) -> list[tuple[slice, Tensor]]:
        return [
            (rows, self.encode(image)[first : first + rows.stop - rows.start])
            for rows, image, first in self.locate(ids)
        ]

    def scatter(self, ids: list[int], x: Tensor) -> Tensor:
        for rows, features in self.spans(ids):
            x[rows] = features.to(x.device)
        return x


def image_parts(messages: list[dict]) -> list[Image]:
    """The images ``Server.open_images`` put in the messages, in prompt order. Raise
    ValueError for any other part that is not text."""
    images = []
    for part in content_parts(messages):
        if part.get("type") == "image" and isinstance(part.get("image"), Image):
            images.append(part["image"])
        elif part.get("type") not in ("text", "input_text", None) or "text" not in part:
            raise ValueError(f"this model does not support {part.get('type')!r} content parts")
    return images


def expand_images(
    ids: list[int],
    images: list[Image],
    placeholder: int,
    *,
    before: tuple[int, ...] = (),
    after: tuple[int, ...] = (),
) -> list[int]:
    """Expand exactly one template placeholder per image, in prompt order."""
    if ids.count(placeholder) != len(images):
        raise ValueError("the chat template did not place every image")
    rest = iter(images)
    out = []
    for token in ids:
        if token == placeholder:
            out += (*before, *next(rest).ids, *after)
        else:
            out.append(token)
    return out


def has_images(ids: list[int]) -> bool:
    return min(ids, default=0) < 0


def vocabulary_ids(ids: list[int], placeholder: int = 0) -> list[int]:
    """Use a valid vocabulary token wherever prefill will substitute an image row."""
    return [i if i >= 0 else placeholder for i in ids]

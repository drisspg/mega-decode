"""Images against Transformers' processor, tower and embedding rule, and as cache identities."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import (
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
)

from mega_decode.glimmer import ref, vision
from mega_decode.megakernel import vision as shared_vision

from .image_support import SIZES, data_url, encoded, gradient

PLACEHOLDER = 5
CPU = torch.device("cpu")
# Transformers 5.24.1's MuseGlimmerImageProcessor (torchvision 0.29.2) on the pinned BF16 release:
# the token grid, and RGB at (1/8, 1/8), (3/8, 5/8), (1/2, 1/2) and (7/8, 1/4) of the result.
ORACLE = {
    "dot": (1, 1, [[255, 255, 200], [255, 255, 200], [255, 255, 200], [255, 255, 200]]),
    "tiny": (1, 2, [[31, 34, 190], [92, 164, 62], [250, 251, 190], [223, 65, 161]]),
    "strip": (1, 42, [[32, 32, 192], [89, 155, 57], [216, 214, 137], [224, 64, 162]]),
    "tower": (32, 1, [[32, 31, 194], [96, 159, 63], [255, 255, 198], [224, 68, 160]]),
    "square": (16, 16, [[32, 32, 192], [96, 160, 64], [255, 255, 200], [224, 64, 163]]),
    "portrait": (43, 25, [[32, 32, 194], [96, 160, 65], [255, 255, 200], [224, 64, 162]]),
    "screen": (48, 85, [[32, 31, 192], [96, 159, 63], [255, 255, 200], [224, 64, 162]]),
    "alpha": (16, 16, [[227, 227, 247], [195, 219, 183], [255, 255, 227], [228, 87, 174]]),
    "palette": (16, 16, [[12, 52, 196], [90, 175, 85], [255, 255, 200], [228, 61, 171]]),
    "gray": (16, 16, [[50, 50, 50], [130, 130, 130], [249, 249, 249], [123, 123, 123]]),
}


def picture(name: str) -> Image.Image:
    if name in SIZES:
        return gradient(*SIZES[name])
    square = gradient(*SIZES["square"])
    if name == "alpha":
        square.putalpha(Image.linear_gradient("L").resize(square.size))
        return square
    return square.quantize(64) if name == "palette" else square.convert("L")


@pytest.mark.parametrize("name", ORACLE)
def test_pixels_match_the_transformers_processor(name):
    rows, cols, samples = ORACLE[name]
    pixels = vision.preprocess(encoded(picture(name)))
    height, width = pixels.shape[1:]
    assert (height, width) == (28 * rows, 28 * cols)
    points = ((1, 1), (3, 5), (4, 4), (7, 2))
    actual = torch.stack([pixels[:, height * a // 8, width * b // 8] for a, b in points])
    # Another architecture's Lanczos may round differently.
    torch.testing.assert_close(actual.int(), torch.tensor(samples).int(), rtol=0, atol=1)


@pytest.mark.parametrize(
    "size", [(1, 1), (1, 4096), (4096, 1), (30, 5000), (7999, 8000), (28 * 64, 28 * 64)]
)
def test_every_accepted_size_is_whole_tokens_within_the_limit(size):
    height, width = vision.target_size(*size)
    assert height % 28 == width % 28 == 0 < min(height, width)
    assert height * width <= vision.MAX_TOKENS * 28 * 28


def test_patches_are_raster_ordered_and_channels_first():
    pixels = torch.arange(3 * 28 * 56).remainder(251).to(torch.uint8).view(3, 28, 56)
    patches = vision.patchify(pixels)
    assert patches.shape == (2 * 4, 2 * 3 * 14 * 14)
    second = pixels[:, :14, 14:28].float() / 127.5 - 1
    for frame in patches[1].view(2, 3, 14, 14):  # a still image fills both frames
        torch.testing.assert_close(frame, second)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP", "GIF"])
def test_formats_decode(fmt):
    pixels = vision.preprocess(encoded(Image.new("RGB", (56, 28), (200, 40, 90)), fmt))
    want = torch.tensor([200, 40, 90]).view(3, 1, 1).expand(3, 28, 56)
    torch.testing.assert_close(pixels.int(), want.int(), rtol=0, atol=6)


def test_16_bit_gray_keeps_its_levels():
    row = b"\x00\x40" * 28 + b"\x00\xc0" * 28  # little-endian
    image = Image.frombytes("I;16", (56, 28), row * 28)
    pixels = vision.preprocess(encoded(image))
    assert pixels[:, 14, 5].tolist() == [0x40] * 3 and pixels[:, 14, 50].tolist() == [0xC0] * 3


def test_16_bit_gray_transparency_is_exact():
    """Only the exact sample is transparent, not its neighbors at 8 bits."""
    row = b"\x00\x40" * 28 + b"\x01\x40" * 28
    image = Image.frombytes("I;16", (56, 28), row * 28)
    pixels = vision.preprocess(encoded(image, transparency=0x4000))
    assert pixels[0, 14, 5] == 255 and pixels[0, 14, 50] == 0x40


def test_an_animation_is_its_first_frame():
    red, blue = (Image.new("RGB", (28, 28), color) for color in ("red", "blue"))
    pixels = vision.preprocess(encoded(red, "GIF", save_all=True, append_images=[blue]))
    assert pixels[:, 0, 0].tolist() == [255, 0, 0]


def test_a_rotated_photo_is_upright():
    image = Image.new("RGB", (56, 28), "black")
    image.paste("white", (0, 0, 28, 28))  # the left half
    exif = Image.Exif()
    exif[0x0112] = 6  # display it a quarter turn clockwise
    pixels = vision.preprocess(encoded(image, exif=exif))
    assert pixels.shape == (3, 56, 28)
    assert pixels[0, 5, 14] == 255 and pixels[0, 50, 14] == 0


@pytest.fixture
def images(tmp_path) -> vision.Images:
    return vision.Images(tmp_path, CPU)


SQUARE = encoded(gradient(56, 56))


@pytest.mark.parametrize(
    "url, error",
    [
        ("https://example.com/a.png", "remote images are not fetched"),
        ("file:///etc/passwd", "remote images are not fetched"),
        ("data:text/plain;base64,aGk=", "base64 data URL"),
        ("data:image/png,raw", "base64 data URL"),
        ("data:image/png;base64,@@@", "invalid base64"),
        ("data:image/png;base64,", "unusable image"),
        (data_url(SQUARE[: len(SQUARE) // 2]), "unusable image"),
        (data_url(b"<svg xmlns='http://www.w3.org/2000/svg'/>"), "unusable image"),
        (data_url(encoded(gradient(8, 8), "BMP")), "unusable image"),
        (data_url(Image.new("1", (8001, 8000))), "exceeds 64,000,000 pixels"),
        (data_url(Image.new("1", (1, 120_000))), "too narrow"),
    ],
    ids=[
        "http",
        "file",
        "text",
        "plain",
        "base64",
        "empty",
        "truncated",
        "svg",
        "bmp",
        "bomb",
        "narrow",
    ],
)
def test_unusable_urls_are_value_errors(images, url, error):
    with pytest.raises(ValueError, match=error):
        images.open(url)


@pytest.mark.parametrize("url", [None, 7, ["data:"]])
def test_a_url_must_be_a_string(images, url):
    with pytest.raises(TypeError, match="url string"):
        images.open(url)


def test_ids_name_the_bytes_not_the_request(images):
    first, other = images.open(data_url(SQUARE)), images.open(data_url(gradient(57, 56)))
    assert len(first.ids) == first.tokens == 4
    assert max(*first.ids, *other.ids) < 0 and set(first.ids).isdisjoint(other.ids)
    ids = list(first.ids)
    assert images.open(data_url(SQUARE)) is first  # requests share a live image
    del first
    again = images.open(data_url(SQUARE))
    assert list(again.ids) == ids  # as does a later turn, after the image was released
    assert again.pixels is None  # which decodes it only if a prefill needs it


def test_forgotten_bytes_get_new_ids(images, monkeypatch):
    monkeypatch.setattr(shared_vision, "KNOWN", 1)
    ids = list(images.open(data_url(SQUARE)).ids)
    images.open(data_url(gradient(8, 8)))
    assert set(images.open(data_url(SQUARE)).ids).isdisjoint(ids)


def test_concurrent_requests_agree_on_an_image(images):
    urls = [data_url(gradient(40 + i % 3, 60)) for i in range(24)]
    with ThreadPoolExecutor(8) as threads:
        opened = list(threads.map(images.open, urls))
    assert len({image.number for image in opened}) == 3
    assert all(image is opened[i % 3] for i, image in enumerate(opened))


@pytest.fixture
def model(seed_cpu) -> MuseGlimmerForConditionalGeneration:
    config = MuseGlimmerConfig(
        text_config=MuseGlimmerTextConfig(
            num_hidden_layers=2,
            hidden_size=96,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            sliding_window=5,
            vocab_size=128,
            eos_token_id=1,
            bos_token_id=2,
            rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        ),
        vision_config=MuseGlimmerVisionConfig(
            num_hidden_layers=2, hidden_size=64, intermediate_size=64, num_attention_heads=4
        ),
        out_hidden_size=4 * 64,  # four merged patches
        projector_hidden_size=64,
        image_token_id=PLACEHOLDER,
    )
    return MuseGlimmerForConditionalGeneration._from_config(
        config, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()


@pytest.fixture
def checkpoint(model, tmp_path):
    model.config.to_json_file(tmp_path / "config.json")
    save_file(model.state_dict(), tmp_path / "model.safetensors")
    return tmp_path


@pytest.mark.parametrize("chunk", [64, 7])
@torch.no_grad()
def test_images_between_text_match_transformers(model, checkpoint, chunk):
    """Two images, whose rows cross prefill chunks, between text rows."""
    assert vision.unsupported(checkpoint) is None
    weights = ref.load_weights(checkpoint, device=CPU)
    images = vision.Images(checkpoint, CPU)
    a, b = (images.open(data_url(gradient(*size))) for size in ((56, 84), (90, 30)))
    ids = [2, 9, *a.ids, 11, 12, *b.ids, 13]
    assert images.missing(ids) == [a, b] and images.missing(ids[-1:]) == []
    pixels = [vision.preprocess(encoded(gradient(*size))) for size in ((56, 84), (90, 30))]
    expected = model(
        torch.tensor([[PLACEHOLDER if i < 0 else i for i in ids]]),
        pixel_values=torch.cat([vision.patchify(x) for x in pixels]),
        image_grid_thw=torch.tensor([[1, x.shape[1] // 14, x.shape[2] // 14] for x in pixels]),
    ).logits[0]
    cache = ref.Cache.empty(weights.config, len(ids), device=CPU)
    actual = []
    for start in range(0, len(ids), chunk):
        part = ids[start : start + chunk]
        kernels = images.bind(part, ref.REFERENCE)
        tokens = torch.tensor(shared_vision.vocabulary_ids(part))
        logits, _ = ref.forward_tokens(weights, cache, tokens, start, eager=True, kernels=kernels)
        actual.append(logits)
    torch.testing.assert_close(torch.cat(actual), expected.float(), rtol=0.02, atol=0.02)
    assert images.encoded == 2 and images.missing(ids) == []


def test_encoded_images_are_reused_until_the_budget_evicts_them(checkpoint, monkeypatch):
    images = vision.Images(checkpoint, CPU)
    urls = [data_url(gradient(56, 56 + 28 * i)) for i in range(3)]
    for url in (urls[0], urls[0]):
        images.encode(images.open(url))
    assert images.encoded == 1  # no live request held it in between
    monkeypatch.setattr(shared_vision, "RETAINED", 6 * 96 * 2)  # one 6-token image
    images.encode(images.open(urls[1]))
    assert images.missing(list(images.open(urls[1]).ids)) == []
    evicted = images.open(urls[0])
    assert images.missing(list(evicted.ids)) == [evicted]
    images.encode(evicted)
    assert images.encoded == 3


@torch.no_grad()
def test_quantized_towers_expand_to_their_values(model, checkpoint):
    """MXFP8 scales 32 weights by a power of two whose stored exponent is biased by 127."""
    state = load_file(checkpoint / "model.safetensors")
    name = "model.vision_tower.layers.0.mlp.fc1"
    weight = torch.randint(-8, 8, (64, 64)).float() / 8
    exponents = torch.randint(120, 131, (64, 2), dtype=torch.uint8)
    state[name + ".weight"] = weight.to(torch.float8_e4m3fn)
    state[name + ".weight_scale_inv"] = exponents
    save_file(state, checkpoint / "model.safetensors")
    config = json.loads((checkpoint / "config.json").read_text())
    config["quantization_config"] = {"quantized_layers": {name: vision.MXFP8}}
    (checkpoint / "config.json").write_text(json.dumps(config))
    assert vision.unsupported(checkpoint) is None
    tower = vision.load_tower(checkpoint, CPU).state_dict()
    scale = 2.0 ** (exponents.float() - 127)
    want = weight * scale.repeat_interleave(32, dim=1)
    assert torch.equal(tower[name.removeprefix("model.") + ".weight"].float(), want)
    other = "vision_tower.layers.1.mlp.fc1.weight"
    assert torch.equal(tower[other], model.state_dict()["model." + other])


@pytest.mark.parametrize("case", ["no tower", "no config", "recipe", "size", "normalize"])
def test_a_checkpoint_without_a_usable_tower_says_why(checkpoint, case):
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    if case == "no tower":
        file = checkpoint / "model.safetensors"
        save_file({k: v for k, v in load_file(file).items() if "vision" not in k}, file)
        error = "no vision tensors"
    elif case == "no config":
        del config["vision_config"]
        error = "no vision_config"
    elif case == "recipe":
        layers = {"model.vision_tower.layers.0.mlp.fc1": {"quant_algo": "INT4"}}
        config["quantization_config"] = {"quantized_layers": layers}
        error = "INT4"
    else:
        setting, value = ("max_image_tokens", 1024) if case == "size" else ("do_normalize", False)
        processor = {"image_processor": {setting: value}}
        (checkpoint / "processor_config.json").write_text(json.dumps(processor))
        error = setting
    path.write_text(json.dumps(config))
    assert error in vision.unsupported(checkpoint)

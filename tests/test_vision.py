"""Image row identity and chunk boundaries, independent of a model's template or tower."""

import pytest
import torch

from mega_decode.megakernel import vision

from .image_support import data_url


class Rows(vision.Images):
    def preprocess(self, data):
        return torch.arange(len(data), dtype=torch.uint8)

    def tokens(self, pixels):
        return len(pixels)

    def load_tower(self):
        return torch.nn.Identity()

    def project(self, pixels):
        return pixels[:, None].bfloat16()


def test_adjacent_repeated_images_across_chunk_boundaries(tmp_path):
    images = Rows(tmp_path, torch.device("cpu"))
    a = images.open(data_url(b"abc"))
    b = images.open(data_url(b"de"))
    ids = vision.expand_images([8, 9, 9, 9, 7], [a, a, b], 9)
    assert images.missing(ids) == [a, b]
    assert vision.vocabulary_ids(ids, 9) == [8] + [9] * 8 + [7]
    output = torch.full((len(ids), 1), -1, dtype=torch.bfloat16)
    for start in range(0, len(ids), 3):
        chunk = slice(start, start + 3)
        images.scatter(ids[chunk], output[chunk])
    assert output.flatten().tolist() == [-1, 0, 1, 2, 0, 1, 2, 0, 1, -1]
    assert not images.missing(ids)
    assert images.encoded == 2
    assert a.pixels is None and a.shape == (3,)
    with pytest.raises(ValueError, match="template"):
        vision.expand_images([9, 9], [a], 9)


def test_largest_image_does_not_alias_the_next_one(tmp_path):
    images = Rows(tmp_path, torch.device("cpu"))
    a = images.open(data_url(bytes(vision.STRIDE)))
    b = images.open(data_url(b"b"))
    assert list(images.locate([a.ids[-1], b.ids[0]])) == [
        (slice(0, 1), a, a.tokens - 1),
        (slice(1, 2), b, 0),
    ]
    with pytest.raises(ValueError, match="size"):
        images.open(data_url(bytes(vision.STRIDE + 1)))

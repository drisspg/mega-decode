"""Independent Glimmer histories survive slot replacement in a captured batch."""

import pytest
import torch

from mega_decode.glimmer import ref
from mega_decode.glimmer.batch import DecodeBatch
from mega_decode.glimmer.runner import Target
from mega_decode.megakernel.device import current_device

from .test_glimmer_chat import checkpoint  # noqa: F401


@pytest.mark.parametrize("width", [2, 4])
@torch.no_grad()
def test_replace_slot_during_replay(checkpoint, width):  # noqa: F811
    device = current_device()
    weights = ref.load_weights(checkpoint, device=device)
    batch = DecodeBatch(weights, width, 64)
    seeds = torch.arange(13, 13 + width, device=device)
    batch.tokens.copy_(seeds)
    batch.advance(4)
    batch.positions[0] = 0
    batch.tokens[0] = 42
    batch.advance(2)

    for i, slot in enumerate(batch.slots):
        solo = Target(weights, ref.Cache.empty(weights.config, 64, device=device))
        token = seeds[i : i + 1].clone() if i else seeds.new_tensor([42])
        pos = torch.zeros(1, device=device, dtype=torch.int32)
        length = 6 if i else 2
        for _ in range(length):
            token.copy_(solo.step(token, pos).argmax())
            pos.add_(1)
        assert torch.equal(batch.positions[i : i + 1], pos)
        assert torch.equal(batch.tokens[i : i + 1], token)
        for actual, expected in ((slot.cache.k, solo.cache.k), (slot.cache.v, solo.cache.v)):
            torch.testing.assert_close(actual[:, :length], expected[:, :length], rtol=0, atol=0)

"""Replacing one decode slot must leave its neighbors on their own histories."""

from dataclasses import replace

import pytest
import torch

from mega_decode.megakernel.device import current_device
from mega_decode.qwen4 import ref
from mega_decode.qwen4.batch import DecodeBatch


@pytest.mark.parametrize("width", [2, 4])
@torch.no_grad()
def test_replace_slot_during_replay(requires_qwen4_gpu, width):
    device = current_device()
    config = ref.KERNEL_TEST_CONFIG
    weights = ref.random_weights(config, seed=0, device=device)
    batch = DecodeBatch(weights, width, 64)
    seeds = torch.arange(13, 13 + width, device=device)
    batch.tokens.copy_(seeds)
    batch.advance(4)
    batch.positions[0] = 0
    batch.tokens[0] = 42
    batch.epochs.remaining = 0
    batch.advance(2)

    # Match the reduction order: slot zero starts fresh, the others run uninterrupted.
    fresh = DecodeBatch(weights, width, 64)
    fresh.tokens.copy_(seeds)
    fresh.tokens[0] = 42
    for slots, steps in [(range(1), 2), (range(1, width), 4)]:
        fresh.advance(steps)
        for i in slots:
            assert torch.equal(batch.positions[i], fresh.positions[i])
            assert torch.equal(batch.tokens[i], fresh.tokens[i])
            assert torch.equal(batch.slots[i].mixed, fresh.slots[i].mixed)


def test_mlp_route_limit(requires_qwen4_gpu):
    config = replace(ref.KERNEL_TEST_CONFIG, experts_per_token=9, num_experts=16)
    weights = ref.random_weights(config, seed=0, device=current_device())
    with pytest.raises(ValueError, match="at most 32 token/slot pairs"):
        DecodeBatch(weights, 4, 64)

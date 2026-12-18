"""Replacing one decode slot must leave its neighbors on their own histories."""

import pytest
import torch

from mega_decode.megakernel.device import current_device
from mega_decode.qwen4 import ref
from mega_decode.qwen4.batch import DecodeBatch
from mega_decode.qwen4.runner import Qwen4Megakernel


@pytest.mark.parametrize("width", [2, 4])
@torch.no_grad()
def test_replace_slot_during_replay(requires_qwen4_gpu, width):
    device = current_device()
    config = ref.KERNEL_TEST_CONFIG
    weights = ref.random_weights(config, seed=0, device=device)
    batch = DecodeBatch(weights, width, 64)
    solo = Qwen4Megakernel(weights, ref.Qwen4Cache.empty(config, 64, device=device))
    solo.epochs.reserve_steps(6 * width)
    seeds = torch.arange(13, 13 + width, device=device)
    batch.tokens.copy_(seeds)
    batch.advance(4)
    batch.positions[0] = 0
    batch.tokens[0] = 42
    batch.advance(2)
    for i in range(width):
        token = seeds[i : i + 1].clone() if i else seeds.new_tensor([42])
        pos = torch.zeros(1, device=device, dtype=torch.int32)
        for _ in range(6 if i else 2):
            token.copy_(solo.step(token, pos).argmax())
            pos.add_(1)
        assert torch.equal(batch.positions[i : i + 1], pos)
        assert torch.equal(batch.tokens[i : i + 1], token)

"""A replacement gets fresh history while the other Inkling slots continue uninterrupted."""

import pytest
import torch

from mega_decode.inkling import ref
from mega_decode.inkling.batch import DecodeBatch
from mega_decode.inkling.megakernel import InklingDecoder
from mega_decode.megakernel.device import current_device

from .test_inkling_megakernel_visit import random_core_layer


def random_weights(device: torch.device) -> ref.InklingWeights:
    config = ref.InklingConfig(
        hidden_size=768, num_q_heads=8, num_kv_heads=4, rel_extent=64, sliding_window=64,
        num_experts=32, experts_per_token=2, moe_intermediate_size=192, vocab_size=127,
        num_layers=3, full_layers=(), block_layers=1, loop_start=1, loop_end=3, num_passes=2,
        fp32_lm_head=True,
    )  # fmt: skip
    h = config.hidden_size
    gen = torch.Generator(device=device).manual_seed(0)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=device, generator=gen)

    return ref.InklingWeights(
        embed=randn(config.vocab_size, h).bfloat16(),
        embed_norm=torch.ones(h, device=device, dtype=torch.bfloat16),
        final_norm=torch.ones(h, device=device, dtype=torch.bfloat16),
        final_query=randn(h),
        lm_head=(randn(config.vocab_size, h) * h**-0.5).bfloat16(),
        message_queries=randn(config.loop_layers, 4, h),
        layers=tuple(
            random_core_layer(config, i, seed=i, device=device) for i in range(config.num_layers)
        ),
        config=config,
    )


@pytest.mark.parametrize("width", [2, 4])
@torch.no_grad()
def test_replace_slot_during_replay(requires_sm100_or_sm121, width):
    device = current_device()
    weights = random_weights(device)
    batch = DecodeBatch(weights, width, 64)
    solo = InklingDecoder(weights)
    seeds = torch.arange(13, 13 + width, device=device)
    batch.tokens.copy_(seeds)
    batch.advance(ref.CONV_RING + 1)
    batch.positions[0] = 0
    batch.tokens[0] = 42
    batch.advance(2)

    for i, slot in enumerate(batch.slots):
        cache = ref.InklingCache.empty(weights.config, 64, device=device)
        token = seeds[i : i + 1].clone() if i else seeds.new_tensor([42])
        pos = torch.zeros(1, device=device, dtype=torch.int32)
        steps = ref.CONV_RING + 3 if i else 2
        for _ in range(steps):
            token.copy_(solo(token, pos, cache).argmax())
            pos.add_(1)
        assert torch.equal(batch.positions[i : i + 1], pos)
        assert torch.equal(batch.tokens[i : i + 1], token)
        assert torch.equal(slot.k[:, :, :steps], cache.k[:, :, :steps])
        assert torch.equal(slot.v[:, :, :steps], cache.v[:, :, :steps])

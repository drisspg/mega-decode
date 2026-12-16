"""Bit-exact prefill weights, including signed zeros and MXFP8 overflow."""

from dataclasses import replace

import pytest
import torch

from mega_decode.inkling import quant
from mega_decode.inkling.prefill_weight_kernel import compile_block_values, unpack_block_values
from mega_decode.megakernel.formats import BLOCK_COLUMNS, MXFP8, NVFP4

pytestmark = [
    pytest.mark.usefixtures("requires_sm100_or_sm121"),
    pytest.mark.parametrize("fmt", [NVFP4, MXFP8]),
]


def check_values(packed: quant.QuantExperts, owners: torch.Tensor | None) -> None:
    actual = unpack_block_values(packed, owners)
    expected = (packed if owners is None else packed.select(owners)).block_values()
    assert actual.dtype == torch.bfloat16 and actual.is_contiguous()
    assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))


@pytest.mark.usefixtures("release_cuda_memory")
@pytest.mark.parametrize("columns", [2304, 1152], ids=["w13", "w2"])
def test_inkling_projections(fmt, columns):
    packed = quant.QuantExperts.from_checkpoint(
        *quant.random_checkpoint_experts(fmt, 128, 2304, columns, seed=0, device="cuda")
    )
    gen = torch.Generator(device="cuda").manual_seed(1)
    owners = torch.randperm(160, device="cuda", generator=gen) % 128
    check_values(packed, owners)
    check_values(packed, None)


def test_contiguous_byte_views(fmt):
    packed = quant.QuantExperts.from_checkpoint(
        *quant.random_checkpoint_experts(fmt, 1, 32, 256, seed=1, device="cuda")
    )
    # Neither vector alignment nor a canonical singleton stride follows from contiguity.
    weight = torch.nn.functional.pad(packed.weight.flatten(), (1, 0))[1:].view_as(packed.weight)
    scale = packed.scale.as_strided(packed.scale.shape, (2**33 + 1, *packed.scale.stride()[1:]))
    check_values(replace(packed, weight=weight, scale=scale), None)


def test_one_compile_across_shapes_and_routes(fmt):
    small = quant.QuantExperts.from_checkpoint(
        *quant.random_checkpoint_experts(fmt, 2, 32, BLOCK_COLUMNS[fmt], seed=2, device="cuda")
    )
    check_values(small, None)
    before = compile_block_values.cache_info()
    packed = quant.QuantExperts.from_checkpoint(
        *quant.random_checkpoint_experts(fmt, 4, 256, 256, seed=3, device="cuda")
    )
    owners = torch.tensor([3, 0, 1, 0, 3], dtype=torch.int32, device="cuda")[::2]
    check_values(packed, owners)
    assert compile_block_values.cache_info().hits == before.hits + 1
    empty = unpack_block_values(packed, owners[:0])
    assert empty.shape == (0, 256, 256) and empty.dtype == torch.bfloat16 and empty.is_cuda

"""Bit-exact Inkling prefill activation quantization across dynamic row counts and widths."""

import pytest
import torch

from mega_decode.inkling import act_quant, prefill_act_quant_kernel
from mega_decode.megakernel.device import capture_graph
from mega_decode.megakernel.formats import BLOCK_COLUMNS, MXFP8, NVFP4

from .test_megakernel_act_quant import input_rows

pytestmark = pytest.mark.usefixtures("requires_sm100_or_sm121", "release_cuda_memory")


def check(quant, x, result):
    values, amax = result
    expected, expected_amax = act_quant.quantize_dequantize(quant, x.contiguous())
    assert values.is_contiguous() and values.dtype == torch.bfloat16
    assert torch.equal(values.view(torch.uint16), expected.view(torch.uint16))
    if expected_amax is None:
        assert amax is None
    else:
        assert amax.is_contiguous() and amax.dtype == torch.float32
        assert torch.equal(amax.view(torch.uint32), expected_amax.view(torch.uint32))


@pytest.mark.parametrize("fmt", [NVFP4, MXFP8])
def test_prefill_matches_oracle(fmt):
    quant = act_quant.ActivationQuant(fmt)
    for columns in (256, 1152, 2304):
        x = input_rows(columns).cuda().bfloat16()
        x = torch.cat((x, x.new_full((1, columns), torch.nan)))
        check(quant, x, prefill_act_quant_kernel.quantize_dequantize(quant, x))

    gen = torch.Generator(device="cuda").manual_seed(9)
    for rows, columns in ((0, 256), (137, 4096), (4096, 2304)):
        x = torch.randn(rows, columns, device="cuda", dtype=torch.bfloat16, generator=gen)
        check(quant, x, prefill_act_quant_kernel.quantize_dequantize(quant, x))


@pytest.mark.parametrize("fmt", [NVFP4, MXFP8])
def test_views_reuse_one_compile_and_capture_on_the_current_stream(fmt):
    quant = act_quant.ActivationQuant(fmt)
    width = BLOCK_COLUMNS[fmt]
    x = torch.arange(1 + width, device="cuda", dtype=torch.bfloat16)[1:].view(1, width)
    assert x.is_contiguous() and x.data_ptr() % 16
    check(quant, x, prefill_act_quant_kernel.quantize_dequantize(quant, x))
    before = prefill_act_quant_kernel.compile_act_quant.cache_info()

    y = torch.arange(3 * 96, device="cuda", dtype=torch.bfloat16).view(96, 3).T

    def run():
        return prefill_act_quant_kernel.quantize_dequantize(quant, y)

    graph, result = capture_graph(y.device, run, run)
    y.neg_()
    graph.replay()
    check(quant, y, result)
    after = prefill_act_quant_kernel.compile_act_quant.cache_info()
    assert after.hits > before.hits and after.misses == before.misses
    assert after.currsize == before.currsize  # a new key can be a disk hit, too

"""One graph per projection, including the same graph's empty and ragged replays."""

import pytest
import torch

from mega_decode.glimmer import chat, modelopt, prefill, prefill_gemm
from mega_decode.megakernel.device import capture_graph, current_device, hardware

from .test_glimmer_layer import _nvfp4_matrix
from .test_glimmer_modelopt import assert_projection_accuracy


@pytest.mark.parametrize(
    "n,k,act",
    [
        (4096, 6656, None),
        (256, 6656, None),
        (6656, 4096, None),
        (19968, 6656, 0.017),
        (6656, 19968, 0.043),
        (6656, 33280, None),
        (1024, 6656, None),
    ],
)
def test_live_prefix(seed_torch, record_compiles, n, k, act):
    device = current_device()
    capacity = prefill_gemm.CAPACITY
    weight = _nvfp4_matrix(n, k, device=device, input_scale=act)
    live = torch.full((1,), capacity, dtype=torch.int32, device=device)
    projections = prefill_gemm.Projections([weight], live)
    x = torch.randn((capacity, k), dtype=torch.bfloat16, device=device)
    # Check the arithmetic against FP64 over two complete feature tiles. Require
    # exact bits separately for every row of the eager and replayed projections.
    full = projections.linear(x, weight)
    operand = x[:17]
    scale = weight.weight_scale_2.double()
    if weight.input_scale is not None:
        operand = modelopt.quantize_nvfp4_activations(operand, weight.input_scale)
        scale = scale * weight.input_scale.double()
    precise = (operand.double() @ weight.block_values(slice(-256, None)).double().T) * scale
    assert_projection_accuracy(full[:17, -256:], precise)
    reference = full.view(torch.int16)
    # The large tile uses the same ascending K order, unlike the short tile.
    assert torch.equal(reference, weight.linear(x).view(torch.int16))
    calls = set(projections.kernels())
    observed = record_compiles(prefill_gemm)

    def project():
        return projections.linear(x, weight)

    graph, out = capture_graph(device, project, project)
    for count in (1, 15, 16, 17, 1024):
        live.fill_(count)
        short = projections.linear(x[:count], weight)
        assert torch.equal(short.view(torch.int16), reference[:count])
    assert calls == observed
    for count in (capacity, 0, 1, 15, 16, 17, 64, 257, 1025, 1217, 2047):
        live.fill_(count)
        out.fill_(torch.nan)
        for _ in range(10):
            graph.replay()
        assert torch.equal(out[:count].view(torch.int16), reference[:count])
        assert out[count:].isnan().all()

    # Move the same row between strips. Neither a live neighbour nor an unfilled
    # row may affect its result, including after the TMA descriptors were reused.
    row = x[0].clone()
    x[::2] = torch.nan
    x[1::2] = torch.inf
    for count in (1, 17, 256, 257, 1024, 2048):
        live.fill_(count)
        x[count - 1].copy_(row)
        graph.replay()
        assert torch.equal(out[count - 1].view(torch.int16), reference[0])
        x[count - 1].fill_(-torch.inf)


def test_short_resumes_use_full_chunk_rounding(seed_torch):
    device = current_device()
    weight = _nvfp4_matrix(4096, 6656, device=device)
    live = torch.empty(1, dtype=torch.int32, device=device)
    projections = prefill_gemm.Projections([weight], live)
    x = torch.randn((chat.CHUNK, 6656), dtype=torch.bfloat16, device=device)

    def project(rows):
        kernels = prefill.for_chunk(projections, device, 0, rows, chat.CHUNK)
        return kernels.linear(x[:rows], weight)

    full = project(chat.CHUNK)
    precise = (x[:17].double() @ weight.block_values().double().T) * weight.weight_scale_2.double()
    for rows in (1, 15, 16, 17):
        short = project(rows)
        assert torch.equal(short.view(torch.int16), full[:rows].view(torch.int16))
        assert_projection_accuracy(short, precise[:rows])


@pytest.mark.parametrize("input_scale", [1.0, 0.017, 0.043])
def test_quantize_only_live_blocks(seed_torch, input_scale):
    # Exact ties, negative zero and scales rounding to zero exercise the sign
    # and rounding boundaries independently of cancellation in the dot product.
    device = current_device()
    x = torch.randn((17, 512), device=device, dtype=torch.bfloat16)
    x[0, :16] = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6, -0.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5],
        device=device,
    )
    x[1].mul_(2**-24)
    scale = torch.tensor(input_scale, device=device)
    live = torch.tensor([16], device=device, dtype=torch.int32)
    expected = modelopt.quantize_nvfp4_activations(x, scale)
    out = torch.full_like(x, torch.nan)
    op = prefill_gemm.Activations.get_or_build()
    prefill_gemm.compile_activations(op, hardware(device).gpu_arch)(x, scale.view(1), live, out)
    assert torch.equal(out[:16].view(torch.int16), expected[:16].view(torch.int16))
    assert out[16].isnan().all()

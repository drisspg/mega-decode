"""Synthetic Glimmer weights and bitwise checks for device-count prefill."""

from collections.abc import Iterable
from types import SimpleNamespace

import torch

from mega_decode.glimmer import dflash, ref
from mega_decode.megakernel import device

from .test_glimmer_layer import _nvfp4_matrix


def glimmer_models(quantized: bool):
    gpu = device.current_device()
    config = ref.MuseGlimmerTextConfig(
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        layer_rope_theta=[500000.0, 0.0],
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
    )
    h = config.hidden_size

    def matrix(n, k, mlp=False):
        if quantized:
            return _nvfp4_matrix(n, k, device=gpu, input_scale=0.017 if mlp else None)
        return torch.randn(n, k, dtype=torch.bfloat16, device=gpu).mul_(k**-0.5)

    matrices = {
        field: matrix(n, k, name.startswith("mlp."))
        for name, (field, n, k) in ref._projections(config).items()
    }
    norm = torch.randn(h, dtype=torch.bfloat16, device=gpu)
    layer = ref.Layer(norm, norm, norm, norm, **matrices)
    table = matrix(256, h)
    weights = ref.Weights(config, table, table, (layer, layer), norm)
    # The assistant may request the same residual more than once.
    c = dflash.DFlash2Config(num_hidden_layers=1, target_layer_ids=(0, 0))
    draft = SimpleNamespace(
        config=c,
        fc=matrix(h, len(c.target_layer_ids) * h),
        hidden_norm=norm,
        inv_freq=ref.inverse_frequency(c, gpu),
        layers=(
            SimpleNamespace(k_proj=matrix(1024, h), v_proj=matrix(1024, h), k_norm=norm[:128]),
        ),
    )
    return weights, draft


def exact(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


def replay_live(
    graph: torch.cuda.CUDAGraph,
    outputs: Iterable[torch.Tensor],
    live: int,
    *,
    start: int = 0,
    repeats: int = 1,
    sentinel: int | None = None,
) -> None:
    """Poison destinations and check that replays only write the live interval."""
    planes = tuple(t.view(torch.int16) if sentinel is not None else t for t in outputs)
    for plane in planes:
        plane.fill_(torch.nan if sentinel is None else sentinel)
    for _ in range(repeats):
        graph.replay()
    for plane in planes:
        for padding in (plane[:start], plane[start + live :]):
            assert (padding.isnan() if sentinel is None else padding == sentinel).all(), live

"""Check the BF16 SwiGLU tiles in isolation at every block width."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import MuseGlimmerTextConfig

from mega_decode.glimmer import mlp
from mega_decode.megakernel.constants import MMA_N
from mega_decode.megakernel.launch import device_gpu_arch


class MLPProbe:
    """Isolate the fused layer's two dense tiles for rounding and tail checks."""

    def __init__(self, config, tokens, device):
        h, i = config.hidden_size, config.intermediate_size
        self.gpu_arch = device_gpu_arch(device)
        groups = (tokens + MMA_N - 1) // MMA_N
        self.gate_up = mlp.Projection.get_or_build(i, h, groups, True, 2, alias_check="strict")
        self.down = mlp.Projection.get_or_build(h, i, groups, False, 2, alias_check="strict")
        self.ctas = torch.cuda.get_device_properties(device).multi_processor_count
        self.act = torch.empty((tokens, i), device=device, dtype=torch.bfloat16)
        self.out = torch.empty((tokens, h), device=device, dtype=torch.bfloat16)

    def __call__(self, layer, x):
        mlp.compile_projection(self.gate_up, self.gpu_arch)(
            (layer.gate_proj, layer.up_proj), x, (self.act,), self.ctas
        )
        mlp.compile_projection(self.down, self.gpu_arch)(
            (layer.down_proj,), self.act, (self.out,), self.ctas
        )
        return self.out


@pytest.fixture
def device(requires_cuda):
    if torch.cuda.get_device_capability() not in ((10, 0), (12, 1)):
        pytest.skip("Glimmer MLP requires SM100 or SM121")
    return torch.device("cuda")


def oracle(layer, x):
    gate = F.linear(x, layer.gate_proj.to(x))
    up = F.linear(x, layer.up_proj.to(x))
    return F.linear(F.silu(gate) * up, layer.down_proj.to(x))


@pytest.mark.parametrize("tokens", [1, 16])
@torch.no_grad()
def test_replay_checkpoint_geometry(
    tokens, device, fp32_bf16_matmul_reductions, release_cuda_memory
):
    config = MuseGlimmerTextConfig()
    h, i = config.hidden_size, config.intermediate_size
    generator = torch.Generator(device=device).manual_seed(23)

    def weight(rows, cols):
        return torch.empty(rows, cols, device=device, dtype=torch.bfloat16).normal_(
            std=cols**-0.5, generator=generator
        )

    layer = SimpleNamespace(gate_proj=weight(i, h), up_proj=weight(i, h), down_proj=weight(h, i))
    stage = MLPProbe(config, tokens, device)
    x = layer.gate_proj.new_zeros((tokens, h))
    stage(layer, x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = stage(layer, x)
    assert out.shape == x.shape and out.dtype == torch.bfloat16
    for _ in range(2):
        x.normal_(generator=generator)
        out.fill_(torch.nan)
        graph.replay()
        eager, high = oracle(layer, x), oracle(layer, x.double())
        # Four independent K quarters differ from cuBLAS's FP32 reduction tree. Allow
        # one BF16 ulp at each row's scale above eager's error against FP64.
        for measure in (torch.amax, torch.mean):
            actual = measure((out - high).abs(), dim=-1)
            baseline = measure((eager - high).abs(), dim=-1)
            slack = torch.finfo(out.dtype).eps * measure(high.abs(), dim=-1)
            assert (actual <= baseline + slack).all(), (actual, baseline, slack)


@torch.no_grad()
def test_mma_tails_preserve_bf16_rounding_and_reuse_compiles(device):
    # One nonzero term per dot removes reduction-order differences. The gate, up,
    # SiLU and product still require separate BF16 rounding before down.
    config = MuseGlimmerTextConfig(hidden_size=256, intermediate_size=256)
    eye = torch.eye(256, dtype=torch.bfloat16, device=device)
    layer = SimpleNamespace(gate_proj=eye * 1.25, up_proj=eye * 0.75, down_proj=eye * 1.5)
    x = torch.linspace(-5, 5, 16 * 256, device=device).view(16, 256).bfloat16()
    expected = oracle(layer, x)
    for tokens in (1, 16):
        MLPProbe(config, tokens, device)(layer, x[:tokens])
    before = mlp.compile_projection.cache_info()
    for tokens in range(1, 17):
        stage = MLPProbe(config, tokens, device)
        torch.testing.assert_close(stage(layer, x[:tokens]), expected[:tokens], rtol=0, atol=0)
    assert mlp.compile_projection.cache_info().misses == before.misses

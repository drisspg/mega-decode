"""Glimmer T16 block boundaries: row selection, positions and BF16 rounding on replay."""

import pytest
import torch

from mega_decode.glimmer import dflash, heads, modelopt, ref
from mega_decode.glimmer.block import BlockIO
from mega_decode.megakernel.bench_support import capture


@pytest.mark.parametrize("plane", ["weight", "weight_scale"])
@pytest.mark.usefixtures("requires_sm100_or_sm121")
def test_strided_nvfp4_table_falls_back(plane):
    c = ref.MuseGlimmerTextConfig()
    h = c.hidden_size
    with torch.device("cuda"):
        norm = torch.ones(h, dtype=torch.bfloat16)
        table = modelopt.NVFP4(
            torch.empty(64, h // 2, dtype=torch.uint8),
            torch.empty(64, h // 16, dtype=torch.float8_e4m3fn),
            torch.tensor(1.0),
        )
    # NVFP4 checks contiguity at construction, but the tensors can change layout.
    tensor = getattr(table, plane)
    tensor.as_strided_(tensor.shape, (1, tensor.size(0)))
    assert BlockIO.bind(table, norm, c.rms_norm_eps, draft=False) is None


@pytest.mark.parametrize("packed", [False, True], ids=["bf16", "nvfp4"])
@pytest.mark.usefixtures("requires_sm100_or_sm121")
@torch.no_grad()
def test_block_boundaries_match_eager_rounding(packed):
    torch.manual_seed(0)
    c = ref.MuseGlimmerTextConfig()
    draft_eps = dflash.DFlash2Config().rms_norm_eps
    h = c.hidden_size
    with torch.device("cuda"):
        weight = torch.randn(h, dtype=torch.bfloat16)
        token = torch.zeros(1, dtype=torch.long)
        pos = torch.zeros(1, dtype=torch.int32)
        drafts = torch.arange(15)
        masks = torch.full((15,), 63)
        positions = torch.empty(16, dtype=torch.long)
        hidden = torch.randn(16, h, dtype=torch.bfloat16)
        if packed:
            table = modelopt.NVFP4(
                torch.randint(256, (64, h // 2), dtype=torch.uint8),
                torch.rand(64, h // 16).to(torch.float8_e4m3fn),
                torch.tensor(0.011),
            )
        else:
            table = torch.randn(64, h, dtype=torch.bfloat16)
    target = BlockIO(table, weight, c.rms_norm_eps, draft=False)
    draft = BlockIO(table, weight, draft_eps, draft=True)

    def run():
        return (
            draft.embed(token, masks, (pos, positions)),
            target.embed(token, drafts),
            draft.norm(hidden[1:]),
            target.norm(hidden),
        )

    captured = capture(run, reps=1, device=weight.device)
    for start in (0, 1, 2047, 8192, 65535, 999123):
        pos.fill_(start)
        token.random_(64)
        drafts.random_(64)
        hidden.normal_()
        hidden[:8].mul_(2**-9)
        weight.normal_()
        if packed:
            table.weight.random_(256)
            table.weight_scale_2.fill_(0.011 if start % 2 else 0.0003)
        else:
            table.normal_()
            table[:32].mul_(2**-10)
        captured.graph.replay()
        noise = heads.embedding(torch.cat((token, masks)), table)
        verify = heads.embedding(torch.cat((token, drafts)), table)
        assert torch.equal(positions, torch.arange(start + 1, start + 17, device=pos.device))
        expected = (
            noise,
            ref.rms_norm(verify, c.rms_norm_eps),
            dflash._rms_norm(hidden[1:], weight, draft_eps),
            ref.rms_norm(hidden, c.rms_norm_eps, weight),
        )
        for actual, eager in zip(captured.output, expected, strict=True):
            torch.testing.assert_close(actual.view(torch.int16), eager.view(torch.int16))

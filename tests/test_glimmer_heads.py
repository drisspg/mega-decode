"""Exact Glimmer head reductions without a checkpoint or full vocabulary weights."""

import pytest
import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer_assistant.modeling_muse_glimmer_assistant import (
    MuseGlimmerAssistantRMSNorm,
)

from mega_decode.glimmer import heads, modelopt, packing, ref
from mega_decode.megakernel.bench_support import capture


def test_only_full_width_specialized_heads():
    c = ref.MuseGlimmerTextConfig()
    head = torch.empty(c.vocab_size, c.hidden_size, device="meta", dtype=torch.bfloat16)
    assert heads.supported(16, 16, head)
    assert not heads.supported(None, 16, head)
    assert not heads.supported(16, 8, head)  # Full noise block, short verification.
    assert not heads.supported(16, 16, head[:128])
    assert not heads.supported(16, 16, head.float())
    with torch.device("meta"):
        packed = modelopt.NVFP4(
            torch.empty(c.vocab_size, c.hidden_size // 2, dtype=torch.uint8),
            torch.empty(c.vocab_size, c.hidden_size // 16, dtype=torch.float8_e4m3fn),
            torch.ones(()),
        )
    assert not heads.supported(16, 16, packed)


def edge_rows(raw: torch.Tensor) -> None:
    raw[:4].fill_(-torch.inf)
    raw[0, [511, 512, -1]] = torch.inf
    raw[1, [600, -1]] = torch.nan
    raw[1, 4] = torch.inf
    raw[2, -1] = -3


def test_draft_argmax_ties_nans_and_padding():
    raw = torch.empty((4, 1027), dtype=torch.bfloat16)
    edge_rows(raw)
    assert heads.draft_argmax(raw).tolist() == [511, 600, 1026, 0]


@pytest.mark.usefixtures("seed_torch", "requires_sm100")
@torch.no_grad()
def test_b200_heads_replay_bitwise():
    c = ref.MuseGlimmerTextConfig()
    draft = ref.MuseGlimmerAssistantConfig()
    h = c.hidden_size
    norm = MuseGlimmerAssistantRMSNorm(h, draft.rms_norm_eps).to("cuda", torch.bfloat16)
    norm.weight.uniform_(-1, 1)
    weight = torch.randn_like(norm.weight)
    table = torch.randn(32, h, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(16, device="cuda")
    raw = table.new_zeros((15, c.vocab_size))
    propose = torch.compile(heads.draft_argmax, fullgraph=True)

    def step():
        x = heads.embedding(ids, table)
        return (
            x,
            heads.rms_norm(x, c.rms_norm_eps),
            heads.rms_norm(x, c.rms_norm_eps, weight),
            heads.rms_norm(x[1:], draft.rms_norm_eps, norm.weight),
            propose(raw),
        )

    captured = capture(step, reps=1, device=ids.device)
    for _ in range(8):
        ids.random_(len(table))
        table.normal_()
        table[:8].mul_(2**-9)  # The RMS epsilon matters on these rows.
        raw.normal_()
        edge_rows(raw)
        captured.graph.replay()
        x = F.embedding(ids, table)
        expected = (
            x,
            ref.rms_norm(x, c.rms_norm_eps),
            ref.rms_norm(x, c.rms_norm_eps, weight),
            norm(x[1:]),
        )
        for actual, eager in zip(captured.output[:-1], expected, strict=True):
            torch.testing.assert_close(actual.view(torch.int16), eager.view(torch.int16))
        torch.testing.assert_close(captured.output[-1], raw.float().argmax(-1))


@pytest.mark.usefixtures("requires_cuda")
@torch.no_grad()
def test_softcap_replay_all_bf16_encodings():
    c = ref.MuseGlimmerTextConfig()
    args = c.output_multiplier, c.final_logit_softcapping
    raw = torch.zeros(65536, device="cuda", dtype=torch.bfloat16)
    replay = capture(lambda: heads.softcap(raw, *args), reps=1, device=raw.device)
    raw.view(torch.int16).copy_(torch.arange(65536, device="cuda"))
    replay.graph.replay()
    actual = replay.output.view(torch.int32)
    expected = ref.softcap(raw, *args).view(torch.int32)
    assert torch.equal(actual, expected)


@pytest.mark.usefixtures("requires_two_gpus")
def test_triton_launches_follow_input_device():
    device = torch.device("cuda", 1)
    c = ref.MuseGlimmerTextConfig()
    args = c.output_multiplier, c.final_logit_softcapping
    w = torch.randn(64, 256, device=device, dtype=torch.bfloat16)
    x = torch.randn(16, c.hidden_size, device=device, dtype=torch.bfloat16)

    def step():
        with torch.cuda.device(0):
            return (
                packing.unpack_projection(packing.pack_projection(w)),
                heads.rms_norm(x, c.rms_norm_eps),
                heads.softcap(x, *args),
            )

    # Peer access may let a launch on GPU 0 read GPU 1's memory, but that
    # launch won't be part of GPU 1's graph when the inputs change.
    with torch.cuda.device(device):
        replay = capture(step, reps=1, device=device)
        w.normal_()
        x.normal_()
        replay.graph.replay()
        matrix, norm, logits = replay.output
        assert torch.equal(matrix, w)
        assert torch.equal(norm, ref.rms_norm(x, c.rms_norm_eps))
        assert torch.equal(logits, ref.softcap(x, *args))

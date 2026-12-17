"""Glimmer projections and exact greedy reductions without a checkpoint."""

import pytest
import torch
import torch.nn.functional as F
from transformers import MuseGlimmerAssistantModel
from transformers.models.muse_glimmer_assistant.modeling_muse_glimmer_assistant import (
    MuseGlimmerAssistantRMSNorm,
)

from mega_decode.glimmer import head_sm100, heads, modelopt, packing, ref, runner
from mega_decode.glimmer.dflash import DFlash
from mega_decode.glimmer.head_sm100 import VocabHead
from mega_decode.megakernel.bench_support import capture

from .test_glimmer_ref import assert_bf16_accuracy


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
    assert heads.supported(16, 16, packed)
    assert not heads.supported(None, 16, packed)
    assert not heads.supported(16, 8, packed)
    small = modelopt.NVFP4(packed.weight[:128], packed.weight_scale[:128], packed.weight_scale_2)
    assert not heads.supported(16, 16, small)
    # The dataclass is frozen, but checkpoint storage can still change in place.
    packed.weight_scale.resize_(c.vocab_size, c.hidden_size // 32)
    assert not heads.supported(16, 16, packed)
    packed.weight_scale.resize_(c.hidden_size // 16, c.vocab_size).t_()
    assert not heads.supported(16, 16, packed)


@pytest.mark.parametrize("target", [False, True], ids=["draft", "target"])
def test_greedy_keys_order_all_bf16_encodings(target):
    config = ref.MuseGlimmerTextConfig() if target else None
    raw = torch.arange(65536).short().view(torch.bfloat16)
    scores = (
        ref.softcap(raw, config.output_multiplier, config.final_logit_softcapping)
        if target
        else raw.float()
    )
    keys = head_sm100.greedy_keys(config, raw.device)
    # Sorting puts NaNs last. The high half must advance exactly at score
    # boundaries, including the first NaN but not between NaN payloads or ±0.
    scores, order = scores.sort()
    ordered = keys[order]
    changes = (scores[1:] != scores[:-1]) & ~scores[:-1].isnan()
    assert torch.equal((ordered[1:] >> 16) > (ordered[:-1] >> 16), changes)
    assert torch.equal(ordered[1:] == ordered[:-1], ~changes)


@pytest.mark.parametrize("ctas, start", [(148, 6784), (152, 6528)])
def test_winners_prefer_earlier_words_across_warps_and_ctas(ctas, start):
    partials = torch.full((2, ctas, 4), torch.iinfo(torch.int32).min, dtype=torch.int32)
    # CTA 5 starts at tile 53 or 51. Its lowest local word wins even
    # though CTA 6 has the same score and a smaller local word.
    partials[0, 5, 3] = (7 << 16) | (0xFFFF - 127)
    partials[0, 5, 0] = (7 << 16) | (0xFFFF - 128)
    partials[0, 6, 0] = (7 << 16) | 0xFFFF
    # Negative scores still beat empty warps, right through the ragged last tile.
    partials[1, 0, 0] = (-9 << 16) | 0xFFFF
    partials[1, -1, 1] = (-8 << 16) | (0xFFFF - 1343)
    assert head_sm100._winners(partials).tolist() == [start + 127, 202_047]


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


def random_head(c: ref.MuseGlimmerTextConfig) -> modelopt.NVFP4:
    n, h = c.vocab_size, c.hidden_size
    codes = torch.randint(256, (n, h // 2), device="cuda", dtype=torch.uint8)
    scales = torch.rand(n, h // 16, device="cuda").to(torch.float8_e4m3fn)
    return modelopt.NVFP4(codes, scales, torch.tensor(0.015, device="cuda"))


@pytest.mark.usefixtures("seed_torch", "requires_b200", "release_cuda_memory")
@torch.no_grad()
def test_nvfp4_heads_replay_logits_and_greedy_ids():
    c = ref.MuseGlimmerTextConfig()
    n, h = c.vocab_size, c.hidden_size
    weight = random_head(c)
    codes, scales = weight.weight, weight.weight_scale
    target, draft = VocabHead(weight, c), VocabHead(weight)
    x = torch.randn(16, h, device="cuda", dtype=torch.bfloat16)

    def project():
        return target(x), draft(x[1:]), target(x, greedy=True), draft(x[1:], greedy=True)

    replay = capture(project, reps=1, device=x.device)
    raw, proposed, verified, drafts = replay.output
    x.normal_()
    replay.graph.replay()
    # Decode nonuniform weights independently in FP64, including the final
    # incomplete 128-word tile. Compare both reductions at the same BF16 scale.
    ids = torch.cat(
        (torch.arange(0, n, 251, device=x.device), torch.arange(n - 64, n, device=x.device))
    )
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=x.device, dtype=torch.float64)
    pairs = codes[ids]
    bits = torch.stack((pairs & 15, pairs >> 4), -1).flatten(1).long()
    blocks = scales.view(torch.uint8)[ids].view(torch.float8_e4m3fn)
    values = torch.cat((table, -table))[bits] * blocks.double().repeat_interleave(16, dim=1)
    precise = (x.double() @ values.T) * weight.weight_scale_2
    assert_bf16_accuracy(raw[:, ids], weight.linear(x)[:, ids], precise)

    def check_greedy():
        torch.testing.assert_close(raw[1:], proposed, rtol=0, atol=0, equal_nan=True)
        capped = ref.softcap(raw, c.output_multiplier, c.final_logit_softcapping)
        assert torch.equal(verified, capped.argmax(-1))
        assert torch.equal(drafts, proposed.float().argmax(-1))

    check_greedy()
    # One-hot rows make the last word win for the draft, but saturation
    # creates a target tie across multiple warps, tiles and CTAs.
    x.zero_()
    x[1, -1] = 1024
    x[2, -1] = 1
    x[3, 0] = torch.nan
    # Every valid word scores -1; an unmasked, zero-filled tail would win.
    x[4, 0] = -1
    codes[:, 0] = 0x02
    scales[:, 0].fill_(1)
    codes[:, -1] = 0
    codes[[31, 32, 128, 100_000], -1] = 0x60
    codes[-1, -1] = 0x70
    scales[:, -1].fill_(1)
    weight.weight_scale_2.fill_(1)
    replay.graph.replay()
    check_greedy()
    assert (raw[4] == -1).all()
    assert drafts[:4].tolist() == [n - 1, n - 1, 0, 0]
    assert verified[:5].tolist() == [0, 31, n - 1, 0, 0]


@pytest.mark.usefixtures("seed_torch", "requires_b200", "release_cuda_memory")
@torch.no_grad()
def test_nvfp4_target_and_dflash_greedy_match_logits(tmp_path, monkeypatch):
    # Only the head needs the full vocabulary. Feed a short embedding table
    # through the real fixed-width layer stacks, sharing one target layer.
    c = ref.MuseGlimmerTextConfig(num_hidden_layers=2)
    assistant = ref.MuseGlimmerAssistantConfig(
        num_hidden_layers=1, target_layer_ids=[0], mask_token_id=16
    )
    assistant.save_pretrained(tmp_path)
    with torch.device("cuda"):
        model = MuseGlimmerAssistantModel._from_config(assistant, dtype=torch.bfloat16)
        embed = torch.randn(17, c.hidden_size, dtype=torch.bfloat16)
        norm = torch.ones(c.hidden_size, dtype=torch.bfloat16)
        projections = {
            field: embed.new_empty(packing.packed_shape(rows, cols)).normal_(std=0.01)
            for field, rows, cols in ref._projections(c).values()
        }
        layer = ref.Layer(norm, norm, norm, norm, **projections)
        ids = torch.arange(16)
        pos = torch.zeros(1, dtype=torch.long)
    monkeypatch.setattr(MuseGlimmerAssistantModel, "from_pretrained", lambda *a, **kw: (model, {}))
    weight = random_head(c)
    weight.weight_scale_2.fill_(1)  # Saturate the target softcap, but not the draft.
    weights = ref.Weights(c, embed, weight, (layer, layer), norm)
    cache = ref.Cache.empty(c, 32, device=embed.device)
    draft = DFlash(tmp_path, weights, 32, 16)
    target = runner.Target(weights, cache, 16, draft.taps)
    assert target.vocab is not None and draft.vocab is not None
    logits, features = target(ids, pos)
    verified, taps = target(ids, pos, greedy=True)
    assert torch.isfinite(logits).all()
    assert torch.equal(verified, logits.argmax(-1))
    assert torch.equal(taps, features)
    proposed = draft.propose(ids[:1], pos)
    scores = draft.logits(ids[:1], pos)
    assert torch.isfinite(scores).all()
    assert torch.equal(proposed, scores.argmax(-1))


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

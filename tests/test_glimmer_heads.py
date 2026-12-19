"""Glimmer projections and exact greedy reductions without a checkpoint."""

import pytest
import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer_assistant.modeling_muse_glimmer_assistant import (
    MuseGlimmerAssistantRMSNorm,
)

from mega_decode.glimmer import block, head_sm100, heads, modelopt, packing, ref, runner
from mega_decode.glimmer.dflash import DFlash, DFlash2Config
from mega_decode.glimmer.head_sm100 import VocabHead
from mega_decode.megakernel.bench_support import capture
from mega_decode.megakernel.constants import STRICT_CHECKS
from mega_decode.megakernel.device import hardware
from mega_decode.megakernel.spec import SpecStep, commit_prefix, greedy_prefix

from .test_glimmer_dflash import save_dflash2_checkpoint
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
    with pytest.raises(ValueError, match="1..4 target slots"):
        VocabHead(packed, c, slots=5)
    with pytest.raises(ValueError, match="one draft slot"):
        VocabHead(packed, slots=2)
    assert not heads.supported(None, 16, packed)
    assert not heads.supported(16, 8, packed)
    small = modelopt.NVFP4(packed.weight[:128], packed.weight_scale[:128], packed.weight_scale_2)
    assert not heads.supported(16, 16, small)
    w4a4 = modelopt.NVFP4(
        packed.weight, packed.weight_scale, packed.weight_scale_2, torch.ones((), device="meta")
    )
    assert not heads.supported(16, 16, w4a4)
    # The dataclass is frozen, but checkpoint storage can still change in place.
    packed.weight_scale.resize_(c.vocab_size, c.hidden_size // 32)
    assert not heads.supported(16, 16, packed)
    packed.weight_scale.resize_(c.hidden_size // 16, c.vocab_size).t_()
    assert not heads.supported(16, 16, packed)


def assert_key_order(keys: torch.Tensor, scores: torch.Tensor) -> None:
    # Sorting puts NaNs last. The high half must advance exactly at score
    # boundaries, including the first NaN but not between NaN payloads or ±0.
    scores, order = scores.sort()
    ordered = keys[order]
    changes = (scores[1:] != scores[:-1]) & ~scores[:-1].isnan()
    assert torch.equal((ordered[1:] >> 16) > (ordered[:-1] >> 16), changes)
    assert torch.equal(ordered[1:] == ordered[:-1], ~changes)


def test_draft_keys_order_all_bf16_encodings():
    raw = torch.arange(65536).short().view(torch.bfloat16)
    assert_key_order(head_sm100.greedy_keys(None, raw.device), raw.float())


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


@pytest.mark.parametrize("ctas", [148, 152])
@pytest.mark.usefixtures("requires_sm100_or_sm121")
@torch.no_grad()
def test_winners_accept_every_prefix_on_replay(ctas):
    torch.manual_seed(0)
    partials = torch.empty((16, ctas, 4), device="cuda", dtype=torch.int32)
    arch = hardware(partials.device).gpu_arch
    op = head_sm100.WinnerKernel.get_or_build(**STRICT_CHECKS)
    kernel = head_sm100.compile_winners(op, arch)
    drafts = partials.new_zeros(15, dtype=torch.long)
    token, last = drafts.new_zeros(1), drafts.new_zeros(1)
    pos = partials.new_zeros(1)
    out = drafts.new_empty(17)
    offsets = torch.arange(1, 17, device=drafts.device)
    state = drafts, token, pos, out[:1], last
    partials.zero_()
    graph = capture(lambda: kernel(partials, out[1:], state), reps=1, device=partials.device)
    for accepted in range(16):
        # Signed keys, ties within and between strips, including the fifth
        # warp-sized group of strips and the ragged last tile.
        partials.random_(-32, 32).mul_(65536).add_(65535).sub_(torch.randint_like(partials, 1024))
        partials[accepted].fill_(torch.iinfo(torch.int32).min)
        partials[accepted, -2, 3] = (-1 << 16) | (65535 - 127)
        partials[accepted, -1, 0] = (-1 << 16) | 65535
        verified = head_sm100._winners(partials)
        drafts.copy_(verified[:-1])
        # A second mismatch distinguishes the first mismatch from the last.
        drafts[accepted : accepted + 2] += 1
        pos.fill_(2047 + accepted)
        expected_token, expected_pos, expected_out = token.clone(), pos.clone(), out.clone()
        count, _ = greedy_prefix(drafts, verified, offsets)
        expected_last = count - 1
        commit_prefix(verified, expected_last, expected_token, expected_pos, expected_out)
        graph.graph.replay()
        assert last.item() == expected_last.item() == accepted
        assert torch.equal(out, expected_out)
        assert torch.equal(token, expected_token)
        assert torch.equal(pos, expected_pos)


@pytest.mark.usefixtures("requires_sm100_or_sm121")
@torch.no_grad()
def test_dense_keys_preserve_softcap_ties_and_nans():
    torch.manual_seed(0)
    c = ref.MuseGlimmerTextConfig()
    raw = torch.randn(16, c.vocab_size, device="cuda", dtype=torch.bfloat16)
    raw[0].fill_(-0.0)
    raw[0, -1] = 0
    raw[1, -1] = torch.inf
    raw[2, [32, 9000]] = torch.nan
    raw[3, [127, 100_000]] = 1024
    partials = raw.new_empty((16, head_sm100.B200_SMS, 4), dtype=torch.int32)
    op = head_sm100.DenseKeys.get_or_build(**STRICT_CHECKS)
    keys = head_sm100.greedy_keys(c, raw.device)
    head_sm100.compile_dense_keys(op, hardware(raw.device).gpu_arch)(raw, keys, partials)
    logits = ref.softcap(raw, c.output_multiplier, c.final_logit_softcapping)
    assert torch.equal(head_sm100._winners(partials), logits.argmax(-1))


def test_heads_embedding_supports_nvfp4_cpu(seed_cpu):
    table = modelopt.NVFP4(
        torch.randint(256, (64, 64), dtype=torch.uint8),
        torch.rand(64, 8).to(torch.float8_e4m3fn),
        torch.tensor(0.015),
    )
    ids = torch.tensor([0, 7, 63, 7])
    torch.testing.assert_close(heads.embedding(ids, table), table.embedding(ids), rtol=0, atol=0)


@pytest.mark.usefixtures("seed_torch", "requires_blackwell")
@torch.no_grad()
def test_b200_heads_replay_bitwise():
    c = ref.MuseGlimmerTextConfig()
    draft = DFlash2Config()
    h = c.hidden_size
    norm = MuseGlimmerAssistantRMSNorm(h, draft.rms_norm_eps).to("cuda", torch.bfloat16)
    norm.weight.uniform_(-1, 1)
    weight = torch.randn_like(norm.weight)
    table = torch.randn(32, h, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(16, device="cuda")

    def step():
        x = heads.embedding(ids, table)
        return (
            x,
            heads.rms_norm(x, c.rms_norm_eps),
            heads.rms_norm(x, c.rms_norm_eps, weight),
            heads.rms_norm(x[1:], draft.rms_norm_eps, norm.weight),
        )

    captured = capture(step, reps=1, device=ids.device)
    for _ in range(8):
        ids.random_(len(table))
        table.normal_()
        table[:8].mul_(2**-9)  # The RMS epsilon matters on these rows.
        captured.graph.replay()
        x = F.embedding(ids, table)
        expected = (
            x,
            ref.rms_norm(x, c.rms_norm_eps),
            ref.rms_norm(x, c.rms_norm_eps, weight),
            norm(x[1:]),
        )
        for actual, eager in zip(captured.output, expected, strict=True):
            torch.testing.assert_close(actual.view(torch.int16), eager.view(torch.int16))


@pytest.mark.usefixtures("requires_cuda")
@pytest.mark.parametrize(
    "settings",
    [{}, {"output_multiplier": 0.37, "final_logit_softcapping": 13.7}],
    ids=["default", "custom"],
)
@torch.no_grad()
def test_softcap_replay_all_bf16_encodings(settings):
    c = ref.MuseGlimmerTextConfig(**settings)
    args = c.output_multiplier, c.final_logit_softcapping
    raw = torch.zeros(65536, device="cuda", dtype=torch.bfloat16)
    replay = capture(lambda: heads.softcap(raw, *args), reps=1, device=raw.device)
    raw.view(torch.int16).copy_(torch.arange(65536, device="cuda"))
    replay.graph.replay()
    actual = replay.output.view(torch.int32)
    scores = ref.softcap(raw, *args)
    assert torch.equal(actual, scores.view(torch.int32))
    # Every entry must match the device score bits, with negative scores
    # reversed, NaNs first, and ±0 tied.
    bits = scores.bfloat16().view(torch.int16).int()
    ordered = torch.where(bits < 0, -(bits & 0x7FFF), bits)
    keys = head_sm100.greedy_keys(c, raw.device)
    assert torch.equal(keys >> 16, ordered.masked_fill(scores.isnan(), 0x7FFF))
    assert_key_order(keys, scores)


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
        return (
            target(x),
            draft(x[1:]),
            head_sm100._winners(target.project(x, greedy=True)),
            head_sm100._winners(draft.project(x[1:], greedy=True)[:15]),
        )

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
@pytest.mark.parametrize(
    "precision, aligned",
    [("nvfp4", True), ("bf16", True), ("nvfp4", False)],
    ids=["nvfp4", "bf16", "unaligned-norm"],
)
@torch.no_grad()
def test_target_and_dflash_greedy_match_logits(tmp_path, record_compiles, precision, aligned):
    # Reuse the head as the full embedding so every proposed id is valid.
    # The real fixed-width layer stacks share one target layer.
    c = ref.MuseGlimmerTextConfig(num_hidden_layers=2)
    assistant = DFlash2Config(
        intermediate_size=1024, num_hidden_layers=1, target_layer_ids=(0,), mask_token_id=16
    )
    save_dflash2_checkpoint(tmp_path, assistant)
    with torch.device("cuda"):
        norm = torch.ones(c.hidden_size, dtype=torch.bfloat16)
        projections = {
            field: norm.new_empty(packing.packed_shape(rows, cols)).normal_(std=0.01)
            for field, rows, cols in ref._projections(c).values()
        }
        layer = ref.Layer(norm, norm, norm, norm, **projections)
        ids = torch.arange(16)
        pos = torch.zeros(1, dtype=torch.long)
    if precision == "nvfp4":
        weight = random_head(c)
        weight.weight_scale_2.fill_(1)  # Saturate the target softcap, but not the draft.
    else:
        weight = norm.new_empty(c.vocab_size, c.hidden_size).normal_(std=0.01)
    if not aligned:
        norm = norm.new_ones(c.hidden_size + 1)[1:]  # Outside BlockIO's vector-load ABI.
    weights = ref.Weights(c, weight, weight, (layer, layer), norm)
    cache = ref.Cache.empty(c, 32, device=ids.device)
    draft = DFlash(tmp_path, weights, 32, 16)
    # Without a selector projection, the greedy walk picks each unary argmax.
    draft.weights.candidate_selector.hidden_projection.zero_()
    target = runner.Target(weights, cache, 16, draft.taps)
    logits, features = target(ids, pos)
    assert torch.isfinite(logits).all()
    proposed = draft.propose(ids[:1], pos)
    scores = draft.logits(ids[:1], pos)
    assert torch.isfinite(scores).all()
    if precision == "nvfp4":
        assert target.vocab is not None and draft.vocab is not None
        x, taps = target.hidden(ids, pos)
        verified = head_sm100._winners(target.vocab.project(x, greedy=True))
        assert torch.equal(verified, logits.argmax(-1))
        assert torch.equal(taps, features)
        assert torch.equal(proposed, scores.argmax(-1))
    else:
        # The BF16 drafter uses topk, whose tie order is unspecified.
        assert torch.equal(scores.gather(1, proposed[:, None]).flatten(), scores.amax(-1))

    # Position zero is already populated. Replaying from the same anchor
    # overwrites every speculative row, including the rejected suffix.
    oracle, step = SpecStep(target, draft), runner.GlimmerStep(target, draft)
    anchor, token = ids.new_zeros(1), ids.new_zeros(1)
    position = ids.new_zeros(1, dtype=torch.int32)
    out = ids.new_empty(17)
    with pytest.raises(AssertionError, match="int32 position"):
        step(token, pos, out)

    def run(call):
        token.copy_(anchor)
        position.zero_()
        call(token, position, out)

    listed = set(target.kernels() + draft.kernels())
    calls = record_compiles(head_sm100, block)
    replay = capture(lambda: run(step), reps=1, device=ids.device)
    assert calls <= listed
    launched = {op.get_name() for _, op, _ in calls}
    assert "glimmer_winners_accept" in launched
    assert ("glimmer_dense_keys" in launched) == (precision == "bf16")
    entries = {
        f"glimmer_block_{role}_{source}"
        for role in ("draft", "target")
        for source in (precision, "norm")
    }
    assert {name for name in launched if name.startswith("glimmer_block_")} == (
        entries if aligned else set()
    )
    for word in (3, c.vocab_size - 1):
        anchor.fill_(word)
        run(oracle)
        state = token, position, out, draft.cache.k[:, 1:17], draft.cache.v[:, 1:17]
        expected = [t.clone() for t in state]
        out.fill_(-1)
        replay.graph.replay()
        for actual, reference in zip(state, expected, strict=True):
            assert torch.equal(actual, reference)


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


@pytest.mark.usefixtures("seed_torch", "requires_b200", "release_cuda_memory")
@pytest.mark.parametrize("slots", [2, 3, 4])
@torch.no_grad()
def test_batch_head_matches_independent_blocks(slots, record_compiles):
    c = ref.MuseGlimmerTextConfig()
    w = random_head(c)
    batch = head_sm100.VocabHead(w, c, slots=slots)
    solo = head_sm100.VocabHead(w, c)
    x = torch.randn(16 * slots, c.hidden_size, device=w.device, dtype=torch.bfloat16)
    listed = set(batch.kernels())
    calls = record_compiles(head_sm100)

    def project():
        y = heads.rms_norm(x, c.rms_norm_eps)
        return batch(y), head_sm100._winners(batch.project(y, greedy=True))[: len(y)]

    captured = capture(project, 1, device=x.device)
    assert listed == calls
    logits, verified = captured.output
    for ties in (False, True):
        x.normal_()
        if ties:
            # All logits in the first row of each slot tie. A NaN in the last
            # row of one slot must not affect any other row or the padded tail.
            x[::16].zero_()
            x[-1, 0] = torch.nan
        captured.graph.replay()
        expected = torch.cat([solo(heads.rms_norm(row, c.rms_norm_eps)) for row in x.split(16)])
        assert torch.equal(logits.view(torch.int16), expected.view(torch.int16))
        capped = ref.softcap(expected, c.output_multiplier, c.final_logit_softcapping)
        assert torch.equal(verified, capped.argmax(-1))

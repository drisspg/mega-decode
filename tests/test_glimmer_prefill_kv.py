"""Device-count prefill appends never store to prefix or padding rows."""

import pytest
import torch

from mega_decode.glimmer import dflash, prefill, prefill_kv, prefill_rows, ref
from mega_decode.megakernel.device import capture_graph, current_device, hardware

from .glimmer_prefill_support import exact, replay_live


@pytest.mark.usefixtures("requires_sm100_or_sm121")
@torch.no_grad()
def test_append_updates_only_live_rows(seed_torch):
    device = current_device()
    arch = hardware(device).gpu_arch
    n = prefill.CAPACITY
    meta = torch.zeros(2, device=device, dtype=torch.int32)
    positions = torch.arange(n, device=device)
    offsets = torch.zeros_like(meta)
    chunk = ref.Chunk(positions, offsets, offsets, offsets)
    angles = prefill_rows.Angles(torch.rand(64, device=device))
    options = {"device": device, "dtype": torch.bfloat16}
    k, v = torch.randn(2, n, 2, 128, **options)
    dk, dv = torch.randn(2, n, 8, 128, **options)
    w = torch.randn(128, **options)
    target = ref.Cache(*torch.empty(2, 1, n + 129, 2, 128, **options))
    draft = ref.Cache(*torch.empty(2, 1, n + 129, 8, 128, **options))

    def step():
        prefill_kv.kv(target, 0, chunk, k, v, meta=meta, arch=arch)
        prefill_kv.draft_kv(draft, 0, dk, dv, w, 1e-5, meta=meta, arch=arch, angles=angles)

    graph, _ = capture_graph(device, step, step)
    for start, live in ((0, n), (113, 15), (128, 1), (0, 0), (127, 17)):
        for src in (k, v, dk, dv):
            src[:live].normal_()
            src[live:].fill_(torch.nan)
        meta.copy_(torch.tensor([start, live], dtype=torch.int32))
        angles.prepare(positions.float() + start)
        planes = (target.k[0], target.v[0], draft.k[0], draft.v[0])
        replay_live(graph, planes, live, start=start, sentinel=0x5A5A)
        rotary = dflash._rotary_angles(positions[:live] + start, angles.inv)
        rotated = ref.rotate(dflash._rms_norm(dk[:live], w, 1e-5), *rotary)
        for plane, expected in zip(planes, (k, v, rotated, dv), strict=True):
            exact(plane[start : start + live], expected[:live])

    misaligned = torch.empty(k.numel() + 1, **options)[1:].view_as(k)
    with pytest.raises(ValueError, match="16-byte aligned"):
        prefill_kv.kv(target, 0, chunk, misaligned, v, meta=meta, arch=arch)


@pytest.mark.usefixtures("requires_blackwell")
@torch.no_grad()
def test_packed_append_matches_stored_bytes_and_decoded_attention(seed_torch):
    device = current_device()
    arch = hardware(device).gpu_arch
    n, capacity = prefill.CAPACITY, 8192
    config = ref.MuseGlimmerTextConfig(
        num_hidden_layers=1, layer_types=["full_attention"], layer_rope_theta=[0]
    )
    actual, oracle = (
        ref.Cache.empty(config, capacity, device=device, kv="nvfp4") for _ in range(2)
    )
    for cache in (actual, oracle):
        for t in cache.session_views(capacity):
            t.view(torch.uint8).fill_(255)
    k, v = torch.randn(2, n, 2, 128, device=device, dtype=torch.bfloat16)
    # Adjacent E2M1 midpoints with a non-power-of-two scale, signed zero,
    # zero scale and saturation. Check bytes, not just decoded magnitudes.
    ties = k.new_tensor(
        [0, -0.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5, 6]
    )
    for src in (k, v):
        src[0, 0, :16] = ties * 0.46875
        src[0, 0, 16:32].zero_()
        src[0, 0, 32:48].mul_(2**20)
    q = torch.randn(n, 32, 128, device=device, dtype=torch.bfloat16)
    meta, cu_q, cu_k = torch.zeros(3, 2, device=device, dtype=torch.int32)
    chunk = ref.Chunk(torch.arange(n, device=device), cu_q, cu_k, cu_k)
    varlen = prefill.flash_attention(device)
    actual.workspace()

    def attend(keys, values):
        return prefill.fa4(q, keys, values, -1, varlen=varlen, cu_q=cu_q, cu_k=cu_k)

    def step():
        return attend(*prefill_kv.kv(actual, 0, chunk, k, v, meta=meta, arch=arch))

    graph, output = capture_graph(device, step, step)
    for start, live in ((0, n), (n, 1), (n + 1, 15), (n, 17)):
        end = start + live
        actual.workspace().fill_(torch.nan)
        meta.copy_(torch.tensor([start, live], dtype=torch.int32))
        cu_q[1], cu_k[1] = live, end
        graph.replay()
        keys, values = ref.kv(oracle, 0, start, k[:live], v[:live])
        exact(output[:live], attend(keys, values)[:live])
        for got, expected in zip(actual.workspace(), (keys, values), strict=True):
            exact(got[:end], expected[:end])
            assert got[end:].isnan().all()
        for got, expected in zip(
            actual.session_views(capacity), oracle.session_views(capacity), strict=True
        ):
            assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))

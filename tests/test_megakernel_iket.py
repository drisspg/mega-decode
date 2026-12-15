"""Offline coverage checks for one persistent Warpdrive launch."""

import json

import pytest
from attn_gym.warpdrive.profiler.perfetto import TraceBuilder
from attn_gym.warpdrive.profiler.ranges import Range

from mega_decode.glimmer.target_sm100 import TargetKernel
from mega_decode.megakernel.iket import add_phase_tracks, read_grid


def test_join_checks_each_warp_on_both_cluster_ranks(tmp_path):
    op = TargetKernel.get_or_build(1e-6, 1e-6, 1.0, alias_check="strict")
    path = tmp_path / "capture.trace.json"
    locations = [{"ctaId": [i, 0, 0], "warpId": w} for i in range(2) for w in range(11)]
    records = [
        {"warpLocIdxs": [i], "startTs": 10, "endTs": 11, "rangeNameIdx": max(0, loc["warpId"] - 7)}
        for i, loc in enumerate(locations)
    ]
    capture = {
        "stringTable": ["compute", "load_weights", "load_activations", "mma"],
        "locationTable": locations,
        "launches": [{"ranges": records}],
    }
    path.write_text(json.dumps(capture))
    ranges = read_grid(path, op, 2, exclude_warps=(0,))
    assert {(r.cta[0], r.warp) for r in ranges} == {(i, w) for i in range(2) for w in range(1, 11)}
    with pytest.raises(ValueError, match="grid"):
        read_grid(path, op, 3)
    del records[12]  # Lose one compute warp, but not the whole role, on rank 1.
    path.write_text(json.dumps(capture))
    with pytest.raises(ValueError, match="Incomplete compute"):
        read_grid(path, op, 2, exclude_warps=(0,))


def test_detail_filter_preserves_grid_counts_and_integer_time():
    trace = TraceBuilder()
    t = 2**60
    phases = [
        Range("down", t, t + 15, (0, 0, 0), 1),
        Range("down", t + 3, t + 10, (1, 0, 0), 1),
        Range("down", t + 10, t + 20, (2, 0, 0), 1),
    ]
    add_phase_tracks(trace, "layer", phases, [1])
    tracks = {track.name: track for track in trace.tracks.values()}
    assert tracks.keys() == {"CTA 1", "CTAs in down"}
    (item,) = tracks["CTA 1"].slices
    assert (item.name, item.start_ns, item.end_ns) == ("down", 3, 10)
    assert tracks["CTAs in down"].samples == [(0, 1), (3, 2), (10, 2), (15, 1), (20, 0)]

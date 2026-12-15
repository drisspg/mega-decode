"""Offline coverage checks for one persistent Warpdrive launch."""

import json

import pytest
from attn_gym.warpdrive.profiler.perfetto import TraceBuilder
from attn_gym.warpdrive.profiler.ranges import Range
from attn_gym.warpdrive.schedule_html import Item
from attn_gym.warpdrive.trace_session import write_trace

from examples.glimmer_schedule import predict
from examples.inspect_glimmer_layer import check_channels
from examples.trace_glimmer_layer import make_op
from mega_decode.glimmer.target_sm100 import TargetKernel
from mega_decode.megakernel.iket import add_phase_tracks, read_grid, recorded_roles, timeline_html


def test_join_checks_each_warp_on_both_cluster_ranks(tmp_path):
    op = TargetKernel.get_or_build(1e-6, 1e-6, 1.0, alias_check="strict")
    path = tmp_path / "capture.trace.json"
    locations = [{"ctaId": [i, 0, 0], "warpId": w} for i in range(2) for w in range(12)]
    records = [
        {"warpLocIdxs": [i], "startTs": 10, "endTs": 11, "rangeNameIdx": max(0, loc["warpId"] - 7)}
        for i, loc in enumerate(locations)
    ]
    capture = {
        "stringTable": ["compute", "load_weights", "load_activations", "mma", "warm"],
        "locationTable": locations,
        "launches": [{"ranges": records}],
    }
    path.write_text(json.dumps(capture))
    ranges = read_grid(path, op, 2, exclude_warps=(0,))
    assert {(r.cta[0], r.warp) for r in ranges} == {(i, w) for i in range(2) for w in range(1, 12)}
    with pytest.raises(ValueError, match="grid"):
        read_grid(path, op, 3)
    del records[13]  # Lose one compute warp, but not the whole role, on rank 1.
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


def test_timeline_separates_model_from_same_assignment_median():
    t = 2**60
    phases = [
        Range("down", t, t + 1500, (0, 0, 0), 1),
        Range("down", t + 500, t + 2500, (1, 0, 0), 1),
        Range("down", t, t + 50, (2, 0, 0), 1),
    ]
    owner = Item("owner", "down", start=0, end=3)
    prediction = [[owner], [owner], [Item("skip", "down", start=0, end=0)]]
    wait = Range("w.wait", t + 750, t + 1000, (1, 0, 0), 10)
    html = timeline_html("example", phases, [wait], prediction=prediction)
    data = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
    assert data["measured"] == {"0": [0, 0, 1.5], "1": [1, 0.5, 2.5], "2": [2, 0, 0.05]}
    assert data["end"] == [3, 3, 0]
    assert "Typical: 1.75 us" in data["label"][0]
    assert data["tracks"] == {"1": [["w10 w.wait", [["w.wait", 0.75, 1, -1]]]]}
    with pytest.raises(ValueError, match="phase sequence"):
        timeline_html("example", [phases[0], wait, phases[2]], [], prediction=prediction)


@pytest.mark.parametrize("trace_waits", [False, True])
def test_prediction_follows_projection_owners_and_cross_cta_dependencies(trace_waits):
    row, _ = predict("row", trace_waits=trace_waits)
    packed, _ = predict("packed", trace_waits=trace_waits)
    assert row[4][2].label != row[8][2].label  # Q + V vs Q + gate
    assert packed[104][5].label != packed[120][5].label  # only 104 prefetches here
    for schedule in (row, packed):
        for track in schedule:
            end = 0
            for item in track:
                assert end <= item.start <= item.end
                end = item.end

    def active(schedule, name):
        return {
            c: item
            for c, track in enumerate(schedule)
            for item in track
            if item.kind == name and item.end > item.start
        }

    down = active(row, "mlp.down")
    assert len(down) == 136 and down[71].end > down[72].end
    assert active(packed, "attention").keys() == set(range(64))
    assert active(packed, "qkv.gate").keys() == set(range(136))
    gu = active(packed, "mlp.gate_up")
    assert gu.keys() == set(range(60)) | set(range(104, 148))
    down = active(packed, "mlp.down")
    assert down.keys() == set(range(104))
    # Without gate/up, CTA 80 enters Down early but needs CTA 147's output.
    assert down[80].start < gu[147].end < down[80].end
    assert down[80].start < down[37].start


def test_matched_missing_epochs_are_not_a_complete_trace():
    op = make_op("row", "waits")
    op._collect()
    _, epochs = predict("row", trace_waits=True)
    cta = (0, 0, 0)
    # Row CTA 0 loads two QKV, two O, five gate/up pairs and two Down tiles.
    count = 2 * 26 + 2 * 16 + 10 * 26 + 2 * 78
    one = [Range("w.acquire", 0, 1, cta, 8)]
    one.extend(Range("w.wait", 1, 2, cta, w) for w in range(1, 8))
    check_channels(one * count, op, epochs[:1])
    with pytest.raises(ValueError, match="epochs"):
        check_channels(one * (count - 1), op, epochs[:1])


def test_timeline_follows_tiles_across_warps_not_overlapping_wall_time():
    cta = (0, 0, 0)
    phases = [Range("attention", 0, 50, cta, 1), Range("output", 50, 100, cta, 1)]
    detail = [
        Range("tile", 60, 90, cta, 1),
        Range("tile", 10, 40, cta, 8),
        Range("w.acquire", 12, 24, cta, 8),
        Range("ready.sync", 40, 40, cta, 8),
        Range("b.tail", 45, 55, cta, 8),
        Range("attention", 5, 45, cta, 2),
        Range("output", 45, 98, cta, 2),
        Range("sync.sync", 47, 49, cta, 2),
        Range("attention", 50, 50, cta, 3),
        Range("output", 50, 95, cta, 3),
    ]
    prediction = [[Item(r.name, r.name, start=0, end=0) for r in phases]]
    html = timeline_html("example", phases, detail, prediction=prediction, shared_tile="tile")
    data = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
    lanes = dict(data["tracks"]["0"])
    assert lanes["w2 phases"] == [["attention", 0.005, 0.045, 0], ["output", 0.045, 0.098, 1]]
    for name in ("w1 tile", "w8 tile", "w8 w.acquire", "w2 sync.sync"):
        assert lanes[name][0][-1] == 1
    assert lanes["w8 b.tail"][0][-1] == -1
    assert lanes["w8 ready.sync"][0][-1] == -1
    assert lanes["w3 phases"][0] == ["attention", 0.05, 0.05, 0]
    with pytest.raises(ValueError, match="tile"):
        timeline_html(
            "example",
            phases,
            detail + [Range("tile", 60, 90, cta, 8)],
            prediction=prediction,
            shared_tile="tile",
        )


def test_perfetto_counts_compute_and_connects_waits_after_excluding_warp_zero(tmp_path):
    proto = pytest.importorskip("perfetto.protos.perfetto.trace.perfetto_trace_pb2")

    op = make_op("row", "waits")
    cta = (0, 0, 0)
    ranges = [Range("load", 0, 1000, cta, 8), Range("w.acquire", 10, 20, cta, 8)]
    for warp in range(1, 8):
        ranges.extend([Range("compute", 0, 2000, cta, warp), Range("w.wait", 50, 700, cta, warp)])
    path = tmp_path / "waits.pftrace"
    write_trace(path, recorded_roles(op, ranges), ranges, split_waits=True)
    packets = proto.Trace.FromString(path.read_bytes()).packet
    tracks = {p.track_descriptor.name: p.track_descriptor.uuid for p in packets}
    assert "compute w1" in tracks and "compute w0" not in tracks
    active = tracks["Active working roles"]
    assert (
        max(p.track_event.counter_value for p in packets if p.track_event.track_uuid == active)
        == 2
    )
    (source,) = [f for p in packets for f in p.track_event.flow_ids]
    assert [
        p.track_event.track_uuid for p in packets if source in p.track_event.terminating_flow_ids
    ] == [tracks["compute w1"]]

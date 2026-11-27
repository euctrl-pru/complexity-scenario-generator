"""Every hotspot of a plan claims traffic that is there (final review I5)."""

import pytest
from shapely.geometry import MultiPolygon, Polygon, box

from csgen.compose import compose, label_sanity
from csgen.config import list_presets, load_config, load_preset, variant_config, with_overrides
from csgen.labels import to_geojson
from csgen.model import Flight, Hotspot, RoutePoint
from csgen.reroute import MOVED_OUT, REROUTED_OUT


def _cfg(blocks, **top):
    return load_config({"name": "t", "airspace": {}, "options": {}, "blocks": blocks, **top})


def _stream(id="s", **kw):
    return {"type": "stream", "id": id, "through": [0, 0], "track": 90, "fl": 350, "rate_per_h": 12, **kw}


def _hotspot(plan, hotspot_id):
    return next(h for h in plan.hotspots if h.id == hotspot_id)


# --- a level-moving modifier ---------------------------------------------------------------------------------

def test_block_hotspot_follows_its_flights_when_all_move_by_one_offset():
    crossing = {"type": "crossing", "id": "x", "at": [0, 0], "rate_per_h": 12,
                "modifiers": [{"type": "wrong_level", "share": 1, "offset_fl": 40}]}
    plan = compose(_cfg([crossing]))
    x = _hotspot(plan, "x")
    # the crossing still happens, at FL390: its label is there, not left empty at FL340-360
    assert (x.fl_min, x.fl_max) == (380, 400) and x.params["band_moved_fl"] == 40
    assert set(x.callsigns) == {f.callsign for f in plan.flights} and len(x.callsigns) == 48
    assert "n_moved_out" not in x.params and x.drivers == ["crossing", "wrong_level"]
    assert {p.fl for f in plan.flights for p in f.route if p.fl is not None} == {390}
    assert plan.warnings == []
    corridor = _hotspot(plan, "x.wrong_level")
    assert (corridor.fl_min, corridor.fl_max) == (380, 400)


def test_block_hotspot_keeps_its_band_when_only_some_flights_move():
    crossing = {"type": "crossing", "id": "x", "at": [0, 0], "rate_per_h": 12,
                "modifiers": [{"type": "wrong_level", "share": 0.5, "offset_fl": 40}]}
    plan = compose(_cfg([crossing]))
    x = _hotspot(plan, "x")
    assert (x.fl_min, x.fl_max) == (340, 360) and "band_moved_fl" not in x.params
    assert len(x.callsigns) == 24 and x.params["n_moved_out"] == 24
    assert plan.warnings == []


def test_hotspot_whose_flights_all_leave_by_different_offsets_is_emptied_not_moved():
    from dataclasses import replace

    from csgen.modifiers import _drop_moved_callsigns

    before = {cs: _flight(cs) for cs in ("A1", "A2")}
    after = [replace(before["A1"], route=[replace(p, fl=390 if p.fl else None) for p in before["A1"].route]),
             replace(before["A2"], route=[replace(p, fl=380 if p.fl else None) for p in before["A2"].route])]
    h = _label(callsigns=["A1", "A2"])
    _drop_moved_callsigns([h], before, after)
    assert (h.fl_min, h.fl_max) == (340, 360) and "band_moved_fl" not in h.params  # no single offset to follow
    assert h.callsigns == [] and h.params["n_moved_out"] == 2
    warnings = []
    assert label_sanity([h], after, [], 600.0, warnings) == []  # ... so the pass at the end drops it, and says so
    assert warnings == ["h: hotspot dropped: no flight is left in it (2 moved to another level or not created)"]


# --- the creation rule ---------------------------------------------------------------------------------------

def test_hotspot_emptied_by_the_creation_rule_is_dropped_with_a_warning():
    plan = compose(_cfg([_stream("one", label_density=True), _stream("two", label_density=True)]))
    assert [h.id for h in plan.hotspots] == ["one:density"]
    assert "two:density: hotspot dropped: no flight is left in it (24 moved to another level or not created)" \
        in plan.warnings
    assert all(h.callsigns for h in plan.hotspots)


def test_params_follow_the_flights_not_created():
    # the eastbounds moved to FL370 are created on top of block a's aircraft there, and are not created
    east = _stream("east", label_density=True, modifiers=[{"type": "wrong_level", "share": 0.5, "offset_fl": 20}])
    plan = compose(_cfg([_stream("a", fl=370), east]))
    assert sum(f.block_id == "east" for f in plan.flights) == 12
    density = _hotspot(plan, "east:density")
    assert len(density.callsigns) == 12 and density.params["n_moved_out"] == 0
    (modifier,) = density.params["modifiers"]
    assert modifier["shifted"] == [] and modifier["achieved_share"] == 0.0 and modifier["share"] == 0.5
    assert "east.wrong_level: hotspot dropped: no flight is left in it (12 moved to another level or not created)" \
        in plan.warnings
    assert not any(h.id.startswith("east.wrong_level") for h in plan.hotspots)


def test_fleet_mix_params_follow_the_flights_not_created():
    mixed = _stream("mixed", fl=250, cas_kt=300, modifiers=[{"type": "fleet_mix", "share": 0.5}])
    alone = compose(_cfg([mixed]))
    replaced = _hotspot(alone, "mixed.fleet_mix").params["replaced"]
    assert len(replaced) == 12
    # the same block with another stream created on top of every aircraft of it that kept its time
    plan = compose(_cfg([_stream("a", fl=250, cas_kt=300, rate_per_h=6), mixed]))
    left = {f.callsign for f in plan.flights if f.block_id == "mixed"}
    assert 0 < len(left) < 24
    params = _hotspot(plan, "mixed.fleet_mix").params
    assert set(params["replaced"]) <= left and 0 < len(params["replaced"]) < len(replaced)
    assert params["achieved_share"] == pytest.approx(len(params["replaced"]) / len(left))


def _flight(callsign, block_id="b"):
    return Flight(callsign, "A320", 0.0, [RoutePoint(50.0, 4.0, fl=350, mach=0.78), RoutePoint(50.0, 6.0)], block_id)


def _label(hotspot_id="h", callsigns=("A1",), t=(0.0, 100.0), polygon=None, **params):
    return Hotspot(hotspot_id, "b", ["crossing"], box(4, 49, 6, 51) if polygon is None else polygon, 340, 360,
                   t[0], t[1], 0.5, dict(params), list(callsigns))


def test_label_sanity_refreshes_counts_and_removes_its_working_keys():
    h = _label(callsigns=["A1"], n_moved_out=3, n_rerouted_out=2, n_rerouted=4,
               **{MOVED_OUT: ["M1", "M2", "M3"], REROUTED_OUT: ["R1", "R2"]},
               modifiers=[{"type": "wrong_level", "shifted": ["M1", "M2"], "achieved_share": 0.5}])
    warnings = []
    (out,) = label_sanity([h], [_flight("A1"), _flight("M1"), _flight("R1")], [_flight("M2"), _flight("M3"),
                                                                              _flight("R2")], 600.0, warnings)
    assert warnings == []
    assert out.params["n_moved_out"] == 1 and out.params["n_rerouted_out"] == 1 and out.params["n_rerouted"] == 1
    assert MOVED_OUT not in out.params and REROUTED_OUT not in out.params
    assert out.params["modifiers"] == [{"type": "wrong_level", "shifted": ["M1"], "achieved_share": pytest.approx(1 / 3)}]


def test_label_sanity_leaves_counts_alone_when_nothing_was_dropped():
    h = _label(n_moved_out=3, **{MOVED_OUT: ["M1", "M2", "M3"]})
    (out,) = label_sanity([h], [_flight("A1")], [], 600.0, [])
    assert out.params == {"n_moved_out": 3}


# --- windows -------------------------------------------------------------------------------------------------

def test_label_sanity_clips_windows_and_drops_empty_ones():
    warnings = []
    kept = label_sanity(
        [_label("early", t=(-50.0, 100.0)), _label("late", t=(500.0, 900.0)), _label("after", t=(780.0, 900.0)),
         _label("inverted", t=(300.0, 180.0)), _label("instant", t=(200.0, 200.0)), _label("empty", callsigns=()),
         _label("nowhere", polygon=Polygon())],
        [_flight("A1")], [], 600.0, warnings)
    assert [(h.id, h.t_start, h.t_end) for h in kept] == [("early", 0.0, 100.0), ("late", 500.0, 600.0)]
    assert warnings == [
        "after: hotspot dropped: its window (T+13:00 to T+15:00) lies outside the run (T+00:00 to T+10:00)",
        "inverted: hotspot dropped: its window (T+05:00 to T+03:00) lies outside the run (T+00:00 to T+10:00)",
        "instant: hotspot dropped: its window (T+03:20 to T+03:20) lies outside the run (T+00:00 to T+10:00)",
        "empty: hotspot dropped: no flight is left in it",
        "nowhere: hotspot dropped: its footprint lies outside the airspace",
    ]


def test_event_after_the_end_of_a_short_run_is_dropped_with_a_warning():
    plan = compose(with_overrides(load_preset("non_nominal_event"), duration_min=5))  # the event is at minute 15
    assert "event" not in [h.id for h in plan.hotspots]
    assert any(w.startswith("event: hotspot dropped: its window (T+13:00 to ") for w in plan.warnings)


def test_hold_starting_after_the_end_of_a_short_run_is_dropped_with_a_warning():
    hold = {"type": "hold", "id": "h", "at": [0, 0], "n": 2, "t_start_min": 30}
    plan = compose(_cfg([hold], duration_min=10))
    assert plan.hotspots == []
    assert any(w.startswith("h: hotspot dropped: its window (T+2") for w in plan.warnings)


@pytest.mark.parametrize("name", list_presets())
@pytest.mark.parametrize("duration_min", [3, 5, 40])
def test_every_hotspot_of_a_preset_has_flights_and_a_window_inside_the_run(name, duration_min):
    cfg = with_overrides(load_preset(name), duration_min=duration_min)
    for c in [cfg] if cfg.variants is None else [variant_config(cfg, k) for k in cfg.variants]:
        plan = compose(c)
        for h in plan.hotspots:
            assert h.callsigns, h.id
            assert 0.0 <= h.t_start < h.t_end <= plan.duration_s, (h.id, h.t_start, h.t_end)
            assert h.polygon.geom_type == "Polygon" and not h.polygon.is_empty, h.id
            assert not any(k.startswith("_") for k in h.params), (h.id, list(h.params))
            assert not any(k.startswith("_") for m in h.params.get("modifiers", []) for k in m)
            assert h.polygon.within(plan.airspace.polygon.buffer(1e-6)), h.id  # every label is clipped


def test_holding_stack_and_event_presets_at_the_review_durations():
    stack = compose(with_overrides(load_preset("holding_stack"), duration_min=3))
    assert all(h.t_start < h.t_end <= 180.0 for h in stack.hotspots)
    event = compose(with_overrides(load_preset("non_nominal_event"), duration_min=5))
    assert all(h.t_start < h.t_end <= 300.0 for h in event.hotspots) and len(event.hotspots) == 5


# --- footprints ----------------------------------------------------------------------------------------------

def test_event_disc_is_clipped_to_the_airspace():
    event = {"type": "event", "id": "e", "at": [90, 40], "track": 180, "t_min": 20, "radius_nm": 30}
    plan = compose(_cfg([event]))
    (h,) = plan.hotspots
    assert h.polygon.within(plan.airspace.polygon.buffer(1e-9))
    east_edge = plan.airspace.polygon.bounds[2]
    assert h.polygon.bounds[2] == pytest.approx(east_edge, abs=1e-6)  # cut along the east boundary


def test_density_window_runs_from_first_entry_to_last_exit():
    plan = compose(_cfg([_stream(label_density=True, rate_per_h=2)], duration_min=240))
    (h,) = plan.hotspots
    # 8 aircraft, passing the centre every 1800 s from t = 0: the first is inside at t = 0 (warm start), the
    # last passes the centre at 12600 s and leaves the airspace 100 NM later (not at its last through time)
    assert h.t_start == 0.0
    assert h.t_end == pytest.approx(12600 + 100 / 449.7 * 3600, abs=5)
    late = compose(_cfg([_stream(label_density=True, rate_per_h=6)], duration_min=240))
    assert late.hotspots[0].t_end == 14400.0  # clipped to the run


def test_geojson_refuses_a_footprint_that_is_not_one_polygon():
    plan = compose(_cfg([{"type": "crossing", "id": "x", "at": [0, 0]}]))
    assert to_geojson(plan)["features"][0]["geometry"]["type"] == "Polygon"
    plan.hotspots[0].polygon = MultiPolygon([box(4, 49, 5, 50), box(6, 51, 7, 52)])
    with pytest.raises(ValueError, match="hotspot x: its footprint is a MultiPolygon, not a single polygon"):
        to_geojson(plan)
    plan.hotspots[0].polygon = Polygon()
    with pytest.raises(ValueError, match="hotspot x: its footprint is an empty geometry"):
        to_geojson(plan)

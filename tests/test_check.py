import copy

import numpy as np
import pandas as pd
import pytest
from shapely import affinity

import dataclasses

from csgen.check import check_run, planned_conflicts


def test_clean_run_has_no_warnings(crossing_run):
    assert check_run(crossing_run.plan, crossing_run.trajectories) == []


def test_missing_aircraft_warned(crossing_run):
    cs = crossing_run.plan.flights[0].callsign
    traj = crossing_run.trajectories
    warnings = check_run(crossing_run.plan, traj[traj.callsign != cs])
    assert any(cs in w and "never appears" in w for w in warnings)


def test_flight_entering_after_end_not_warned(crossing_run):
    plan = copy.deepcopy(crossing_run.plan)
    plan.flights[0].t_entry = plan.duration_s + 10
    cs = plan.flights[0].callsign
    traj = crossing_run.trajectories
    assert not any(cs in w for w in check_run(plan, traj[traj.callsign != cs]))


def test_hotspot_never_visited_warned(crossing_run):
    plan = copy.deepcopy(crossing_run.plan)
    h = plan.hotspots[0]
    h.polygon = affinity.translate(h.polygon, xoff=5.0)
    warnings = check_run(plan, crossing_run.trajectories)
    assert any(h.id in w and "no aircraft" in w for w in warnings)


def test_timing_drift_warned(crossing_run):
    traj = crossing_run.trajectories.copy()
    traj["timestamp"] = traj["timestamp"] + pd.Timedelta(300, "s")
    h = crossing_run.plan.hotspots[0]
    warnings = check_run(crossing_run.plan, traj)
    assert any(h.id in w and "300 s" in w for w in warnings)


def test_timing_drift_skipped_only_for_hotspots_flagged_without_a_pass_point(crossing_run):
    """Rings, corridors and the whole airspace have no point the flights pass: no pass time to compare."""
    traj = crossing_run.trajectories.copy()
    traj["timestamp"] = traj["timestamp"] + pd.Timedelta(300, "s")
    plan = copy.deepcopy(crossing_run.plan)
    h = plan.hotspots[0]
    h.polygon = h.polygon.buffer(0.3).difference(h.polygon.buffer(-0.05))  # a ring, not flagged: checked
    assert any("off the planned time" in w for w in check_run(plan, traj))
    h.params["no_drift_check"] = True
    assert not any("off the planned time" in w for w in check_run(plan, traj))


def test_hotspot_without_callsigns_skipped(crossing_run):
    plan = copy.deepcopy(crossing_run.plan)
    plan.hotspots[0].callsigns = []
    assert check_run(plan, crossing_run.trajectories) == []


def _with_altitude_offset(traj, callsigns, offset_ft, t_from_s=0.0, t_to_s=1e9):
    traj = traj.copy()
    t = (traj["timestamp"] - traj["timestamp"].min()).dt.total_seconds()
    sel = traj["callsign"].isin(callsigns) & (t >= t_from_s) & (t <= t_to_s)
    traj.loc[sel, "altitude"] += offset_ft
    return traj


def _level_warnings(warnings):
    return [w for w in warnings if "planned level" in w]


def test_level_bust_warned_with_callsign_and_levels(crossing_run):
    f = next(f for f in crossing_run.plan.flights if f.t_entry > 0)
    traj = _with_altitude_offset(crossing_run.trajectories, [f.callsign], 700)
    (w,) = _level_warnings(check_run(crossing_run.plan, traj))
    assert f.callsign in w and "FL350" in w and "FL357" in w


def test_many_level_busts_give_one_summary_per_block(crossing_run):
    callsigns = [f.callsign for f in crossing_run.plan.flights]
    traj = _with_altitude_offset(crossing_run.trajectories, callsigns, -700)
    (w,) = _level_warnings(check_run(crossing_run.plan, traj))
    assert "crossing" in w and f"{len(callsigns)} flights" in w and "FL343" in w


def test_short_or_small_level_deviations_not_warned(crossing_run):
    plan, traj = crossing_run.plan, crossing_run.trajectories
    callsigns = [f.callsign for f in plan.flights]
    assert _level_warnings(check_run(plan, _with_altitude_offset(traj, callsigns, 250))) == []
    assert _level_warnings(check_run(plan, _with_altitude_offset(traj, callsigns, 700, 600, 650))) == []


def test_level_deviation_just_after_creation_not_warned(crossing_run):
    plan = crossing_run.plan
    traj = crossing_run.trajectories
    for f in plan.flights:  # every flight off level for its first 110 s
        traj = _with_altitude_offset(traj, [f.callsign], 700, f.t_entry, f.t_entry + 110)
    assert _level_warnings(check_run(plan, traj)) == []


def _planned_trajectory(plan, step=5.0):
    """Trajectories that fly the plan exactly (positions and levels from the planning estimate)."""
    from csgen.timing import position_at, t_end

    rows = []
    start = pd.Timestamp(plan.options.start_time)
    for f in plan.flights:
        for t in np.arange(f.t_entry, min(t_end(f), plan.duration_s), step):
            lat, lon, fl = position_at(f, float(t))
            rows.append((start + pd.Timedelta(float(t), "s"), f.callsign, lat, lon, fl * 100.0))
    return pd.DataFrame(rows, columns=["timestamp", "callsign", "latitude", "longitude", "altitude"])


@pytest.fixture(scope="module")
def climber():
    from csgen.compose import compose
    from csgen.config import load_config

    block = {"type": "vertical", "id": "vert", "at": [0, 0], "cruise_track": 90, "cruise_rate_per_h": 0,
             "mover_track": 0, "from_fl": 290, "to_fl": 390, "mover_rate_per_h": 3}
    plan = compose(load_config({"name": "t", "duration_min": 40, "airspace": {}, "options": {},
                                "blocks": [block]}))
    (f,) = [f for f in plan.flights if f.t_entry > 0]
    from csgen.timing import leg_times

    t_level = next(t for p, t in zip(f.route, leg_times(f)) if p.fl == 390)  # planned level-off at FL390
    return plan, f, t_level, _planned_trajectory(plan)


def test_flying_the_plan_holds_every_level(climber):
    plan, _, _, traj = climber
    assert _level_warnings(check_run(plan, traj)) == []


def test_level_deviation_just_after_a_planned_level_off_not_warned(climber):
    plan, f, t_level, traj = climber
    off = _offset_after(plan, traj, f.callsign, -700, t_level, t_level + 110)
    assert _level_warnings(check_run(plan, off)) == []


def test_level_deviation_persisting_past_the_settle_time_warned(climber):
    plan, f, t_level, traj = climber
    off = _offset_after(plan, traj, f.callsign, -700, t_level, t_level + 400)
    (w,) = _level_warnings(check_run(plan, off))
    assert f.callsign in w and "FL390" in w and "FL383" in w


def _offset_after(plan, traj, callsign, offset_ft, t_from_s, t_to_s):
    traj = traj.copy()
    t = (traj["timestamp"] - pd.Timestamp(plan.options.start_time)).dt.total_seconds()
    sel = (traj["callsign"] == callsign) & (t >= t_from_s) & (t <= t_to_s)
    traj.loc[sel, "altitude"] += offset_ft
    return traj


def test_planned_pass_time_is_the_closest_approach_on_a_multi_leg_straight_route():
    """The centre projects just past the junction of two legs, 40 NM off the route: the pass is at the
    projection, not at the junction that also lies within the first-pass tolerance."""
    from csgen import geo
    from csgen.check import _planned_pass_time
    from csgen.model import Flight, RoutePoint
    from csgen.timing import groundspeed_kt

    center = (50.0, 5.0)

    def pt(x, y, **kw):
        return RoutePoint(*geo.to_latlon(center, x, y), **kw)

    f = Flight("TST001", "A320", 100.0, [pt(0, 0, fl=350, mach=0.78), pt(50, 0), pt(150, 0)], "b")
    lat0, lon0 = geo.to_latlon(center, 52, 40)
    gs = groundspeed_kt(350, 0.78, None)
    assert _planned_pass_time(f, lat0, lon0, None) == pytest.approx(100.0 + 52 / gs * 3600, abs=6)


# --- planned_conflicts ------------------------------------------------------------------------------------

def _crossing_plan(**kw):
    from csgen.compose import compose
    from csgen.config import load_config

    block = {"type": "crossing", "id": "x", "at": [0, 0], "rate_per_h": 12, **kw}
    return compose(load_config({"name": "t", "duration_min": 30, "airspace": {}, "options": {}, "blocks": [block]}))


def test_planned_conflicts_quiet_when_the_meeting_is_labelled():
    plan = _crossing_plan()
    assert plan.warnings == [] and planned_conflicts(plan) == []


def test_planned_conflicts_warn_for_an_unlabelled_meeting():
    plan = _crossing_plan()
    plan.hotspots = []
    (w,) = planned_conflicts(plan)
    assert w.startswith("planned loss of separation outside any hotspot: ")
    assert "between blocks x and x" in w and "FL350" in w and "near local (0, 0) NM" in w
    n = int(w.split(": ")[1].split(" pairs")[0])
    assert n == 5  # one pair per crossing slot in 30 min at 12/h, but t = 0's (one of it is not created)


def test_planned_conflicts_ignore_pairs_outside_the_airspace():
    from csgen.geo import to_latlon
    from csgen.model import Flight, RoutePoint

    def leg(cs, a, b):
        p, q = to_latlon((50.0, 5.0), *a), to_latlon((50.0, 5.0), *b)
        return Flight(cs, "A320", 0.0, [RoutePoint(*p, fl=350, mach=0.78), RoutePoint(*q, fl=350)], "out")

    plan = _crossing_plan()
    plan.hotspots = []
    # they meet at local (130, 0), 30 NM east of the boundary
    plan.flights = [leg("OUT001", (130, -30), (130, 30)), leg("OUT002", (100, 0), (160, 0))]
    assert planned_conflicts(plan) == []
    plan.flights = [leg("IN001", (70, -30), (70, 30)), leg("IN002", (40, 0), (100, 0))]  # the same, inside
    assert len(planned_conflicts(plan)) == 1


def test_planned_conflicts_respect_level_and_time():
    plan = _crossing_plan(fl_b=360)  # 1000 ft apart: separated
    plan.hotspots = []
    assert planned_conflicts(plan) == []
    plan = _crossing_plan()
    plan.hotspots[0].t_end = 600  # the label ends early: later meetings are unlabelled
    assert planned_conflicts(plan) and "T+1" in planned_conflicts(plan)[0]


def test_planned_conflicts_are_fast_for_250_aircraft_over_three_hours():
    import time

    from csgen.compose import compose
    from csgen.config import load_config

    blocks = [{"type": "stream", "id": f"s{i}", "through": [0, -95 + 10 * i], "track": 90 + 180 * (i % 2),
               "fl": 300 + 10 * (i % 5), "rate_per_h": 40} for i in range(20)]
    plan = compose(load_config({"name": "t", "duration_min": 180, "airspace": {}, "options": {}, "blocks": blocks}))
    t0 = time.perf_counter()
    planned_conflicts(plan)
    elapsed = time.perf_counter() - t0
    from csgen.run import planned_peak
    assert planned_peak(plan) >= 250
    assert elapsed < 1.0, elapsed


@pytest.mark.parametrize("intensity", [None, 0.1, 0.9])
def test_no_preset_plans_a_loss_of_separation_outside_its_hotspots(intensity):
    from csgen.compose import compose
    from csgen.config import list_presets, load_preset, with_overrides

    found = {}
    for name in list_presets():
        plan = compose(with_overrides(load_preset(name), intensity=intensity))
        found[name] = [w for w in plan.warnings if w.startswith("planned loss of separation")]
    assert {k: v for k, v in found.items() if v} == {}

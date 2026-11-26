import copy

import pandas as pd
from shapely import affinity

from csgen.check import check_run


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

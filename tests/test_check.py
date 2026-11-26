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

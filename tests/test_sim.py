from datetime import datetime, timezone

import pandas as pd
import pytest

from csgen.geo import destination, distance_nm
from csgen.model import Airspace, Flight, Options, Plan, RoutePoint, Wind
from csgen.scenario import to_commands
from csgen.sim import CONFLICT_COLUMNS, TRAJ_COLUMNS, SimError, run_scn, simulate

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
CENTER = (50.0, 5.0)


def make_plan(flights, duration_s, seed=0, **options):
    airspace = Airspace.rectangle(CENTER, 200, 200, 200, 400)
    return Plan("t", seed, airspace, duration_s, flights, [], [], Options(**options))


def eastbound(callsign="STR001", t_entry=0.0, lon0=4.0, block_id="s"):
    # ends beyond the airspace's east edge (~7.6E): a route ending inside is deleted at its planned end
    route = [RoutePoint(50.0, lon0, fl=350, mach=0.78), RoutePoint(50.0, lon0 + 4.0)]
    return Flight(callsign, "A320", t_entry, route, block_id)


def head_on_pair(gap_nm):
    half = gap_nm / 2
    w = destination(*CENTER, 270, half)
    e = destination(*CENTER, 90, half)
    w_far = destination(*CENTER, 90, half + 20)
    e_far = destination(*CENTER, 270, half + 20)
    a = Flight("HDB001", "A320", 0.0, [RoutePoint(*e, fl=350, mach=0.78), RoutePoint(*e_far)], "b")
    b = Flight("HDA001", "A320", 0.0, [RoutePoint(*w, fl=350, mach=0.78), RoutePoint(*w_far)], "a")
    return [a, b]


def test_trajectory_columns_units_and_sampling():
    res = simulate(make_plan([eastbound()], duration_s=600))
    assert list(res.trajectories.columns) == TRAJ_COLUMNS
    assert list(res.conflicts.columns) == CONFLICT_COLUMNS
    df = res.trajectories
    assert df.altitude.iloc[0] == pytest.approx(35000, abs=50)
    assert 400 < df.groundspeed.iloc[0] < 500
    assert df.timestamp.diff().dropna().dt.total_seconds().eq(5).all()
    assert str(df.timestamp.dt.tz) == "UTC"
    assert df.timestamp.iloc[0] == pd.Timestamp(T0) and df.timestamp.iloc[-1] == pd.Timestamp(T0) + pd.Timedelta(600, "s")
    assert df.track.iloc[-1] == pytest.approx(90, abs=2)
    assert df.vertical_rate.abs().max() < 1
    assert (df.typecode == "A320").all() and (df.flight_id == df.callsign).all()
    assert (df.block_id == "s").all()
    assert df.latitude.iloc[0] == pytest.approx(50.0) and df.longitude.iloc[0] == pytest.approx(4.0)


def test_sample_interval_coarser_than_step():
    plan = make_plan([eastbound()], duration_s=120, sample_s=30)
    df = simulate(plan).trajectories
    assert df.timestamp.diff().dropna().dt.total_seconds().eq(30).all() and len(df) == 5


def test_icao24_by_first_appearance_and_block_ids():
    plan = make_plan([eastbound("LAT001", 30.0, block_id="x"), eastbound("ERL001", 0.0, 4.2, "y")], 60)
    df = simulate(plan).trajectories
    first = df.drop_duplicates("callsign").set_index("callsign")
    assert first.icao24.to_dict() == {"ERL001": "c50000", "LAT001": "c50001"}
    assert first.block_id.to_dict() == {"ERL001": "y", "LAT001": "x"}


def test_timed_creation_and_deletion():
    f = eastbound(t_entry=60.0)
    f.route[1] = RoutePoint(50.0, 4.3)  # short route: planned end well inside the run
    plan = make_plan([f], duration_s=900)
    (t_del,) = [t for t, c in to_commands(plan) if c.startswith("DEL")]
    assert t_del < 900
    secs = (simulate(plan).trajectories.timestamp - pd.Timestamp(T0)).dt.total_seconds()
    assert secs.min() == 60
    assert secs.max() < t_del and secs.max() >= t_del - 5


def test_aircraft_follows_route():
    p0 = (50.0, 4.0)
    p1 = destination(*p0, 90, 30)
    p2 = destination(*p1, 60, 30)  # 30 degree turn at p1
    route = [RoutePoint(*p0, fl=350, mach=0.78), RoutePoint(*p1), RoutePoint(*p2)]
    df = simulate(make_plan([Flight("RTE001", "A320", 0.0, route, "r")], duration_s=600)).trajectories

    def closest(p):
        return min(distance_nm(*p, la, lo) for la, lo in zip(df.latitude, df.longitude))

    assert closest(p1) < 2
    assert closest(p2) < 2


def test_level_change_along_route():
    route = [RoutePoint(50.0, 4.0, fl=350, mach=0.78), RoutePoint(50.0, 4.5, fl=310), RoutePoint(50.0, 6.0)]
    df = simulate(make_plan([Flight("DSC001", "A320", 0.0, route, "d")], duration_s=600)).trajectories
    assert df.vertical_rate.min() < -500
    assert df.altitude.iloc[-1] == pytest.approx(31000, abs=100)


def test_head_on_pair_reports_conflict_then_los():
    res = simulate(make_plan(head_on_pair(40), duration_s=300))
    c = res.conflicts
    assert set(c.kind) == {"conflict", "los"}
    assert (c.callsign_a < c.callsign_b).all()
    assert set(zip(c.callsign_a, c.callsign_b)) == {("HDA001", "HDB001")}
    assert c[c.kind == "conflict"].timestamp.min() < c[c.kind == "los"].timestamp.min()
    assert str(c.timestamp.dt.tz) == "UTC"


def test_resolution_avoids_los_in_head_on():
    res = simulate(make_plan(head_on_pair(60), duration_s=400, resolution=True))
    assert (res.conflicts.kind == "conflict").any()
    assert not (res.conflicts.kind == "los").any()


def test_rejected_command_raises_simerror():
    with pytest.raises(SimError) as e:
        run_scn("00:00:00.00>CRE A1 A320 50 4 90 FL350 280\n", duration_s=10, start_time=T0)
    assert "airspeed" in e.value.message and "CRE A1" in e.value.command


def test_later_rejected_command_raises_simerror():
    scn = "00:00:00.00>CRE A1 A320 50 4 90 FL350 M0.78\n00:00:20.00>LNAV NOPE ON\n"
    with pytest.raises(SimError) as e:
        run_scn(scn, duration_s=60, start_time=T0)
    assert e.value.command == "LNAV NOPE ON"


def test_adapter_is_quiet(capfd):
    simulate(make_plan(head_on_pair(40), duration_s=60))
    with pytest.raises(SimError):
        run_scn("00:00:00.00>FOO\n", duration_s=10, start_time=T0)
    out, err = capfd.readouterr()
    assert out == "" and err == ""


def test_progress_reported_about_once_per_minute():
    seen = []
    simulate(make_plan([eastbound()], duration_s=300), progress=seen.append)
    assert seen == sorted(seen) and seen[-1] == 1.0
    assert 5 <= len(seen) <= 7


def test_same_seed_identical_trajectories():
    plan = make_plan(head_on_pair(40), duration_s=300, seed=3)
    a, b = simulate(plan), simulate(plan)
    pd.testing.assert_frame_equal(a.trajectories, b.trajectories)
    pd.testing.assert_frame_equal(a.conflicts, b.conflicts)


def test_empty_scenario_returns_empty_frames_with_columns():
    res = run_scn("", duration_s=10, start_time=T0)
    assert res.trajectories.empty and list(res.trajectories.columns) == TRAJ_COLUMNS
    assert res.conflicts.empty and list(res.conflicts.columns) == CONFLICT_COLUMNS


def test_block_id_empty_without_block_of():
    res = run_scn("00:00:00.00>CRE A1 A320 50 4 90 FL350 M0.78\n", duration_s=10, start_time=T0)
    assert (res.trajectories.block_id == "").all() and len(res.trajectories) == 3


def test_invalid_scenario_line_raises_simerror():
    with pytest.raises(SimError) as e:
        run_scn("00:00:00.00 CRE A1 A320 50 4 90 FL350 M0.78\n", duration_s=10, start_time=T0)
    assert e.value.command == "00:00:00.00 CRE A1 A320 50 4 90 FL350 M0.78"


def test_progress_callback_output_is_visible(capfd):
    import sys

    def show(frac):
        print(f"progress {frac:.2f}")
        print(f"err {frac:.2f}", file=sys.stderr)

    simulate(make_plan([eastbound()], duration_s=120), progress=show)
    out, err = capfd.readouterr()
    assert out.splitlines() == ["progress 0.00", "progress 0.50", "progress 1.00"]
    assert err.splitlines() == ["err 0.00", "err 0.50", "err 1.00"]
    assert "MINISKY" not in out + err


def test_nan_state_from_minisky_raises(monkeypatch):
    """The arccos warning minisky emits is silenced, so a NaN position must not pass silently."""
    import numpy as np

    from csgen import sim

    original = sim._sample

    def corrupt(simt, traffic, traj, conflicts):
        original(simt, traffic, traj, conflicts)
        if simt >= 60 and traj["lat"]:
            traj["lat"][-1] = np.full_like(traj["lat"][-1], np.nan)

    monkeypatch.setattr(sim, "_sample", corrupt)
    with pytest.raises(SimError, match="STR001"):
        simulate(make_plan([eastbound()], duration_s=120))


def test_tailwind_raises_groundspeed_by_the_wind_speed():
    """Locks in the WIND command `scenario` writes: 80 kt from the west adds ~80 kt eastbound."""
    calm = simulate(make_plan([eastbound()], duration_s=300)).trajectories
    windy = simulate(make_plan([eastbound()], duration_s=300, wind=Wind(270, 80))).trajectories
    gain = windy.groundspeed.iloc[6:].median() - calm.groundspeed.iloc[6:].median()
    assert gain == pytest.approx(80, abs=3)


def test_conflict_pairs_recorded_in_sorted_order():
    """minisky keeps its pairs in sets, whose iteration order depends on the process's hash seed."""
    from types import SimpleNamespace

    import numpy as np

    from csgen import sim

    cs = ["C", "A", "D", "B"]
    traffic = SimpleNamespace(
        ntraf=4, callsign=cs, typecode=["A320"] * 4,
        **{k: np.zeros(4) for k in ("lat", "lon", "alt", "gs", "trk", "vs")},
        cd=SimpleNamespace(confpairs_unique=[frozenset(p) for p in (("D", "C"), ("B", "A"), ("C", "A"))],
                           lospairs_unique=[frozenset(("D", "B")), frozenset(("B", "A"))]),
    )
    traj = {k: [] for k in ("t", "cs", "type", "lat", "lon", "alt", "gs", "trk", "vs")}
    conflicts = []
    sim._sample(0.0, traffic, traj, conflicts)
    assert conflicts == [(0.0, "A", "B", "conflict"), (0.0, "A", "C", "conflict"), (0.0, "C", "D", "conflict"),
                         (0.0, "A", "B", "los"), (0.0, "B", "D", "los")]


def test_exception_inside_minisky_is_a_simerror(monkeypatch):
    """A failure inside minisky (here a step raising, as its conflict detection does on NaN positions) is
    reported as a SimError naming the simulation time and the original exception."""
    from csgen import sim

    real = sim.MiniSky

    class Faulty:
        def __enter__(self):
            self.cm = real()
            rt = self.cm.__enter__()
            step = rt.simulation.step

            def failing_step():
                if rt.simulation.simt >= 60:
                    raise ValueError("data must be finite, check for nan or inf values")
                return step()

            rt.simulation.step = failing_step
            return rt

        def __exit__(self, *exc):
            return self.cm.__exit__(*exc)

    monkeypatch.setattr(sim, "MiniSky", Faulty)
    with pytest.raises(SimError) as e:
        simulate(make_plan([eastbound()], duration_s=120))
    assert e.value.simt == 60
    assert "ValueError: data must be finite" in str(e.value)
    assert "T+60" in str(e.value)
    assert str(e.value).count("\n") == 0


def _crossing_pair(fl_other: int):
    """Two aircraft crossing at a right angle over the centre at the same time, at FL350 and `fl_other`."""
    w, s = destination(*CENTER, 270, 30), destination(*CENTER, 180, 30)
    e, n = destination(*CENTER, 90, 30), destination(*CENTER, 0, 30)
    a = Flight("XA001", "A320", 0.0, [RoutePoint(*w, fl=350, mach=0.78), RoutePoint(*e)], "a")
    b = Flight("XB001", "A320", 0.0, [RoutePoint(*s, fl=fl_other, mach=0.78), RoutePoint(*n)], "b")
    return [a, b]


def test_aircraft_exactly_1000_ft_apart_are_not_a_loss_of_separation():
    """minisky's 1000 ft protected zone counts adjacent flight levels as inside it (floating point); the
    scenario's ZONEDH 999FT makes them separated, deterministically."""
    plan = make_plan(_crossing_pair(360), duration_s=420)
    assert (0.0, "ZONEDH 999FT") in to_commands(plan)
    res = simulate(plan)
    alt = res.trajectories.pivot(index="timestamp", columns="callsign", values="altitude").dropna()
    assert (alt["XB001"] - alt["XA001"]).round(3).eq(1000.0).all()  # exactly 1000 ft apart, all the way
    pos = res.trajectories.pivot(index="timestamp", columns="callsign", values=["latitude", "longitude"]).dropna()
    closest = min(distance_nm(r["latitude"]["XA001"], r["longitude"]["XA001"],
                              r["latitude"]["XB001"], r["longitude"]["XB001"]) for _, r in pos.iterrows())
    assert closest < 1.0  # they pass over each other
    assert len(res.conflicts) == 0


def test_aircraft_900_ft_apart_are_a_loss_of_separation():
    res = simulate(make_plan(_crossing_pair(359), duration_s=420))
    kinds = set(res.conflicts["kind"])
    assert kinds == {"conflict", "los"}
    los = res.conflicts[res.conflicts["kind"] == "los"]
    assert set(zip(los["callsign_a"], los["callsign_b"])) == {("XA001", "XB001")}


def test_without_the_reduced_zone_height_adjacent_levels_are_reported(monkeypatch):
    """The artefact this guards against: with minisky's default 1000 ft zone the same pair is reported (as a
    predicted conflict here; as a loss of separation too for other level pairs)."""
    from csgen import scenario

    monkeypatch.setattr(scenario, "PROTECTED_ZONE_HEIGHT", "ZONEDH 1000FT")
    res = simulate(make_plan(_crossing_pair(360), duration_s=420))
    assert len(res.conflicts) > 0

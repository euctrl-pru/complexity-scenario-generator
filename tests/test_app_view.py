import subprocess
import sys
import threading
import time
from datetime import timedelta

import pandas as pd
import pytest

from csgen import app_view
from csgen.config import list_presets, load_config, load_preset
from csgen.run import generate


def _at(run, minutes):
    return run.plan.options.start_time + timedelta(minutes=minutes)


def _band(run):
    return (run.plan.airspace.fl_min, run.plan.airspace.fl_max)


@pytest.fixture(scope="module")
def empty_run():
    return generate(load_config({"name": "empty", "duration_min": 5, "airspace": {}, "options": {}, "blocks": []}))


def test_paths_respect_time_and_level_filter(crossing_run):
    traj = crossing_run.trajectories
    points = app_view.track_points(traj)
    t_max = _at(crossing_run, 10)
    full = app_view.paths_frame(points, t_max, _band(crossing_run))
    flown = traj[traj["timestamp"] <= pd.Timestamp(t_max)]
    assert set(full["callsign"]) == set(flown["callsign"])
    assert full["callsign"].is_unique
    assert {"callsign", "block_id", "path"} <= set(full.columns)
    t0 = traj["timestamp"].min()
    for _, row in full.iterrows():
        own = flown[flown["callsign"] == row["callsign"]]
        span_s = (own["timestamp"].max() - own["timestamp"].min()).total_seconds()
        # one point per 30 s window: neither the full 5 s table nor coarser than that
        # (+1: an aircraft whose last sample is before t_max also keeps that sample)
        assert max(1, span_s // 30) <= len(row["path"]) <= (own["timestamp"].max() - t0).total_seconds() // 30 + 2
        lons = own["longitude"].to_numpy()
        assert all(lons.min() - 1e-9 <= lon <= lons.max() + 1e-9 for lon, _ in row["path"])
        assert row["block_id"] == "crossing"

    later = app_view.paths_frame(points, _at(crossing_run, 20), _band(crossing_run))
    assert later["path"].map(len).sum() > full["path"].map(len).sum()

    levels = traj["altitude"] / 100
    lo = int(levels.min()) - 50
    assert app_view.paths_frame(points, t_max, (lo, lo + 10)).empty


def test_track_points_thin_to_30s_and_keep_last_sample(crossing_run):
    traj = crossing_run.trajectories
    points = app_view.track_points(traj)
    assert list(points.columns) == app_view.TRACK_POINT_COLUMNS
    assert len(points) < len(traj) / 4  # 5 s samples thinned to about one per 30 s
    last = traj.sort_values("timestamp").drop_duplicates("callsign", keep="last").set_index("callsign")
    for cs, own in points.groupby("callsign"):
        windows = (own["timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds() // 30
        assert windows.iloc[:-1].is_unique  # one point per 30 s window, plus the last sample
        assert (own["timestamp"].diff().dt.total_seconds().dropna() <= 30).all()
        assert own["timestamp"].iloc[-1] == last.loc[cs, "timestamp"]
        assert own["longitude"].iloc[-1] == last.loc[cs, "longitude"]


def test_positions_one_row_per_airborne_aircraft(crossing_run):
    traj = crossing_run.trajectories
    t = _at(crossing_run, 10)
    pos = app_view.positions_frame(traj, t, _band(crossing_run))
    at_t = traj[traj["timestamp"] == pd.Timestamp(t)]
    assert len(at_t) > 0
    assert sorted(pos["callsign"]) == sorted(at_t["callsign"])
    assert {"longitude", "latitude", "block_id"} <= set(pos.columns)
    # between two samples: the latest earlier sample, still one row per aircraft
    between = app_view.positions_frame(traj, t + timedelta(seconds=2), _band(crossing_run))
    assert sorted(between["callsign"]) == sorted(at_t["callsign"])
    # long after the run: nobody is within two samples
    assert app_view.positions_frame(traj, _at(crossing_run, 60), _band(crossing_run)).empty


def test_hotspot_active_flag_follows_time(crossing_run):
    plan = crossing_run.plan
    h = plan.hotspots[0]
    band = _band(crossing_run)
    inside = app_view.hotspot_frame(plan, (h.t_start + h.t_end) / 2, band)
    assert list(inside["id"]) == [h.id] and inside["active"].tolist() == [True]
    assert inside["polygon"].iloc[0][0] == list(h.polygon.exterior.coords[0])
    assert not app_view.hotspot_frame(plan, h.t_end + 60, band)["active"].any()
    assert app_view.hotspot_frame(plan, h.t_start, (h.fl_max + 10, h.fl_max + 20)).empty

    table = app_view.hotspot_table(plan)
    assert list(table.columns) == ["id", "drivers", "FL band", "start", "end", "intensity", "aircraft"]
    assert table.iloc[0]["aircraft"] == len(h.callsigns)
    assert table.iloc[0]["FL band"] == f"FL{h.fl_min}–FL{h.fl_max}"
    start = plan.options.start_time + timedelta(seconds=h.t_start)
    assert table.iloc[0]["start"] == start.strftime("%H:%M")


def test_summary_counts_match_frames(crossing_run):
    s = app_view.summary(crossing_run)
    traj = crossing_run.trajectories
    assert s["aircraft"] == traj["callsign"].nunique() > 0
    assert s["peak_simultaneous"] == traj.groupby("timestamp")["callsign"].nunique().max()
    assert s["interactions"] == len(crossing_run.interactions) > 0
    c = crossing_run.conflicts
    assert s["conflicts"] == len(c[c["kind"] == "conflict"][["callsign_a", "callsign_b"]].drop_duplicates())
    assert s["los"] == len(c[c["kind"] == "los"][["callsign_a", "callsign_b"]].drop_duplicates())
    assert s["warnings"] == len(crossing_run.warnings)


def test_views_handle_empty_run(empty_run):
    t = _at(empty_run, 2)
    band = _band(empty_run)
    assert app_view.track_points(empty_run.trajectories).empty
    assert app_view.paths_frame(app_view.track_points(empty_run.trajectories), t, band).empty
    assert app_view.positions_frame(empty_run.trajectories, t, band).empty
    assert app_view.hotspot_frame(empty_run.plan, 60, band).empty
    assert app_view.hotspot_table(empty_run.plan).empty
    assert app_view.summary(empty_run) == dict.fromkeys(
        ["aircraft", "peak_simultaneous", "interactions", "conflicts", "los", "warnings"], 0
    )


@pytest.mark.parametrize("name", list_presets())
def test_config_yaml_round_trips(name):
    cfg = load_preset(name)
    assert load_config(app_view.config_yaml(cfg)) == cfg


def test_app_view_imports_neither_streamlit_nor_minisky():
    code = "import sys, csgen.app_view; print(sorted(m for m in ('streamlit', 'minisky', 'pydeck') if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_exclusive_serialises_callers_and_reports_waiting():
    lock = threading.Lock()
    spans, waited = [], []
    first_inside = threading.Event()

    def work(name):
        def fn():
            start = time.monotonic()
            first_inside.set()
            time.sleep(0.2)
            spans.append((name, start, time.monotonic()))
            return name
        return fn

    results = []
    a = threading.Thread(target=lambda: results.append(app_view.exclusive(lock, work("a"))))
    a.start()
    first_inside.wait(5)
    b = threading.Thread(target=lambda: results.append(
        app_view.exclusive(lock, work("b"), on_wait=lambda: waited.append("b"))))
    b.start()
    a.join(5)
    b.join(5)
    assert sorted(results) == ["a", "b"] and waited == ["b"]
    (_, s1, e1), (_, s2, e2) = sorted(spans, key=lambda s: s[1])
    assert e1 <= s2  # no overlap
    assert not lock.locked()


def test_exclusive_releases_the_lock_on_error():
    lock = threading.Lock()
    with pytest.raises(KeyError):
        app_view.exclusive(lock, lambda: {}["missing"])
    assert not lock.locked()

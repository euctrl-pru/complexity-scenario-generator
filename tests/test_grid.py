from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from csgen.geo import disc, to_latlon
from csgen.grid import GRID_KEYS, Grid, count_variability, grid_metrics, rasterise
from csgen.metrics import INTERACTION_COLUMNS
from csgen.model import Airspace, Flight, Hotspot, RoutePoint

CENTER = (50.0, 5.0)
START = datetime(2026, 1, 1, tzinfo=timezone.utc)
METRIC_COLUMNS = GRID_KEYS + [
    "count", "n_interactions", "n_horizontal", "n_vertical", "n_speed", "n_conflict", "n_los",
    "track_dispersion", "speed_dispersion", "share_turning", "share_vertical",
    "route_deviation_nm",
]


def make_grid(**kw):
    asp = Airspace.rectangle(CENTER, 200, 200, 245, 410)
    return Grid(asp, kw.pop("duration_s", 7200), START, **kw)


def pos(x, y):
    return to_latlon(CENTER, x, y)


def traj_rows(rows):
    """rows: (callsign, x_nm, y_nm, fl, t_s, gs, track, vr)"""
    recs = []
    for cs, x, y, fl, t, gs, trk, vr in rows:
        lat, lon = pos(x, y)
        recs.append(dict(timestamp=START + timedelta(seconds=t), callsign=cs, latitude=lat,
                         longitude=lon, altitude=fl * 100.0, groundspeed=gs, track=trk,
                         vertical_rate=vr))
    return pd.DataFrame(recs)


def inter_rows(rows):
    """rows: (a, b, x, y, fl, t_s, flags dict)"""
    recs = []
    for a, b, x, y, fl, t, flags in rows:
        lat, lon = pos(x, y)
        rec = dict(timestamp=START + timedelta(seconds=t), callsign_a=a, callsign_b=b,
                   latitude=lat, longitude=lon, altitude=fl * 100.0, h_sep_nm=5.0, v_sep_ft=0.0,
                   closure_kt=0.0, track_diff=0.0, horizontal=False, vertical=False,
                   speed=False, conflict=False, los=False)
        rec.update(flags)
        recs.append(rec)
    return pd.DataFrame(recs, columns=INTERACTION_COLUMNS)


def hotspot(hid, poly, fl_min, fl_max, t0, t1, drivers=("density",), intensity=0.5):
    return Hotspot(hid, "b", list(drivers), poly, fl_min, fl_max, t0, t1, intensity, {}, [])


def test_shape_for_default_airspace():
    assert make_grid().shape == (10, 10, 9, 24)


def test_index_of_centre_and_out_of_range():
    g = make_grid()
    lat, lon = pos(0, 0)
    lat2, lon2 = pos(150, 0)
    ix, iy, iz, it, inside = g.index(
        np.array([lat, lat2]), np.array([lon, lon2]), np.array([35000.0, 35000.0]),
        pd.Series([START, START]))
    assert (ix[0], iy[0], iz[0], it[0], inside[0]) == (5, 5, 5, 0, True)
    assert not inside[1]
    assert inside.dtype == bool


def test_index_upper_edge_belongs_to_last_cell():
    g = make_grid()
    lat, lon = pos(100, 100)
    ix, iy, iz, it, inside = g.index(
        np.array([lat]), np.array([lon]), np.array([41000.0]),
        pd.Series([START + timedelta(seconds=7200)]))
    assert (ix[0], iy[0], iz[0], it[0], inside[0]) == (9, 9, 8, 23, True)


def test_cell_polygon_is_lonlat_cell():
    g = make_grid()
    poly = g.cell_polygon(5, 5)
    lat, lon = pos(10, 10)
    from shapely.geometry import Point
    assert poly.contains(Point(lon, lat))
    assert not poly.contains(Point(pos(30, 10)[1], pos(30, 10)[0]))


def test_count_is_distinct_aircraft():
    rows = [(cs, 5, 5, 350, t, 400, 90, 0) for cs in ("A", "B") for t in (0, 5, 10)]
    rows.append(("C", 5, 5, 350, 400, 400, 90, 0))  # next time bin
    gm = grid_metrics(traj_rows(rows), inter_rows([]), make_grid())
    assert list(gm.columns) == METRIC_COLUMNS
    by_bin = gm.set_index("it")["count"]
    assert by_bin[0] == 2 and by_bin[1] == 1
    assert gm["count"].dtype.kind == "i"


def test_interactions_binned_by_midpoint_and_class():
    traj = traj_rows([("A", 5, 5, 350, 0, 400, 90, 0)])
    inter = inter_rows([
        ("A", "B", 5, 5, 350, 0, dict(horizontal=True, conflict=True)),
        ("A", "B", 6, 6, 350, 30, dict(horizontal=True)),       # same pair, same cell/bin
        ("A", "C", 5, 5, 350, 60, dict(vertical=True, los=True)),
        ("D", "E", 65, 5, 350, 0, dict(speed=True)),             # other cell, no trajectory
    ])
    gm = grid_metrics(traj, inter, make_grid()).set_index(["ix", "iy"])
    r = gm.loc[(5, 5)]
    assert (r.n_interactions, r.n_horizontal, r.n_vertical, r.n_speed) == (2, 1, 1, 0)
    assert (r.n_conflict, r.n_los) == (1, 1)
    r2 = gm.loc[(8, 5)]
    assert (r2["count"], r2.n_interactions, r2.n_speed) == (0, 1, 1)


def test_track_dispersion_parallel_vs_random():
    par = grid_metrics(traj_rows([(f"P{i}", 5, 5, 350, 0, 400, 90, 0) for i in range(4)]),
                       inter_rows([]), make_grid())
    rnd = grid_metrics(
        traj_rows([(f"R{i}", 5, 5, 350, 0, 400, trk, 0) for i, trk in enumerate((0, 90, 180, 270))]),
        inter_rows([]), make_grid())
    assert par["track_dispersion"].iloc[0] < 0.05
    assert rnd["track_dispersion"].iloc[0] > 0.9


def test_speed_dispersion_is_std_of_aircraft_means():
    rows = [("A", 5, 5, 350, 0, 400, 90, 0), ("A", 5, 5, 350, 5, 400, 90, 0),
            ("B", 5, 5, 350, 0, 500, 90, 0)]
    gm = grid_metrics(traj_rows(rows), inter_rows([]), make_grid())
    assert gm["speed_dispersion"].iloc[0] == pytest.approx(50.0)


def test_share_turning_and_share_vertical():
    rows = [
        ("T", 5, 5, 350, 0, 400, 90, 0), ("T", 6, 5, 350, 10, 400, 130, 0),    # turns 40 deg
        ("S", 5, 5, 350, 0, 400, 355, 0), ("S", 6, 5, 350, 10, 400, 5, 0),     # wraps, 10 deg: no
        ("C", 5, 5, 350, 0, 400, 90, 0), ("C", 6, 5, 350, 10, 400, 90, 1200),  # climbs
        ("L", 5, 5, 350, 0, 400, 90, 0),
    ]
    gm = grid_metrics(traj_rows(rows), inter_rows([]), make_grid())
    assert gm["share_turning"].iloc[0] == pytest.approx(0.25)
    assert gm["share_vertical"].iloc[0] == pytest.approx(0.25)


def _flight(cs, pts):
    return Flight(cs, "A320", 0.0, [RoutePoint(*pos(x, y), fl=350, mach=0.78) for x, y in pts], "b")


def test_route_deviation_zero_on_route_and_positive_off_route():
    planned = [_flight("A", [(-50, 5), (50, 5)]), _flight("B", [(-50, 5), (50, 5)])]
    rows = [("A", 0, 5, 350, 0, 400, 90, 0), ("B", 0, 15, 350, 0, 400, 90, 0)]
    traj = traj_rows(rows)
    gm = grid_metrics(traj, inter_rows([]), make_grid(), planned=planned)
    assert gm["route_deviation_nm"].iloc[0] == pytest.approx(5.0, abs=0.05)  # mean of 0 and 10
    one = grid_metrics(traj.iloc[:1], inter_rows([]), make_grid(), planned=planned)
    assert one["route_deviation_nm"].iloc[0] == pytest.approx(0.0, abs=0.01)
    # aircraft without a planned flight are ignored in the cell mean
    part = grid_metrics(traj, inter_rows([]), make_grid(), planned=planned[:1])
    assert part["route_deviation_nm"].iloc[0] == pytest.approx(0.0, abs=0.01)
    assert grid_metrics(traj, inter_rows([]), make_grid())["route_deviation_nm"].isna().all()


def test_rasterise_disc_hotspot():
    g = make_grid()
    hs = hotspot("h1", disc(*CENTER, 15), 340, 360, 600, 1500, drivers=("density", "merge"),
                 intensity=0.7)
    r = rasterise([hs], g)
    assert list(r.columns) == GRID_KEYS + ["hotspot_id", "drivers", "intensity"]
    assert set(r["iz"]) == {4, 5}
    assert set(r["it"]) == {2, 3, 4}
    cells = set(zip(r["ix"], r["iy"]))
    assert (5, 5) in cells
    xs, ys = {c[0] for c in cells}, {c[1] for c in cells}
    assert len(cells) == len(xs) * len(ys)
    assert xs == set(range(min(xs), max(xs) + 1)) and ys == set(range(min(ys), max(ys) + 1))
    assert (r["drivers"] == "density+merge").all() and (r["intensity"] == 0.7).all()
    assert len(r) == len(cells) * 2 * 3
    assert r["ix"].dtype.kind == "i"


def test_rasterise_degenerate_ranges_cover_containing_cell():
    g = make_grid()
    r = rasterise([hotspot("h", disc(*CENTER, 5), 350, 350, 600, 600)], g)
    assert set(r["iz"]) == {5} and set(r["it"]) == {2}


def test_rasterise_overlapping_hotspots_gives_one_row_each():
    g = make_grid()
    r = rasterise([hotspot("a", disc(*CENTER, 5), 340, 360, 0, 600),
                   hotspot("b", disc(*CENTER, 5), 340, 360, 0, 600)], g)
    sub = r[(r.ix == 5) & (r.iy == 5) & (r.iz == 5) & (r.it == 0)]
    assert sorted(sub["hotspot_id"]) == ["a", "b"]


def test_count_variability_higher_for_bursty_counts():
    rows = []
    for it in range(4):
        rows.append(dict(ix=0, iy=0, iz=0, it=it, count=5))
    rows.append(dict(ix=1, iy=0, iz=0, it=0, count=20))
    cv = count_variability(pd.DataFrame(rows)).set_index(["ix", "iy", "iz"])["count_cv"]
    assert cv[(0, 0, 0)] == pytest.approx(0.0)
    assert cv[(1, 0, 0)] == pytest.approx(np.sqrt(3))  # [20, 0, 0, 0]


def test_count_variability_counts_trailing_empty_bins_when_n_bins_is_given():
    rows = [dict(ix=0, iy=0, iz=0, it=it, count=5) for it in range(4)]
    gm = pd.DataFrame(rows)
    assert count_variability(gm)["count_cv"].iloc[0] == pytest.approx(0.0)  # bins 0..3 from the data
    cv = count_variability(gm, n_bins=8)["count_cv"].iloc[0]  # [5, 5, 5, 5, 0, 0, 0, 0]
    assert cv == pytest.approx(1.0)


def test_cell_larger_than_airspace_gives_single_cell():
    g = make_grid(cell_nm=500)
    assert g.shape[:2] == (1, 1)
    r = rasterise([hotspot("h", disc(*CENTER, 15), 340, 360, 0, 600)], g)
    assert set(r["ix"]) == {0} and set(r["iy"]) == {0}


def test_time_bin_longer_than_run_gives_single_bin():
    g = make_grid(time_bin_s=1e6)
    assert g.shape[3] == 1


def test_hotspot_partly_outside_grid_is_clipped():
    g = make_grid()
    lat, lon = pos(100, 100)
    r = rasterise([hotspot("h", disc(lat, lon, 30), 400, 500, 7000, 9000)], g)
    assert len(r) > 0
    for k, n in zip(GRID_KEYS, g.shape):
        assert r[k].min() >= 0 and r[k].max() < n


def test_hotspot_fully_outside_gives_no_rows():
    r = rasterise([hotspot("h", disc(*CENTER, 5), 340, 360, 8000, 9000)], make_grid())
    assert len(r) == 0


def test_empty_inputs_return_empty_frames_with_columns():
    g = make_grid()
    empty_traj = traj_rows([("A", 0, 0, 350, 0, 400, 90, 0)]).iloc[:0]
    gm = grid_metrics(empty_traj, inter_rows([]), g)
    assert len(gm) == 0 and list(gm.columns) == METRIC_COLUMNS
    assert all(gm[c].dtype.kind == "i" for c in GRID_KEYS + ["count", "n_los"])
    r = rasterise([], g)
    assert len(r) == 0 and list(r.columns) == GRID_KEYS + ["hotspot_id", "drivers", "intensity"]
    cv = count_variability(gm)
    assert len(cv) == 0 and list(cv.columns) == ["ix", "iy", "iz", "count_cv"]

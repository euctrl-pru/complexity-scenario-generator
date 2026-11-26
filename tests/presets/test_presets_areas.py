"""Acceptance tests for the blocked-area, wind and boundary presets. "Outside" counts only interactions
inside the airspace, as in test_presets_flows."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest
from shapely import contains_xy

from csgen import geo, timing
from csgen.config import load_preset, with_overrides
from csgen.grid import GRID_KEYS, Grid, grid_metrics, rasterise
from csgen.run import generate

from .conftest import _seconds, inside, run_preset
from .test_presets_flows import _outside_in_airspace

LOW, HIGH = 0.1, 0.9

PRESETS = {
    "avoidance": "route_deviation_nm",
    "sudden_closure": "share_turning",
    "narrow_corridor": "n_interactions",
    "wind": "groundspeed_difference",
    "boundary_interactions": "n_horizontal",
}
# sudden_closure warns, by design, about the flights already inside the area when it closes
WARNS_BY_DESIGN = {"sudden_closure": "planned inside the area (or at its edge) when it becomes active keep their route"}


@pytest.mark.parametrize("name", PRESETS)
def test_preset_declares_its_evidence_and_main_driver(name):
    cfg = load_preset(name)
    assert cfg.evidence == PRESETS[name]
    assert cfg.intensity is not None
    mains = [b.main for b in cfg.blocks] + [a.main for a in cfg.blocked_areas]
    mains.append(cfg.options.wind is not None and cfg.options.wind.main)
    assert any(mains)


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_preset_runs_without_warnings(name, intensity):
    run = run_preset(name, intensity=intensity)
    assert run.plan.hotspots
    expected = WARNS_BY_DESIGN.get(name)
    assert [w for w in run.warnings if expected is None or expected not in w] == []


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_no_loss_of_separation_outside_hotspots(name, intensity):
    out = _outside_in_airspace(run_preset(name, intensity=intensity))
    assert out["los"].sum() == 0, out[out["los"]].head(10).to_string()


def _grid(run) -> Grid:
    return Grid(run.plan.airspace, run.plan.duration_s, run.plan.options.start_time)


def _samples_inside_area(run, area) -> pd.DataFrame:
    traj = run.trajectories
    fl = traj["altitude"].to_numpy() / 100.0
    sel = (fl >= area.fl_min) & (fl <= area.fl_max)
    sel &= contains_xy(area.polygon, traj["longitude"].to_numpy(), traj["latitude"].to_numpy())
    return traj[sel]


def _cells(run, hotspot, t_range=None) -> pd.DataFrame:
    """Grid metrics of the cells and bins the hotspot covers (optionally only bins starting in t_range)."""
    grid = _grid(run)
    region = rasterise([hotspot], grid)[GRID_KEYS].drop_duplicates()
    gm = grid_metrics(run.trajectories, run.interactions, grid, run.plan.flights)
    cells = region.merge(gm, on=GRID_KEYS)
    if t_range is not None:
        t = cells["it"] * grid.time_bin_s
        cells = cells[(t >= t_range[0]) & (t < t_range[1])]
    return cells


def _hotspot(run, hid):
    return next(h for h in run.plan.hotspots if h.id == hid)


# --- avoidance ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_avoidance_no_aircraft_inside_the_area_and_detours_in_the_ring(intensity):
    run = run_preset("avoidance", intensity=intensity)
    (area,) = run.plan.blocked_areas
    assert _samples_inside_area(run, area).empty
    cells = _cells(run, _hotspot(run, area.id))
    assert cells["route_deviation_nm"].mean() > 3


def test_avoidance_area_grows_with_intensity():
    low = run_preset("avoidance", intensity=LOW).plan.blocked_areas[0].polygon.area
    high = run_preset("avoidance", intensity=HIGH).plan.blocked_areas[0].polygon.area
    assert high > 4 * low


# --- sudden closure -------------------------------------------------------------------------------------

@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_sudden_closure_empties_the_area_and_turns_traffic_in_the_ring(intensity):
    run = run_preset("sudden_closure", intensity=intensity)
    (area,) = run.plan.blocked_areas
    assert area.t_start == 20 * 60
    t = _seconds(run, _samples_inside_area(run, area))
    assert (t < 20 * 60).any()
    assert not (t > 25 * 60).any()
    ring = _hotspot(run, area.id)
    assert (ring.t_start, ring.t_end) == (20 * 60, 40 * 60)  # closed until the end of the 40 min run
    settle = ring.params["settle_until"]
    assert settle == 40 * 60

    def turning(cells):
        return float((cells["share_turning"] * cells["count"]).sum() / cells["count"].sum())

    before = turning(_cells(run, replace(ring, t_start=0, t_end=20 * 60), (0, 20 * 60)))
    during = turning(_cells(run, ring, (20 * 60, settle)))
    assert during > before, (before, during)


def test_sudden_closure_en_route_flights_divert_at_closure_time():
    run = run_preset("sudden_closure", intensity=HIGH)
    en_route = [f for f in run.plan.flights if f.planned_route is not None and 0 < f.t_entry < 20 * 60]
    assert en_route  # entered before the closure, rerouted from their position at minute 20
    for f in en_route:
        planned = replace(f, route=f.planned_route)
        lat, lon, _ = timing.position_at(planned, 20 * 60)
        assert min(geo.distance_nm(p.lat, p.lon, lat, lon) for p in f.route) < 0.5
        for t in (f.t_entry, (f.t_entry + 20 * 60) / 2):  # same plan up to the closure
            a, b = timing.position_at(planned, t), timing.position_at(f, t)
            assert geo.distance_nm(a[0], a[1], b[0], b[1]) < 0.1


# --- narrow corridor ------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _corridor_without_areas(intensity: float):
    cfg = with_overrides(load_preset("narrow_corridor"), seed=1, intensity=intensity, duration_min=40)
    cfg.blocked_areas = []
    return generate(cfg)


def _interactions_in(run, hotspot) -> pd.DataFrame:
    df = run.interactions
    fl = df["altitude"].to_numpy() / 100.0
    t = _seconds(run, df)
    sel = contains_xy(hotspot.polygon, df["longitude"].to_numpy(), df["latitude"].to_numpy())
    sel &= (fl >= hotspot.fl_min) & (fl <= hotspot.fl_max) & (t >= hotspot.t_start) & (t <= hotspot.t_end)
    return df[sel]


def test_narrow_corridor_reroutes_all_four_arms_through_the_gap():
    run = run_preset("narrow_corridor", intensity=HIGH)
    assert len(run.plan.blocked_areas) == 2
    crossing = [f for f in run.plan.flights if f.block_id == "crossing"]
    assert crossing and all(f.planned_route is not None for f in crossing)
    for area in run.plan.blocked_areas:
        assert _samples_inside_area(run, area).empty


@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_narrow_corridor_has_more_interactions_than_the_open_crossing(intensity):
    squeezed = run_preset("narrow_corridor", intensity=intensity)
    open_ = _corridor_without_areas(intensity)
    hotspot = _hotspot(open_, "crossing")
    assert len(_interactions_in(squeezed, hotspot)) > len(_interactions_in(open_, hotspot))


# --- wind -----------------------------------------------------------------------------------------------

def _groundspeed_difference(run) -> float:
    """Mean groundspeed of the crossing's first stream minus its second, over the airspace samples."""
    track = {f.callsign: round(geo.bearing_deg(f.route[0].lat, f.route[0].lon, f.route[1].lat, f.route[1].lon), -1)
             for f in run.plan.flights}
    traj = run.trajectories
    traj = traj[contains_xy(run.plan.airspace.polygon, traj["longitude"].to_numpy(), traj["latitude"].to_numpy())]
    gs = traj.groupby(traj["callsign"].map(track))["groundspeed"].mean()
    assert len(gs) == 2, gs
    return float(abs(gs.iloc[0] - gs.iloc[1]))


def test_wind_groundspeed_difference_rises_with_intensity():
    low = _groundspeed_difference(run_preset("wind", intensity=LOW))
    high = _groundspeed_difference(run_preset("wind", intensity=HIGH))
    assert high > low + 60, (low, high)


@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_wind_crossing_still_meets_inside_its_hotspot(intensity):
    run = run_preset("wind", intensity=intensity)
    assert inside(run, "crossing")["horizontal"].sum() > 0
    assert run.warnings == []
    wind = _hotspot(run, "wind")
    assert wind.drivers == ["wind"] and wind.polygon.equals(run.plan.airspace.polygon)


@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_wind_no_loss_of_separation_outside_the_crossing(intensity):
    """The wind label covers everything; the crossing's own label must still hold every loss."""
    run = run_preset("wind", intensity=intensity)
    los = run.interactions[run.interactions["los"]]
    los = los[contains_xy(run.plan.airspace.polygon, los["longitude"].to_numpy(), los["latitude"].to_numpy())]
    assert len(los) and len(los) == len(inside(run, "crossing").query("los"))


# --- boundary interactions ------------------------------------------------------------------------------

def test_boundary_hotspot_is_clipped_to_the_airspace():
    run = run_preset("boundary_interactions", intensity=HIGH)
    h = _hotspot(run, "crossing")
    assert run.plan.airspace.polygon.buffer(1e-9).contains(h.polygon)


@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_boundary_interactions_reach_the_easternmost_column(intensity):
    run = run_preset("boundary_interactions", intensity=intensity)
    grid = _grid(run)
    df = run.interactions
    ix, _, _, _, ok = grid.index(df["latitude"], df["longitude"], df["altitude"], df["timestamp"])
    east = ok & (ix == grid.shape[0] - 1)
    assert df.loc[east, "horizontal"].sum() > 0


def test_boundary_evidence_rises_with_intensity():
    low = inside(run_preset("boundary_interactions", intensity=LOW), "crossing")["horizontal"].sum()
    high = inside(run_preset("boundary_interactions", intensity=HIGH), "crossing")["horizontal"].sum()
    assert high > low


@pytest.mark.parametrize("name", ["avoidance", "sudden_closure", "narrow_corridor"])
@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_detour_arcs_lie_inside_their_area_labels(name, intensity):
    from test_reroute import detour_arcs_inside_labels

    plan = run_preset(name, intensity=intensity).plan
    assert detour_arcs_inside_labels(plan) > 0

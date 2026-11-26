"""Acceptance tests for the disordered, holding_stack and non_nominal_event presets. "Outside" counts only
interactions inside the airspace, as in test_presets_flows."""

import numpy as np
import pandas as pd
import pytest
import shapely

from csgen import geo
from csgen.config import load_preset
from csgen.grid import GRID_KEYS, Grid, grid_metrics, rasterise

from .conftest import _seconds, inside, run_preset
from .test_presets_flows import _outside_in_airspace

LOW, MID, HIGH = 0.1, 0.5, 0.9

PRESETS = {"disordered": "track_dispersion", "holding_stack": "share_turning", "non_nominal_event": "n_vertical"}


def _hotspot_cells(run, hotspot_ids=None, **grid_kw) -> pd.DataFrame:
    """Grid metrics of the non-empty cells and time bins the run's hotspots (or the given ones) cover."""
    grid = Grid(run.plan.airspace, run.plan.duration_s, run.plan.options.start_time, **grid_kw)
    gm = grid_metrics(run.trajectories, run.interactions, grid, run.plan.flights)
    hotspots = [h for h in run.plan.hotspots if hotspot_ids is None or h.id in hotspot_ids]
    cells = rasterise(hotspots, grid)[GRID_KEYS].drop_duplicates()
    return cells.merge(gm, on=GRID_KEYS)


def _peak_aircraft(run) -> int:
    return int(run.trajectories.groupby("timestamp")["callsign"].nunique().max())


@pytest.mark.parametrize("name", PRESETS)
def test_preset_declares_its_evidence_and_main_block(name):
    cfg = load_preset(name)
    assert cfg.evidence == PRESETS[name]
    assert cfg.intensity is not None
    assert any(b.main for b in cfg.blocks)


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_preset_runs_without_warnings(name, intensity):
    run = run_preset(name, intensity=intensity)
    assert run.plan.hotspots
    assert run.warnings == []


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_no_loss_of_separation_outside_hotspots(name, intensity):
    out = _outside_in_airspace(run_preset(name, intensity=intensity))
    assert out["los"].sum() == 0, out[out["los"]].head(10).to_string()


# --- disordered ---------------------------------------------------------------------------------------

# Track dispersion is a circular variance over a cell's samples, so it needs several aircraft per cell:
# a coarse grid (100 NM cells, one level band, 5 min bins), cells with at least two aircraft.
COARSE = {"cell_nm": 100, "fl_band": 200, "time_bin_s": 300}


def _mean_dispersion(run) -> float:
    cells = _hotspot_cells(run, **COARSE)
    return float(cells.loc[cells["count"] >= 2, "track_dispersion"].mean())


def test_disordered_matches_dense_ordered_peak_count():
    disordered, dense = _peak_aircraft(run_preset("disordered", intensity=MID)), _peak_aircraft(
        run_preset("dense_ordered", intensity=MID))
    assert disordered == pytest.approx(dense, rel=0.2)


def test_disordered_track_dispersion_is_high_and_well_above_dense_ordered():
    disordered = _mean_dispersion(run_preset("disordered", intensity=MID))
    dense = _mean_dispersion(run_preset("dense_ordered", intensity=MID))
    assert disordered > 0.5
    assert disordered > dense + 0.4


def test_disordered_pair_interactions_rise_with_intensity():
    low = inside(run_preset("disordered", intensity=LOW), "disorder")["horizontal"].sum()
    high = inside(run_preset("disordered", intensity=HIGH), "disorder")["horizontal"].sum()
    assert high > low > 0


# --- holding_stack ------------------------------------------------------------------------------------

def _stack_cells(run) -> pd.DataFrame:
    """Hotspot cells in the level bands of the stack itself (the band also covers the passing stream)."""
    (h,) = run.plan.hotspots
    grid = Grid(run.plan.airspace, run.plan.duration_s, run.plan.options.start_time)
    bands = {(fl - run.plan.airspace.fl_min) // grid.fl_band for fl in h.params["fls"]}
    cells = _hotspot_cells(run)
    return cells[cells["iz"].isin(bands)]


def _holders(run):
    return [f for f in run.plan.flights if any(p.turn_radius_nm for p in f.route)]


@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_holding_stack_traffic_at_the_stack_levels_is_mostly_turning(intensity):
    cells = _stack_cells(run_preset("holding_stack", intensity=intensity))
    share = float((cells["share_turning"] * cells["count"]).sum() / cells["count"].sum())
    assert share > 0.5


@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_holding_stack_passing_interactions_with_the_stack_are_labelled(intensity):
    run = run_preset("holding_stack", intensity=intensity)
    (h,) = run.plan.hotspots
    holders = {f.callsign for f in _holders(run)}
    passing = {f.callsign for f in run.plan.flights} - holders

    def mixed(df):
        a, b = df["callsign_a"], df["callsign_b"]
        return df[(a.isin(holders) & b.isin(passing)) | (a.isin(passing) & b.isin(holders))]

    inter = run.interactions
    t = _seconds(run, inter)
    in_disc_and_window = shapely.contains_xy(h.polygon, inter["longitude"], inter["latitude"]) & (
        t >= h.t_start) & (t <= h.t_end)
    candidates = mixed(inter[in_disc_and_window])
    assert len(candidates) > 0
    assert len(mixed(inside(run, "hold"))) == len(candidates)  # none falls outside the level band


@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_holding_stack_aircraft_stay_inside_the_disc_while_holding(intensity):
    run = run_preset("holding_stack", intensity=intensity)
    (h,) = run.plan.hotspots
    at = h.params["at"]
    holders = _holders(run)
    assert len(holders) == h.params["n"] > 0
    traj = run.trajectories
    t = _seconds(run, traj)
    xy = np.array([geo.to_local(run.plan.airspace.center, lat, lon)
                   for lat, lon in zip(traj["latitude"], traj["longitude"])])
    dist = np.hypot(xy[:, 0] - at[0], xy[:, 1] - at[1])
    in_disc = shapely.contains_xy(h.polygon, traj["longitude"], traj["latitude"])
    for f in holders:
        mine = (traj["callsign"] == f.callsign).to_numpy()
        passes = t[mine & (dist < 2)]  # samples near the fix: arrival, each lap, departure
        assert passes.max() - passes.min() > 0.8 * h.params["laps"] * h.params["lap_s"]
        holding = mine & (t >= passes.min()) & (t <= passes.max())
        assert dist[holding].max() < 15
        assert in_disc[holding].all()


def test_holding_stack_has_more_interactions_with_a_taller_stack():
    low = len(inside(run_preset("holding_stack", intensity=LOW), "hold"))
    high = len(inside(run_preset("holding_stack", intensity=HIGH), "hold"))
    assert high > low > 0


# --- non_nominal_event --------------------------------------------------------------------------------

@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_non_nominal_event_descent_interacts_vertically_inside_its_hotspot_and_not_before(intensity):
    run = run_preset("non_nominal_event", intensity=intensity)
    assert inside(run, "event")["vertical"].sum() >= 1
    inter = run.interactions
    before = inter[_seconds(run, inter) < 15 * 60]
    assert before["vertical"].sum() == 0


@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_non_nominal_event_has_no_vertical_interactions_outside_its_hotspot(intensity):
    out = _outside_in_airspace(run_preset("non_nominal_event", intensity=intensity))
    assert out["vertical"].sum() == 0

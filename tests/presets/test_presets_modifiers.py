"""Acceptance tests for the modifier presets. Each has a modified stream (the hotspots) and a calm contrast
stream; the evidence statistic is computed on the grid cells of the modified stream's hotspots at intensity
0.9, so the low and high runs are compared on the same cells. "Outside" counts only interactions inside the
airspace, as in test_presets_flows."""

import numpy as np
import pandas as pd
import pytest
import shapely

from csgen import geo
from csgen.config import load_preset
from csgen.grid import GRID_KEYS, Grid, count_variability, grid_metrics, rasterise
from csgen.model import Hotspot

from .conftest import _seconds, inside, run_preset
from .test_presets_flows import _outside_in_airspace

LOW, HIGH = 0.1, 0.9

# preset -> (evidence, modified block, contrast block)
PRESETS = {
    "performance_mix": ("speed_dispersion", "mixed", "calm"),
    "wrong_level": ("n_los", "east", "calm"),
    "turning_traffic": ("share_turning", "turning", "straight"),
    "bunching": ("count_variability", "bunched", "calm"),
    "non_conformance": ("route_deviation_nm", "deviating", "calm"),
}


def _grid(run) -> Grid:
    return Grid(run.plan.airspace, run.plan.duration_s, run.plan.options.start_time)


def _metrics(run) -> pd.DataFrame:
    return grid_metrics(run.trajectories, run.interactions, _grid(run), run.plan.flights)


def _region(hotspots, grid) -> pd.DataFrame:
    return rasterise(hotspots, grid)[GRID_KEYS].drop_duplicates()


def _hotspot_region(name: str, grid: Grid) -> pd.DataFrame:
    """Cells and bins of the modified block's hotspots in the intensity-0.9 run."""
    block = PRESETS[name][1]
    return _region([h for h in run_preset(name, intensity=HIGH).plan.hotspots if h.block_id == block], grid)


def _contrast_region(name: str, run, grid: Grid) -> pd.DataFrame:
    """Cells and bins along the contrast stream (5 NM corridor, its level +/- 10), minus the hotspot cells."""
    block = PRESETS[name][2]
    f = next(f for f in run.plan.flights if f.block_id == block and f.t_entry > 0)
    poly = geo.corridor([(p.lat, p.lon) for p in f.route], 5).intersection(run.plan.airspace.polygon)
    fl = f.route[0].fl
    band = Hotspot("contrast", block, ["density"], poly, fl - 10, fl + 10, 0, run.plan.duration_s, 0, {}, [])
    cells = _region([band], grid)
    hot = _hotspot_region(name, grid)
    cells = cells.merge(hot, on=GRID_KEYS, how="left", indicator=True)
    return cells[cells["_merge"] == "left_only"][GRID_KEYS]


def _statistic(evidence: str, run, region: pd.DataFrame) -> float:
    gm = _metrics(run)
    if evidence == "count_variability":
        cv = count_variability(gm, n_bins=_grid(run).shape[3])
        cells = region[["ix", "iy", "iz"]].drop_duplicates().merge(cv, on=["ix", "iy", "iz"])
        return float(cells["count_cv"].mean())
    cells = region.merge(gm, on=GRID_KEYS)
    if evidence == "n_los":
        return float(cells["n_los"].sum())
    if evidence == "share_turning":
        return float((cells["share_turning"] * cells["count"]).sum() / cells["count"].sum())
    if evidence == "speed_dispersion":
        return float(cells.loc[cells["count"] >= 2, "speed_dispersion"].mean())
    if evidence == "route_deviation_nm":
        return float(cells["route_deviation_nm"].mean())
    raise ValueError(evidence)


def _evidence(name: str, intensity: float) -> float:
    run = run_preset(name, intensity=intensity)
    return _statistic(PRESETS[name][0], run, _hotspot_region(name, _grid(run)))


def _contrast(name: str, intensity: float) -> float:
    run = run_preset(name, intensity=intensity)
    value = _statistic(PRESETS[name][0], run, _contrast_region(name, run, _grid(run)))
    return 0.0 if np.isnan(value) else value


@pytest.mark.parametrize("name", PRESETS)
def test_preset_declares_its_evidence_and_main_modifier(name):
    cfg = load_preset(name)
    evidence, modified, contrast = PRESETS[name]
    assert cfg.evidence == evidence
    assert cfg.intensity is not None
    blocks = {b.id: b for b in cfg.blocks}
    assert any(m.main for m in blocks[modified].modifiers)
    assert blocks[contrast].modifiers == []


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_preset_runs_without_warnings(name, intensity):
    run = run_preset(name, intensity=intensity)
    assert run.warnings == []


@pytest.mark.parametrize("name", PRESETS)
def test_preset_labels_its_modifier_at_high_intensity(name):
    run = run_preset(name, intensity=HIGH)
    block = PRESETS[name][1]
    (h,) = [h for h in run.plan.hotspots if h.block_id == block]
    mod = load_preset(name).blocks[0].modifiers[0].type
    assert h.id == f"{block}.{mod}" and h.drivers == [mod]


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_no_loss_of_separation_outside_hotspots(name, intensity):
    out = _outside_in_airspace(run_preset(name, intensity=intensity))
    assert out["los"].sum() == 0, out[out["los"]].head(10).to_string()


@pytest.mark.parametrize("name", PRESETS)
def test_evidence_rises_with_intensity_and_exceeds_the_contrast_stream(name):
    low, high = _evidence(name, LOW), _evidence(name, HIGH)
    contrast = _contrast(name, HIGH)
    assert high > low, (low, high)
    assert high > contrast, (contrast, high)


# --- performance_mix ------------------------------------------------------------------------------------

def test_performance_mix_types_fly_their_planned_speeds_and_levels():
    run = run_preset("performance_mix", intensity=HIGH)
    traj = run.trajectories
    types = {f.callsign: f.typecode for f in run.plan.flights}
    assert {"A320", "AT76", "B77W"} <= set(types.values())
    t = _seconds(run, traj)
    for typecode, gs in (("AT76", 322), ("B77W", 458), ("A320", 430)):
        sel = traj["callsign"].map(types).eq(typecode).to_numpy() & (t > 600)
        assert traj.loc[sel, "groundspeed"].median() == pytest.approx(gs, abs=6), typecode
        assert traj.loc[sel, "altitude"].to_numpy() == pytest.approx(25000, abs=10)


def test_performance_mix_catch_ups_are_inside_the_corridor():
    run = run_preset("performance_mix", intensity=HIGH)
    hits = inside(run, "mixed.fleet_mix")
    assert hits["los"].sum() > 0  # a jet catches a turboprop in trail
    assert hits["speed"].sum() > 0


# --- wrong_level ----------------------------------------------------------------------------------------

def test_wrong_level_flights_meet_the_opposite_stream_inside_their_hotspot():
    run = run_preset("wrong_level", intensity=HIGH)
    (h,) = [h for h in run.plan.hotspots if h.block_id == "east"]
    shifted = set(h.callsigns)
    west = {f.callsign for f in run.plan.flights if f.block_id == "west"}
    los = inside(run, h.id)
    los = los[los["los"]]
    assert len(los) > 0
    pairs = set(zip(los["callsign_a"], los["callsign_b"]))
    assert all((a in shifted and b in west) or (b in shifted and a in west) for a, b in pairs)


# --- turning_traffic ------------------------------------------------------------------------------------

@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_turning_traffic_turns_inside_the_disc(intensity):
    """minisky flies each fly-by turn inside the 10 NM disc: every sample where the track changes by more
    than 3 degrees in 5 s lies inside it, and those changes add up to the angle. (A turn changes the track by
    about 7 degrees per sample; the joins of the great-circle legs at a stream's through point by under 2.)"""
    run = run_preset("turning_traffic", intensity=intensity)
    (h,) = [h for h in run.plan.hotspots if h.block_id == "turning"]
    traj = run.trajectories[run.trajectories["callsign"].isin(h.callsigns)].sort_values(["callsign", "timestamp"])
    in_disc = shapely.contains_xy(h.polygon, traj["longitude"].to_numpy(), traj["latitude"].to_numpy())
    turned = []
    for _, rows in traj.groupby("callsign").indices.items():
        trk = traj["track"].to_numpy()[rows]
        rate = np.abs((np.diff(trk) + 180) % 360 - 180)
        turning = np.concatenate([[False], rate > 3.0])
        assert in_disc[rows][turning].all()
        turned.append(rate[rate > 3.0].sum())
    assert np.median(turned) == pytest.approx(h.params["angle"], abs=3)


# --- non_conformance ------------------------------------------------------------------------------------

def test_non_conformance_deviation_is_measured_against_the_planned_route():
    run = run_preset("non_conformance", intensity=HIGH)
    planned = [f for f in run.plan.flights if f.block_id == "deviating"]
    assert all(f.planned_route is not None and f.planned_route != f.route for f in planned if len(f.route) > 2)
    gm = _metrics(run)
    assert gm["route_deviation_nm"].max() > 3

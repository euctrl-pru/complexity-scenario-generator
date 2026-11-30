"""Acceptance tests for the flow presets: each preset's evidence statistic lands in its hotspots and rises
with intensity. "Outside" counts only interactions inside the airspace: the routes' lead-in and lead-out
legs beyond the boundary are not part of the scored airspace."""

import numpy as np
import pandas as pd
import pytest
from shapely import contains_xy

from csgen import geo
from csgen.config import load_preset

from .conftest import inside, outside, run_preset

LOW, HIGH = 0.1, 0.9


def _inside_all(run) -> pd.DataFrame:
    """Interactions inside any of the run's hotspots."""
    frames = [inside(run, h.id) for h in run.plan.hotspots]
    df = pd.concat(frames)
    return df[~df.index.duplicated()]


def _outside_in_airspace(run) -> pd.DataFrame:
    df = outside(run)
    poly = run.plan.airspace.polygon
    return df[contains_xy(poly, df["longitude"].to_numpy(), df["latitude"].to_numpy())]


EVIDENCE_COLUMN = {"n_horizontal": "horizontal", "n_vertical": "vertical", "n_los": "los", "n_speed": "speed"}


def _count(df: pd.DataFrame, evidence: str) -> int:
    if evidence == "n_interactions":
        return len(df)
    return int(df[EVIDENCE_COLUMN[evidence]].sum())


PRESETS = {
    "merge_point": "n_horizontal",
    "opposite_flows": "n_los",
    "speed_mix": "n_speed",
    "vertical_mix": "n_vertical",
    "climb_through_crossing": "n_horizontal",
    "arrival_funnel": "n_vertical",
    "neighbouring_hotspots": "n_horizontal",
    "shallow_convergence": "n_interactions",
}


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
def test_evidence_inside_hotspots_rises_with_intensity(name):
    evidence = PRESETS[name]
    low = _count(_inside_all(run_preset(name, intensity=LOW)), evidence)
    high = _count(_inside_all(run_preset(name, intensity=HIGH)), evidence)
    assert high > low, (low, high)
    assert high > 0


@pytest.mark.parametrize("name", [n for n in PRESETS if n != "speed_mix"])
@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_no_evidence_outside_hotspots(name, intensity):
    run = run_preset(name, intensity=intensity)
    out = _outside_in_airspace(run)
    assert _count(out, PRESETS[name]) == 0, out.head(10).to_string()


@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_no_loss_of_separation_outside_hotspots(name, intensity):
    out = _outside_in_airspace(run_preset(name, intensity=intensity))
    assert out["los"].sum() == 0, out[out["los"]].head(10).to_string()


@pytest.mark.parametrize("intensity", [LOW, HIGH])
def test_speed_mix_has_no_horizontal_interactions_in_its_corridor(intensity):
    run = run_preset("speed_mix", intensity=intensity)
    assert _inside_all(run)["horizontal"].sum() == 0


def test_opposite_flows_closure_is_head_on():
    """Closing losses of separation inside the corridor close at head-on rates (two ~450 kt aircraft)."""
    hits = _inside_all(run_preset("opposite_flows", intensity=HIGH))
    closing = hits[hits["los"] & (hits["closure_kt"] > 0)]
    assert len(closing) > 0 and closing["closure_kt"].mean() > 700


def _centre_xy(run, h):
    c = h.polygon.centroid
    return np.array(geo.to_local(run.plan.airspace.center, c.y, c.x))


def test_climb_through_crossing_has_two_hotspots_on_the_same_cells():
    run = run_preset("climb_through_crossing", intensity=HIGH)
    hs = run.plan.hotspots
    assert len(hs) == 2 and {d for h in hs for d in h.drivers} == {"crossing", "vertical"}
    assert np.linalg.norm(_centre_xy(run, hs[0]) - _centre_xy(run, hs[1])) < 1.0


def test_neighbouring_hotspots_are_30nm_apart():
    run = run_preset("neighbouring_hotspots", intensity=HIGH)
    hs = run.plan.hotspots
    assert len(hs) == 2
    assert np.linalg.norm(_centre_xy(run, hs[0]) - _centre_xy(run, hs[1])) == pytest.approx(30, abs=1)
    for h in hs:
        assert _count(inside(run, h.id), "n_horizontal") > 0


def _mean_converging_pair_duration_s(run, hotspot_id) -> float:
    """Interaction rows per distinct converging pair x 30 s (in-trail pairs of one arm left out)."""
    df = inside(run, hotspot_id)
    df = df[df["track_diff"] > 10]
    per_pair = df.groupby(["callsign_a", "callsign_b"]).size()
    return float(per_pair.mean() * 30)


def test_shallow_convergence_interactions_last_longer_than_a_right_angle_crossing():
    shallow = _mean_converging_pair_duration_s(run_preset("shallow_convergence", intensity=HIGH), "crossing")
    right = _mean_converging_pair_duration_s(run_preset("crossing_flows", intensity=HIGH), "crossing")
    assert shallow > right

"""Acceptance tests for the composite preset: three timed hotspots that appear and dissolve over a disorder
region lasting the whole run. Its windows span the full 120 minutes, so these runs use the preset's default
duration (each takes a few seconds)."""

import pytest
from shapely import contains_xy

from csgen.config import load_preset
from csgen.grid import GRID_KEYS, Grid, rasterise

from .conftest import _seconds, inside, run_preset
from .test_presets_flows import _outside_in_airspace

LOW, MID, HIGH = 0.1, 0.5, 0.9
FULL = 120
TIMED = ("crossing", "merge", "vertical")


def composite(intensity=MID):
    return run_preset("composite", intensity=intensity, duration_min=FULL)


def _hotspot(run, hid):
    return next(h for h in run.plan.hotspots if h.id == hid)


def _interactions_in(run, h, t0: float, t1: float):
    """Interactions inside the hotspot's polygon and level band at times in [t0, t1) (any time window)."""
    df = run.interactions
    fl = df["altitude"].to_numpy() / 100.0
    t = _seconds(run, df)
    mask = (contains_xy(h.polygon, df["longitude"].to_numpy(), df["latitude"].to_numpy())
            & (fl >= h.fl_min) & (fl <= h.fl_max) & (t >= t0) & (t < t1))
    return df[mask]


def test_composite_declares_its_evidence_and_main_blocks():
    cfg = load_preset("composite")
    assert cfg.evidence == "n_interactions" and cfg.intensity is not None and cfg.duration_min == FULL
    main = {b.id for b in cfg.blocks if b.main}
    assert main == {"crossing", "merge", "vertical", "disorder"}
    windows = {b.id: (b.t_start_min, b.t_end_min) for b in cfg.blocks if b.id in TIMED}
    assert windows == {"crossing": (10, 50), "merge": (40, 90), "vertical": (70, 110)}


@pytest.mark.parametrize("intensity", [LOW, MID, HIGH])
def test_composite_runs_clean(intensity):
    run = composite(intensity)
    assert {h.id for h in run.plan.hotspots} == {*TIMED, "disorder"}
    assert run.warnings == []
    out = _outside_in_airspace(run)
    assert out["los"].sum() == 0, out[out["los"]].head(10).to_string()
    # every conflict that occurs is inside a hotspot active at that time
    assert out["conflict"].sum() == 0, out[out["conflict"]].head(10).to_string()


def test_composite_hotspots_follow_their_windows():
    run = composite()
    for hid, (start_min, end_min) in {"crossing": (10, 50), "merge": (40, 90), "vertical": (70, 110)}.items():
        h = _hotspot(run, hid)
        # the label's window is the block's, widened by the time to cross the hotspot
        assert start_min * 60 - 600 < h.t_start <= start_min * 60
        assert end_min * 60 - 600 < h.t_end <= end_min * 60 + 600
        during = _interactions_in(run, h, h.t_start, h.t_end)
        assert len(during) >= 3, hid
        before = _interactions_in(run, h, h.t_start - 15 * 60, h.t_start - 5 * 60)
        assert before.empty, (hid, before.head().to_string())
        after = _interactions_in(run, h, h.t_end + 5 * 60, h.t_end + 15 * 60)
        assert after.empty, (hid, after.head().to_string())  # and dissolves
    assert len(inside(run, "disorder")) >= 3


def test_composite_rasterised_mask_has_overlapping_layers_only_where_designed():
    run = composite()
    grid = Grid(run.plan.airspace, run.plan.duration_s, run.plan.options.start_time)
    mask = rasterise(run.plan.hotspots, grid)
    # footprints never stack: no cell, level band and time bin carries two hotspots
    assert mask.groupby(GRID_KEYS)["hotspot_id"].nunique().max() == 1
    # but the layers overlap in time as designed: the disorder throughout, the crossing with the merge
    # around minutes 40-50, the merge with the vertical block around minutes 70-90, never all three
    active = mask.groupby("it")["hotspot_id"].agg(frozenset)
    at = {m: active.get(int(m * 60 // grid.time_bin_s), frozenset()) for m in (2, 25, 45, 60, 80, 100, 117)}
    assert at == {
        2: {"disorder"}, 25: {"crossing", "disorder"}, 45: {"crossing", "merge", "disorder"},
        60: {"merge", "disorder"}, 80: {"merge", "vertical", "disorder"}, 100: {"vertical", "disorder"},
        117: {"disorder"},
    }
    assert not any(set(TIMED) <= s for s in active)


def test_composite_interactions_rise_with_intensity():
    counts = [sum(len(inside(composite(x), h)) for h in TIMED) for x in (LOW, HIGH)]
    assert counts[0] < counts[1]


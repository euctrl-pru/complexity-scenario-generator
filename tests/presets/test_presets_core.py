import pandas as pd

from .conftest import inside, outside, run_preset


def _peak_aircraft(run) -> int:
    t = run.trajectories
    return int(t.groupby("timestamp")["callsign"].nunique().max())


def _pairs(df: pd.DataFrame) -> int:
    return len(df[["callsign_a", "callsign_b"]].drop_duplicates())


def test_baseline_has_no_hotspots_and_no_horizontal_interactions():
    run = run_preset("calm_baseline")
    assert run.plan.hotspots == []
    assert run.interactions["horizontal"].sum() == 0
    assert run.interactions["los"].sum() == 0


def test_dense_ordered_is_dense_but_not_interacting():
    dense = run_preset("dense_ordered", intensity=1.0)
    base = run_preset("calm_baseline")
    assert _peak_aircraft(dense) > 3 * _peak_aircraft(base)
    assert not (dense.interactions["horizontal"] | dense.interactions["vertical"]).any()
    assert not dense.interactions["los"].any()
    assert len(dense.plan.hotspots) == 5


def test_crossing_interactions_concentrate_in_hotspot():
    run = run_preset("crossing_flows")
    hits = inside(run, "crossing")
    assert hits["horizontal"].sum() >= 5
    assert outside(run)["horizontal"].sum() == 0


def test_crossing_intensity_is_monotonic():
    counts = [
        _pairs(inside(run_preset("crossing_flows", intensity=x), "crossing")
               .query("horizontal"))
        for x in (0.1, 0.5, 0.9)
    ]
    assert counts[0] < counts[1] < counts[2]

import json

import pandas as pd
import pytest

from csgen import sim
from csgen.bundle import write_bundle
from csgen.compose import compose
from csgen.config import load_config
from csgen.model import Flight, RoutePoint
from csgen.run import Cap, CapExceeded, generate, hosted_cap, planned_peak
from csgen.scenario import to_scn
from csgen.sim import TRAJ_COLUMNS
from csgen.timing import t_end

from conftest import crossing_cfg


def test_generate_crossing_end_to_end(crossing_run):
    assert not crossing_run.trajectories.empty
    assert not crossing_run.interactions.empty
    assert crossing_run.warnings == []
    assert crossing_run.scn == to_scn(crossing_run.plan)


def test_generate_is_deterministic(crossing_run):
    again = generate(crossing_cfg())
    pd.testing.assert_frame_equal(again.trajectories, crossing_run.trajectories)


def test_cap_blocks_before_simulating(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("simulate must not run")

    monkeypatch.setattr(sim, "simulate", boom)
    cfg = crossing_cfg()
    assert planned_peak(compose(cfg)) > 5
    with pytest.raises(CapExceeded) as e:
        generate(cfg, cap=Cap(5, 3))
    assert "csgen generate" in str(e.value)
    assert e.value.peak > 5 and e.value.cap == Cap(5, 3)


def test_cap_on_duration(monkeypatch):
    monkeypatch.setattr(sim, "simulate", lambda *a, **k: pytest.fail("simulate must not run"))
    with pytest.raises(CapExceeded) as e:
        generate(crossing_cfg(duration_min=240), cap=Cap(250, 3))
    assert e.value.duration_h == 4


def test_no_cap_by_default_and_hosted_cap_env(monkeypatch):
    monkeypatch.delenv("CSGEN_HOSTED", raising=False)
    assert hosted_cap() is None
    monkeypatch.setenv("CSGEN_HOSTED", "1")
    assert hosted_cap() == Cap(250, 3)
    monkeypatch.setenv("CSGEN_MAX_SIMULTANEOUS", "10")
    monkeypatch.setenv("CSGEN_MAX_DURATION_H", "1.5")
    assert hosted_cap() == Cap(10, 1.5)


def _flight(cs, t_entry):
    route = [RoutePoint(50.0, 4.0, fl=350, mach=0.78), RoutePoint(50.0, 5.0)]
    return Flight(cs, "A320", t_entry, route, "b")


def test_planned_peak_counts_overlap():
    plan = compose(crossing_cfg())
    f = _flight("X1", 0.0)
    life = t_end(f) + 300
    plan.flights = [f, _flight("X2", life - 1), _flight("X3", life + 10)]
    assert planned_peak(plan) == 2  # X1 and X2 overlap by 1 s; X3 starts after X1 is deleted
    plan.flights = [f, _flight("X2", life)]
    assert planned_peak(plan) == 1  # back-to-back: the departing aircraft is gone first
    plan.flights = []
    assert planned_peak(plan) == 0


def test_zero_flight_run_succeeds_and_bundles(tmp_path):
    cfg = load_config({
        "name": "z", "duration_min": 10, "airspace": {}, "options": {},
        "blocks": [dict(type="stream", id="s", through=[0, 0], track=90, fl=350, rate_per_h=0)],
    })
    run = generate(cfg)
    assert run.trajectories.empty and list(run.trajectories.columns) == TRAJ_COLUMNS
    p = write_bundle(run, tmp_path)
    assert json.loads((p / "labels.geojson").read_text())["features"] == []
    assert pd.read_parquet(p / "trajectories.parquet").empty


def test_crossing_flows_runs_with_conflict_resolution():
    """The crossing's t = 0 pair used to be created on top of each other, where MVP resolution gave NaN."""
    import numpy as np

    from csgen.config import load_preset, with_overrides

    run = generate(with_overrides(load_preset("crossing_flows"), resolution=True, duration_min=20))
    assert "RESO MVP" in run.scn
    pos = run.trajectories[["latitude", "longitude", "altitude", "groundspeed", "track"]].to_numpy(float)
    assert len(pos) and np.isfinite(pos).all()


@pytest.mark.parametrize("tracks", [(90, 90), (90, 270)])
def test_streams_exactly_stacked_1000_ft_apart_fly_with_conflict_resolution(tracks):
    """Aircraft created exactly above one another at adjacent levels used to stop minisky's MVP resolution
    (it took them for a conflict with zero horizontal distance); with the 999 ft zone they are separated."""
    blocks = [dict(type="stream", id=f"s{k}", through=[0, 0], track=track, fl=350 + 10 * k, rate_per_h=12)
              for k, track in enumerate(tracks)]
    cfg = load_config({"name": "t", "duration_min": 20, "airspace": {}, "options": {"resolution": True},
                       "blocks": blocks})
    run = generate(cfg)
    assert run.plan.notes == [] and run.warnings == []
    assert len(run.conflicts) == 0 and run.trajectories["callsign"].nunique() == len(run.plan.flights) > 4

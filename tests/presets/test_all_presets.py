"""Preset-wide acceptance: every spec preset exists, declares its knob, evidence and main driver, runs under
the hosted cap at its own defaults without warnings, and is reproducible."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from csgen.bundle import write_bundle
from csgen.compose import compose
from csgen.config import list_presets, load_preset, variant_config, with_overrides
from csgen.model import DRIVERS
from csgen.run import Cap, Run, generate, generate_pair

EXPECTED = {"calm_baseline", "dense_ordered", "crossing_flows", "merge_point", "opposite_flows", "vertical_mix",
            "speed_mix", "disordered", "avoidance", "composite", "climb_through_crossing", "arrival_funnel",
            "neighbouring_hotspots", "shallow_convergence", "performance_mix", "wrong_level", "turning_traffic",
            "holding_stack", "bunching", "sudden_closure", "non_nominal_event", "narrow_corridor",
            "boundary_interactions", "wind", "non_conformance", "matched_density", "matched_interactions"}

# The only warning a preset gives at its defaults: sudden_closure's flights already inside the area when it
# closes keep their route (see the preset file).
WARNS_BY_DESIGN = {
    "sudden_closure": "planned inside the area (or at its edge) when it becomes active keep their route",
}


def _configs(name: str):
    """The preset's single-run configs: itself, or one per variant of a matched pair."""
    cfg = load_preset(name)
    if cfg.variants is None:
        return {"": cfg}
    return {key: variant_config(cfg, key) for key in cfg.variants}


def _default_runs(name: str) -> dict[str, Run]:
    """The preset's run (or pair) at its own defaults under the hosted cap."""
    cfg = load_preset(name)
    if cfg.variants is None:
        return {"": generate(cfg, cap=Cap())}
    return dict(generate_pair(cfg, cap=Cap()))


def test_all_spec_presets_exist():
    assert set(list_presets()) == EXPECTED


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_preset_contract(name):
    cfg = load_preset(name)
    assert cfg.intensity is not None and cfg.evidence
    blocks = list(cfg.blocks) + [b for v in (cfg.variants or {}).values() for b in v]
    mains = [b.main for b in blocks] + [m.main for b in blocks for m in b.modifiers]
    mains += [a.main for a in cfg.blocked_areas]
    mains.append(cfg.options.wind is not None and cfg.options.wind.main)
    assert any(mains), "no block, modifier, blocked area or wind is driven by the preset's intensity"
    hotspots = [h for c in _configs(name).values() for h in compose(c).hotspots]
    assert {d for h in hotspots for d in h.drivers} <= set(DRIVERS)


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_preset_runs_under_hosted_cap_at_defaults(name):
    runs = _default_runs(name)  # raises CapExceeded if any run exceeds the hosted cap; one run checks both
    allowed = WARNS_BY_DESIGN.get(name)
    for key, run in runs.items():
        assert run.plan.duration_s == load_preset(name).duration_min * 60
        assert [w for w in run.warnings if allowed is None or allowed not in w] == [], key
    if allowed is not None:
        assert any(allowed in w for run in runs.values() for w in run.warnings)


# The second run is made in a fresh interpreter with a fixed hash seed (the test's own is random): set
# iteration order differs between processes, so an in-process comparison alone would miss order that depends
# on it.
REPRO_SCRIPT = textwrap.dedent("""
    import sys
    from pathlib import Path

    from csgen.bundle import write_bundle
    from csgen.config import load_preset, with_overrides
    from csgen.run import generate, generate_pair

    cfg = with_overrides(load_preset(sys.argv[1]), duration_min=20)
    write_bundle(generate(cfg) if cfg.variants is None else generate_pair(cfg), Path(sys.argv[2]))
""")


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_preset_is_reproducible(name, tmp_path):
    """Two runs at 20 min give byte-identical bundles: trajectories, interactions, conflicts, flights,
    labels, scenario and config."""
    cfg = with_overrides(load_preset(name), duration_min=20)  # as REPRO_SCRIPT does
    write_bundle(generate(cfg) if cfg.variants is None else generate_pair(cfg), tmp_path / "a")
    subprocess.run([sys.executable, "-c", REPRO_SCRIPT, name, str(tmp_path / "b")], check=True, timeout=600,
                   env={**os.environ, "PYTHONHASHSEED": "1"})
    files = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(tmp_path / "b") for p in (tmp_path / "b").rglob("*") if p.is_file())
    assert Path("trajectories.parquet") in files or Path("a/trajectories.parquet") in files
    for f in files:
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes(), f


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_preset_runs_with_conflict_resolution(name):
    """Every preset (each variant of a pair) flies 20 minutes with resolution on, with finite states."""
    cfg = with_overrides(load_preset(name), resolution=True, duration_min=20)
    runs = {"": generate(cfg)} if cfg.variants is None else dict(generate_pair(cfg))
    for key, run in runs.items():
        states = run.trajectories[["latitude", "longitude", "altitude", "groundspeed", "track"]].to_numpy(float)
        assert len(states) and np.isfinite(states).all(), key

"""Intensity sweeps at each preset's own duration (final review C2): raising the knob never thins the traffic,
the creation rule takes at most a few flights, and the evidence does not saw-tooth."""

from __future__ import annotations

import pandas as pd
import pytest

from csgen.compose import compose
from csgen.config import list_presets, load_preset, variant_config, with_overrides

from .conftest import inside, run_preset

SWEEP = [round(0.1 * k, 1) for k in range(11)]
CREATION_LOSS_MAX = 0.05  # of the flights built

# Evidence is counted as distinct aircraft pairs with the preset's interaction class inside its hotspots.
EVIDENCE = {
    "opposite_flows": "los",
    "speed_mix": "speed",
    "crossing_flows": "horizontal",
    "merge_point": "horizontal",
    "vertical_mix": "vertical",
}
EVIDENCE_SWEEP = [0.1, 0.3, 0.5, 0.7, 0.9]
# A step up in intensity may lower the evidence by at most this share: the count depends on how the two
# streams' times fall against each other, which changes with the rate (noise, not a trend).
NOISE_TOLERANCE = 0.10


def _configs(name: str, intensity: float):
    cfg = with_overrides(load_preset(name), intensity=intensity)
    if cfg.variants is None:
        return {"": cfg}
    return {key: variant_config(cfg, key) for key in cfg.variants}


def _dropped(plan) -> int:
    return sum(int(n.split(" ")[0]) for n in plan.notes if "not created" in n)


@pytest.mark.slow
@pytest.mark.parametrize("name", list_presets())
def test_intensity_never_thins_a_main_block_and_few_flights_are_dropped_at_creation(name):
    counts: dict[tuple[str, str], list[int]] = {}
    for intensity in SWEEP:
        for key, cfg in _configs(name, intensity).items():
            plan = compose(cfg)
            assert plan.duration_s == load_preset(name).duration_min * 60
            dropped, built = _dropped(plan), len(plan.flights) + _dropped(plan)
            assert dropped <= CREATION_LOSS_MAX * built, (key, intensity, dropped, built)
            for block in cfg.blocks:
                if block.main:
                    n = sum(f.block_id == block.id for f in plan.flights)
                    counts.setdefault((key, block.id), []).append(n)
    for where, per_intensity in counts.items():
        assert per_intensity == sorted(per_intensity), (where, per_intensity)


def _evidence_pairs(run, column: str) -> int:
    frames = [inside(run, h.id) for h in run.plan.hotspots]
    df = pd.concat(frames)
    df = df[~df.index.duplicated()]
    return len(df.loc[df[column], ["callsign_a", "callsign_b"]].drop_duplicates())


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(EVIDENCE))
def test_evidence_does_not_fall_as_intensity_rises(name):
    duration = load_preset(name).duration_min
    pairs = [_evidence_pairs(run_preset(name, intensity=x, duration_min=duration), EVIDENCE[name])
             for x in EVIDENCE_SWEEP]
    assert pairs[0] < pairs[-1], pairs
    for low, high in zip(pairs, pairs[1:]):
        assert high >= (1 - NOISE_TOLERANCE) * low, pairs

"""One-call generation: compose, cap check, simulate, interaction metrics, plan-vs-reality checks."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from csgen import sim
from csgen.check import check_run
from csgen.compose import compose, t_delete
from csgen.config import ConfigError, ScenarioConfig, variant_config
from csgen.metrics import horizontal_pairs, interactions, peak_in_airspace
from csgen.model import Plan
from csgen.scenario import to_scn


@dataclass(frozen=True)
class Cap:
    max_simultaneous: int = 250
    max_duration_h: float = 3


class CapExceeded(RuntimeError):
    def __init__(self, peak: int, duration_h: float, cap: Cap, variant: str | None = None) -> None:
        self.peak = peak
        self.duration_h = duration_h
        self.cap = cap
        self.variant = variant
        subject = "This scenario" if variant is None else f"Variant {variant} of this pair"
        super().__init__(
            f"{subject} plans {peak} simultaneous aircraft over {duration_h:g} h; the hosted limit is "
            f"{cap.max_simultaneous} aircraft and {cap.max_duration_h:g} h. "
            "Run `csgen generate` locally to remove the limit."
        )


@dataclass
class Run:
    config: ScenarioConfig
    plan: Plan
    scn: str
    trajectories: pd.DataFrame
    conflicts: pd.DataFrame
    interactions: pd.DataFrame
    warnings: list[str]


def planned_peak(plan: Plan) -> int:
    """Max simultaneous aircraft, each counted from t_entry to its deletion (`t_delete`, half-open)."""
    events: list[tuple[float, int]] = []
    for f in plan.flights:
        if f.t_entry >= plan.duration_s:
            continue  # never created
        events.append((f.t_entry, 1))
        events.append((t_delete(f, plan.airspace, plan.options.wind), -1))
    events.sort()  # at equal times the departure (-1) sorts before the arrival (+1)
    peak = cur = 0
    for _, d in events:
        cur += d
        peak = max(peak, cur)
    return peak


def hosted_cap() -> Cap | None:
    if os.environ.get("CSGEN_HOSTED") != "1":
        return None
    default = Cap()
    return Cap(
        int(os.environ.get("CSGEN_MAX_SIMULTANEOUS", default.max_simultaneous)),
        float(os.environ.get("CSGEN_MAX_DURATION_H", default.max_duration_h)),
    )


def check_cap(plan: Plan, cap: Cap | None, variant: str | None = None) -> None:
    """CapExceeded (naming `variant`, if given) when the plan exceeds the cap; nothing without a cap."""
    if cap is None:
        return
    peak = planned_peak(plan)
    duration_h = plan.duration_s / 3600
    if peak > cap.max_simultaneous or duration_h > cap.max_duration_h:
        raise CapExceeded(peak, duration_h, cap, variant)


def simulate_plan(cfg: ScenarioConfig, plan: Plan, progress: Callable[[float], None] | None = None) -> Run:
    """Simulate an already composed plan of `cfg` (`compose(cfg)`) and derive the run's metrics and checks."""
    result = sim.simulate(plan, progress=progress)
    return Run(
        config=cfg, plan=plan, scn=to_scn(plan),
        trajectories=result.trajectories, conflicts=result.conflicts,
        interactions=interactions(result.trajectories, result.conflicts),
        warnings=list(plan.warnings) + check_run(plan, result.trajectories),
    )


def generate(cfg: ScenarioConfig, *, cap: Cap | None = None, progress: Callable[[float], None] | None = None) -> Run:
    if cfg.variants is not None:
        raise ConfigError("variants: this config is a matched pair; generate it with generate_pair")
    plan = compose(cfg)
    check_cap(plan, cap)
    return simulate_plan(cfg, plan, progress)


def pair_plans(cfg: ScenarioConfig, cap: Cap | None = None) -> tuple[dict[str, ScenarioConfig], dict[str, Plan]]:
    """Each variant's config and plan; CapExceeded (naming the variant) if any variant exceeds `cap`."""
    if cfg.variants is None:
        raise ConfigError("variants: this config is not a matched pair; generate it with generate")
    configs = {key: variant_config(cfg, key) for key in cfg.variants}
    plans = {key: compose(c) for key, c in configs.items()}
    for key, plan in plans.items():
        check_cap(plan, cap, key)
    return configs, plans


class Pair(dict[str, Run]):
    """The runs of a matched pair, keyed by variant, plus the pair's own config (with `variants` and `match`)."""

    def __init__(self, config: ScenarioConfig, runs: dict[str, Run]) -> None:
        super().__init__(runs)
        self.config = config


def generate_pair(cfg: ScenarioConfig, *, cap: Cap | None = None,
                  progress: Callable[[float], None] | None = None) -> Pair:
    """One run per variant, one after another, each from `variant_config` (the same seed).

    Every variant is composed and checked against the cap before any is simulated; `progress` reports the
    fraction of the whole pair.
    """
    configs, plans = pair_plans(cfg, cap)
    runs = {}
    n = len(plans)
    for i, (key, plan) in enumerate(plans.items()):
        step = None if progress is None else (lambda f, i=i: progress((i + f) / n))
        runs[key] = simulate_plan(configs[key], plan, step)
    return Pair(cfg, runs)


_MATCHED = {"peak_count": lambda r: peak_in_airspace(r.trajectories, r.plan.airspace.polygon),
            "interaction_pairs": lambda r: horizontal_pairs(r.interactions)}


def match_report(runs: dict[str, Run], match: str) -> dict:
    """The matched quantity of each run and their relative difference |a - b| / max(a, b) (0 when both are 0).

    `peak_count`: peak simultaneous aircraft inside the airspace polygon; `interaction_pairs`: distinct pairs
    with a horizontal interaction.
    """
    if match not in _MATCHED:
        raise ValueError(f"unknown matched quantity {match!r} (known: {', '.join(_MATCHED)})")
    values = {key: int(_MATCHED[match](run)) for key, run in runs.items()}
    hi, lo = max(values.values()), min(values.values())
    return {"quantity": match, "values": values, "relative_difference": (hi - lo) / hi if hi else 0.0}

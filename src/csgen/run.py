"""One-call generation: compose, cap check, simulate, interaction metrics, plan-vs-reality checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from csgen import sim
from csgen.cap import Cap, CapExceeded, hosted_cap  # noqa: F401  (re-exported: the cap belongs to a run)
from csgen.check import check_run
from csgen.compose import compose, peak_simultaneous
from csgen.config import ConfigError, ScenarioConfig, variant_config
from csgen.metrics import horizontal_pairs, interactions, peak_in_airspace
from csgen.model import Plan
from csgen.scenario import to_scn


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
    return peak_simultaneous(plan.flights, plan.airspace, plan.options.wind, plan.duration_s)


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
    plan = compose(cfg, cap)  # refuses a plan far over the cap before its costly passes
    check_cap(plan, cap)
    return simulate_plan(cfg, plan, progress)


def pair_plans(cfg: ScenarioConfig, cap: Cap | None = None) -> tuple[dict[str, ScenarioConfig], dict[str, Plan]]:
    """Each variant's config and plan; CapExceeded (naming the variant) if any variant exceeds `cap`."""
    if cfg.variants is None:
        raise ConfigError("variants: this config is not a matched pair; generate it with generate")
    configs = {key: variant_config(cfg, key) for key in cfg.variants}
    plans = {}
    for key, c in configs.items():
        try:
            plans[key] = compose(c, cap)
        except CapExceeded as exc:
            raise exc.for_variant(key) from None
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

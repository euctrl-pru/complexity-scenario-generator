"""One-call generation: compose, cap check, simulate, interaction metrics, plan-vs-reality checks."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from csgen import sim
from csgen.check import check_run
from csgen.compose import DEL_MARGIN_S, compose
from csgen.config import ScenarioConfig
from csgen.metrics import interactions
from csgen.model import Plan
from csgen.scenario import to_scn
from csgen.timing import t_end


@dataclass(frozen=True)
class Cap:
    max_simultaneous: int = 250
    max_duration_h: float = 3


class CapExceeded(RuntimeError):
    def __init__(self, peak: int, duration_h: float, cap: Cap) -> None:
        self.peak = peak
        self.duration_h = duration_h
        self.cap = cap
        super().__init__(
            f"This scenario plans {peak} simultaneous aircraft over {duration_h:g} h; the hosted limit is "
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
    """Max simultaneous aircraft, each counted from t_entry to t_end + DEL_MARGIN_S (half-open)."""
    events: list[tuple[float, int]] = []
    for f in plan.flights:
        if f.t_entry >= plan.duration_s:
            continue  # never created
        events.append((f.t_entry, 1))
        events.append((t_end(f, plan.options.wind) + DEL_MARGIN_S, -1))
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


def generate(cfg: ScenarioConfig, *, cap: Cap | None = None, progress: Callable[[float], None] | None = None) -> Run:
    plan = compose(cfg)
    if cap is not None:
        peak = planned_peak(plan)
        duration_h = plan.duration_s / 3600
        if peak > cap.max_simultaneous or duration_h > cap.max_duration_h:
            raise CapExceeded(peak, duration_h, cap)
    result = sim.simulate(plan, progress=progress)
    return Run(
        config=cfg, plan=plan, scn=to_scn(plan),
        trajectories=result.trajectories, conflicts=result.conflicts,
        interactions=interactions(result.trajectories, result.conflicts),
        warnings=list(plan.warnings) + check_run(plan, result.trajectories),
    )

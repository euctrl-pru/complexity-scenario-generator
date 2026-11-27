"""The hosted size cap: how large a scenario the hosted app accepts. Local runs have none."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

from csgen.config import ConfigError


@dataclass(frozen=True)
class Cap:
    max_simultaneous: int = 250
    max_duration_h: float = 3
    min_step_s: float = 5.0  # smallest sim_dt_s (so sample_s too): finer steps multiply rows and run time

    def max_flights(self, duration_h: float) -> int:
        """Ceiling on a plan's total number of flights, far above what a run under the cap holds (an aircraft
        crosses the airspace in about half an hour): building stops there, before any costly pass."""
        return math.ceil(self.max_simultaneous * max(duration_h, 0.0) * 20)


class CapExceeded(RuntimeError):
    """The plan is larger than the cap allows. `peak` is the planned number of simultaneous aircraft (None
    when the plan was refused before it was counted: too long, or `total` flights reached the ceiling)."""

    def __init__(self, peak: int | None, duration_h: float, cap: Cap, variant: str | None = None,
                 total: int | None = None) -> None:
        self.peak = peak
        self.duration_h = duration_h
        self.cap = cap
        self.variant = variant
        self.total = total
        subject = "This scenario" if variant is None else f"Variant {variant} of this pair"
        if peak is not None:
            what = f"plans {peak} simultaneous aircraft over {duration_h:g} h"
        elif total is not None:
            what = f"plans more than {total} flights over {duration_h:g} h"
        else:
            what = f"lasts {duration_h:g} h"
        super().__init__(
            f"{subject} {what}; the hosted limit is {cap.max_simultaneous} aircraft and "
            f"{cap.max_duration_h:g} h. Run `csgen generate` locally to remove the limit."
        )

    def for_variant(self, variant: str) -> CapExceeded:
        return CapExceeded(self.peak, self.duration_h, self.cap, variant, self.total)


def hosted_cap() -> Cap | None:
    """The cap when CSGEN_HOSTED=1 (CSGEN_MAX_SIMULTANEOUS and CSGEN_MAX_DURATION_H override its defaults),
    else None. ConfigError for a value that is not a positive number."""
    if os.environ.get("CSGEN_HOSTED") != "1":
        return None
    default = Cap()
    return Cap(
        _env_number("CSGEN_MAX_SIMULTANEOUS", default.max_simultaneous, int),
        _env_number("CSGEN_MAX_DURATION_H", default.max_duration_h, float),
    )


def _env_number(name: str, default, kind):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = kind(raw.strip())
    except ValueError:
        value = None
    if value is None or not math.isfinite(value) or value <= 0:
        what = "a whole number" if kind is int else "a number"
        raise ConfigError(f"{name}: must be {what} greater than 0, got {raw!r}")
    return value

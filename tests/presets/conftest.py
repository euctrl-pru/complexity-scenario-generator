"""Shared helpers for the preset acceptance tests."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from shapely import contains_xy

from csgen.config import load_preset, with_overrides
from csgen.run import Run, generate


@lru_cache(maxsize=None)
def run_preset(name: str, intensity: float | None = None, duration_min: float = 40, seed: int = 1) -> Run:
    """Generate a preset once per argument tuple for the whole test session."""
    cfg = with_overrides(load_preset(name), seed=seed, intensity=intensity, duration_min=duration_min)
    return generate(cfg)


def _seconds(run: Run, df: pd.DataFrame) -> np.ndarray:
    start = pd.Timestamp(run.plan.options.start_time)
    ts = pd.to_datetime(df["timestamp"], utc=True)
    return (ts - (start if start.tzinfo else start.tz_localize("UTC"))).dt.total_seconds().to_numpy()


def _in_polygon(run: Run, h, df: pd.DataFrame, margin_nm: float) -> np.ndarray:
    poly = h.polygon
    if margin_nm:
        lat0 = poly.centroid.y
        poly = poly.buffer(margin_nm / (60.0 * np.cos(np.radians(lat0))))  # degrees of longitude ~ NM / (60 cos lat)
    return np.asarray(contains_xy(poly, df["longitude"].to_numpy(), df["latitude"].to_numpy()))


def _mask(run: Run, h, margin_nm: float) -> np.ndarray:
    df = run.interactions
    fl = df["altitude"].to_numpy() / 100.0
    t = _seconds(run, df)
    return (
        _in_polygon(run, h, df, margin_nm)
        & (fl >= h.fl_min) & (fl <= h.fl_max)
        & (t >= h.t_start) & (t <= h.t_end)
    )


def inside(run: Run, hotspot_id: str, margin_nm: float = 0.0) -> pd.DataFrame:
    """Interactions whose midpoint, level and time fall inside the hotspot (polygon grown by margin_nm)."""
    h = next(h for h in run.plan.hotspots if h.id == hotspot_id)
    return run.interactions[_mask(run, h, margin_nm)]


def outside(run: Run, margin_nm: float = 0.0) -> pd.DataFrame:
    """Interactions inside no hotspot (the airspace-wide wind hotspot does not count)."""
    mask = np.zeros(len(run.interactions), dtype=bool)
    for h in run.plan.hotspots:
        if h.drivers == ["wind"]:
            continue
        mask |= _mask(run, h, margin_nm)
    return run.interactions[~mask]

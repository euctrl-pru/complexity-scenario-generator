"""Plan-vs-reality checks on a simulated run. Each warning is one string."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import shapely

from csgen.model import Flight, Hotspot, Plan
from csgen.timing import leg_times

DRIFT_LIMIT_S = 120.0
LEVEL_TOL_FL = 2.0  # slack around a hotspot's level band for aircraft still climbing or descending


def _seconds(plan: Plan, traj: pd.DataFrame) -> np.ndarray:
    start = pd.Timestamp(plan.options.start_time)
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    return (traj["timestamp"] - start).dt.total_seconds().to_numpy()


def _planned_pass_time(flight: Flight, lat0: float, lon0: float, wind) -> float:
    """Time the planning estimate is closest to (lat0, lon0), projecting onto each route leg."""
    times = leg_times(flight, wind)
    kx = math.cos(math.radians(lat0))
    xy = [((p.lon - lon0) * kx, p.lat - lat0) for p in flight.route]
    if len(xy) == 1:
        return times[0]
    best_d, best_t = math.inf, times[0]
    for i in range(len(xy) - 1):
        (x0, y0), (x1, y1) = xy[i], xy[i + 1]
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        u = 0.0 if L2 == 0 else min(max(-(x0 * dx + y0 * dy) / L2, 0.0), 1.0)
        d = math.hypot(x0 + u * dx, y0 + u * dy)
        if d < best_d - 1e-12:
            best_d, best_t = d, times[i] + u * (times[i + 1] - times[i])
    return best_t


def _visited(h: Hotspot, traj: pd.DataFrame, t: np.ndarray) -> bool:
    mine = traj["callsign"].isin(h.callsigns).to_numpy()
    fl = traj["altitude"].to_numpy() / 100.0
    ok = (
        mine
        & (t >= h.t_start) & (t <= h.t_end)
        & (fl >= h.fl_min - LEVEL_TOL_FL) & (fl <= h.fl_max + LEVEL_TOL_FL)
    )
    if not ok.any():
        return False
    inside = shapely.contains_xy(h.polygon, traj["longitude"].to_numpy()[ok], traj["latitude"].to_numpy()[ok])
    return bool(inside.any())


def _median_offset_s(plan: Plan, h: Hotspot, traj: pd.DataFrame, t: np.ndarray) -> float | None:
    c = h.polygon.centroid
    lat0, lon0 = c.y, c.x
    kx = math.cos(math.radians(lat0))
    flights = {f.callsign: f for f in plan.flights}
    offsets = []
    for cs in h.callsigns:
        if cs not in flights:
            continue
        sel = (traj["callsign"] == cs).to_numpy()
        if not sel.any():
            continue
        dx = (traj["longitude"].to_numpy()[sel] - lon0) * kx
        dy = traj["latitude"].to_numpy()[sel] - lat0
        t_sim = t[sel][int(np.argmin(np.hypot(dx, dy)))]
        offsets.append(abs(t_sim - _planned_pass_time(flights[cs], lat0, lon0, plan.options.wind)))
    return float(np.median(offsets)) if offsets else None


def check_run(plan: Plan, traj: pd.DataFrame) -> list[str]:
    warnings: list[str] = []
    present = set(traj["callsign"])
    for f in plan.flights:
        if f.callsign not in present and f.t_entry < plan.duration_s:
            warnings.append(f"{f.callsign}: planned flight (block {f.block_id}) never appears in the trajectories")
    t = _seconds(plan, traj)
    for h in plan.hotspots:
        if not h.callsigns:
            continue
        if not _visited(h, traj, t):
            warnings.append(
                f"{h.id}: no aircraft was inside the hotspot's area, level band and time window"
            )
        offset = _median_offset_s(plan, h, traj, t)
        if offset is not None and offset > DRIFT_LIMIT_S:
            warnings.append(f"{h.id}: aircraft reach the hotspot a median {offset:.0f} s off the planned time")
    return warnings

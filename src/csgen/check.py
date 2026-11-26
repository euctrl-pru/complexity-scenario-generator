"""Plan-vs-reality checks on a simulated run. Each warning is one string."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import shapely

from csgen.model import Flight, Hotspot, Plan
from csgen.timing import leg_times

DRIFT_LIMIT_S = 120.0
PASS_TOL_NM = 2.0  # a later pass of the hotspot centre this close to the closest approach counts as a pass
LEVEL_TOL_FL = 2.0  # slack around a hotspot's level band for aircraft still climbing or descending
LEVEL_HOLD_TOL_FT = 300.0  # a level flight further than this from its planned level is off level...
LEVEL_HOLD_MAX_S = 60.0  # ...and is warned when off level for longer than this...
LEVEL_SETTLE_S = 120.0  # ...not counting this long after creation or a planned level change


def _seconds(plan: Plan, traj: pd.DataFrame) -> np.ndarray:
    start = pd.Timestamp(plan.options.start_time)
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    return (traj["timestamp"] - start).dt.total_seconds().to_numpy()


def _planned_pass_time(flight: Flight, lat0: float, lon0: float, wind) -> float:
    """Time the planning estimate first passes closest to (lat0, lon0), projecting onto each route leg.

    A route can pass the point several times (a hold): the first leg that comes within PASS_TOL_NM of the
    route's closest approach is used.
    """
    times = leg_times(flight, wind)
    kx = math.cos(math.radians(lat0))
    xy = [((p.lon - lon0) * kx, p.lat - lat0) for p in flight.route]
    if len(xy) == 1:
        return times[0]
    closest = []  # (distance, time) of each leg's closest point
    for i in range(len(xy) - 1):
        (x0, y0), (x1, y1) = xy[i], xy[i + 1]
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        u = 0.0 if L2 == 0 else min(max(-(x0 * dx + y0 * dy) / L2, 0.0), 1.0)
        closest.append((math.hypot(x0 + u * dx, y0 + u * dy), times[i] + u * (times[i + 1] - times[i])))
    best = min(d for d, _ in closest)
    return next(t for d, t in closest if d <= best + PASS_TOL_NM / 60.0)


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


def _first_pass_time(t: np.ndarray, dist: np.ndarray) -> float:
    """Time of the closest sample on the first pass within PASS_TOL_NM of the closest approach."""
    order = np.argsort(t, kind="stable")
    t, dist = t[order], dist[order]
    near = dist <= dist.min() + PASS_TOL_NM / 60.0
    start = int(np.argmax(near))
    away = ~near[start:]
    end = start + (int(np.argmax(away)) if away.any() else len(away))
    return float(t[start + int(np.argmin(dist[start:end]))])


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
        t_sim = _first_pass_time(t[sel], np.hypot(dx, dy))
        offsets.append(abs(t_sim - _planned_pass_time(flights[cs], lat0, lon0, plan.options.wind)))
    return float(np.median(offsets)) if offsets else None


def _level_bust(flight: Flight, t: np.ndarray, fl_obs: np.ndarray, sample_s: float, wind) -> tuple[int, int] | None:
    """(planned FL, observed FL) when the flight was off its planned level too long on its level legs."""
    times = leg_times(flight, wind)
    off = np.zeros(len(t), dtype=bool)
    planned = np.zeros(len(t))
    fl, settle = flight.route[0].fl, True  # creation counts as a level change
    for i, b in enumerate(flight.route[1:]):
        b_fl = fl if b.fl is None else b.fl
        if b_fl != fl:
            fl, settle = b_fl, True
            continue
        start = times[i] + (LEVEL_SETTLE_S if settle else 0.0)
        sel = (t >= start) & (t <= times[i + 1])
        off |= sel & (np.abs(fl_obs - fl) * 100 > LEVEL_HOLD_TOL_FT)
        planned[sel] = fl
        settle = False
    if off.sum() * sample_s <= LEVEL_HOLD_MAX_S:
        return None
    return int(np.median(planned[off])), int(round(float(np.median(fl_obs[off]))))


def _level_warnings(plan: Plan, traj: pd.DataFrame, t: np.ndarray) -> list[str]:
    """One warning per block whose flights did not hold their planned levels (count and an example)."""
    rows = traj.groupby("callsign").indices
    fl_obs = traj["altitude"].to_numpy() / 100.0
    busts: dict[str, list[tuple[str, int, int]]] = {}
    for f in plan.flights:
        idx = rows.get(f.callsign)
        if idx is None:
            continue
        bust = _level_bust(f, t[idx], fl_obs[idx], plan.options.sample_s, plan.options.wind)
        if bust is not None:
            busts.setdefault(f.block_id, []).append((f.callsign, *bust))
    warnings = []
    for block_id, found in busts.items():
        cs, planned, observed = found[0]
        if len(found) == 1:
            warnings.append(f"{cs}: did not hold its planned level FL{planned:03d} "
                            f"(observed FL{observed:03d}, block {block_id})")
        else:
            warnings.append(f"block {block_id}: {len(found)} flights did not hold their planned level, "
                            f"e.g. {cs} planned FL{planned:03d}, observed FL{observed:03d}")
    return warnings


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
    return warnings + _level_warnings(plan, traj, t)

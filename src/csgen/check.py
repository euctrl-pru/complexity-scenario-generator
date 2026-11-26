"""Plan-vs-reality checks on a simulated run. Each warning is one string."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

from csgen.geo import NM_PER_DEG_LAT
from csgen.model import Flight, Hotspot, Plan
from csgen.timing import leg_times, levels_at, positions_at, t_end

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


PLAN_SAMPLE_S = 5.0


def _planned_pass_time(flight: Flight, lat0: float, lon0: float, wind) -> float:
    """Time the planning estimate first passes closest to (lat0, lon0): the planned position sampled every
    PLAN_SAMPLE_S, with the same first-pass rule as the simulated trajectory (`_first_pass_time`)."""
    t0, t1 = flight.t_entry, t_end(flight, wind)
    ts = np.append(np.arange(t0, t1, PLAN_SAMPLE_S), t1)
    lat, lon = positions_at(flight, ts, wind)
    kx = math.cos(math.radians(lat0))
    return _first_pass_time(ts, np.hypot((lon - lon0) * kx, lat - lat0))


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
        if h.params.get("no_drift_check"):
            continue  # a ring, corridor or the whole airspace: no point the flights pass, no pass time to compare
        offset = _median_offset_s(plan, h, traj, t)
        if offset is not None and offset > DRIFT_LIMIT_S:
            warnings.append(f"{h.id}: aircraft reach the hotspot a median {offset:.0f} s off the planned time")
    return warnings + _level_warnings(plan, traj, t)


PLANNED_SAMPLE_S = 30.0
PLANNED_SEP_NM = 5.0
PLANNED_SEP_FL = 10  # 1000 ft


def planned_conflicts(plan: Plan) -> list[str]:
    """Pairs the planning estimate puts closer than 5 NM and 1000 ft at a point inside the airspace but inside
    no hotspot (polygon, level band and window), sampled every 30 s: one warning per pair of blocks. The
    airspace-wide wind hotspot does not count as labelling an encounter."""
    lat0, lon0 = plan.airspace.center
    kx = NM_PER_DEG_LAT * math.cos(math.radians(lat0))
    grid = np.arange(0.0, plan.duration_s + 1e-9, PLANNED_SAMPLE_S)
    t_all, x_all, y_all, fl_all, idx_all = [], [], [], [], []
    for i, f in enumerate(plan.flights):
        ts = grid[(grid >= f.t_entry) & (grid <= t_end(f, plan.options.wind))]
        if not len(ts):
            continue
        lat, lon = positions_at(f, ts, plan.options.wind)
        t_all.append(ts)
        x_all.append((lon - lon0) * kx)
        y_all.append((lat - lat0) * NM_PER_DEG_LAT)
        fl_all.append(levels_at(f, ts, plan.options.wind))
        idx_all.append(np.full(len(ts), i))
    if not t_all:
        return []
    t, x, y, fl, idx = (np.concatenate(v) for v in (t_all, x_all, y_all, fl_all, idx_all))
    order = np.argsort(t, kind="stable")
    t, x, y, fl, idx = t[order], x[order], y[order], fl[order], idx[order]
    bounds = np.flatnonzero(np.diff(t)) + 1
    hits = []  # (t, a, b, x, y, fl) of the pairs too close
    for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(t)]):
        if hi - lo < 2:
            continue
        pairs = cKDTree(np.column_stack([x[lo:hi], y[lo:hi]])).query_pairs(PLANNED_SEP_NM, output_type="ndarray")
        if not len(pairs):
            continue
        a, b = pairs[:, 0] + lo, pairs[:, 1] + lo
        close = np.abs(fl[a] - fl[b]) < PLANNED_SEP_FL
        hits += [(t[i], idx[i], idx[j], (x[i] + x[j]) / 2, (y[i] + y[j]) / 2, (fl[i] + fl[j]) / 2)
                 for i, j in zip(a[close], b[close])]
    if not hits:
        return []
    ht, ha, hb, hx, hy, hfl = (np.array(v) for v in zip(*hits))
    lon, lat = lon0 + hx / kx, lat0 + hy / NM_PER_DEG_LAT
    keep = shapely.contains_xy(plan.airspace.polygon, lon, lat)
    for h in plan.hotspots:
        if h.drivers == ["wind"]:
            continue  # wind is labelled everywhere: it does not account for any particular encounter
        sel = keep & (ht >= h.t_start) & (ht <= h.t_end) & (hfl >= h.fl_min) & (hfl <= h.fl_max)
        if sel.any():
            keep[sel] &= ~shapely.contains_xy(h.polygon, lon[sel], lat[sel])
    found: dict[tuple[str, str], list] = {}
    for k in np.flatnonzero(keep):
        fa, fb = plan.flights[ha[k]], plan.flights[hb[k]]
        if (fa.block_id, fa.callsign) > (fb.block_id, fb.callsign):
            fa, fb = fb, fa
        found.setdefault((fa.block_id, fb.block_id), []).append((ht[k], fa.callsign, fb.callsign, hx[k], hy[k], hfl[k]))
    warnings = []
    for (ba, bb), rows in sorted(found.items()):
        rows.sort()
        t0, _, _, x0, y0, fl0 = rows[0]
        n = len({(r[1], r[2]) for r in rows})
        minutes, seconds = divmod(int(round(t0)), 60)
        warnings.append(f"planned loss of separation outside any hotspot: {n} pairs between blocks {ba} and {bb}, "
                        f"first at T+{minutes:02d}:{seconds:02d} near local ({x0:.0f}, {y0:.0f}) NM, "
                        f"FL{int(round(fl0)):03d}")
    return warnings

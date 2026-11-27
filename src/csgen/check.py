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
    fl, settled = flight.route[0].fl, times[0] + LEVEL_SETTLE_S  # creation counts as a level change
    for i, b in enumerate(flight.route[1:]):
        b_fl = fl if b.fl is None else b.fl
        if b_fl != fl:
            fl, settled = b_fl, times[i + 1] + LEVEL_SETTLE_S
            continue
        sel = (t >= max(times[i], settled)) & (t <= times[i + 1])
        off |= sel & (np.abs(fl_obs - fl) * 100 > LEVEL_HOLD_TOL_FT)
        planned[sel] = fl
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
    airspace-wide wind hotspot does not count as labelling an encounter.

    A guard, not a guarantee: an encounter shorter than the 30 s between samples can be missed. Memory is
    bounded by the planned positions (one row per flight and sample) and the distinct pairs found: each
    sample instant is searched and reduced on its own."""
    lat0, lon0 = plan.airspace.center
    kx = NM_PER_DEG_LAT * math.cos(math.radians(lat0))
    wind = plan.options.wind
    grid = np.arange(0.0, plan.duration_s + 1e-9, PLANNED_SAMPLE_S)
    t_all, x_all, y_all, fl_all, idx_all = [], [], [], [], []
    for i, f in enumerate(plan.flights):
        ts = grid[(grid >= f.t_entry) & (grid <= t_end(f, wind))]
        if not len(ts):
            continue
        lat, lon = positions_at(f, ts, wind)
        t_all.append(ts)
        x_all.append((lon - lon0) * kx)
        y_all.append((lat - lat0) * NM_PER_DEG_LAT)
        fl_all.append(levels_at(f, ts, wind))
        idx_all.append(np.full(len(ts), i))
    if not t_all:
        return []
    t, x, y, fl, idx = (np.concatenate(v) for v in (t_all, x_all, y_all, fl_all, idx_all))
    order = np.argsort(t, kind="stable")
    t, x, y, fl, idx = t[order], x[order], y[order], fl[order], idx[order]
    bounds = np.flatnonzero(np.diff(t)) + 1
    labels = [h for h in plan.hotspots if h.drivers != ["wind"]]  # wind is labelled everywhere: it does not
    # account for any particular encounter
    blocks = sorted({f.block_id for f in plan.flights})
    block_of = np.array([blocks.index(f.block_id) for f in plan.flights])
    callsigns = np.array([f.callsign for f in plan.flights])
    n = len(plan.flights)
    first: dict[tuple[int, int], tuple] = {}  # block pair -> (t, callsign a, callsign b, x, y, fl) of its first hit
    pairs_of: dict[tuple[int, int], list[np.ndarray]] = {}  # block pair -> ids of the flight pairs found
    for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(t)]):
        if hi - lo < 2:
            continue
        found = cKDTree(np.column_stack([x[lo:hi], y[lo:hi]])).query_pairs(PLANNED_SEP_NM, output_type="ndarray")
        if not len(found):
            continue
        a, b = found[:, 0] + lo, found[:, 1] + lo
        close = np.abs(fl[a] - fl[b]) < PLANNED_SEP_FL
        a, b = a[close], b[close]
        if not len(a):
            continue
        hx, hy, hfl = (x[a] + x[b]) / 2, (y[a] + y[b]) / 2, (fl[a] + fl[b]) / 2
        lon, lat = lon0 + hx / kx, lat0 + hy / NM_PER_DEG_LAT
        keep = shapely.contains_xy(plan.airspace.polygon, lon, lat)
        for h in labels:
            if not h.t_start <= t[lo] <= h.t_end:
                continue
            sel = keep & (hfl >= h.fl_min) & (hfl <= h.fl_max)
            if sel.any():
                keep[sel] &= ~shapely.contains_xy(h.polygon, lon[sel], lat[sel])
        if not keep.any():
            continue
        ia, ib, hx, hy, hfl = idx[a[keep]], idx[b[keep]], hx[keep], hy[keep], hfl[keep]
        # each pair ordered by (block, callsign), as it is named in the warning
        swap = (block_of[ia] > block_of[ib]) | ((block_of[ia] == block_of[ib]) & (callsigns[ia] > callsigns[ib]))
        ia, ib = np.where(swap, ib, ia), np.where(swap, ia, ib)
        key = block_of[ia] * len(blocks) + block_of[ib]
        for k in np.unique(key):
            sel = np.flatnonzero(key == k)
            bp = (int(k) // len(blocks), int(k) % len(blocks))
            pairs_of.setdefault(bp, []).append(ia[sel].astype(np.int64) * n + ib[sel])
            if bp not in first:
                j = min(sel, key=lambda r: (callsigns[ia[r]], callsigns[ib[r]]))
                first[bp] = (t[lo], hx[j], hy[j], hfl[j])
            if len(pairs_of[bp]) > 64:  # keep the list short: merge what was found so far
                pairs_of[bp] = [np.unique(np.concatenate(pairs_of[bp]))]
    warnings = []
    for bp in sorted(first):
        t0, x0, y0, fl0 = first[bp]
        n_pairs = len(np.unique(np.concatenate(pairs_of[bp])))
        minutes, seconds = divmod(int(round(t0)), 60)
        warnings.append(f"planned loss of separation outside any hotspot: {n_pairs} pairs between blocks "
                        f"{blocks[bp[0]]} and {blocks[bp[1]]}, "
                        f"first at T+{minutes:02d}:{seconds:02d} near local ({round(x0) + 0:d}, {round(y0) + 0:d}) NM, "
                        f"FL{int(round(fl0)):03d}")
    return warnings

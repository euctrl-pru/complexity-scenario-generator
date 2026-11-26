"""Frames the Streamlit page draws from a run. Pure: pandas/numpy/shapely only (no streamlit, no minisky)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Callable, TypeVar

import pandas as pd
import yaml

if TYPE_CHECKING:  # csgen.run imports the minisky adapter; keep this module free of it
    from csgen.config import ScenarioConfig
    from csgen.model import Plan
    from csgen.run import Run

T = TypeVar("T")

PATH_EVERY_S = 30
HOTSPOT_TABLE_COLUMNS = ["id", "drivers", "FL band", "start", "end", "intensity", "aircraft"]


def _in_band(traj: pd.DataFrame, fl_range: tuple[int, int]) -> pd.Series:
    fl = pd.to_numeric(traj["altitude"], errors="coerce") / 100
    return fl.between(fl_range[0], fl_range[1])


def _until(traj: pd.DataFrame, t: datetime) -> pd.Series:
    return traj["timestamp"] <= pd.Timestamp(t)


TRACK_POINT_COLUMNS = ["callsign", "block_id", "timestamp", "longitude", "latitude", "altitude"]


def track_points(traj: pd.DataFrame, every_s: int = PATH_EVERY_S) -> pd.DataFrame:
    """The light copy of the trajectories the map's paths are drawn from; compute once per run.

    Keeps the first sample of each aircraft in every `every_s` window (UTC-epoch aligned) plus each
    aircraft's last sample, so a full path ends where the aircraft was last seen. Sorted by callsign, time.
    """
    if traj.empty:
        return traj[TRACK_POINT_COLUMNS].copy()
    window = (traj["timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds() // every_s
    keep = ~pd.DataFrame({"c": traj["callsign"], "w": window}).duplicated()
    keep |= ~traj["callsign"].duplicated(keep="last")
    return traj.loc[keep, TRACK_POINT_COLUMNS].sort_values(["callsign", "timestamp"], kind="stable").reset_index(drop=True)


def paths_frame(points: pd.DataFrame, t_max: datetime, fl_range: tuple[int, int]) -> pd.DataFrame:
    """One row per callsign: `path` = [[lon, lat], ...] for `track_points` up to t_max within the level range."""
    sel = points[_until(points, t_max) & _in_band(points, fl_range)]
    if sel.empty:
        return pd.DataFrame({"callsign": [], "block_id": [], "path": []})
    pts = pd.Series([[lon, lat] for lon, lat in zip(sel["longitude"], sel["latitude"])], index=sel.index)
    grouped = pts.groupby(sel["callsign"], sort=True)
    return pd.DataFrame({
        "callsign": list(grouped.groups),
        "block_id": sel.groupby("callsign", sort=True)["block_id"].first().to_list(),
        "path": grouped.agg(list).to_list(),
    })


def positions_frame(traj: pd.DataFrame, t: datetime, fl_range: tuple[int, int],
                    sample_s: float = 5) -> pd.DataFrame:
    """Latest sample per callsign at or before t, if no older than two samples, within the level range."""
    ts = pd.Timestamp(t)
    recent = traj[_until(traj, t) & (traj["timestamp"] >= ts - pd.Timedelta(seconds=2 * sample_s))]
    latest = recent.sort_values("timestamp").drop_duplicates("callsign", keep="last")
    latest = latest[_in_band(latest, fl_range)]
    out = latest[["callsign", "block_id", "typecode", "longitude", "latitude"]].copy()
    out["fl"] = (pd.to_numeric(latest["altitude"]) / 100).round().astype(int)
    out["groundspeed"] = pd.to_numeric(latest["groundspeed"]).round().astype(int)
    return out.sort_values("callsign").reset_index(drop=True)


def hotspot_frame(plan: Plan, t_s: float, fl_range: tuple[int, int]) -> pd.DataFrame:
    """Hotspots whose level band overlaps fl_range: outline coords, id, drivers, intensity, active at t_s."""
    rows = [
        {
            "id": h.id,
            "drivers": ", ".join(h.drivers),
            "intensity": h.intensity,
            "fl_min": h.fl_min,
            "fl_max": h.fl_max,
            "active": h.t_start <= t_s <= h.t_end,
            "polygon": [list(c) for c in h.polygon.exterior.coords],
        }
        for h in plan.hotspots
        if h.fl_min <= fl_range[1] and h.fl_max >= fl_range[0]
    ]
    return pd.DataFrame(rows, columns=["id", "drivers", "intensity", "fl_min", "fl_max", "active", "polygon"])


def hotspot_table(plan: Plan) -> pd.DataFrame:
    def clock(t_s: float) -> str:
        return (plan.options.start_time + timedelta(seconds=t_s)).strftime("%H:%M")

    rows = [
        [h.id, ", ".join(h.drivers), f"FL{h.fl_min}–FL{h.fl_max}", clock(h.t_start), clock(h.t_end),
         round(h.intensity, 2), len(h.callsigns)]
        for h in plan.hotspots
    ]
    return pd.DataFrame(rows, columns=HOTSPOT_TABLE_COLUMNS)


def _pairs(conflicts: pd.DataFrame, kind: str) -> int:
    sel = conflicts[conflicts["kind"] == kind]
    return len(sel[["callsign_a", "callsign_b"]].drop_duplicates())


def summary(run: Run) -> dict:
    """Aircraft flown, peak simultaneous, interaction samples, conflict and LoS pairs, warnings."""
    traj = run.trajectories
    peak = int(traj.groupby("timestamp")["callsign"].nunique().max()) if len(traj) else 0
    return {
        "aircraft": int(traj["callsign"].nunique()),
        "peak_simultaneous": peak,
        "interactions": len(run.interactions),
        "conflicts": _pairs(run.conflicts, "conflict"),
        "los": _pairs(run.conflicts, "los"),
        "warnings": len(run.warnings),
    }


def config_yaml(cfg: ScenarioConfig) -> str:
    """The full config as YAML for the advanced editor; `load_config` reads it back unchanged."""
    data = cfg.model_dump(mode="json", exclude_none=True, exclude={"meta"})
    return yaml.safe_dump(data, sort_keys=False)


def exclusive(lock, fn: Callable[[], T], *, on_wait: Callable[[], None] | None = None) -> T:
    """Run `fn` holding `lock`; if another caller holds it, call `on_wait` first, then wait for it.

    The lock is released on every path, exceptions included.
    """
    if not lock.acquire(blocking=False):
        if on_wait is not None:
            on_wait()
        lock.acquire()
    try:
        return fn()
    finally:
        lock.release()

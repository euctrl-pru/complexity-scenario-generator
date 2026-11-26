"""Frames the Streamlit page draws from a run. Pure: pandas/numpy/shapely only (no streamlit, no minisky)."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Callable, TypeVar

import numpy as np
import pandas as pd
import yaml

from csgen import geo

if TYPE_CHECKING:  # csgen.run imports the minisky adapter; keep this module free of it
    from csgen.config import ScenarioConfig
    from csgen.model import Airspace, Hotspot, Plan
    from csgen.run import Run

T = TypeVar("T")

PATH_EVERY_S = 30
HOTSPOT_TABLE_COLUMNS = ["id", "drivers", "FL band", "start", "end", "intensity", "aircraft"]
TIMELINE_COLUMNS = ["id", "label", "driver", "t_start_min", "t_end_min", "intensity"]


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
    out = latest[["callsign", "block_id", "typecode", "longitude", "latitude", "track"]].copy()
    out["fl"] = (pd.to_numeric(latest["altitude"]) / 100).round().astype(int)
    out["groundspeed"] = pd.to_numeric(latest["groundspeed"]).round().astype(int)
    return out.sort_values("callsign").reset_index(drop=True)


def with_leaders(positions: pd.DataFrame, seconds: float = 60) -> pd.DataFrame:
    """A copy of `positions_frame` with `lead_lon`/`lead_lat`: where each aircraft will be after `seconds`.

    A radar display's speed vector, drawn from the flown track and groundspeed (display only, a
    flat-earth step that is exact enough over a few NM).
    """
    out = positions.copy()
    dist_nm = out["groundspeed"].astype(float) * seconds / 3600
    track = np.radians(out["track"].astype(float))
    out["lead_lat"] = out["latitude"] + dist_nm * np.cos(track) / geo.NM_PER_DEG_LAT
    out["lead_lon"] = out["longitude"] + dist_nm * np.sin(track) / (
        geo.NM_PER_DEG_LAT * np.cos(np.radians(out["latitude"])))
    return out


def declutter(positions: pd.DataFrame, px_per_deg: float, box_px: tuple[float, float] = (64, 13)) -> pd.Series:
    """Which aircraft keep a map tag: greedily, in row order, a tag is dropped if its box overlaps a kept one.

    Boxes are `box_px` (width, height) to the upper right of each aircraft at the map's initial zoom,
    `px_per_deg` pixels per degree of longitude (latitude is scaled by 1 / cos(lat), as on the map).
    """
    if positions.empty:
        return pd.Series([], dtype=bool, index=positions.index)
    lat = positions["latitude"].to_numpy()
    x = positions["longitude"].to_numpy() * px_per_deg
    y = -np.degrees(np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))) * px_per_deg  # web mercator, y down
    w, h = box_px
    kept_x, kept_y, keep = [], [], []
    for xi, yi in zip(x, y):
        clash = any(abs(xi - kx) < w and abs(yi - ky) < h for kx, ky in zip(kept_x, kept_y))
        keep.append(not clash)
        if not clash:
            kept_x.append(xi)
            kept_y.append(yi)
    return pd.Series(keep, index=positions.index)


def range_rings(airspace: Airspace, step_nm: float = 25) -> pd.DataFrame:
    """Closed rings every `step_nm` around the airspace centre, up to the airspace's half-extent.

    `label_at` is the ring's point at bearing 135° (clear of north-south and east-west flows, and of
    the hotspot labels that sit on north-east corners).
    """
    lat, lon = airspace.center
    corners = [geo.to_local(airspace.center, plat, plon) for plon, plat in airspace.polygon.exterior.coords]
    half = min(max(abs(x) for x, _ in corners), max(abs(y) for _, y in corners))
    radii = [step_nm * k for k in range(1, int(round(half / step_nm, 6)) + 1)]
    paths = [[list(c) for c in geo.disc(lat, lon, r, n=96).exterior.coords] for r in radii]
    label_at = [list(reversed(geo.destination(lat, lon, 135, r))) for r in radii]
    return pd.DataFrame({"radius_nm": radii, "path": paths, "label_at": label_at})


def graticule(airspace: Airspace, step_deg: float = 1.0, extent_deg: float = 12.0) -> pd.DataFrame:
    """Meridians and parallels every `step_deg` over `extent_deg` around the airspace: `path` per line."""
    lat, lon = airspace.center
    lo_lat, lo_lon = (step_deg * math.floor((v - extent_deg) / step_deg) for v in (lat, lon))
    n = int(2 * extent_deg / step_deg) + 2
    lats = [lo_lat + i * step_deg for i in range(n)]
    lons = [lo_lon + i * step_deg for i in range(n)]
    paths = [[[x, lats[0]], [x, lats[-1]]] for x in lons] + [[[lons[0], y], [lons[-1], y]] for y in lats]
    return pd.DataFrame({"path": paths})


def hotspot_label(h: Hotspot) -> str:
    """The hotspot's id and every driver; just the id when it names its only driver. ASCII (map glyphs)."""
    if h.drivers == [h.id]:
        return h.id
    return f"{h.id} / {' + '.join(h.drivers)}"


def timeline_frame(plan: Plan) -> pd.DataFrame:
    """One row per hotspot: its active window in minutes from start, coloured by its first driver."""
    rows = [
        [h.id, hotspot_label(h), h.drivers[0], h.t_start / 60, h.t_end / 60, h.intensity]
        for h in plan.hotspots
    ]
    return pd.DataFrame(rows, columns=TIMELINE_COLUMNS)


def hotspot_frame(plan: Plan, t_s: float, fl_range: tuple[int, int]) -> pd.DataFrame:
    """Hotspots whose level band overlaps fl_range: outline coords, id, drivers, intensity, active at t_s.

    `driver` is the first driver (the one the hotspot is coloured by); `label` lists them all;
    `label_at` is [lon, lat], the outline's north-east bounding corner: a map label there sits clear of
    flows through the hotspot's centre.
    """
    rows = [
        {
            "id": h.id,
            "drivers": ", ".join(h.drivers),
            "driver": h.drivers[0],
            "label": hotspot_label(h),
            "intensity": h.intensity,
            "fl_min": h.fl_min,
            "fl_max": h.fl_max,
            "active": h.t_start <= t_s <= h.t_end,
            "polygon": [list(c) for c in h.polygon.exterior.coords],
            "label_at": [h.polygon.bounds[2], h.polygon.bounds[3]],
        }
        for h in plan.hotspots
        if h.fl_min <= fl_range[1] and h.fl_max >= fl_range[0]
    ]
    return pd.DataFrame(rows, columns=["id", "drivers", "driver", "label", "intensity", "fl_min", "fl_max",
                                       "active", "polygon", "label_at"])


def hotspot_tips(hotspots: pd.DataFrame) -> pd.Series:
    """Map tooltip per `hotspot_frame` row, as plain text with line breaks.

    Plain text on purpose: the map shows it through deck.gl's `text` tooltip (set as text, never parsed as
    HTML), so user-supplied ids cannot inject markup and need no escaping.
    """
    tips = [
        f"{lbl}\nFL{int(lo)}–FL{int(hi)} · intensity {float(i):.2f}" + ("" if a else " · inactive")
        for lbl, lo, hi, i, a in zip(hotspots["label"], hotspots["fl_min"], hotspots["fl_max"],
                                     hotspots["intensity"], hotspots["active"])
    ]
    return pd.Series(tips, index=hotspots.index, dtype=object)


def aircraft_tips(positions: pd.DataFrame) -> pd.Series:
    """Map tooltip per `positions_frame` row, as plain text with line breaks (see `hotspot_tips`)."""
    tips = [
        f"{c}  {ty}\nFL{int(fl):03d} · {int(gs)} kt · {float(trk):03.0f}°\n{b}"
        for c, ty, fl, gs, trk, b in zip(positions["callsign"], positions["typecode"], positions["fl"],
                                         positions["groundspeed"], positions["track"], positions["block_id"])
    ]
    return pd.Series(tips, index=positions.index, dtype=object)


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


def _modifier_text(m: dict) -> str:
    """'turn(at=[20, 0], main)': the type, then the fields that are set, defaults left out."""
    parts = []
    for k, v in m.items():
        if k == "type" or v is None or (k == "main" and not v):
            continue
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        elif isinstance(v, list):
            v = [int(x) if isinstance(x, float) and x.is_integer() else x for x in v]
        parts.append("main" if k == "main" else f"{k}={v}")
    return f"{m['type']}({', '.join(parts)})"


def block_rows(cfg: ScenarioConfig) -> pd.DataFrame:
    """One row of text per block for the read-only parameter table; modifiers as `type(field=value, ...)`."""
    rows = []
    for b in cfg.blocks:
        d = b.model_dump(mode="json")
        mods = d.pop("modifiers", [])
        row = {k: str(v) for k, v in d.items()}
        row["modifiers"] = "; ".join(_modifier_text(m) for m in mods)
        rows.append(row)
    return pd.DataFrame(rows)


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

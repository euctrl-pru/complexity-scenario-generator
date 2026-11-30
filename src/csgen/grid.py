"""Space/level/time grid: bins trajectory metrics and rasterises hotspot labels onto it."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from shapely.prepared import prep

from csgen.geo import to_latlon, to_local
from csgen.model import Airspace, Flight, Hotspot

GRID_KEYS = ["ix", "iy", "iz", "it"]

TURN_DEG = 10.0
VERTICAL_FPM = 500.0
_EPS = 1e-9

_COUNT_COLUMNS = ["count", "n_interactions", "n_horizontal", "n_vertical", "n_speed",
                  "n_conflict", "n_los"]
_FLOAT_COLUMNS = ["track_dispersion", "speed_dispersion", "share_turning", "share_vertical",
                  "route_deviation_nm"]
METRIC_COLUMNS = GRID_KEYS + _COUNT_COLUMNS + _FLOAT_COLUMNS
RASTER_COLUMNS = GRID_KEYS + ["hotspot_id", "drivers", "intensity"]


def _n_cells(extent: float, step: float) -> int:
    return max(1, math.ceil(round(extent / step, 9)))


@dataclass(frozen=True)
class Grid:
    airspace: Airspace
    duration_s: float
    start_time: datetime
    cell_nm: float = 20
    fl_band: int = 20
    time_bin_s: float = 300
    _geom: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        pts = [to_local(self.airspace.center, lat, lon)
               for lon, lat in self.airspace.polygon.exterior.coords]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        object.__setattr__(self, "_geom", (min(xs), min(ys), max(xs), max(ys)))

    @property
    def origin_nm(self) -> tuple[float, float]:
        """South-west corner of the airspace bounds in local NM."""
        return self._geom[0], self._geom[1]

    @property
    def shape(self) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = self._geom
        fl = self.airspace
        return (_n_cells(x1 - x0, self.cell_nm), _n_cells(y1 - y0, self.cell_nm),
                _n_cells(fl.fl_max - fl.fl_min, self.fl_band),
                _n_cells(self.duration_s, self.time_bin_s))

    def _seconds(self, timestamp) -> np.ndarray:
        ts = pd.to_datetime(pd.Series(np.asarray(timestamp)), utc=True)
        start = pd.Timestamp(self.start_time)
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        return (ts - start).dt.total_seconds().to_numpy(dtype=float)

    def index(self, lat, lon, alt_ft, timestamp):
        """(ix, iy, iz, it, inside); a point on the grid's upper edge is in the last cell."""
        lat = np.asarray(lat, dtype=float)
        lon = np.asarray(lon, dtype=float)
        lat0, lon0 = self.airspace.center
        x = (lon - lon0) * 60.0 * math.cos(math.radians(lat0))
        y = (lat - lat0) * 60.0
        x0, y0, x1, y1 = self._geom
        fl = np.asarray(alt_ft, dtype=float) / 100.0
        t = self._seconds(timestamp)
        nx, ny, nz, nt = self.shape
        axes = [(x - x0, x1 - x0, self.cell_nm, nx), (y - y0, y1 - y0, self.cell_nm, ny),
                (fl - self.airspace.fl_min, self.airspace.fl_max - self.airspace.fl_min,
                 self.fl_band, nz),
                (t, self.duration_s, self.time_bin_s, nt)]
        inside = np.ones(len(x), dtype=bool)
        idx = []
        for rel, extent, step, n in axes:
            rel = np.round(rel, 9)
            inside &= (rel >= 0) & (rel <= round(extent, 9))
            idx.append(np.clip(np.floor(np.where(inside, rel, 0) / step).astype(np.int64),
                               0, n - 1))
        return idx[0], idx[1], idx[2], idx[3], inside

    def cell_polygon(self, ix: int, iy: int) -> Polygon:
        x0, y0, x1, y1 = self._geom
        xa, xb = x0 + ix * self.cell_nm, min(x0 + (ix + 1) * self.cell_nm, x1)
        ya, yb = y0 + iy * self.cell_nm, min(y0 + (iy + 1) * self.cell_nm, y1)
        c = self.airspace.center
        corners = [(xa, ya), (xb, ya), (xb, yb), (xa, yb)]
        return Polygon([(lon, lat) for lat, lon in (to_latlon(c, x, y) for x, y in corners)])


def _empty_metrics() -> pd.DataFrame:
    cols = {c: pd.Series([], dtype=np.int64) for c in GRID_KEYS + _COUNT_COLUMNS}
    cols.update({c: pd.Series([], dtype=float) for c in _FLOAT_COLUMNS})
    return pd.DataFrame(cols)[METRIC_COLUMNS]


def _route_deviation(traj: pd.DataFrame, x: np.ndarray, y: np.ndarray, grid: Grid,
                     planned: list[Flight]) -> np.ndarray:
    """Distance (NM) from each sample to its aircraft's planned polyline; NaN if unplanned."""
    center = grid.airspace.center
    routes = {}
    for f in planned:
        pts = getattr(f, "planned_route", None) or f.route
        routes[f.callsign] = np.array([to_local(center, p.lat, p.lon) for p in pts])
    dev = np.full(len(traj), np.nan)
    for cs, rows in traj.groupby("callsign", sort=False).indices.items():
        route = routes.get(cs)
        if route is None or len(route) == 0:
            continue
        px, py = x[rows][:, None], y[rows][:, None]
        if len(route) == 1:
            dev[rows] = np.hypot(px - route[0, 0], py - route[0, 1])[:, 0]
            continue
        ax, ay = route[:-1, 0][None, :], route[:-1, 1][None, :]
        dx, dy = route[1:, 0][None, :] - ax, route[1:, 1][None, :] - ay
        len2 = dx * dx + dy * dy
        u = np.where(len2 > 0, ((px - ax) * dx + (py - ay) * dy) / np.where(len2 > 0, len2, 1), 0)
        u = np.clip(u, 0.0, 1.0)
        dev[rows] = np.hypot(px - (ax + u * dx), py - (ay + u * dy)).min(axis=1)
    return dev


def _trajectory_metrics(traj: pd.DataFrame, grid: Grid, planned) -> pd.DataFrame:
    traj = traj.sort_values("timestamp", kind="stable")
    ix, iy, iz, it, inside = grid.index(traj["latitude"], traj["longitude"], traj["altitude"],
                                        traj["timestamp"])
    lat0, lon0 = grid.airspace.center
    x = (traj["longitude"].to_numpy(float) - lon0) * 60.0 * math.cos(math.radians(lat0))
    y = (traj["latitude"].to_numpy(float) - lat0) * 60.0
    df = pd.DataFrame({
        "ix": ix, "iy": iy, "iz": iz, "it": it, "callsign": traj["callsign"].to_numpy(),
        "gs": traj["groundspeed"].to_numpy(float), "track": traj["track"].to_numpy(float),
        "vertical": np.abs(traj["vertical_rate"].to_numpy(float)) > VERTICAL_FPM,
    })
    rad = np.radians(df["track"])
    df["sin"], df["cos"] = np.sin(rad), np.cos(rad)
    df["dev"] = (_route_deviation(traj, x, y, grid, planned) if planned is not None
                 else np.full(len(df), np.nan))
    df = df[inside]
    if df.empty:
        return _empty_metrics()[GRID_KEYS + ["count"] + _FLOAT_COLUMNS]

    # per aircraft within a cell/bin
    ac = df.groupby(GRID_KEYS + ["callsign"], sort=False).agg(
        gs=("gs", "mean"), first=("track", "first"), last=("track", "last"),
        vertical=("vertical", "any")).reset_index()
    turn = np.abs((ac["last"] - ac["first"] + 180.0) % 360.0 - 180.0) > TURN_DEG
    ac["turning"] = turn
    per_cell = ac.groupby(GRID_KEYS).agg(
        count=("callsign", "size"), speed_dispersion=("gs", lambda s: s.std(ddof=0)),
        share_turning=("turning", "mean"), share_vertical=("vertical", "mean"))
    # per sample
    samples = df.groupby(GRID_KEYS).agg(s=("sin", "mean"), c=("cos", "mean"),
                                        route_deviation_nm=("dev", "mean"))
    samples["track_dispersion"] = 1.0 - np.hypot(samples["s"], samples["c"])
    out = per_cell.join(samples[["track_dispersion", "route_deviation_nm"]]).reset_index()
    return out


def _interaction_counts(inter: pd.DataFrame, grid: Grid) -> pd.DataFrame:
    ix, iy, iz, it, inside = grid.index(inter["latitude"], inter["longitude"],
                                        inter["altitude"], inter["timestamp"])
    a, b = inter["callsign_a"].to_numpy(), inter["callsign_b"].to_numpy()
    swap = a > b
    flags = ["horizontal", "vertical", "speed", "conflict", "los"]
    df = pd.DataFrame({"ix": ix, "iy": iy, "iz": iz, "it": it,
                       "a": np.where(swap, b, a), "b": np.where(swap, a, b)})
    for f in flags:
        df[f] = inter[f].to_numpy(bool)
    df = df[inside]
    if df.empty:
        return pd.DataFrame(columns=GRID_KEYS + _COUNT_COLUMNS[1:])
    pairs = df.groupby(GRID_KEYS + ["a", "b"], sort=False)[flags].any().reset_index()
    pairs["n_interactions"] = 1
    out = pairs.groupby(GRID_KEYS).agg(
        n_interactions=("n_interactions", "sum"), n_horizontal=("horizontal", "sum"),
        n_vertical=("vertical", "sum"), n_speed=("speed", "sum"),
        n_conflict=("conflict", "sum"), n_los=("los", "sum")).reset_index()
    return out


def grid_metrics(traj: pd.DataFrame, inter: pd.DataFrame, grid: Grid,
                 planned: list[Flight] | None = None) -> pd.DataFrame:
    """One row per non-empty cell/time bin with counts, interaction counts and dispersions."""
    t = _trajectory_metrics(traj, grid, planned) if len(traj) else None
    i = _interaction_counts(inter, grid) if len(inter) else None
    if t is None or t.empty:
        t = pd.DataFrame(columns=GRID_KEYS + ["count"] + _FLOAT_COLUMNS)
    if i is None or i.empty:
        i = pd.DataFrame(columns=GRID_KEYS + _COUNT_COLUMNS[1:])
    if t.empty and i.empty:
        return _empty_metrics()
    t = t.astype({k: np.int64 for k in GRID_KEYS})
    i = i.astype({k: np.int64 for k in GRID_KEYS})
    gm = t.merge(i, on=GRID_KEYS, how="outer")
    for c in _COUNT_COLUMNS:
        gm[c] = gm[c].fillna(0).astype(np.int64)
    for c in _FLOAT_COLUMNS:
        gm[c] = gm[c].astype(float)
    return gm.sort_values(GRID_KEYS).reset_index(drop=True)[METRIC_COLUMNS]


def _span(a: float, b: float, origin: float, step: float, n: int) -> range:
    """Indices of cells [origin + k*step, origin + (k+1)*step) overlapped by [a, b], clipped."""
    lo_f = round((a - origin) / step, 9)
    if b > a:
        lo = math.floor(lo_f)
        hi = math.ceil(round((b - origin) / step, 9)) - 1  # strict: touching the edge excluded
    else:
        lo = hi = math.floor(lo_f)
        if lo_f == n:  # a value on the grid's upper edge belongs to the last cell
            lo = hi = n - 1
    return range(max(lo, 0), min(hi, n - 1) + 1)


def rasterise(hotspots: list[Hotspot], grid: Grid) -> pd.DataFrame:
    """One row per (cell, time bin, hotspot) the hotspot covers."""
    nx, ny, nz, nt = grid.shape
    x0, y0 = grid.origin_nm
    center = grid.airspace.center
    frames = []
    for h in hotspots:
        minlon, minlat, maxlon, maxlat = h.polygon.bounds
        xa, ya = to_local(center, minlat, minlon)
        xb, yb = to_local(center, maxlat, maxlon)
        izs = _span(h.fl_min, h.fl_max, grid.airspace.fl_min, grid.fl_band, nz)
        its = _span(h.t_start, h.t_end, 0.0, grid.time_bin_s, nt)
        if not izs or not its:
            continue
        prepared = prep(h.polygon)
        cells = [(i, j) for i in _span(xa, xb, x0, grid.cell_nm, nx)
                 for j in _span(ya, yb, y0, grid.cell_nm, ny)
                 if prepared.intersects(grid.cell_polygon(i, j))]
        if not cells:
            continue
        cxy = np.array(cells, dtype=np.int64)
        iz_a, it_a = np.array(izs, dtype=np.int64), np.array(its, dtype=np.int64)
        n_c, n_z, n_t = len(cxy), len(iz_a), len(it_a)
        frames.append(pd.DataFrame({
            "ix": np.repeat(cxy[:, 0], n_z * n_t), "iy": np.repeat(cxy[:, 1], n_z * n_t),
            "iz": np.tile(np.repeat(iz_a, n_t), n_c), "it": np.tile(it_a, n_c * n_z),
            "hotspot_id": h.id, "drivers": "+".join(h.drivers), "intensity": float(h.intensity),
        }))
    if not frames:
        out = pd.DataFrame({c: pd.Series([], dtype=np.int64) for c in GRID_KEYS})
        out["hotspot_id"] = pd.Series([], dtype=object)
        out["drivers"] = pd.Series([], dtype=object)
        out["intensity"] = pd.Series([], dtype=float)
        return out[RASTER_COLUMNS]
    return pd.concat(frames, ignore_index=True)[RASTER_COLUMNS]


def count_variability(gm: pd.DataFrame, n_bins: int | None = None) -> pd.DataFrame:
    """Coefficient of variation of count over time bins, zeros included, per cell.

    The bins are 0..n_bins-1 (pass `grid.shape[3]` to count empty bins at the end of the run), or
    0..max(it) of the data when `n_bins` is None.
    """
    cols = ["ix", "iy", "iz", "count_cv"]
    if gm.empty:
        out = pd.DataFrame({c: pd.Series([], dtype=np.int64) for c in cols[:3]})
        out["count_cv"] = pd.Series([], dtype=float)
        return out
    if n_bins is None:
        n_bins = int(gm["it"].max()) + 1
    g = gm.assign(sq=gm["count"].astype(float) ** 2).groupby(["ix", "iy", "iz"])
    mean = g["count"].sum() / n_bins
    var = (g["sq"].sum() / n_bins - mean ** 2).clip(lower=0)
    cv = np.sqrt(var) / mean.where(mean > 0)
    return cv.rename("count_cv").reset_index()

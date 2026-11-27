"""Pairwise interaction metrics derived from recorded trajectories."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely import contains_xy

INTERACTION_COLUMNS = [
    "timestamp", "callsign_a", "callsign_b", "latitude", "longitude", "altitude",
    "h_sep_nm", "v_sep_ft", "closure_kt", "track_diff",
    "horizontal", "vertical", "speed", "conflict", "los",
]

NM_M = 1852.0
TRACK_DIFF_DEG = 20.0
SPEED_DIFF_KT = 35.0
PHASE_FPM = 500.0

# The vertical bound is exclusive, with this tolerance: aircraft exactly `v_ft` apart (three flight levels at
# the default 3000 ft) are never an interaction, whatever the floating-point noise in their altitudes.
V_EDGE_FT = 0.5

_BOOL_COLUMNS = ["horizontal", "vertical", "speed", "conflict", "los"]
_DTYPES = {
    "callsign_a": object, "callsign_b": object,
    "latitude": float, "longitude": float, "altitude": float,
    "h_sep_nm": float, "v_sep_ft": float, "closure_kt": float, "track_diff": float,
    **{c: bool for c in _BOOL_COLUMNS},
}


def phase(vertical_rate_fpm: pd.Series) -> pd.Series:
    """Classify vertical rate as "climb", "level" or "descent" (threshold 500 ft/min)."""
    vr = np.asarray(vertical_rate_fpm, dtype=float)
    out = np.where(vr > PHASE_FPM, "climb", np.where(vr < -PHASE_FPM, "descent", "level"))
    return pd.Series(out, index=vertical_rate_fpm.index, dtype=object)


def _empty(ts_dtype) -> pd.DataFrame:
    cols = {}
    for c in INTERACTION_COLUMNS:
        cols[c] = pd.Series([], dtype=ts_dtype if c == "timestamp" else _DTYPES[c])
    return pd.DataFrame(cols)


def _sample_timestamps(ts: pd.Series, step_s: float) -> np.ndarray:
    """Unique timestamps whose offset from the first one is a multiple of step_s."""
    uniq = ts.drop_duplicates().sort_values()
    offset_s = (uniq - uniq.iloc[0]).dt.total_seconds().to_numpy()
    if len(offset_s) > 1 and np.diff(offset_s).min() > step_s + 1e-6:
        return uniq.tolist()  # sampled more coarsely than step_s: use every sample
    k = np.round(offset_s / step_s)
    keep = np.isclose(offset_s, k * step_s, atol=1e-6)
    return uniq[keep].tolist()


def interactions(traj: pd.DataFrame, conflicts: pd.DataFrame | None = None, *,
                 h_nm: float = 20, v_ft: float = 3000, step_s: float = 30) -> pd.DataFrame:
    """Pairs within h_nm (inclusive) and less than v_ft (exclusive, see V_EDGE_FT) of each other at sample
    times, with their classes."""
    ts_dtype = traj["timestamp"].dtype
    if len(traj) == 0:
        return _empty(ts_dtype)

    lat0 = float(traj["latitude"].mean())
    lon0 = float(traj["longitude"].mean())
    kx = np.cos(np.radians(lat0)) * 60.0  # NM per degree of longitude
    ky = 60.0                              # NM per degree of latitude

    frames = []
    for t in _sample_timestamps(traj["timestamp"], step_s):
        snap = traj[traj["timestamp"] == t]
        snap = snap.drop_duplicates("callsign")
        if len(snap) < 2:
            continue
        x = (snap["longitude"].to_numpy(float) - lon0) * kx
        y = (snap["latitude"].to_numpy(float) - lat0) * ky
        pairs = cKDTree(np.column_stack([x, y])).query_pairs(h_nm, output_type="ndarray")
        if len(pairs) == 0:
            continue
        cs = snap["callsign"].to_numpy(object)
        i, j = pairs[:, 0], pairs[:, 1]
        swap = cs[i] > cs[j]
        i, j = np.where(swap, pairs[:, 1], pairs[:, 0]), np.where(swap, pairs[:, 0], pairs[:, 1])
        # query_pairs' order depends on the process's hash seed: sort so the table is reproducible
        order = np.lexsort((cs[j].astype(str), cs[i].astype(str)))
        i, j = i[order], j[order]

        alt = snap["altitude"].to_numpy(float)
        v_sep = np.abs(alt[i] - alt[j])
        ok = v_sep < v_ft - V_EDGE_FT
        if not ok.any():
            continue
        i, j, v_sep = i[ok], j[ok], v_sep[ok]

        lat = snap["latitude"].to_numpy(float)
        lon = snap["longitude"].to_numpy(float)
        gs = snap["groundspeed"].to_numpy(float)
        trk = np.radians(snap["track"].to_numpy(float))
        vx, vy = gs * np.sin(trk), gs * np.cos(trk)
        dx, dy = x[j] - x[i], y[j] - y[i]
        dist = np.hypot(dx, dy)
        dvx, dvy = vx[j] - vx[i], vy[j] - vy[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            closure = np.where(dist > 0, -(dx * dvx + dy * dvy) / dist, 0.0)

        tdiff = np.abs(snap["track"].to_numpy(float)[i] - snap["track"].to_numpy(float)[j]) % 360.0
        tdiff = np.minimum(tdiff, 360.0 - tdiff)
        ph = phase(snap["vertical_rate"].reset_index(drop=True)).to_numpy(object)

        frames.append(pd.DataFrame({
            "timestamp": t,
            "callsign_a": cs[i], "callsign_b": cs[j],
            "latitude": (lat[i] + lat[j]) / 2, "longitude": (lon[i] + lon[j]) / 2,
            "altitude": (alt[i] + alt[j]) / 2,
            "h_sep_nm": dist,
            "v_sep_ft": v_sep, "closure_kt": closure, "track_diff": tdiff,
            "horizontal": tdiff > TRACK_DIFF_DEG,
            "vertical": ph[i] != ph[j],
            "speed": np.abs(gs[i] - gs[j]) > SPEED_DIFF_KT,
        }))

    if not frames:
        return _empty(ts_dtype)
    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).astype(ts_dtype)

    for kind, col in (("conflict", "conflict"), ("los", "los")):
        out[col] = False
        if conflicts is not None and len(conflicts):
            c = conflicts[conflicts["kind"] == kind]
            if len(c):
                a = np.minimum(c["callsign_a"], c["callsign_b"])
                b = np.maximum(c["callsign_a"], c["callsign_b"])
                keys = set(zip(c["timestamp"], a, b))
                out[col] = [k in keys for k in zip(out["timestamp"], out["callsign_a"], out["callsign_b"])]
    out = out[INTERACTION_COLUMNS]
    return out.astype({k: v for k, v in _DTYPES.items() if v is not object})


def peak_in_airspace(traj: pd.DataFrame, polygon) -> int:
    """Peak number of aircraft simultaneously inside `polygon` ((lon, lat)) over the recorded samples."""
    if traj.empty:
        return 0
    inside = contains_xy(polygon, traj["longitude"].to_numpy(float), traj["latitude"].to_numpy(float))
    sel = traj[inside]
    return int(sel.groupby("timestamp")["callsign"].nunique().max()) if len(sel) else 0


def horizontal_pairs(inter: pd.DataFrame) -> int:
    """Number of distinct aircraft pairs with at least one horizontal interaction."""
    sel = inter[inter["horizontal"]]
    return len(sel[["callsign_a", "callsign_b"]].drop_duplicates())


def interaction_pairs(inter: pd.DataFrame) -> int:
    """Number of distinct aircraft pairs with at least one interaction (of any class or none)."""
    return len(inter[["callsign_a", "callsign_b"]].drop_duplicates())

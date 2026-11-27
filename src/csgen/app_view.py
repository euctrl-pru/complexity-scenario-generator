"""Frames the Streamlit page draws from a run. Pure: pandas/numpy/shapely only (no streamlit, no minisky)."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Callable, NamedTuple, TypeVar

import numpy as np
import pandas as pd
import yaml

from csgen import geo
from csgen.metrics import interaction_pairs, peak_in_airspace

if TYPE_CHECKING:  # csgen.run imports the minisky adapter; keep this module free of it
    from csgen.config import ScenarioConfig
    from csgen.model import Airspace, BlockedArea, Hotspot, Plan
    from csgen.run import Run

T = TypeVar("T")


class RunCache:
    """The page's process-wide run cache: at most `max_entries` values, each kept `ttl_s` after it was stored,
    least recently used evicted first. Thread-safe.

    Sessions keep only keys and look values up with `get`, which never creates an entry: once a value is
    evicted or expired nothing holds it, so resident runs are bounded by the cache alone. A failed generation
    stores nothing.
    """

    def __init__(self, max_entries: int = 4, ttl_s: float = 1800.0, clock: Callable[[], float] | None = None):
        import threading
        import time

        self.max_entries, self.ttl_s = max_entries, ttl_s
        self._clock = clock or time.monotonic
        self._items: dict = {}  # key -> (stored at, value), least recently used first
        self._lock = threading.Lock()

    def get(self, key):
        """The value stored under `key`, or None if it was never stored, was evicted or has expired."""
        with self._lock:
            self._expire()
            item = self._items.pop(key, None)
            if item is None:
                return None
            self._items[key] = item  # now the most recently used
            return item[1]

    def put(self, key, value) -> None:
        with self._lock:
            self._items.pop(key, None)
            self._items[key] = (self._clock(), value)
            self._expire()
            while len(self._items) > self.max_entries:
                self._items.pop(next(iter(self._items)))

    def make_room(self) -> None:
        """Evict least recently used values until one more fits: call before generating a new value, so the
        cache never holds `max_entries` values while another is being made."""
        with self._lock:
            self._expire()
            while self._items and len(self._items) > self.max_entries - 1:
                self._items.pop(next(iter(self._items)))

    def evict(self, key) -> None:
        with self._lock:
            self._items.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            self._expire()
            return len(self._items)

    def _expire(self) -> None:
        now = self._clock()
        for key in [k for k, (t, _) in self._items.items() if now - t > self.ttl_s]:
            del self._items[key]


_RUN_CACHE: RunCache | None = None


def run_cache(max_entries: int | None = None, ttl_s: float | None = None) -> RunCache:
    """The process-wide `RunCache` (created on the first call); given limits replace its current ones."""
    global _RUN_CACHE
    if _RUN_CACHE is None:
        _RUN_CACHE = RunCache()
    if max_entries is not None:
        _RUN_CACHE.max_entries = max_entries
    if ttl_s is not None:
        _RUN_CACHE.ttl_s = ttl_s
    return _RUN_CACHE


# The page's results. Defined here, not in the page script: the script is re-run on every interaction, and a
# class it defines would be a new class each time (an object kept in session state would fail isinstance).
class Generated(NamedTuple):
    """A run plus the light map data the sliders redraw from. Shared between sessions: read-only."""

    run: Run
    points: pd.DataFrame  # track_points(run.trajectories)
    summary: dict


PATH_EVERY_S = 30
HOTSPOT_TABLE_COLUMNS = ["id", "drivers", "FL band", "start", "end", "intensity", "aircraft"]
TIMELINE_COLUMNS = ["id", "label", "driver", "t_start_min", "t_end_min", "intensity", "kind"]
HATCH_NM = 6  # spacing of the hatch lines drawn across a blocked area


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
    """One row per hotspot (`kind` 'hotspot'): its active window in minutes from start, coloured by its first
    driver; then one row per blocked area (`kind` 'closure', id 'closed:<area id>') over the time it is
    closed."""
    rows = [
        [h.id, hotspot_label(h), h.drivers[0], h.t_start / 60, h.t_end / 60, h.intensity, "hotspot"]
        for h in plan.hotspots
    ]
    rows += [
        [f"closed:{a.id}", f"{a.id} / closed", "blocked_area", a.t_start / 60, a.t_end / 60, None, "closure"]
        for a in plan.blocked_areas
    ]
    return pd.DataFrame(rows, columns=TIMELINE_COLUMNS)


def pair_timeline_frame(plans: dict[str, Plan]) -> pd.DataFrame:
    """`timeline_frame` of each variant's plan, one after the other: ids '<variant>:<id>' and labels
    '<VARIANT> · <label>', so each bar names its scope; `variant` says which."""
    frames = []
    for key, plan in plans.items():
        f = timeline_frame(plan)
        f["id"] = [f"{key}:{i}" for i in f["id"]]
        f["label"] = [f"{key.upper()} · {lbl}" for lbl in f["label"]]
        f["variant"] = key
        frames.append(f)
    if not frames:
        return pd.DataFrame(columns=TIMELINE_COLUMNS + ["variant"])
    return pd.concat(frames, ignore_index=True)


def hatch_paths(polygon, spacing_nm: float = HATCH_NM) -> list[list[list[float]]]:
    """Parallel diagonal strokes (south-west to north-east, `spacing_nm` apart) clipped to `polygon`
    ((lon, lat)), as [[lon, lat], [lon, lat]] paths: the "closed" pattern of a blocked area."""
    from shapely.geometry import LineString

    minx, miny, maxx, maxy = polygon.bounds
    kx = geo.NM_PER_DEG_LAT * math.cos(math.radians((miny + maxy) / 2))  # NM per degree of longitude
    w, h = (maxx - minx) * kx, (maxy - miny) * geo.NM_PER_DEG_LAT
    reach = w + h

    def lonlat(x_nm: float, y_nm: float) -> tuple[float, float]:  # NM from the south-west corner
        return minx + x_nm / kx, miny + y_nm / geo.NM_PER_DEG_LAT

    paths = []
    for c in np.arange(-h + spacing_nm / 2, w, spacing_nm):  # the line x - y = c
        cut = LineString([lonlat(c - reach, -reach), lonlat(c + reach, reach)]).intersection(polygon)
        paths += [[list(xy) for xy in g.coords] for g in getattr(cut, "geoms", [cut])
                  if isinstance(g, LineString) and not g.is_empty]
    return paths


def blocked_area_frame(plan: Plan, t_s: float, fl_range: tuple[int, int]) -> pd.DataFrame:
    """Blocked areas whose level band overlaps fl_range: outline, hatch strokes, closed at t_s or not.

    `label_at` is [lon, lat], the centre of the outline's bounding box: the "closed" mark sits on the hatch.
    """
    rows = [
        {
            "id": a.id,
            "fl_min": a.fl_min,
            "fl_max": a.fl_max,
            "t_start_min": a.t_start / 60,
            "t_end_min": a.t_end / 60,
            "active": a.t_start <= t_s <= a.t_end,
            "polygon": [list(c) for c in a.polygon.exterior.coords],
            "hatch": hatch_paths(a.polygon),
            "label_at": [(a.polygon.bounds[0] + a.polygon.bounds[2]) / 2,
                         (a.polygon.bounds[1] + a.polygon.bounds[3]) / 2],
        }
        for a in plan.blocked_areas
        if a.fl_min <= fl_range[1] and a.fl_max >= fl_range[0]
    ]
    return pd.DataFrame(rows, columns=["id", "fl_min", "fl_max", "t_start_min", "t_end_min", "active", "polygon",
                                       "hatch", "label_at"])


def blocked_area_tips(areas: pd.DataFrame) -> pd.Series:
    """Map tooltip per `blocked_area_frame` row, as plain text (see `hotspot_tips`)."""
    tips = [
        f"{i} · blocked area\nFL{int(lo)}–FL{int(hi)} · closed T+{t0:03.0f}–T+{t1:03.0f}"
        + ("" if a else " · open now")
        for i, lo, hi, t0, t1, a in zip(areas["id"], areas["fl_min"], areas["fl_max"], areas["t_start_min"],
                                        areas["t_end_min"], areas["active"])
    ]
    return pd.Series(tips, index=areas.index, dtype=object)


def hatch_frame(areas: pd.DataFrame) -> pd.DataFrame:
    """One row per hatch stroke of a `blocked_area_frame`: `path` and the area's `active` flag."""
    rows = [(p, a) for paths, a in zip(areas["hatch"], areas["active"]) for p in paths]
    return pd.DataFrame(rows, columns=["path", "active"])


def wind_text(plan: Plan) -> str | None:
    """'270°/80 kt' (from where it blows / speed), or None without wind."""
    w = plan.options.wind
    if w is None:
        return None
    return f"{w.direction_deg % 360:03.0f}°/{w.speed_kt:.0f} kt"


def _deck_polygon(polygon) -> list:
    """deck.gl polygon: the outline's [lon, lat] points, or [outline, hole, ...] rings when it has holes (the
    ring around a blocked area)."""
    outline = [list(c) for c in polygon.exterior.coords]
    if not polygon.interiors:
        return outline
    return [outline] + [[list(c) for c in ring.coords] for ring in polygon.interiors]


def hotspot_frame(plan: Plan, t_s: float, fl_range: tuple[int, int]) -> pd.DataFrame:
    """Hotspots whose level band overlaps fl_range: outline coords, id, drivers, intensity, active at t_s.

    `polygon` is the outline, or the outline and its holes (see `_deck_polygon`). `driver` is the first
    driver (the one the hotspot is coloured by); `label` lists them all;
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
            "polygon": _deck_polygon(h.polygon),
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
    """Aircraft flown, peak simultaneous inside the airspace (a pair's `peak_count`), and distinct aircraft
    pairs that interacted, were in predicted conflict and lost separation; warnings."""
    traj = run.trajectories
    return {
        "aircraft": int(traj["callsign"].nunique()),
        "peak_in_airspace": peak_in_airspace(traj, run.plan.airspace.polygon),
        "interactions": interaction_pairs(run.interactions),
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
    """One row of text per block for the read-only parameter table; modifiers as `type(field=value, ...)`.
    A pair's blocks come variant by variant, with a leading `variant` column."""
    groups = [(None, cfg.blocks)] if cfg.variants is None else list(cfg.variants.items())
    rows = []
    for key, blocks in groups:
        for b in blocks:
            d = b.model_dump(mode="json")
            mods = d.pop("modifiers", [])
            row = ({} if key is None else {"variant": key}) | {k: str(v) for k, v in d.items()}
            row["modifiers"] = "; ".join(_modifier_text(m) for m in mods)
            rows.append(row)
    return pd.DataFrame(rows)


def next_frame(t_min: int, duration_min: int, step_min: int = 1) -> tuple[int, bool]:
    """The time of the animation's next frame and whether it keeps playing: it stops at the end of the run."""
    t = min(t_min + step_min, duration_min)
    return t, t < duration_min


def block_types(cfg: ScenarioConfig) -> tuple[list[str], list[str]]:
    """The block types and the modifier types a config uses (all variants of a pair), each once, in order."""
    blocks = cfg.blocks if cfg.variants is None else [b for v in cfg.variants.values() for b in v]
    return (list(dict.fromkeys(b.type for b in blocks)),
            list(dict.fromkeys(m.type for b in blocks for m in b.modifiers)))


MATCH_LABELS = {"peak_count": "peak aircraft in the airspace", "interaction_pairs": "horizontal interaction pairs"}


def variant_captions(cfg: ScenarioConfig) -> dict[str, str]:
    """A line per variant naming what it is made of: its block types ('stream × 5', 'disorder'), and where
    both variants have the same blocks, the parameters that tell them apart ('crossing · angle 90')."""
    out = {}
    dumps = {k: [b.model_dump(mode="json") for b in blocks] for k, blocks in cfg.variants.items()}
    same_shape = len({tuple((d["type"], d["id"]) for d in v) for v in dumps.values()}) == 1
    for key, blocks in dumps.items():
        types = list(dict.fromkeys(d["type"] for d in blocks))
        counts = {t: sum(d["type"] == t for d in blocks) for t in types}
        text = ", ".join(t if n == 1 else f"{t} × {n}" for t, n in counts.items()) or "no blocks"
        if same_shape:
            others = [v for k, v in dumps.items() if k != key]
            diffs = [f"{f} {_short(d[f])}" for i, d in enumerate(blocks) for f in d
                     if f not in ("id", "type") and any(o[i].get(f) != d[f] for o in others)]
            if diffs:
                text += " · " + ", ".join(dict.fromkeys(diffs))
        out[key] = text
    return out


def _short(v) -> str:
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def match_tiles(report: dict) -> list[tuple[str, str]]:
    """Stat tiles for a match report: the value per variant, then the relative difference."""
    items = [(f"{key.upper()}", str(v)) for key, v in report["values"].items()]
    return items + [("Rel. diff", f"{report['relative_difference']:.1%}")]


def local_command(name: str, *, seed: int, intensity: float, duration_min: float, resolution: bool) -> str:
    """The `csgen generate` command that runs what the controls are set to, for the cap message."""
    return (f"csgen generate {name} --seed {seed} --intensity {intensity:g} --duration-min {duration_min:g} "
            f"{'--resolution' if resolution else '--no-resolution'}")


def mode_text(cap) -> str:
    """How the app runs, for its readout: 'HOSTED · cap 250 / 3 h' with a size cap (`csgen.cap.Cap`),
    'LOCAL · no cap' without one."""
    if cap is None:
        return "LOCAL · no cap"
    return f"HOSTED · cap {cap.max_simultaneous} / {cap.max_duration_h:g} h"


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

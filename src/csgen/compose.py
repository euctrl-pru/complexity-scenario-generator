"""Compose a scenario config into a plan: build every block, then merge flights and labels."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np

from shapely.geometry import LineString, Point, Polygon

from csgen.cap import Cap, CapExceeded
from csgen.config import BlockBase, BlockedAreaConfig, ConfigError, ScenarioConfig, WindConfig, effective_intensity
from csgen.model import Airspace, BlockedArea, Flight, Hotspot, Options, Plan, Wind
from csgen.check import planned_conflicts
from csgen.timing import leg_times, levels_at, positions_at, t_end
from csgen.reroute import (
    MOVED_OUT, REROUTED_OUT, RING_NM, apply_blocked_areas, area_hotspot, latlon_polygon, planned_inside,
    prune_hotspots, rejoin_time,
)

EXTEND_NM = 20  # routes start and end this far outside the boundary
DEL_MARGIN_S = 300  # a flight is deleted this long after its planned end (slack for the simulator running late)


def t_delete(flight: Flight, airspace: Airspace, wind: Wind | None) -> float:
    """When the simulator deletes the flight: DEL_MARGIN_S after its planned end, or at the planned end when
    its route ends inside the airspace (a disorder region's chord), where flying on past its last point would
    put unplanned traffic in the scored airspace."""
    last = flight.route[-1]
    inside = airspace.polygon.contains(Point(last.lon, last.lat))
    return t_end(flight, wind) + (0.0 if inside else DEL_MARGIN_S)


_VOWELS = set("AEIOU")


def _base_prefix(block_id: str) -> str:
    """Up to 3 uppercase letters: first letter, then consonants ('crossing' -> 'CRS')."""
    letters = [c for c in block_id.upper() if "A" <= c <= "Z"]
    if not letters:
        return "AC"
    picked = [letters[0]] + [c for c in letters[1:] if c not in _VOWELS]
    if len(picked) < 3:
        picked += [c for c in letters[1:] if c in _VOWELS]
    return "".join(picked[:3])


@dataclass
class Ctx:
    cfg: ScenarioConfig
    airspace: Airspace
    duration_s: float
    rng: np.random.Generator
    wind: Wind | None
    # Burst size each block's bunched streams actually got (the smallest over its streams).
    effective_burst: dict[str, int] = field(default_factory=dict)
    # With a hosted cap: the cap, and the number of flights at which building stops (`Cap.max_flights`).
    cap: Cap | None = None
    max_flights: int | None = None
    _prefixes: dict[str, str] = field(default_factory=dict, repr=False)
    _counters: dict[str, int] = field(default_factory=dict, repr=False)
    _issued: set[str] = field(default_factory=set, repr=False)

    def _prefix(self, block_id: str) -> str:
        if block_id not in self._prefixes:
            base = _base_prefix(block_id)
            taken = set(self._prefixes.values())
            prefix, n = base, 0
            while prefix in taken:
                n += 1
                prefix = base[: 3 - len(str(n))] + str(n)
            self._prefixes[block_id] = prefix
        return self._prefixes[block_id]

    def callsign(self, block_id: str) -> str:
        """Unique across the plan: block prefix plus a counter of at least 3 digits. Every flight gets its
        callsign here, so this is also where a plan far beyond the hosted cap stops being built."""
        if self.max_flights is not None and len(self._issued) >= self.max_flights:
            raise CapExceeded(None, self.duration_s / 3600.0, self.cap, total=self.max_flights)
        prefix = self._prefix(block_id)
        while True:
            n = self._counters.get(block_id, 0) + 1
            self._counters[block_id] = n
            name = f"{prefix}{n:03d}"
            if name not in self._issued:
                self._issued.add(name)
                return name


@dataclass
class BlockOutput:
    flights: list[Flight] = field(default_factory=list)
    hotspots: list[Hotspot] = field(default_factory=list)


_BUILDERS: dict[str, Callable[[BlockBase, Ctx], BlockOutput]] = {}
_VALIDATORS: dict[str, Callable[[ScenarioConfig, BlockBase], None]] = {}


def register(type_name: str, validate: Callable[[ScenarioConfig, BlockBase], None] | None = None) -> Callable:
    """Decorator for `build(cfg_block, ctx) -> BlockOutput`; `validate(cfg, block)` raises ConfigError."""

    def deco(build: Callable[[BlockBase, Ctx], BlockOutput]):
        _BUILDERS[type_name] = build
        if validate is not None:
            _VALIDATORS[type_name] = validate
        return build

    return deco


def _wind_config(cfg: ScenarioConfig) -> WindConfig | None:
    w = cfg.options.wind
    return WindConfig.model_validate(w) if isinstance(w, dict) else w


def wind_of(cfg: ScenarioConfig) -> Wind | None:
    w = _wind_config(cfg)
    if w is None:
        return None
    return Wind(w.direction_deg, w.speed_at(effective_intensity(cfg, w)))


def _wind_hotspot(cfg: ScenarioConfig, airspace: Airspace, duration_s: float, wind: Wind,
                  flights: list[Flight], taken: set[str]) -> Hotspot:
    """The whole airspace, every level, the whole run."""
    hid = "wind" if "wind" not in taken else "options.wind"
    return Hotspot(
        id=hid, block_id=hid, drivers=["wind"], polygon=airspace.polygon,
        fl_min=airspace.fl_min, fl_max=airspace.fl_max, t_start=0.0, t_end=duration_s,
        intensity=effective_intensity(cfg, _wind_config(cfg)),
        params={"direction_deg": wind.direction_deg, "speed_kt": wind.speed_kt, "no_drift_check": True},
        callsigns=[f.callsign for f in flights],
    )


def _area_local_polygon(cfg: ScenarioConfig, a: BlockedAreaConfig) -> Polygon:
    if a.polygon is not None:
        poly = Polygon(a.polygon)
        if not poly.is_valid or poly.area <= 0:
            raise ConfigError(f"{a.id}.polygon: not a valid simple polygon")
        return poly
    return Point(a.center).buffer(a.radius_at(effective_intensity(cfg, a)), quad_segs=12)


def blocked_areas_of(cfg: ScenarioConfig, airspace: Airspace, duration_s: float) -> list[BlockedArea]:
    """The config's blocked areas in (lon, lat), with the airspace band and run end filled in."""
    areas = []
    for a in cfg.blocked_areas:
        poly = latlon_polygon(_area_local_polygon(cfg, a), airspace.center)
        if not poly.intersects(airspace.polygon):
            field = "polygon" if a.polygon is not None else "center"
            raise ConfigError(f"{a.id}.{field}: the blocked area lies wholly outside the airspace")
        fl_min = airspace.fl_min if a.fl_min is None else a.fl_min
        fl_max = airspace.fl_max if a.fl_max is None else a.fl_max
        for name, fl in (("fl_min", fl_min), ("fl_max", fl_max)):
            if not airspace.fl_min <= fl <= airspace.fl_max:
                raise ConfigError(f"{a.id}.{name}: FL{fl} is outside the airspace band "
                                  f"FL{airspace.fl_min}-FL{airspace.fl_max}")
        t0 = a.t_start_min * 60.0
        t1 = duration_s if a.t_end_min is None else min(a.t_end_min * 60.0, duration_s)
        areas.append(BlockedArea(a.id, poly, fl_min, fl_max, t0, max(t0, t1), a.margin_nm))
    return areas


def _apply_areas(cfg: ScenarioConfig, airspace: Airspace, areas: list[BlockedArea], wind: Wind | None,
                 flights: list[Flight], hotspots: list[Hotspot], warnings: list[str]):
    """Reroute around the areas, keep the block hotspots true to the rerouted flights, label each area."""
    ring_nm: dict[str, float] = {}
    flights, rerouted = apply_blocked_areas(flights, areas, airspace, wind, warnings, ring_nm)
    moved = {cs for css in rerouted.values() for cs in css}
    hotspots = prune_hotspots(hotspots, flights, moved, wind, warnings) if moved else hotspots
    for a, area in zip(cfg.blocked_areas, areas):
        if not rerouted[a.id]:
            if not any(planned_inside(f, area.polygon, area.fl_min, area.fl_max, area.t_start, area.t_end, wind)
                       for f in flights):
                warnings.append(f"{a.id}: no flight is planned through the blocked area while it is active")
            continue
        params = {
            "radius_nm": None if a.polygon is not None else a.radius_at(effective_intensity(cfg, a)),
            "margin_nm": a.margin_nm, "t_start_min": a.t_start_min, "t_end_min": a.t_end_min,
            "settle_min": a.settle_min, "n_rerouted": len(rerouted[a.id]),
        }
        others = [b for b in areas if b is not area]
        mine = set(rerouted[a.id])
        back = max(rejoin_time(f, wind) for f in flights if f.callsign in mine)
        hotspots.append(area_hotspot(area, airspace, a.settle_min * 60.0, effective_intensity(cfg, a),
                                     rerouted[a.id], params, ring_nm.get(a.id, RING_NM), others,
                                     t_end=min(cfg.duration_min * 60.0, back)))
    return flights, hotspots


CREATION_SEP_NM = 5.0
CREATION_SEP_FL = 10  # 1000 ft
CREATION_LOSS_WARN = 0.05  # a block losing more than this share of its flights to the creation rule is warned about
NOTE_MAX_CALLSIGNS = 10
_CREATION_ROWS = 2_000_000  # planned positions held at once by `drop_creation_conflicts` (about 100 MB)


def left_airspace_time(flight: Flight, airspace: Airspace, wind: Wind | None) -> float:
    """Planned time the flight leaves the airspace for the last time: its planned end when its route ends
    inside, its creation when its route never enters (a warm-started flight already in its run-out)."""
    times = leg_times(flight, wind)
    route, poly = flight.route, airspace.polygon
    if poly.contains(Point(route[-1].lon, route[-1].lat)):
        return times[-1]
    for i in range(len(route) - 1, 0, -1):
        a, b = route[i - 1], route[i]
        leg = LineString([(a.lon, a.lat), (b.lon, b.lat)])
        inside = leg.intersection(poly)
        if inside.is_empty or leg.length == 0:
            continue
        coords = [c for g in getattr(inside, "geoms", [inside]) for c in g.coords]
        frac = max(leg.project(Point(c), normalized=True) for c in coords)
        return times[i - 1] + frac * (times[i] - times[i - 1])
    return times[0]


def drop_creation_conflicts(flights: list[Flight], wind: Wind | None,
                            airspace: Airspace | None = None) -> tuple[list[Flight], list[Flight]]:
    """(kept, dropped): in order, a flight is dropped when, at its creation, a flight kept before it is within
    CREATION_SEP_NM and less than CREATION_SEP_FL of it. "Before it" is a flight created at the same instant
    (earlier in the list), or one created earlier that has not yet left the airspace for good
    (`left_airspace_time`; its planned end when no `airspace` is given): an aircraft in its run-out beyond the
    boundary, about to be deleted, does not block a creation.

    An aircraft appearing inside another's protected zone is an artefact of the warm start and of blocks
    sharing reference times, not designed complexity (and minisky's conflict resolution fails on it).

    Memory is bounded: planned positions are computed for a run of creation instants at a time
    (`_CREATION_ROWS` rows), whatever the number of flights."""
    if not flights:
        return [], []
    entries = np.array([f.t_entry for f in flights])
    if airspace is None:
        until = np.array([t_end(f, wind) for f in flights])
    else:
        until = np.array([left_airspace_time(f, airspace, wind) for f in flights])
    until = np.maximum(until, entries)  # a flight is there at its own creation
    times = np.unique(entries)
    lo = np.searchsorted(times, entries, side="left")
    hi = np.searchsorted(times, until, side="right")  # the flight is airborne at times[lo:hi]
    per_instant = np.zeros(len(times) + 1, dtype=np.int64)
    np.add.at(per_instant, lo, 1)
    np.add.at(per_instant, hi, -1)
    rows_before = np.concatenate([[0], np.cumsum(np.cumsum(per_instant)[:-1])])  # rows of instants < k
    alive = np.ones(len(flights), dtype=bool)
    k0 = 0
    while k0 < len(times):
        k1 = int(np.searchsorted(rows_before, rows_before[k0] + _CREATION_ROWS, side="right")) - 1
        k1 = min(max(k1, k0 + 1), len(times))
        _drop_in_chunk(flights, wind, entries, times, lo, hi, k0, k1, alive)
        k0 = k1
    return ([f for f, a in zip(flights, alive) if a], [f for f, a in zip(flights, alive) if not a])


def _drop_in_chunk(flights: list[Flight], wind: Wind | None, entries: np.ndarray, times: np.ndarray,
                   lo: np.ndarray, hi: np.ndarray, k0: int, k1: int, alive: np.ndarray) -> None:
    """Apply the creation rule at the creation instants times[k0:k1], clearing `alive` for dropped flights."""
    rows_k, rows_i, rows_lat, rows_lon, rows_fl = [], [], [], [], []
    for i in np.flatnonzero((lo < k1) & (hi > k0)):
        a, b = max(int(lo[i]), k0), min(int(hi[i]), k1)
        ts = times[a:b]
        lat, lon = positions_at(flights[i], ts, wind)
        rows_k.append(np.arange(a, b))
        rows_i.append(np.full(b - a, i))
        rows_lat.append(lat)
        rows_lon.append(lon)
        rows_fl.append(levels_at(flights[i], ts, wind))
    k, idx, lat, lon, fl = (np.concatenate(v) for v in (rows_k, rows_i, rows_lat, rows_lon, rows_fl))
    order = np.argsort(k, kind="stable")  # rows of one instant keep the flights' order
    k, idx, lat, lon, fl = k[order], idx[order], lat[order], lon[order], fl[order]
    bounds = np.searchsorted(k, np.arange(k0, k1 + 1))
    for n, t in enumerate(times[k0:k1]):
        g = slice(bounds[n], bounds[n + 1])
        gi, glat, glon, gfl = idx[g], lat[g], lon[g], fl[g]
        created = np.flatnonzero(entries[gi] == t)
        if len(gi) < 2:
            continue
        for r in created:  # in plan order
            c = gi[r]
            others = alive[gi] & (gi != c) & ((entries[gi] < t) | (gi < c))
            if not others.any():
                continue
            dx = (glon[others] - glon[r]) * 60.0 * np.cos(np.radians(glat[r]))
            dy = (glat[others] - glat[r]) * 60.0
            close = (np.hypot(dx, dy) < CREATION_SEP_NM) & (np.abs(gfl[others] - gfl[r]) < CREATION_SEP_FL)
            if close.any():
                alive[c] = False


def _drop_from_hotspots(dropped: list[Flight], hotspots: list[Hotspot]) -> list[str]:
    """Take the dropped flights out of every hotspot (counted in `params["n_dropped_at_creation"]`); the note,
    which names at most NOTE_MAX_CALLSIGNS of them."""
    if not dropped:
        return []
    gone = {f.callsign for f in dropped}
    for h in hotspots:
        n = sum(cs in gone for cs in h.callsigns)
        if n:
            h.callsigns = [cs for cs in h.callsigns if cs not in gone]
            h.params["n_dropped_at_creation"] = n
    names = ", ".join(f.callsign for f in dropped[:NOTE_MAX_CALLSIGNS])
    if len(dropped) > NOTE_MAX_CALLSIGNS:
        names += f" … and {len(dropped) - NOTE_MAX_CALLSIGNS} more"
    return [f"{len(dropped)} flight(s) not created: each would have appeared within {CREATION_SEP_NM:g} NM and "
            f"{CREATION_SEP_FL * 100} ft of another aircraft: {names}"]


def _creation_loss_warnings(kept: list[Flight], dropped: list[Flight]) -> list[str]:
    """One warning per block that lost more than CREATION_LOSS_WARN of its flights to the creation rule."""
    built: dict[str, int] = {}
    lost: dict[str, int] = {}
    for f in kept + dropped:
        built[f.block_id] = built.get(f.block_id, 0) + 1
    for f in dropped:
        lost[f.block_id] = lost.get(f.block_id, 0) + 1
    return [
        f"{block_id}: {n} of its {built[block_id]} flights were not created (each would have appeared within "
        f"{CREATION_SEP_NM:g} NM and {CREATION_SEP_FL * 100} ft of another aircraft), so the block has less "
        "traffic than configured"
        for block_id, n in lost.items() if n > CREATION_LOSS_WARN * built[block_id]
    ]


def entered_airspace_time(flight: Flight, airspace: Airspace, wind: Wind | None) -> float:
    """Planned time the flight first is inside the airspace: its creation when it is created inside (warm
    start), its planned end when its route never enters."""
    times = leg_times(flight, wind)
    route, poly = flight.route, airspace.polygon
    if poly.contains(Point(route[0].lon, route[0].lat)):
        return times[0]
    for i in range(1, len(route)):
        a, b = route[i - 1], route[i]
        leg = LineString([(a.lon, a.lat), (b.lon, b.lat)])
        inside = leg.intersection(poly)
        if inside.is_empty or leg.length == 0:
            continue
        coords = [c for g in getattr(inside, "geoms", [inside]) for c in g.coords]
        frac = min(leg.project(Point(c), normalized=True) for c in coords)
        return times[i - 1] + frac * (times[i] - times[i - 1])
    return times[-1]


def _clock(t_s: float) -> str:
    minutes, seconds = divmod(int(round(t_s)), 60)
    return f"T+{minutes:02d}:{seconds:02d}"


def label_sanity(hotspots: list[Hotspot], flights: list[Flight], dropped: list[Flight], duration_s: float,
                 warnings: list[str]) -> list[Hotspot]:
    """The last pass over the labels, after the creation rule: every hotspot left claims traffic that is there.

    - Parameters that count or list flights follow the flights not created: `n_moved_out`, `n_rerouted_out`,
      `n_rerouted`, a modifier's `replaced`, `shifted`, `skipped_above_ceiling` and `achieved_share` (the share
      of the block's remaining flights).
    - Windows are clipped to the run, [0, duration].
    - A hotspot with no flight left, with a window that is empty after clipping, or with an empty footprint
      is dropped, with a warning that says which and why."""
    gone = {f.callsign for f in dropped}
    per_block: dict[str, int] = {}
    for f in flights:
        per_block[f.block_id] = per_block.get(f.block_id, 0) + 1

    def refresh(params: dict, block_id: str) -> None:
        for key in ("replaced", "skipped_above_ceiling"):
            if key in params:
                params[key] = {cs: v for cs, v in params[key].items() if cs not in gone}
        if "shifted" in params:
            params["shifted"] = [cs for cs in params["shifted"] if cs not in gone]
        if "achieved_share" in params:
            changed = params["replaced"] if "replaced" in params else params.get("shifted", [])
            n = per_block.get(block_id, 0)
            params["achieved_share"] = len(changed) / n if n else 0.0

    kept = []
    for h in hotspots:
        for key, count in ((MOVED_OUT, "n_moved_out"), (REROUTED_OUT, "n_rerouted_out")):
            names = h.params.pop(key, None)
            if names is not None and gone:
                h.params[count] = sum(cs not in gone for cs in names)
        if gone:
            if "n_rerouted" in h.params:
                h.params["n_rerouted"] = len(h.callsigns)
            refresh(h.params, h.block_id)
            for m in h.params.get("modifiers", []):
                refresh(m, h.block_id)
        t0, t1 = h.t_start, h.t_end
        h.t_start, h.t_end = max(0.0, t0), min(duration_s, t1)
        if not h.callsigns:
            n = h.params.get("n_dropped_at_creation", 0) + h.params.get("n_moved_out", 0)
            why = f" ({n} moved to another level or not created)" if n else ""
            warnings.append(f"{h.id}: hotspot dropped: no flight is left in it{why}")
        elif not h.t_start < h.t_end:
            warnings.append(f"{h.id}: hotspot dropped: its window ({_clock(t0)} to {_clock(t1)}) lies outside the "
                            f"run (T+00:00 to {_clock(duration_s)})")
        elif h.polygon.is_empty:
            warnings.append(f"{h.id}: hotspot dropped: its footprint lies outside the airspace")
        else:
            kept.append(h)
    return kept


EARLY_CAP_MARGIN = 1.1  # see `compose`


def peak_simultaneous(flights: list[Flight], airspace: Airspace, wind: Wind | None, duration_s: float) -> int:
    """Max simultaneous aircraft, each counted from t_entry to its deletion (`t_delete`, half-open)."""
    events: list[tuple[float, int]] = []
    for f in flights:
        if f.t_entry >= duration_s:
            continue  # never created
        events.append((f.t_entry, 1))
        events.append((t_delete(f, airspace, wind), -1))
    events.sort()  # at equal times the departure (-1) sorts before the arrival (+1)
    peak = cur = 0
    for _, d in events:
        cur += d
        peak = max(peak, cur)
    return peak


def compose(cfg: ScenarioConfig, cap: Cap | None = None) -> Plan:
    """The plan of `cfg`. With a `cap` (the hosted app), a plan far too large is refused with CapExceeded
    before the passes whose cost grows with its size (rerouting, the creation rule, the planned-conflict
    check): one longer than the cap allows, one with more than `cap.max_flights` flights, or one whose built
    flights put more than EARLY_CAP_MARGIN times the cap's aircraft in the air at once. A plan that passes may
    still be just over the cap: `run.check_cap` decides that on the finished plan."""
    import csgen.blocks  # noqa: F401  (registers the block builders)
    from csgen.modifiers import apply_modifiers, validate_modifiers

    a = cfg.airspace
    airspace = Airspace.rectangle(a.center, a.width_nm, a.height_nm, a.fl_min, a.fl_max)
    for block in cfg.blocks:
        if block.type not in _BUILDERS:
            raise ConfigError(f"{block.id}.type: no builder registered for block type {block.type!r}")
        if block.type in _VALIDATORS:
            _VALIDATORS[block.type](cfg, block)
        validate_modifiers(cfg, block)
    duration_s = cfg.duration_min * 60.0
    if cap is not None and duration_s / 3600.0 > cap.max_duration_h:
        raise CapExceeded(None, duration_s / 3600.0, cap)
    if cap is not None and cfg.options.sim_dt_s < cap.min_step_s:  # sample_s is a multiple of sim_dt_s
        raise ConfigError(
            f"options.sim_dt_s: the hosted limit is {cap.min_step_s:g} s or more, got {cfg.options.sim_dt_s:g}. "
            "Run `csgen generate` locally to remove the limit."
        )
    areas = blocked_areas_of(cfg, airspace, duration_s)

    wind = wind_of(cfg)
    o = cfg.options
    options = Options(
        resolution=o.resolution, sim_dt_s=o.sim_dt_s, sample_s=o.sample_s,
        start_time=datetime.fromisoformat(o.start_time), wind=wind,
    )
    ctx = Ctx(cfg, airspace, duration_s, np.random.default_rng(cfg.seed), wind, cap=cap,
              max_flights=None if cap is None else cap.max_flights(duration_s / 3600.0))
    flights: list[Flight] = []
    hotspots: list[Hotspot] = []
    for block in cfg.blocks:
        out = apply_modifiers(block, _BUILDERS[block.type](block, ctx), ctx)
        flights += out.flights
        hotspots += out.hotspots
    if cap is not None:
        peak = peak_simultaneous(flights, airspace, wind, duration_s)
        if peak > EARLY_CAP_MARGIN * cap.max_simultaneous:
            raise CapExceeded(peak, duration_s / 3600.0, cap)
    warnings: list[str] = []
    if areas:
        flights, hotspots = _apply_areas(cfg, airspace, areas, wind, flights, hotspots, warnings)
    if wind is not None and wind.speed_kt > 0:
        taken = {b.id for b in cfg.blocks} | {x.id for x in cfg.blocked_areas}
        hotspots.append(_wind_hotspot(cfg, airspace, duration_s, wind, flights, taken))
    flights.sort(key=lambda f: (f.t_entry, f.callsign))
    flights, dropped = drop_creation_conflicts(flights, wind, airspace)
    notes = _drop_from_hotspots(dropped, hotspots)
    warnings += _creation_loss_warnings(flights, dropped)
    hotspots = label_sanity(hotspots, flights, dropped, duration_s, warnings)
    plan = Plan(cfg.name, cfg.seed, airspace, duration_s, flights, hotspots, areas, options, warnings, notes)
    plan.warnings += planned_conflicts(plan)
    return plan

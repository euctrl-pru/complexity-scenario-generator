"""Compose a scenario config into a plan: build every block, then merge flights and labels."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np

from shapely.geometry import Point, Polygon

from csgen.config import BlockBase, BlockedAreaConfig, ConfigError, ScenarioConfig, WindConfig, effective_intensity
from csgen.model import Airspace, BlockedArea, Flight, Hotspot, Options, Plan, Wind
from csgen.check import planned_conflicts
from csgen.timing import levels_at, positions_at, t_end
from csgen.reroute import (
    RING_NM, apply_blocked_areas, area_hotspot, latlon_polygon, planned_inside, prune_hotspots, rejoin_time,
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
        """Unique across the plan: block prefix plus a counter of at least 3 digits."""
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


def drop_creation_conflicts(flights: list[Flight], wind: Wind | None) -> tuple[list[Flight], list[Flight]]:
    """(kept, dropped): in order, a flight is dropped when, at its creation, a flight kept before it is
    airborne (or created at the same instant) within CREATION_SEP_NM and less than CREATION_SEP_FL of it.

    An aircraft appearing inside another's protected zone is an artefact of the warm start and of blocks
    sharing reference times, not designed complexity (and minisky's conflict resolution fails on it)."""
    if not flights:
        return [], []
    entries = np.array([f.t_entry for f in flights])
    times = np.unique(entries)
    # each flight's planned position at every creation instant of its life, in one vectorised call
    rows_k, rows_i, rows_lat, rows_lon, rows_fl = [], [], [], [], []
    for i, f in enumerate(flights):
        lo = int(np.searchsorted(times, f.t_entry, side="left"))
        hi = int(np.searchsorted(times, t_end(f, wind), side="right"))
        if hi <= lo:
            continue
        ts = times[lo:hi]
        lat, lon = positions_at(f, ts, wind)
        rows_k.append(np.arange(lo, hi))
        rows_i.append(np.full(hi - lo, i))
        rows_lat.append(lat)
        rows_lon.append(lon)
        rows_fl.append(levels_at(f, ts, wind))
    k, idx, lat, lon, fl = (np.concatenate(v) for v in (rows_k, rows_i, rows_lat, rows_lon, rows_fl))
    order = np.argsort(k, kind="stable")
    k, idx, lat, lon, fl = k[order], idx[order], lat[order], lon[order], fl[order]
    bounds = np.searchsorted(k, np.arange(len(times) + 1))
    alive = np.ones(len(flights), dtype=bool)
    for t_k in range(len(times)):
        g = slice(bounds[t_k], bounds[t_k + 1])
        gi, glat, glon, gfl = idx[g], lat[g], lon[g], fl[g]
        created = np.flatnonzero(entries[gi] == times[t_k])
        if len(gi) < 2 or not len(created):
            continue
        for r in created:  # in plan order: rows of one instant keep the flights' order
            c = gi[r]
            others = alive[gi] & (gi != c) & ((entries[gi] < times[t_k]) | (gi < c))
            if not others.any():
                continue
            dx = (glon[others] - glon[r]) * 60.0 * np.cos(np.radians(glat[r]))
            dy = (glat[others] - glat[r]) * 60.0
            close = (np.hypot(dx, dy) < CREATION_SEP_NM) & (np.abs(gfl[others] - gfl[r]) < CREATION_SEP_FL)
            if close.any():
                alive[c] = False
    return ([f for f, a in zip(flights, alive) if a], [f for f, a in zip(flights, alive) if not a])


def _drop_from_hotspots(dropped: list[Flight], hotspots: list[Hotspot]) -> list[str]:
    """Take the dropped flights out of every hotspot (counted in `params["n_dropped_at_creation"]`); the note."""
    if not dropped:
        return []
    gone = {f.callsign for f in dropped}
    for h in hotspots:
        n = sum(cs in gone for cs in h.callsigns)
        if n:
            h.callsigns = [cs for cs in h.callsigns if cs not in gone]
            h.params["n_dropped_at_creation"] = n
    return [f"{len(dropped)} flight(s) not created: each would have appeared within {CREATION_SEP_NM:g} NM and "
            f"{CREATION_SEP_FL * 100} ft of another aircraft: {', '.join(f.callsign for f in dropped)}"]


def compose(cfg: ScenarioConfig) -> Plan:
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
    areas = blocked_areas_of(cfg, airspace, duration_s)

    wind = wind_of(cfg)
    o = cfg.options
    options = Options(
        resolution=o.resolution, sim_dt_s=o.sim_dt_s, sample_s=o.sample_s,
        start_time=datetime.fromisoformat(o.start_time), wind=wind,
    )
    ctx = Ctx(cfg, airspace, duration_s, np.random.default_rng(cfg.seed), wind)
    flights: list[Flight] = []
    hotspots: list[Hotspot] = []
    for block in cfg.blocks:
        out = apply_modifiers(block, _BUILDERS[block.type](block, ctx), ctx)
        flights += out.flights
        hotspots += out.hotspots
    warnings: list[str] = []
    if areas:
        flights, hotspots = _apply_areas(cfg, airspace, areas, wind, flights, hotspots, warnings)
    if wind is not None and wind.speed_kt > 0:
        taken = {b.id for b in cfg.blocks} | {x.id for x in cfg.blocked_areas}
        hotspots.append(_wind_hotspot(cfg, airspace, duration_s, wind, flights, taken))
    flights.sort(key=lambda f: (f.t_entry, f.callsign))
    flights, dropped = drop_creation_conflicts(flights, wind)
    notes = _drop_from_hotspots(dropped, hotspots)
    plan = Plan(cfg.name, cfg.seed, airspace, duration_s, flights, hotspots, areas, options, warnings, notes)
    plan.warnings += planned_conflicts(plan)
    return plan

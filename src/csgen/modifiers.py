"""Block modifiers: change the flights of the block they are attached to, and label where that matters.

`bunching` and `turn` change how the block builds its streams (see `stream_spacing` and `stream_turn` in
`csgen.blocks.stream`); `fleet_mix`, `wrong_level` and `nonconformance` change the built flights. Every
modifier that changes at least one flight appends its driver to the block's own hotspots and adds a hotspot
`<block id>.<modifier type>` that covers where its effect can occur:

- fleet_mix, bunching: a 5 NM corridor along every route of the block (a slower aircraft is caught, and
  bursts travel, anywhere along the route), levels of the block's flights +/- 10, while they fly.
- wrong_level: the corridor along the shifted flights' routes at their new levels +/- 10 (they meet the
  traffic of the level they moved to anywhere on their route).
- nonconformance: the corridor along both the flown and the planned routes (time shifts bring neighbours
  close anywhere along the route).
- turn: a 10 NM disc at the turn point, levels +/- 10, while the turning flights pass it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import shapely
from pydantic import Field, field_validator
from shapely.geometry import Polygon

from csgen import geo
from csgen.blocks.common import HOTSPOT_FL_MARGIN, HOTSPOT_TIME_MARGIN_S, HOTSPOT_TIME_MARGIN_S_PER_NM
from csgen.blocks.stream import CORRIDOR_HALF_WIDTH_NM
from csgen.compose import BlockOutput, Ctx
from csgen.config import (
    BlockBase, ConfigError, ModifierConfig, ScenarioConfig, check_point, effective_intensity, lerp,
    register_modifier,
)
from csgen.model import Flight, Hotspot, RoutePoint
from csgen.timing import groundspeed_kt, route_times, t_end

TURN_RADIUS_NM = 10.0
ON_LINE_TOL_NM = 0.5


@dataclass(frozen=True)
class TypeSpeed:
    """A type's cruise speed as a CAS/Mach schedule: below the crossover level it flies `cas_kt`, above it
    `mach` (whichever gives the lower true airspeed), and it is kept at or below `max_fl`.

    Verified in minisky 0.0.2, which caps CAS at each type's en-route maximum (A320 317 kt, B77W 330 kt):
    M0.78 / M0.84 alone would not be flown at FL250. The AT76 holds 220 kt CAS at FL250 (322 kt
    groundspeed in still air); the B77W and the A320 hold FL360.
    """

    cas_kt: float | None
    mach: float | None
    max_fl: int

    def at(self, fl: int) -> tuple[float | None, float | None]:
        """(mach, cas_kt) to fly at `fl`: exactly one is set."""
        if self.mach is None:
            return None, self.cas_kt
        if self.cas_kt is None:
            return self.mach, None
        if groundspeed_kt(fl, None, self.cas_kt) < groundspeed_kt(fl, self.mach, None):
            return None, self.cas_kt
        return self.mach, None


TYPE_SPEED = {
    "A320": TypeSpeed(cas_kt=300, mach=0.78, max_fl=360),
    "B77W": TypeSpeed(cas_kt=320, mach=0.84, max_fl=360),
    "AT76": TypeSpeed(cas_kt=220, mach=None, max_fl=250),
}


@register_modifier
class FleetMixConfig(ModifierConfig):
    type: Literal["fleet_mix"] = "fleet_mix"
    types: dict[str, float] = Field(default_factory=lambda: {"AT76": 0.5, "B77W": 0.5})  # type -> weight
    share: float | None = Field(None, ge=0.0, le=1.0)  # None -> lerp(0, 0.6, intensity)

    @field_validator("types")
    @classmethod
    def _known_types(cls, v: dict[str, float]) -> dict[str, float]:
        if not v:
            raise ValueError("needs at least one type")
        for name, weight in v.items():
            if name not in TYPE_SPEED:
                raise ValueError(f"unknown type {name!r} (known: {', '.join(sorted(TYPE_SPEED))})")
            if not weight > 0:
                raise ValueError(f"weight of {name} must be > 0, got {weight:g}")
        return v

    def share_at(self, intensity: float) -> float:
        return lerp(0.0, 0.6, intensity) if self.share is None else self.share


@register_modifier
class WrongLevelConfig(ModifierConfig):
    type: Literal["wrong_level"] = "wrong_level"
    share: float | None = Field(None, ge=0.0, le=1.0)  # None -> lerp(0, 0.5, intensity)
    offset_fl: int = 10

    def share_at(self, intensity: float) -> float:
        return lerp(0.0, 0.5, intensity) if self.share is None else self.share


@register_modifier
class BunchingConfig(ModifierConfig):
    type: Literal["bunching"] = "bunching"
    burst: int | None = Field(None, ge=1)  # None -> round(lerp(1, 8, intensity))

    def burst_size(self, intensity: float) -> int:
        return round(lerp(1, 8, intensity)) if self.burst is None else self.burst


@register_modifier
class TurnConfig(ModifierConfig):
    type: Literal["turn"] = "turn"
    at: tuple[float, float]
    # Degrees, positive to the right; None -> lerp(0, 90, intensity). At most 90 so the fly-by turn stays
    # inside the 10 NM disc.
    angle: float | None = Field(None, ge=-90.0, le=90.0)

    def turn_angle(self, intensity: float) -> float:
        return lerp(0.0, 90.0, intensity) if self.angle is None else self.angle


@register_modifier
class NonConformanceConfig(ModifierConfig):
    type: Literal["nonconformance"] = "nonconformance"
    lateral_sigma_nm: float | None = Field(None, ge=0.0)  # None -> lerp(0, 5, intensity)
    time_sigma_s: float | None = Field(None, ge=0.0)  # None -> lerp(0, 120, intensity)

    def sigmas(self, intensity: float) -> tuple[float, float]:
        lateral = lerp(0.0, 5.0, intensity) if self.lateral_sigma_nm is None else self.lateral_sigma_nm
        timing = lerp(0.0, 120.0, intensity) if self.time_sigma_s is None else self.time_sigma_s
        return lateral, timing


# --- validation -----------------------------------------------------------------------------------------

def validate_modifiers(cfg: ScenarioConfig, block: BlockBase) -> None:
    """Checks that need the block or the airspace; raise ConfigError '<block id>.modifiers[<i>].<field>: '."""
    seen: set[str] = set()
    for i, m in enumerate(block.modifiers):
        where = f"{block.id}.modifiers[{i}]"
        if m.type in seen:
            raise ConfigError(f"{where}.type: the block already has a {m.type} modifier")
        seen.add(m.type)
        if m.type == "bunching" and "spacing" not in type(block).model_fields:
            raise ConfigError(f"{where}.type: bunching needs a block built from streams, not {block.type!r}")
        if m.type == "turn":
            _validate_turn(cfg, block, m, where)


def _validate_turn(cfg: ScenarioConfig, block: BlockBase, m: TurnConfig, where: str) -> None:
    if block.type != "stream":
        raise ConfigError(f"{where}.type: turn applies to stream blocks only, not {block.type!r}")
    check_point(cfg, where, "at", m.at)
    ux, uy = math.sin(math.radians(block.track)), math.cos(math.radians(block.track))
    dx, dy = m.at[0] - block.through[0], m.at[1] - block.through[1]
    ahead, off = dx * ux + dy * uy, abs(dx * uy - dy * ux)
    if off > ON_LINE_TOL_NM or ahead < -ON_LINE_TOL_NM:
        raise ConfigError(
            f"{where}.at: {list(m.at)} must lie on the stream's line at or after its through point "
            f"{list(block.through)} along track {block.track:g} ({off:.1f} NM off the line, {ahead:.1f} NM ahead)"
        )


# --- application ----------------------------------------------------------------------------------------

def apply_modifiers(block_cfg: BlockBase, out: BlockOutput, ctx: Ctx) -> BlockOutput:
    """Apply the block's modifiers in order (drawing from ctx.rng) and label their effect."""
    own = out.hotspots
    flights = list(out.flights)
    added: list[Hotspot] = []
    for m in block_cfg.modifiers:
        intensity = effective_intensity(ctx.cfg, m)
        flights, hotspots, params = _APPLY[m.type](block_cfg, m, intensity, flights, ctx)
        if not hotspots:
            continue  # nothing changed: no driver, no label
        for h in own:
            if m.type not in h.drivers:
                h.drivers.append(m.type)
            h.params.setdefault("modifiers", []).append(dict(params))
        added += hotspots
    return BlockOutput(flights, own + added)


def _choose(n: int, share: float, ctx: Ctx) -> np.ndarray:
    """round(share * n) distinct indices out of n, sorted."""
    k = int(round(share * n))
    if k <= 0:
        return np.zeros(0, dtype=int)
    return np.sort(ctx.rng.choice(n, size=k, replace=False))


def _levels(f: Flight) -> list[int]:
    return [p.fl for p in f.route if p.fl is not None]


def _with_level(route: list[RoutePoint], fl: int) -> list[RoutePoint]:
    """The route flown level at `fl` (no level changes, so no commanded vertical rates)."""
    return [replace(p, fl=None if p.fl is None else fl, vs_fpm=None) for p in route]


def _fleet_mix(block, m: FleetMixConfig, intensity, flights, ctx):
    share = m.share_at(intensity)
    chosen = _choose(len(flights), share, ctx)
    if len(chosen) == 0:
        return flights, [], {}
    names = list(m.types)
    weights = np.array([m.types[n] for n in names], dtype=float)
    drawn = ctx.rng.choice(len(names), size=len(chosen), p=weights / weights.sum())
    a = ctx.airspace
    flights = list(flights)
    replaced: dict[str, str] = {}
    for idx, k in zip(chosen, drawn):
        f, name = flights[idx], names[k]
        spec = TYPE_SPEED[name]
        route = f.route
        if max(_levels(f)) > spec.max_fl:
            if not a.fl_min <= spec.max_fl <= a.fl_max:
                continue  # the type cannot fly this flight's level inside the airspace: keep its type
            route = _with_level(route, spec.max_fl)
        new_route, fl = [], route[0].fl
        for p in route:
            fl = fl if p.fl is None else p.fl
            if p.mach is not None or p.cas_kt is not None:
                mach, cas = spec.at(fl)
                p = replace(p, mach=mach, cas_kt=cas)
            new_route.append(p)
        flights[idx] = replace(f, typecode=name, route=new_route)
        replaced[f.callsign] = name
    if not replaced:
        return flights, [], {}
    params = {"type": m.type, "share": share, "types": dict(m.types), "replaced": replaced}
    hotspots = _corridor_hotspots(block, m, intensity, ctx, flights, [f.route for f in flights], params)
    return flights, hotspots, params


def _wrong_level(block, m: WrongLevelConfig, intensity, flights, ctx):
    share = m.share_at(intensity)
    chosen = _choose(len(flights), share, ctx)
    a = ctx.airspace
    flights = list(flights)
    shifted = []
    for idx in chosen:
        f = flights[idx]
        route = [replace(p, fl=None if p.fl is None else min(max(p.fl + m.offset_fl, a.fl_min), a.fl_max))
                 for p in f.route]
        if [p.fl for p in route] == [p.fl for p in f.route]:
            continue  # already at the edge of the airspace band
        flights[idx] = replace(f, route=route)
        shifted.append(flights[idx])
    if not shifted:
        return flights, [], {}
    params = {"type": m.type, "share": share, "offset_fl": m.offset_fl,
              "shifted": [f.callsign for f in shifted]}
    hotspots = _corridor_hotspots(block, m, intensity, ctx, shifted, [f.route for f in shifted], params)
    return flights, hotspots, params


def _bunching(block, m: BunchingConfig, intensity, flights, ctx):
    # The block already built its streams bunched (`stream_spacing`); here only the label is added.
    burst = m.burst_size(intensity)
    if burst <= 1 or not flights:
        return flights, [], {}
    params = {"type": m.type, "burst": burst}
    hotspots = _corridor_hotspots(block, m, intensity, ctx, flights, [f.route for f in flights], params)
    return flights, hotspots, params


def _turn(block, m: TurnConfig, intensity, flights, ctx):
    # The block already built its route with the turn (`stream_turn`); label the flights that fly it.
    angle = m.turn_angle(intensity)
    if angle == 0:
        return flights, [], {}
    lat, lon = geo.to_latlon(ctx.airspace.center, *m.at)
    passes, turning = [], []
    for f in flights:
        hit = [i for i, p in enumerate(f.route) if geo.distance_nm(p.lat, p.lon, lat, lon) < 1e-3]
        if hit and 0 < hit[0] < len(f.route) - 1:
            passes.append(route_times(f.route, ctx.wind, f.t_entry)[hit[0]])
            turning.append(f)
    if not turning:
        return flights, [], {}
    params = {"type": m.type, "at": list(m.at), "angle": angle, "radius_nm": TURN_RADIUS_NM}
    margin = max(HOTSPOT_TIME_MARGIN_S, HOTSPOT_TIME_MARGIN_S_PER_NM * TURN_RADIUS_NM)
    levels = [fl for f in turning for fl in _levels(f)]
    hotspot = Hotspot(
        id=f"{block.id}.{m.type}", block_id=block.id, drivers=[m.type],
        polygon=geo.disc(lat, lon, TURN_RADIUS_NM),
        fl_min=min(levels) - HOTSPOT_FL_MARGIN, fl_max=max(levels) + HOTSPOT_FL_MARGIN,
        t_start=max(0.0, min(passes) - margin), t_end=min(ctx.duration_s, max(passes) + margin),
        intensity=intensity, params=params, callsigns=[f.callsign for f in turning],
    )
    return flights, [hotspot], params


def _nonconformance(block, m: NonConformanceConfig, intensity, flights, ctx):
    lateral, timing = m.sigmas(intensity)
    if (lateral == 0 and timing == 0) or not flights:
        return flights, [], {}
    centre = ctx.airspace.center
    out = []
    for f in flights:
        xy = [geo.to_local(centre, p.lat, p.lon) for p in f.route]
        offsets = ctx.rng.normal(0.0, lateral, size=len(xy) - 2)  # interior points only
        dt = float(ctx.rng.normal(0.0, timing))
        route = [replace(p) for p in f.route]
        for i, d in enumerate(offsets, start=1):
            x, y = _offset(xy[i - 1], xy[i], xy[i + 1], float(d))
            lat, lon = geo.to_latlon(centre, x, y)
            route[i] = replace(route[i], lat=lat, lon=lon)
        # A warm-started flight (created at t=0 on its route) keeps its time: delaying it would make it
        # appear mid-airspace.
        t_entry = f.t_entry if f.t_entry <= 0 else max(0.0, f.t_entry + dt)
        out.append(replace(f, route=route, t_entry=t_entry, planned_route=f.planned_route or f.route))
    params = {"type": m.type, "lateral_sigma_nm": lateral, "time_sigma_s": timing}
    routes = [f.route for f in out] + [f.planned_route for f in out]
    hotspots = _corridor_hotspots(block, m, intensity, ctx, out, routes, params)
    return out, hotspots, params


def _offset(prev, p, nxt, d: float) -> tuple[float, float]:
    """`p` moved `d` NM to the right of the local track (the bisector of the legs in and out)."""
    u1 = np.subtract(p, prev) / max(math.dist(p, prev), 1e-9)
    u2 = np.subtract(nxt, p) / max(math.dist(nxt, p), 1e-9)
    b = u1 + u2
    b = b / np.linalg.norm(b) if np.linalg.norm(b) > 1e-9 else u1
    return p[0] + d * b[1], p[1] - d * b[0]  # right of (bx, by) is (by, -bx)


_APPLY = {
    "fleet_mix": _fleet_mix, "wrong_level": _wrong_level, "bunching": _bunching, "turn": _turn,
    "nonconformance": _nonconformance,
}


# --- labels ---------------------------------------------------------------------------------------------

def _corridor_hotspots(
    block: BlockBase, m: ModifierConfig, intensity: float, ctx: Ctx, flights: list[Flight],
    routes: list[list[RoutePoint]], params: dict,
) -> list[Hotspot]:
    """Hotspot `<block id>.<type>` over the 5 NM corridors of `routes` clipped to the airspace, levels of
    `flights` +/- 10, from their first entry to their last exit. A corridor union that falls apart (routes
    that never meet) gives one hotspot per part, suffixed `.2`, `.3`, ... with the flights that fly it."""
    corridors: dict[tuple, Polygon] = {}
    for r in routes:
        key = tuple((round(p.lat, 6), round(p.lon, 6)) for p in r)
        if key not in corridors:
            corridors[key] = geo.corridor([(p.lat, p.lon) for p in r], CORRIDOR_HALF_WIDTH_NM)
    area = shapely.union_all(list(corridors.values())).intersection(ctx.airspace.polygon)
    parts = sorted((g for g in getattr(area, "geoms", [area]) if isinstance(g, Polygon) and not g.is_empty),
                   key=lambda g: -g.area)
    hotspots = []
    for n, part in enumerate(parts, start=1):
        mine = flights if len(parts) == 1 else [f for f in flights if _flies_through(f, part)]
        if not mine:
            continue
        levels = [fl for f in mine for fl in _levels(f)]
        hotspots.append(Hotspot(
            id=f"{block.id}.{m.type}" + ("" if n == 1 else f".{n}"), block_id=block.id, drivers=[m.type],
            polygon=part, fl_min=min(levels) - HOTSPOT_FL_MARGIN, fl_max=max(levels) + HOTSPOT_FL_MARGIN,
            t_start=max(0.0, min(f.t_entry for f in mine)),
            t_end=min(ctx.duration_s, max(t_end(f, ctx.wind) for f in mine)),
            intensity=intensity, params=params, callsigns=[f.callsign for f in mine],
        ))
    return hotspots


def _flies_through(f: Flight, part: Polygon) -> bool:
    line = shapely.LineString([(p.lon, p.lat) for p in f.route])
    return part.intersects(line)


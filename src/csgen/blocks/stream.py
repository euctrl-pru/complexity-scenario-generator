"""Stream block: aircraft along one straight route through a point, at a rate."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Literal

import numpy as np
from pydantic import Field
from shapely.geometry import LineString, Polygon

from csgen import geo
from csgen.compose import (
    EXTEND_NM, BlockOutput, Ctx, entered_airspace_time, left_airspace_time, register,
)
from csgen.config import (
    BlockBase, CasKt, Mach, Rate, Typecode, ConfigError, ScenarioConfig, check_fl, check_point, effective_intensity, lerp, register_block,
)
from csgen.model import Airspace, Flight, Hotspot, RoutePoint, Wind
from csgen.timing import leg_times, position_at, route_times

CORRIDOR_HALF_WIDTH_NM = 5.0
MIN_CHORD_NM = 1.0  # a route must cross at least this much of the airspace
BURST_GAP_S = 60.0  # between members of a burst
# Closest planned in-trail spacing, about 6.5 NM at M0.78: with conflict resolution off, two aircraft on the
# same route, level and speed closer than ~5 NM stay in conflict for the whole route.
MIN_GAP_S = 50.0


@register_block
class StreamConfig(BlockBase):
    type: Literal["stream"] = "stream"
    through: tuple[float, float]
    track: float
    fl: int
    rate_per_h: Rate | None = None  # None -> lerp(rate_min, rate_max, intensity)
    rate_min: Rate = 4  # used only when rate_per_h is None
    rate_max: Rate = 30
    mach: Mach = 0.78
    cas_kt: CasKt | None = None
    typecode: Typecode = "A320"
    spacing: Literal["even", "poisson", "bunched"] = "even"
    burst: int = Field(4, ge=1)  # used only when bunched
    label_density: bool = False


def chord_ends(
    airspace: Airspace, through_xy: tuple[float, float], track: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Local points where the line along `track` through `through_xy` enters and leaves the airspace."""
    centre = airspace.center
    local_poly = Polygon([geo.to_local(centre, lat, lon) for lon, lat in airspace.polygon.exterior.coords])
    ux, uy = math.sin(math.radians(track)), math.cos(math.radians(track))
    x0, y0 = through_xy
    reach = 10.0 * max(local_poly.bounds[2] - local_poly.bounds[0], local_poly.bounds[3] - local_poly.bounds[1])
    chord = LineString([(x0 - ux * reach, y0 - uy * reach), (x0 + ux * reach, y0 + uy * reach)]).intersection(local_poly)
    if chord.geom_type != "LineString" or chord.length < MIN_CHORD_NM:
        raise ConfigError(f"the line through {list(through_xy)} along track {track:g} crosses less than "
                          f"{MIN_CHORD_NM:g} NM of the airspace")
    return chord.coords[0], chord.coords[-1]


def check_line(cfg: ScenarioConfig, block_id: str, field: str, through_xy: tuple[float, float], track: float) -> None:
    """ConfigError '<block id>.<field>: ' when the line through `through_xy` along `track` does not cross the
    airspace (a point on the boundary with a track along or away from it): there is no route to fly."""
    a = cfg.airspace
    try:
        chord_ends(Airspace.rectangle(a.center, a.width_nm, a.height_nm, a.fl_min, a.fl_max), through_xy, track)
    except ConfigError as exc:
        raise ConfigError(f"{block_id}.{field}: {exc}") from None


def along(xy: tuple[float, float], track: float, dist_nm: float) -> tuple[float, float]:
    """Local point `dist_nm` from `xy` along `track` (negative: backwards)."""
    return (xy[0] + math.sin(math.radians(track)) * dist_nm, xy[1] + math.cos(math.radians(track)) * dist_nm)


def local_route(
    airspace: Airspace, points: list[tuple[float, float, int]], mach: float, cas_kt: float | None
) -> list[RoutePoint]:
    """Route through local (x_nm, y_nm, fl) points; the speed is set on the first point."""
    route = []
    for i, (x, y, fl) in enumerate(points):
        lat, lon = geo.to_latlon(airspace.center, x, y)
        route.append(RoutePoint(lat, lon, fl, mach, cas_kt) if i == 0 else RoutePoint(lat, lon, fl))
    return route


def straight_route(
    airspace: Airspace,
    through_xy: tuple[float, float],
    track: float,
    fl: int,
    mach: float,
    cas_kt: float | None,
    turn: tuple[tuple[float, float], float] | None = None,
) -> list[RoutePoint]:
    """Entry point (EXTEND_NM outside the boundary), the through point, exit point (EXTEND_NM outside).

    With `turn=(at_xy, angle)` (`at_xy` on the line at or after the through point) the route turns by
    `angle` degrees (positive: right) at `at_xy` and leaves along `track + angle`.
    """
    enter, leave = chord_ends(airspace, through_xy, track)
    entry = along(enter, track, -EXTEND_NM)
    if turn is None or turn[1] == 0:
        return local_route(airspace, [(*entry, fl), (*through_xy, fl), (*along(leave, track, EXTEND_NM), fl)],
                           mach, cas_kt)
    at, angle = turn
    points = [entry, through_xy] + ([] if math.dist(at, through_xy) < 1e-6 else [at])
    route = local_route(airspace, [(x, y, fl) for x, y in points], mach, cas_kt)
    # The leg out starts on the great-circle bearing of the leg in plus `angle`, so the turn at `at` is
    # exactly `angle` as flown; it ends EXTEND_NM beyond the boundary.
    a, b = route[-2], route[-1]
    out_brg = (geo.bearing_deg(b.lat, b.lon, a.lat, a.lon) + 180.0 + angle) % 360.0
    _, leave = chord_ends(airspace, at, out_brg)
    lat, lon = geo.destination(b.lat, b.lon, out_brg, math.dist(at, leave) + EXTEND_NM)
    return route + [RoutePoint(lat, lon, fl)]


def modifier_of(block: BlockBase, type_name: str):
    """The block's modifier of `type_name`, or None (a block has at most one of each type)."""
    return next((m for m in block.modifiers if m.type == type_name), None)


def stream_spacing(block: BlockBase, ctx: Ctx) -> tuple[str, int]:
    """(spacing, burst) the block's streams are built with: its own, or `bunched` from a bunching modifier."""
    m = modifier_of(block, "bunching")
    if m is not None:
        burst = m.burst_size(effective_intensity(ctx.cfg, m))
        if burst > 1:
            return "bunched", burst
    return block.spacing, getattr(block, "burst", 4)


def stream_turn(block: BlockBase, ctx: Ctx) -> tuple[tuple[float, float], float] | None:
    """(at, angle) of the block's turn modifier, or None."""
    m = modifier_of(block, "turn")
    if m is None:
        return None
    return tuple(m.at), m.turn_angle(effective_intensity(ctx.cfg, m))


def entry_offset_s(route: list[RoutePoint], wind: Wind | None = None, through_index: int = 1) -> float:
    """Estimated time from the entry point to the through point (route[through_index])."""
    return route_times(route, wind)[through_index]


def ref_times(
    rate_per_h: float,
    duration_s: float,
    spacing: str,
    burst: int,
    rng: np.random.Generator,
    offset_s: float = 0.0,
    field: str = "rate_per_h",
) -> np.ndarray:
    """Sorted times at which aircraft pass the through point, all within [0, duration_s).

    `poisson` gaps are MIN_GAP_S plus an exponential with the remaining mean headway (ConfigError naming
    `field` when the mean headway is below MIN_GAP_S). `bunched` puts bursts of `burst` aircraft
    BURST_GAP_S apart around evenly spaced centres; the burst is reduced where neighbouring bursts would
    overlap. `offset_s` is a phase offset: the pattern is shifted and wrapped around the duration.
    """
    check_count(rate_per_h * duration_s / 3600.0, field, f"{rate_per_h:g}/h over {duration_s / 3600.0:g} h")
    n = int(round(rate_per_h * duration_s / 3600.0))
    if n <= 0 or rate_per_h <= 0:
        return np.zeros(0)
    if spacing == "even":
        t = np.arange(n) * (3600.0 / rate_per_h)
    elif spacing == "poisson":
        headway = 3600.0 / rate_per_h
        if headway < MIN_GAP_S:
            raise ConfigError(
                f"{field}: poisson spacing keeps aircraft at least {MIN_GAP_S:g} s apart, so the rate can be at "
                f"most {3600.0 / MIN_GAP_S:g}/h; {rate_per_h:g}/h gives a mean headway of {headway:.0f} s"
            )
        gaps = MIN_GAP_S + rng.exponential(headway - MIN_GAP_S, size=n * 2 + 20)
        t = np.cumsum(gaps)
        t = t[t < duration_s]
    elif spacing == "bunched":
        burst = bunched_burst(rate_per_h, duration_s, burst)
        centres = math.ceil(n / burst)
        idx = np.arange(n)
        centre_t = (idx // burst + 0.5) * (duration_s / centres)
        t = centre_t + ((idx % burst) - (burst - 1) / 2.0) * BURST_GAP_S
        t = np.sort(t[(t >= 0) & (t < duration_s)])
    else:
        raise ValueError(f"unknown spacing {spacing!r}")
    return np.sort((t + offset_s) % duration_s) if offset_s else t


MAX_STREAM_FLIGHTS = 100_000


def check_count(n: float, field: str, what: str) -> None:
    """ConfigError naming `field` when a stream would hold more than MAX_STREAM_FLIGHTS aircraft: nothing is
    built for a rate that could not be composed in reasonable time and memory."""
    if not n <= MAX_STREAM_FLIGHTS:
        raise ConfigError(f"{field}: {what} is {n:,.0f} aircraft; a stream holds at most {MAX_STREAM_FLIGHTS:,}")


def bunched_burst(rate_per_h: float, duration_s: float, burst: int) -> int:
    """The burst `bunched` spacing uses: `burst`, reduced until neighbouring bursts do not overlap."""
    n = int(round(rate_per_h * duration_s / 3600.0))
    burst = max(1, burst)
    while burst > 1 and duration_s / math.ceil(n / burst) < burst * BURST_GAP_S:
        burst -= 1
    return burst


def note_burst(block: BlockBase, ctx: Ctx, spacing: str, rate_per_h: float, duration_s: float, burst: int) -> None:
    """Record in ctx the burst a bunched stream of the block gets (the smallest over its streams)."""
    if spacing != "bunched" or int(round(rate_per_h * duration_s / 3600.0)) <= 0:
        return
    eff = bunched_burst(rate_per_h, duration_s, burst)
    ctx.effective_burst[block.id] = min(eff, ctx.effective_burst.get(block.id, eff))


def default_ref_times(cfg: StreamConfig, ctx: Ctx) -> np.ndarray:
    rate = cfg.rate_per_h
    if rate is None:
        rate = lerp(cfg.rate_min, cfg.rate_max, effective_intensity(ctx.cfg, cfg))
    spacing, burst = stream_spacing(cfg, ctx)
    note_burst(cfg, ctx, spacing, rate, ctx.duration_s, burst)
    return ref_times(rate, ctx.duration_s, spacing, burst, ctx.rng, field=f"{cfg.id}.rate_per_h")


def stream_route(cfg: StreamConfig, ctx: Ctx) -> list[RoutePoint]:
    """The stream's route, with its turn modifier's turn if it has one."""
    return straight_route(ctx.airspace, cfg.through, cfg.track, cfg.fl, cfg.mach, cfg.cas_kt, stream_turn(cfg, ctx))


def make_stream(cfg: StreamConfig, ctx: Ctx, t_ref: np.ndarray | None = None) -> list[Flight]:
    """One flight per reference time; flight i passes the through point at t_ref[i]."""
    route = stream_route(cfg, ctx)
    if t_ref is None:
        t_ref = default_ref_times(cfg, ctx)
    return flights_on_route(route, ctx, t_ref, block_id=cfg.id, typecode=cfg.typecode)


def flights_on_route(
    route: list[RoutePoint], ctx: Ctx, t_ref: np.ndarray, *, block_id: str, typecode: str, through_index: int = 1
) -> list[Flight]:
    """One flight per reference time along `route`; flight i passes route[through_index] at t_ref[i].

    t_entry = t_ref - entry offset. A flight whose planned entry is before t=0 starts at t=0 at its
    estimated position and level on the route (warm start, possibly mid-climb), so indices stay aligned
    across streams sharing `t_ref`. Only a flight already past its last route point at t=0 is dropped.
    """
    offset = entry_offset_s(route, ctx.wind, through_index)
    mach, cas_kt = route[0].mach, route[0].cas_kt
    flights = []
    for ref in t_ref:
        t_entry = float(ref) - offset
        pts = [replace(p) for p in route]
        if t_entry < 0:
            planned = Flight("", typecode, t_entry, pts, block_id)
            pos = position_at(planned, 0.0, ctx.wind)
            if pos is None:
                continue
            times = leg_times(planned, ctx.wind)
            ahead = [p for p, t in zip(pts, times) if t > 0]
            lat, lon, fl = pos
            pts = [RoutePoint(lat, lon, round(fl), mach, cas_kt)] + ahead
            t_entry = 0.0
        flights.append(Flight(ctx.callsign(block_id), typecode, t_entry, pts, block_id))
    return flights


def _validate(cfg: ScenarioConfig, block: StreamConfig) -> None:
    check_point(cfg, block.id, "through", block.through)
    check_line(cfg, block.id, "through", block.through, block.track)
    check_fl(cfg, block.id, "fl", block.fl)


@register("stream", validate=_validate)
def build_stream(cfg: StreamConfig, ctx: Ctx) -> BlockOutput:
    t_ref = default_ref_times(cfg, ctx)
    flights = make_stream(cfg, ctx, t_ref)
    if not (cfg.label_density and flights):
        return BlockOutput(flights, [])
    route = stream_route(cfg, ctx)
    polygon = geo.corridor([(p.lat, p.lon) for p in route], CORRIDOR_HALF_WIDTH_NM).intersection(ctx.airspace.polygon)
    hotspot = Hotspot(
        id=f"{cfg.id}:density", block_id=cfg.id, drivers=["density"], polygon=polygon,
        fl_min=cfg.fl - 10, fl_max=cfg.fl + 10,
        # while the stream's traffic is inside the airspace: first entry to last exit
        t_start=max(0.0, min(entered_airspace_time(f, ctx.airspace, ctx.wind) for f in flights)),
        t_end=min(ctx.duration_s, max(left_airspace_time(f, ctx.airspace, ctx.wind) for f in flights)),
        intensity=effective_intensity(ctx.cfg, cfg),
        params={"rate_per_h": len(flights) * 3600.0 / ctx.duration_s, "spacing": stream_spacing(cfg, ctx)[0],
                "no_drift_check": True},
        callsigns=[f.callsign for f in flights],
    )
    return BlockOutput(flights, [hotspot])

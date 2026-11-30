"""Hold block: aircraft stacked at levels 10 FL apart fly racetrack laps at a fix, with an optional
passing stream through the fix.

minisky has no holding command, so each lap is planned as route points. They are fly-turn waypoints with
a turn radius of half the racetrack's width: fly-by waypoints cut the 4 NM wide racetrack badly at
230 kt CAS (the turn radius at 25 deg bank is over 4 NM), and minisky then skips laps.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import Field

from csgen import geo
from csgen.blocks.common import HOTSPOT_FL_MARGIN, INTERACTION_HALF_RANGE_NM
from csgen.blocks.stream import (
    along, check_line, chord_ends, flights_on_route, local_route, ref_times, straight_route,
)
from csgen.compose import EXTEND_NM, BlockOutput, Ctx, register
from csgen.config import (
    BlockBase, CasKt, Typecode, ConfigError, ScenarioConfig, check_fl, check_point, effective_intensity, lerp, register_block,
)
from csgen.model import Hotspot, RoutePoint
from csgen.timing import groundspeed_kt, route_times

HOLD_OFFSET_NM = 4.0  # racetrack width: the outbound leg lies this far right of the inbound leg
TURN_RADIUS_NM = HOLD_OFFSET_NM / 2.0
PASSING_MACH = 0.78
# Closest spacing of arrivals at the fix, about 6 NM at 230 kt CAS, so stacked aircraft are not one above
# the other on the shared inbound and exit legs. The top of the stack arrives first: at one CAS a higher
# aircraft is faster, so the gaps on those legs grow instead of closing.
ARRIVAL_GAP_S = 60.0
INTERACTION_NM = 2.0 * INTERACTION_HALF_RANGE_NM  # the 20 NM interaction distance of `metrics.interactions`


@register_block
class HoldConfig(BlockBase):
    type: Literal["hold"] = "hold"
    at: tuple[float, float]
    inbound_track: float = 90
    bottom_fl: int = 310
    n: int | None = Field(None, ge=1)  # None -> round(lerp(1, 6, intensity))
    leg_nm: float = 8
    laps: int = Field(6, ge=1, le=100)
    cas_kt: CasKt = 230
    typecode: Typecode = "A320"  # holds 230 kt CAS up to FL360 in minisky
    radius_nm: float | None = None  # None -> default_radius_nm(leg_nm)
    t_start_min: float = Field(5, ge=0)  # first arrival at the fix
    passing_track: float | None = None
    passing_fl: int | None = None
    passing_rate_per_h: float = 12


def racetrack_reach_nm(leg_nm: float) -> float:
    """Upper bound of the distance from the fix the racetrack is flown at: its far corner plus a turn
    radius (the fly-turn arcs stay inside the corners; this covers overshoot)."""
    return math.hypot(leg_nm, HOLD_OFFSET_NM) + TURN_RADIUS_NM


def default_radius_nm(leg_nm: float) -> float:
    return racetrack_reach_nm(leg_nm) + 3.0


def _n(cfg: ScenarioConfig, block: HoldConfig) -> int:
    if block.n is not None:
        return block.n
    return int(round(lerp(1, 6, effective_intensity(cfg, block))))


def _validate(cfg: ScenarioConfig, block: HoldConfig) -> None:
    for name in ("leg_nm", "cas_kt", "radius_nm"):
        value = getattr(block, name)
        if value is not None and not value > 0:
            raise ConfigError(f"{block.id}.{name}: must be > 0, got {value:g}")
    if block.passing_rate_per_h < 0:
        raise ConfigError(f"{block.id}.passing_rate_per_h: must be >= 0, got {block.passing_rate_per_h:g}")
    if block.radius_nm is not None and block.radius_nm < racetrack_reach_nm(block.leg_nm) + 1.0:
        raise ConfigError(
            f"{block.id}.radius_nm: {block.radius_nm:g} NM does not contain the racetrack, which reaches "
            f"{racetrack_reach_nm(block.leg_nm):.1f} NM from the fix; use at least "
            f"{racetrack_reach_nm(block.leg_nm) + 1.0:.1f} NM"
        )
    check_point(cfg, block.id, "at", block.at)
    # The racetrack and the label's disc lie inside the airspace: a hold at the edge would circle, and be
    # labelled, partly outside it.
    radius = default_radius_nm(block.leg_nm) if block.radius_nm is None else block.radius_nm
    a = cfg.airspace
    if abs(block.at[0]) + radius > a.width_nm / 2.0 or abs(block.at[1]) + radius > a.height_nm / 2.0:
        raise ConfigError(
            f"{block.id}.at: the hold's {radius:.1f} NM disc around {list(block.at)} reaches outside the airspace "
            f"({a.width_nm:g} x {a.height_nm:g} NM); place the fix at least {radius:.1f} NM inside the boundary"
        )
    check_line(cfg, block.id, "at", block.at, block.inbound_track)
    if block.passing_track is not None:
        check_line(cfg, block.id, "passing_track", block.at, block.passing_track)
    check_fl(cfg, block.id, "bottom_fl", block.bottom_fl)
    n_max = 6 if block.n is None else block.n  # the preset knob can raise the intensity to 1
    top = block.bottom_fl + 10 * (n_max - 1)
    if top > cfg.airspace.fl_max:
        raise ConfigError(
            f"{block.id}.bottom_fl: the stack would reach FL{top}, above the airspace's FL{cfg.airspace.fl_max}"
        )
    if (block.passing_track is None) != (block.passing_fl is None):
        raise ConfigError(f"{block.id}.passing_fl: give both passing_track and passing_fl, or neither")
    if block.passing_fl is not None:
        check_fl(cfg, block.id, "passing_fl", block.passing_fl)


def lap_points(cfg: HoldConfig) -> list[tuple[float, float]]:
    """One right-hand racetrack lap after the fix: abeam the fix on the outbound side, the outbound end,
    the start of the inbound leg, the fix."""
    out = cfg.inbound_track + 180.0
    abeam = along(cfg.at, cfg.inbound_track + 90.0, HOLD_OFFSET_NM)
    return [abeam, along(abeam, out, cfg.leg_nm), along(cfg.at, out, cfg.leg_nm), tuple(cfg.at)]


def hold_route(cfg: HoldConfig, ctx: Ctx, fl: int) -> list[RoutePoint]:
    """Entry EXTEND_NM outside along `inbound_track` -> the fix -> `laps` laps -> exit along `inbound_track`."""
    enter, leave = chord_ends(ctx.airspace, cfg.at, cfg.inbound_track)
    hold = [tuple(cfg.at)] + lap_points(cfg) * cfg.laps
    points = [along(enter, cfg.inbound_track, -EXTEND_NM)] + hold + [along(leave, cfg.inbound_track, EXTEND_NM)]
    route = local_route(ctx.airspace, [(x, y, fl) for x, y in points], None, cfg.cas_kt)
    for p in route[1:-1]:
        p.turn_radius_nm = TURN_RADIUS_NM
    return route


def _times_at_fix(route: list[RoutePoint], cfg: HoldConfig, ctx: Ctx) -> list[float]:
    """Planned times at each pass of the fix, from the first arrival."""
    lat, lon = geo.to_latlon(ctx.airspace.center, *cfg.at)
    times = [t for p, t in zip(route, route_times(route, ctx.wind)) if geo.distance_nm(p.lat, p.lon, lat, lon) < 1e-6]
    return [t - times[0] for t in times]


@register("hold", validate=_validate)
def build_hold(cfg: HoldConfig, ctx: Ctx) -> BlockOutput:
    n = _n(ctx.cfg, cfg)
    fls = [cfg.bottom_fl + 10 * k for k in range(n)]
    routes = [hold_route(cfg, ctx, fl) for fl in reversed(fls)]
    hold_s = [_times_at_fix(route, cfg, ctx)[-1] for route in routes]  # first arrival to last departure
    lap_s = max(hold_s) / cfg.laps
    # Arrivals are spread over one lap (at least ARRIVAL_GAP_S apart), so the stack's aircraft are spread
    # around the racetrack.
    t_first = cfg.t_start_min * 60.0
    t_arrive = t_first + np.arange(n) * max(lap_s / n, ARRIVAL_GAP_S)
    flights = []
    for route, t in zip(routes, t_arrive):
        flights += flights_on_route(route, ctx, np.array([t]), block_id=cfg.id, typecode=cfg.typecode)
    t_last = float(max(t + s for t, s in zip(t_arrive, hold_s)))
    params = {
        "at": list(cfg.at), "inbound_track": cfg.inbound_track, "n": n, "fls": fls, "leg_nm": cfg.leg_nm,
        "laps": cfg.laps, "cas_kt": cfg.cas_kt, "lap_s": lap_s, "turn_radius_nm": TURN_RADIUS_NM,
    }
    if cfg.passing_fl is not None:
        passing = straight_route(ctx.airspace, cfg.at, cfg.passing_track, cfg.passing_fl, PASSING_MACH, None)
        t_pass = ref_times(cfg.passing_rate_per_h, ctx.duration_s, "even", 1, ctx.rng,
                           field=f"{cfg.id}.passing_rate_per_h")
        flights += flights_on_route(passing, ctx, t_pass, block_id=cfg.id, typecode=cfg.typecode)
        params.update(passing_track=cfg.passing_track, passing_fl=cfg.passing_fl,
                      passing_rate_per_h=cfg.passing_rate_per_h)
    radius = default_radius_nm(cfg.leg_nm) if cfg.radius_nm is None else cfg.radius_nm
    params["radius_nm"] = radius
    # The stack's levels, down to the passing stream's: its interactions with the stack are designed.
    low = min(fls + ([cfg.passing_fl] if cfg.passing_fl is not None else []))
    lat, lon = geo.to_latlon(ctx.airspace.center, *cfg.at)
    # From the first aircraft coming within the interaction distance of the fix until the last one is that
    # far away again: on their way in and out the holders interact with traffic at the fix.
    lead = INTERACTION_NM / groundspeed_kt(cfg.bottom_fl, None, cfg.cas_kt, ctx.wind, cfg.inbound_track) * 3600.0
    hotspot = Hotspot(
        id=cfg.id, block_id=cfg.id, drivers=["hold"],
        polygon=geo.disc(lat, lon, radius).intersection(ctx.airspace.polygon),
        fl_min=low - HOTSPOT_FL_MARGIN, fl_max=max(fls) + HOTSPOT_FL_MARGIN,
        t_start=max(0.0, t_first - lead), t_end=min(ctx.duration_s, t_last + lead),
        intensity=effective_intensity(ctx.cfg, cfg), params=params,
        callsigns=[f.callsign for f in flights],
    )
    return BlockOutput(flights, [hotspot])

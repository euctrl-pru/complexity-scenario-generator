"""Stream block: aircraft along one straight route through a point, at a rate."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Literal

import numpy as np
from shapely.geometry import LineString, Polygon

from csgen import geo
from csgen.compose import EXTEND_NM, BlockOutput, Ctx, register
from csgen.config import BlockBase, ScenarioConfig, check_fl, check_point, effective_intensity, lerp, register_block
from csgen.model import Airspace, Flight, Hotspot, RoutePoint, Wind
from csgen.timing import route_times

CORRIDOR_HALF_WIDTH_NM = 5.0
BURST_GAP_S = 60.0


@register_block
class StreamConfig(BlockBase):
    type: Literal["stream"] = "stream"
    through: tuple[float, float]
    track: float
    fl: int
    rate_per_h: float | None = None  # None -> lerp(4, 30, intensity)
    mach: float = 0.78
    cas_kt: float | None = None
    typecode: str = "A320"
    spacing: Literal["even", "poisson", "bunched"] = "even"
    burst: int = 4  # used only when bunched
    label_density: bool = False


def straight_route(
    airspace: Airspace, through_xy: tuple[float, float], track: float, fl: int, mach: float, cas_kt: float | None
) -> list[RoutePoint]:
    """Entry point (EXTEND_NM outside the boundary), the through point, exit point (EXTEND_NM outside)."""
    centre = airspace.center
    local_poly = Polygon([geo.to_local(centre, lat, lon) for lon, lat in airspace.polygon.exterior.coords])
    ux, uy = math.sin(math.radians(track)), math.cos(math.radians(track))
    x0, y0 = through_xy
    reach = 10.0 * max(local_poly.bounds[2] - local_poly.bounds[0], local_poly.bounds[3] - local_poly.bounds[1])
    chord = LineString([(x0 - ux * reach, y0 - uy * reach), (x0 + ux * reach, y0 + uy * reach)]).intersection(local_poly)
    (ex, ey), (qx, qy) = chord.coords[0], chord.coords[-1]
    entry = (ex - ux * EXTEND_NM, ey - uy * EXTEND_NM)
    exit_ = (qx + ux * EXTEND_NM, qy + uy * EXTEND_NM)
    route = []
    for i, xy in enumerate((entry, (x0, y0), exit_)):
        lat, lon = geo.to_latlon(centre, *xy)
        route.append(RoutePoint(lat, lon, fl, mach, cas_kt) if i == 0 else RoutePoint(lat, lon, fl))
    return route


def entry_offset_s(route: list[RoutePoint], wind: Wind | None = None) -> float:
    """Estimated time from the entry point to the through point (route[1])."""
    return route_times(route, wind)[1]


def ref_times(
    rate_per_h: float, duration_s: float, spacing: str, burst: int, rng: np.random.Generator, offset_s: float = 0.0
) -> np.ndarray:
    """Sorted times at which aircraft pass the through point: in [0, duration_s), then shifted by offset_s."""
    n = int(round(rate_per_h * duration_s / 3600.0))
    if n <= 0 or rate_per_h <= 0:
        return np.zeros(0)
    if spacing == "even":
        t = np.arange(n) * (3600.0 / rate_per_h)
    elif spacing == "poisson":
        gaps = rng.exponential(3600.0 / rate_per_h, size=n * 2 + 20)
        t = np.cumsum(gaps)
        t = t[t < duration_s]
    elif spacing == "bunched":
        burst = max(1, burst)
        centres = math.ceil(n / burst)
        idx = np.arange(n)
        centre_t = (idx // burst + 0.5) * (duration_s / centres)
        t = centre_t + ((idx % burst) - (burst - 1) / 2.0) * BURST_GAP_S
        t = np.sort(t[(t >= 0) & (t < duration_s)])
    else:
        raise ValueError(f"unknown spacing {spacing!r}")
    return t + offset_s


def make_stream(cfg: StreamConfig, ctx: Ctx, t_ref: np.ndarray | None = None) -> list[Flight]:
    """Flights whose i-th aircraft passes the through point at t_ref[i].

    Without `t_ref`, passing times are `ref_times(...)` shifted by the entry offset, so entries
    span [0, duration). Flights with t_entry < 0 are dropped, which shifts indices; callers that
    must keep several streams aligned should pre-filter `t_ref` using `entry_offset_s`.
    """
    route = straight_route(ctx.airspace, cfg.through, cfg.track, cfg.fl, cfg.mach, cfg.cas_kt)
    offset = entry_offset_s(route, ctx.wind)
    if t_ref is None:
        rate = cfg.rate_per_h
        if rate is None:
            rate = lerp(4, 30, effective_intensity(ctx.cfg, cfg))
        t_ref = ref_times(rate, ctx.duration_s, cfg.spacing, cfg.burst, ctx.rng, offset_s=offset)
    flights = []
    for ref in t_ref:
        t_entry = float(ref) - offset
        if t_entry < -1e-6:
            continue
        flights.append(
            Flight(ctx.callsign(cfg.id), cfg.typecode, max(t_entry, 0.0), [replace(p) for p in route], cfg.id)
        )
    return flights


def _validate(cfg: ScenarioConfig, block: StreamConfig) -> None:
    check_point(cfg, block.id, "through", block.through)
    check_fl(cfg, block.id, "fl", block.fl)


@register("stream", validate=_validate)
def build_stream(cfg: StreamConfig, ctx: Ctx) -> BlockOutput:
    flights = make_stream(cfg, ctx)
    if not (cfg.label_density and flights):
        return BlockOutput(flights, [])
    route = straight_route(ctx.airspace, cfg.through, cfg.track, cfg.fl, cfg.mach, cfg.cas_kt)
    offset = entry_offset_s(route, ctx.wind)
    polygon = geo.corridor([(p.lat, p.lon) for p in route], CORRIDOR_HALF_WIDTH_NM).intersection(ctx.airspace.polygon)
    hotspot = Hotspot(
        id=f"{cfg.id}:density", block_id=cfg.id, drivers=["density"], polygon=polygon,
        fl_min=cfg.fl - 10, fl_max=cfg.fl + 10,
        t_start=flights[0].t_entry + offset, t_end=flights[-1].t_entry + offset,
        intensity=effective_intensity(ctx.cfg, cfg),
        params={"rate_per_h": len(flights) * 3600.0 / ctx.duration_s, "spacing": cfg.spacing},
        callsigns=[f.callsign for f in flights],
    )
    return BlockOutput(flights, [hotspot])

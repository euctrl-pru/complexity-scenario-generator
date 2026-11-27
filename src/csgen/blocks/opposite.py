"""Opposite block: two streams head-on on the same line and level."""

from __future__ import annotations

from typing import Literal

from csgen.blocks.common import (
    CREATION_CLEAR_NM, active_window, check_timing, corridor_hotspot, window_ref_times,
)
from csgen.blocks.stream import check_line, entry_offset_s, flights_on_route, straight_route
from csgen.compose import BlockOutput, Ctx, register
from csgen.config import (
    BlockBase, Mach, ScenarioConfig, Typecode, check_fl, check_point, effective_intensity, lerp, register_block,
)
from csgen.geo import distance_nm
from csgen.model import RoutePoint
from csgen.timing import route_times


@register_block
class OppositeConfig(BlockBase):
    type: Literal["opposite"] = "opposite"
    through: tuple[float, float]
    track: float
    fl: int = 350
    rate_per_h: float | None = None  # per direction; None -> lerp(4, 30, intensity)
    mach: Mach = 0.78
    typecode: Typecode = "A320"
    spacing: Literal["even", "poisson", "bunched"] = "even"
    half_width_nm: float = 5
    t_start_min: float = 0
    t_end_min: float | None = None  # None -> scenario duration


def _validate(cfg: ScenarioConfig, block: OppositeConfig) -> None:
    check_timing(block, positive=("half_width_nm",), rates=("rate_per_h",))
    check_point(cfg, block.id, "through", block.through)
    check_line(cfg, block.id, "through", block.through, block.track)
    check_fl(cfg, block.id, "fl", block.fl)


def direction_phases(routes: list[list[RoutePoint]], ctx: Ctx, rate: float) -> tuple[float, float]:
    """Phase (s) of each direction's reference times, so that no aircraft is created head-on on top of one of
    the other direction.

    Each direction is created where the other's route ends. With headway h, the time between a creation and
    the nearest passage of an opposite aircraft through that point is x for one direction and y for the
    other, with x + y = (the two route times) modulo h whatever the phases: the second direction's phase is
    chosen to make x = y, as far from 0 as that sum allows (at least h / 4, half a headway when the route
    times add up to a whole number of headways). The first direction's phase then keeps the first two
    aircraft, created mid-route at t = 0 by the warm start, CREATION_CLEAR_NM apart."""
    if rate <= 0:
        return 0.0, 0.0
    h = 3600.0 / rate
    times = [route_times(r, ctx.wind) for r in routes]
    (lead_a, total_a), (lead_b, total_b) = ((t[1], t[-1]) for t in times)
    s = (total_a + total_b) % h
    x = s / 2.0 if s >= h / 2.0 else (s + h) / 2.0
    second = (x - (total_b - lead_b) - lead_a) % h
    # at t = 0 the first aircraft of each direction are gs_a * first and gs_b * (first + second) from the point
    gs_a, gs_b = (_length_nm(r) / t[-1] for r, t in zip(routes, times))  # NM per second
    first = max(0.0, (CREATION_CLEAR_NM - gs_b * second) / (gs_a + gs_b))
    return first, first + second


def _length_nm(route: list[RoutePoint]) -> float:
    return sum(distance_nm(a.lat, a.lon, b.lat, b.lon) for a, b in zip(route, route[1:]))


@register("opposite", validate=_validate)
def build_opposite(cfg: OppositeConfig, ctx: Ctx) -> BlockOutput:
    rate = cfg.rate_per_h
    if rate is None:
        rate = lerp(4, 30, effective_intensity(ctx.cfg, cfg))
    flights = []
    routes = [straight_route(ctx.airspace, cfg.through, track, cfg.fl, cfg.mach, None)
              for track in (cfg.track, (cfg.track + 180.0) % 360.0)]
    for route, phase in zip(routes, direction_phases(routes, ctx, rate)):
        t_ref = window_ref_times(cfg, ctx, rate, phase)  # independent per direction
        flights += flights_on_route(route, ctx, t_ref, block_id=cfg.id, typecode=cfg.typecode)
    if not flights:
        return BlockOutput([], [])
    # Traffic is on the line from the first entry before the window to the last exit after it.
    t0, t1 = active_window(cfg, ctx)
    lead = max(entry_offset_s(r, ctx.wind) for r in routes)
    params = {"through": list(cfg.through), "track": cfg.track, "fl": cfg.fl, "rate_per_h": rate,
              "spacing": cfg.spacing}
    hotspot = corridor_hotspot(
        cfg, ctx, ["opposite"], routes[0], cfg.half_width_nm, cfg.fl, (t0 - lead, t1 + lead),
        [f.callsign for f in flights], params,
    )
    return BlockOutput(flights, [hotspot])

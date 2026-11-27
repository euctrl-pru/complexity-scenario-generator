"""Overtake block: slow and fast traffic in trail on one route and level; every fast aircraft catches a slow
one inside the airspace."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from csgen.blocks.common import active_window, check_timing, corridor_hotspot, window_ref_times
from csgen.blocks.stream import along, chord_ends, entry_offset_s, flights_on_route, local_route, straight_route
from csgen.compose import BlockOutput, Ctx, register
from csgen.config import BlockBase, Typecode, ScenarioConfig, check_fl, check_point, effective_intensity, lerp, register_block
from csgen.timing import route_times

CATCH_SPAN = (0.2, 0.8)  # catch points are drawn along the middle 60 % of the route inside the airspace


@register_block
class OvertakeConfig(BlockBase):
    type: Literal["overtake"] = "overtake"
    through: tuple[float, float]
    track: float
    fl: int = 350
    slow_mach: float = 0.70
    fast_mach: float = 0.84
    slow_rate_per_h: float = 12
    fast_rate_per_h: float | None = None  # None -> lerp(2, 20, intensity)
    typecode: Typecode = "B788"  # flies M0.84 in minisky; the A320 and B738 are capped near M0.80
    spacing: Literal["even", "poisson", "bunched"] = "even"
    half_width_nm: float = 5
    t_start_min: float = 0
    t_end_min: float | None = None  # None -> scenario duration


def _validate(cfg: ScenarioConfig, block: OvertakeConfig) -> None:
    check_timing(block, positive=("half_width_nm",), rates=("slow_rate_per_h", "fast_rate_per_h"))
    check_point(cfg, block.id, "through", block.through)
    check_fl(cfg, block.id, "fl", block.fl)


def _time_from_through(cfg: OvertakeConfig, ctx: Ctx, xy: tuple[float, float], mach: float) -> float:
    """Planned time from the through point to `xy` on the route (negative when `xy` is before it)."""
    ahead = (xy[0] - cfg.through[0]) * math.sin(math.radians(cfg.track)) + \
        (xy[1] - cfg.through[1]) * math.cos(math.radians(cfg.track)) >= 0
    a, b = (cfg.through, xy) if ahead else (xy, cfg.through)
    leg = local_route(ctx.airspace, [(*a, cfg.fl), (*b, cfg.fl)], mach, None)
    dt = route_times(leg, ctx.wind)[1]
    return dt if ahead else -dt


def _fast_ref_times(cfg: OvertakeConfig, ctx: Ctx, slow_ref: np.ndarray, rate: float) -> np.ndarray:
    """Times the fast aircraft pass the through point, each placed to catch a slow aircraft.

    Each fast aircraft gets a nominal catch time (at the fast rate) and a catch point drawn uniformly
    along the middle 60 % of the route inside the airspace; it is matched with the slow aircraft that
    reaches that point inside the run closest to the nominal time.
    """
    nominal = window_ref_times(cfg, ctx, rate, field="fast_rate_per_h")
    if len(slow_ref) == 0:
        return nominal
    enter, leave = chord_ends(ctx.airspace, cfg.through, cfg.track)
    length = math.dist(enter, leave)
    out = []
    for tau in nominal:
        catch = along(enter, cfg.track, ctx.rng.uniform(*CATCH_SPAN) * length)
        t_catch = slow_ref + _time_from_through(cfg, ctx, catch, cfg.slow_mach)
        valid = t_catch[(t_catch >= 0) & (t_catch < ctx.duration_s)]
        if len(valid) == 0:
            continue
        t_c = valid[int(np.argmin(np.abs(valid - tau)))]
        out.append(t_c - _time_from_through(cfg, ctx, catch, cfg.fast_mach))
    return np.sort(np.array(out))


@register("overtake", validate=_validate)
def build_overtake(cfg: OvertakeConfig, ctx: Ctx) -> BlockOutput:
    fast_rate = cfg.fast_rate_per_h
    if fast_rate is None:
        fast_rate = lerp(2, 20, effective_intensity(ctx.cfg, cfg))
    slow_route = straight_route(ctx.airspace, cfg.through, cfg.track, cfg.fl, cfg.slow_mach, None)
    fast_route = straight_route(ctx.airspace, cfg.through, cfg.track, cfg.fl, cfg.fast_mach, None)
    slow_ref = window_ref_times(cfg, ctx, cfg.slow_rate_per_h, field="slow_rate_per_h")
    fast_ref = _fast_ref_times(cfg, ctx, slow_ref, fast_rate)
    flights = flights_on_route(slow_route, ctx, slow_ref, block_id=cfg.id, typecode=cfg.typecode)
    flights += flights_on_route(fast_route, ctx, fast_ref, block_id=cfg.id, typecode=cfg.typecode)
    if not flights:
        return BlockOutput([], [])
    t0, t1 = active_window(cfg, ctx)
    lead = entry_offset_s(slow_route, ctx.wind)
    params = {
        "through": list(cfg.through), "track": cfg.track, "fl": cfg.fl, "slow_mach": cfg.slow_mach,
        "fast_mach": cfg.fast_mach, "slow_rate_per_h": cfg.slow_rate_per_h, "fast_rate_per_h": fast_rate,
    }
    hotspot = corridor_hotspot(
        cfg, ctx, ["overtake"], slow_route, cfg.half_width_nm, cfg.fl, (t0 - lead, t1 + lead),
        [f.callsign for f in flights], params,
    )
    return BlockOutput(flights, [hotspot])

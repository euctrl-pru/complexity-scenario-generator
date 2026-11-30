"""Overtake block: slow and fast traffic in trail on one route and level; every fast aircraft catches a slow
one inside the airspace."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from csgen.blocks.common import (
    CREATION_CLEAR_NM, active_window, check_timing, corridor_hotspot, window_ref_times,
)
from csgen.blocks.stream import (
    MIN_GAP_S, along, check_line, chord_ends, entry_offset_s, flights_on_route, local_route, straight_route,
)
from csgen.compose import EXTEND_NM, BlockOutput, Ctx, register
from csgen.config import (
    BlockBase, ConfigError, Mach, ScenarioConfig, Typecode, check_fl, check_point, effective_intensity, lerp, register_block,
)
from csgen.timing import groundspeed_kt, route_times

CATCH_SPAN = (0.2, 0.8)  # catch points are drawn along the middle 60 % of the route inside the airspace
CATCH_TRIES = 20  # catch points drawn for one fast aircraft before it is placed closer than MIN_GAP_S to another


@register_block
class OvertakeConfig(BlockBase):
    type: Literal["overtake"] = "overtake"
    through: tuple[float, float]
    track: float
    fl: int = 350
    slow_mach: Mach = 0.70
    fast_mach: Mach = 0.84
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
    check_line(cfg, block.id, "through", block.through, block.track)
    if not block.fast_mach > block.slow_mach:
        raise ConfigError(f"{block.id}.fast_mach: must be above slow_mach ({block.slow_mach:g}), "
                          f"got {block.fast_mach:g}")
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

    No aircraft is created on top of another: a placement is taken only if the fast aircraft is created
    CREATION_CLEAR_NM from every slow aircraft (behind its target, when the warm start creates it mid-route at
    t = 0), no slow aircraft is created that close to it, and it is MIN_GAP_S from every other fast aircraft
    (they fly one speed, so they keep that spacing). Otherwise the next closest slow aircraft or another catch
    point is tried, CATCH_TRIES times.
    """
    nominal = window_ref_times(cfg, ctx, rate, field="fast_rate_per_h")
    if len(slow_ref) == 0:
        return nominal
    enter, leave = chord_ends(ctx.airspace, cfg.through, cfg.track)
    length = math.dist(enter, leave)
    clear_of_slow = _creation_check(cfg, ctx, slow_ref, enter, leave)
    out: list[float] = []
    for tau in nominal:
        chosen = fallback = None
        for _ in range(CATCH_TRIES):
            catch = along(enter, cfg.track, ctx.rng.uniform(*CATCH_SPAN) * length)
            t_catch = slow_ref + _time_from_through(cfg, ctx, catch, cfg.slow_mach)
            valid = t_catch[(t_catch >= 0) & (t_catch < ctx.duration_s)]
            fast_s = _time_from_through(cfg, ctx, catch, cfg.fast_mach)
            for t_c in valid[np.argsort(np.abs(valid - tau), kind="stable")][:3]:
                ref = float(t_c - fast_s)
                fallback = ref if fallback is None else fallback
                if all(abs(ref - o) >= MIN_GAP_S for o in out) and clear_of_slow(ref):
                    chosen = ref
                    break
            if chosen is not None:
                break
        if chosen is not None or fallback is not None:
            out.append(fallback if chosen is None else chosen)
    return np.sort(np.array(out))


def _creation_check(cfg: OvertakeConfig, ctx: Ctx, slow_ref: np.ndarray, enter, leave):
    """`clear(ref)`: whether a fast aircraft passing the through point at `ref` and the slow aircraft are
    CREATION_CLEAR_NM apart whenever one of them is created (at its entry time, or at t = 0 on its route).
    Positions are distances along the route from the through point, at constant groundspeed."""
    v_s = groundspeed_kt(cfg.fl, cfg.slow_mach, None, ctx.wind, cfg.track) / 3600.0  # NM per second
    v_f = groundspeed_kt(cfg.fl, cfg.fast_mach, None, ctx.wind, cfg.track) / 3600.0
    x_in = -(math.dist(cfg.through, enter) + EXTEND_NM)  # where both are created
    x_out = math.dist(cfg.through, leave) + EXTEND_NM
    slow_created = np.maximum(slow_ref + x_in / v_s, 0.0)

    def clear(ref: float) -> bool:
        created = max(ref + x_in / v_f, 0.0)
        x_fast = v_f * (created - ref)
        x_slow = v_s * (created - slow_ref)  # the slow aircraft when the fast one is created
        there = (slow_created <= created) & (x_slow <= x_out)
        if (np.abs(x_slow[there] - x_fast) < CREATION_CLEAR_NM).any():
            return False
        x_fast = v_f * (slow_created - ref)  # the fast aircraft when each slow one is created
        there = (slow_created >= created) & (x_fast <= x_out)
        return not (np.abs(x_fast[there] - v_s * (slow_created[there] - slow_ref[there])) < CREATION_CLEAR_NM).any()

    return clear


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

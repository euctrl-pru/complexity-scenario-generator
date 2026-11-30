"""Vertical block: climbers or descenders pass through the level of a cruise stream at one point."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from csgen.blocks.common import (
    CREATION_CLEAR_NM, active_window, check_timing, hotspot_for_point, meeting_clear_s, window_ref_times,
)
from csgen.blocks.stream import along, check_line, chord_ends, flights_on_route, local_route, straight_route
from csgen.compose import EXTEND_NM, BlockOutput, Ctx, register
from csgen.config import (
    BlockBase, Mach, Typecode, ConfigError, ScenarioConfig, check_fl, check_point, effective_intensity, lerp, register_block,
)
from csgen.model import RoutePoint
from csgen.timing import CLIMB_FT_PER_NM, DESCENT_FT_PER_NM, groundspeed_kt


@register_block
class VerticalConfig(BlockBase):
    type: Literal["vertical"] = "vertical"
    at: tuple[float, float]
    cruise_track: float
    cruise_fl: int = 350
    cruise_rate_per_h: float = 12
    mover_track: float
    from_fl: int  # climbers if to_fl > from_fl, else descenders
    to_fl: int
    mover_rate_per_h: float | None = None  # None -> lerp(2, 24, intensity)
    mach: Mach = 0.78
    typecode: Typecode = "B38M"  # holds FL390 in minisky; the A320 tops out near FL363
    spacing: Literal["even", "poisson", "bunched"] = "even"
    radius_nm: float = 20
    phase_s: float = Field(0, ge=0)  # shifts all reference times, e.g. to interleave blocks at one point
    t_start_min: float = 0
    t_end_min: float | None = None  # None -> scenario duration


def _validate(cfg: ScenarioConfig, block: VerticalConfig) -> None:
    check_timing(block, positive=("radius_nm",), rates=("cruise_rate_per_h", "mover_rate_per_h"))
    check_point(cfg, block.id, "at", block.at)
    for track in (block.cruise_track, block.mover_track):
        check_line(cfg, block.id, "at", block.at, track)
    for name in ("cruise_fl", "from_fl", "to_fl"):
        check_fl(cfg, block.id, name, getattr(block, name))
    if block.to_fl == block.from_fl:
        raise ConfigError(f"{block.id}.to_fl: must differ from from_fl (FL{block.from_fl})")
    lo, hi = sorted((block.from_fl, block.to_fl))
    if not lo < block.cruise_fl < hi:
        raise ConfigError(f"{block.id}.cruise_fl: FL{block.cruise_fl} must lie strictly between FL{lo} and FL{hi}")


def mover_route(cfg: VerticalConfig, ctx: Ctx) -> list[RoutePoint]:
    """Along `mover_track` through `at`: level at from_fl, a level change that passes `at` at cruise_fl,
    level at to_fl. The change follows the planning gradient, so it starts and ends at fixed distances
    either side of `at`; the route reaches EXTEND_NM outside the airspace or the ends of the change."""
    gradient = CLIMB_FT_PER_NM if cfg.to_fl > cfg.from_fl else DESCENT_FT_PER_NM
    before = abs(cfg.cruise_fl - cfg.from_fl) * 100 / gradient
    after = abs(cfg.to_fl - cfg.cruise_fl) * 100 / gradient
    enter, leave = chord_ends(ctx.airspace, cfg.at, cfg.mover_track)
    entry, exit_ = along(enter, cfg.mover_track, -EXTEND_NM), along(leave, cfg.mover_track, EXTEND_NM)
    start, end = along(cfg.at, cfg.mover_track, -before), along(cfg.at, cfg.mover_track, after)
    points = [(*start, cfg.from_fl), (*cfg.at, cfg.cruise_fl), (*end, cfg.to_fl)]
    if _dist(entry, cfg.at) > before:
        points.insert(0, (*entry, cfg.from_fl))
    if _dist(exit_, cfg.at) > after:
        points.append((*exit_, cfg.to_fl))
    return local_route(ctx.airspace, points, cfg.mach, None)


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _shared(times: np.ndarray, n: int) -> np.ndarray:
    """n of `times`, spread evenly over them (all of them when n >= len(times))."""
    if n >= len(times):
        return times
    if n <= 0:
        return times[:0]
    return times[np.round(np.linspace(0, len(times) - 1, n)).astype(int)]


def _first_meeting_s(cfg: VerticalConfig, ctx: Ctx, mover_rate: float) -> float:
    """Shift of the reference times so the first mover and cruiser are not created on one spot (with the warm
    start a meeting at t = 0 would be): until they are CREATION_CLEAR_NM apart, or the mover is 1300 ft from
    the cruise level. Added to `phase_s`; zero when the window starts late enough or one of the streams is empty."""
    if cfg.cruise_rate_per_h <= 0 or mover_rate <= 0:
        return 0.0
    gs_c = groundspeed_kt(cfg.cruise_fl, cfg.mach, None, ctx.wind, cfg.cruise_track)
    gs_m = groundspeed_kt(cfg.cruise_fl, cfg.mach, None, ctx.wind, cfg.mover_track)
    gradient = CLIMB_FT_PER_NM if cfg.to_fl > cfg.from_fl else DESCENT_FT_PER_NM
    level_clear = CREATION_CLEAR_NM / 5.0 * 1000.0 / gradient / gs_m * 3600.0
    clear = min(meeting_clear_s(gs_c, gs_m, cfg.mover_track - cfg.cruise_track), level_clear)
    return max(0.0, clear - active_window(cfg, ctx)[0])


@register("vertical", validate=_validate)
def build_vertical(cfg: VerticalConfig, ctx: Ctx) -> BlockOutput:
    mover_rate = cfg.mover_rate_per_h
    if mover_rate is None:
        mover_rate = lerp(2, 24, effective_intensity(ctx.cfg, cfg))
    phase = cfg.phase_s + _first_meeting_s(cfg, ctx, mover_rate)
    cruise_ref = window_ref_times(cfg, ctx, cfg.cruise_rate_per_h, phase, field="cruise_rate_per_h")
    mover_ref = window_ref_times(cfg, ctx, mover_rate, phase, field="mover_rate_per_h")
    # Share the reference times: the sparser stream reuses a spread subset of the denser stream's times,
    # so each aircraft of the sparser stream meets one of the other at `at`.
    if 0 < len(mover_ref) <= len(cruise_ref):
        mover_ref = _shared(cruise_ref, len(mover_ref))
    elif 0 < len(cruise_ref) < len(mover_ref):
        cruise_ref = _shared(mover_ref, len(cruise_ref))
    cruise_route = straight_route(ctx.airspace, cfg.at, cfg.cruise_track, cfg.cruise_fl, cfg.mach, None)
    route = mover_route(cfg, ctx)
    through = next(i for i, p in enumerate(route) if p.fl == cfg.cruise_fl)
    flights = flights_on_route(cruise_route, ctx, cruise_ref, block_id=cfg.id, typecode=cfg.typecode)
    flights += flights_on_route(route, ctx, mover_ref, block_id=cfg.id, typecode=cfg.typecode,
                                through_index=through)
    if not flights:
        return BlockOutput([], [])
    params = {
        "at": list(cfg.at), "cruise_track": cfg.cruise_track, "cruise_fl": cfg.cruise_fl,
        "cruise_rate_per_h": cfg.cruise_rate_per_h, "mover_track": cfg.mover_track, "from_fl": cfg.from_fl,
        "to_fl": cfg.to_fl, "mover_rate_per_h": mover_rate, "spacing": cfg.spacing, "phase_s": cfg.phase_s,
    }
    hotspot = hotspot_for_point(
        cfg, ctx, ["vertical"], cfg.at, cfg.radius_nm, [cfg.from_fl, cfg.to_fl],
        np.concatenate([cruise_ref, mover_ref]), [f.callsign for f in flights], params, fl_margin=0,
    )
    return BlockOutput(flights, [hotspot])

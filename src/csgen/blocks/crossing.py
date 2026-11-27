"""Crossing block: two streams whose aircraft reach the crossing point at the same times."""

from __future__ import annotations

import math
from typing import Literal

from csgen.blocks.common import (
    active_window, check_timing, hotspot_for_point, interaction_radius_nm, meeting_clear_s, window_ref_times,
)
from csgen.blocks.stream import StreamConfig, check_line, make_stream
from csgen.compose import BlockOutput, Ctx, register
from csgen.config import (
    BlockBase, Mach, ScenarioConfig, Typecode, check_fl, check_point, effective_intensity, lerp, register_block,
)
from csgen.timing import groundspeed_kt


@register_block
class CrossingConfig(BlockBase):
    type: Literal["crossing"] = "crossing"
    at: tuple[float, float]
    track: float = 90
    angle: float = 90  # second stream track = track + angle
    fl: int = 350
    fl_b: int | None = None  # second stream level; None -> fl
    rate_per_h: float | None = None  # per stream; None -> lerp(rate_min, rate_max, intensity)
    rate_min: float = 4  # used only when rate_per_h is None
    rate_max: float = 30
    mach: Mach = 0.78
    typecode: Typecode = "A320"
    spacing: Literal["even", "poisson", "bunched"] = "even"
    radius_nm: float | None = None  # None -> interaction_radius_nm(angle)
    t_start_min: float = 0
    t_end_min: float | None = None  # None -> scenario duration


def _validate(cfg: ScenarioConfig, block: CrossingConfig) -> None:
    check_timing(block, positive=("radius_nm",), rates=("rate_per_h", "rate_min", "rate_max"))
    check_point(cfg, block.id, "at", block.at)
    for track in (block.track, block.track + block.angle):
        check_line(cfg, block.id, "at", block.at, track)
    check_fl(cfg, block.id, "fl", block.fl)
    if block.fl_b is not None:
        check_fl(cfg, block.id, "fl_b", block.fl_b)


def _first_meeting_s(cfg: CrossingConfig, ctx: Ctx, rate: float, fl_b: int) -> float:
    """Shift of the reference times so the first pair is not created on one spot: with the warm start a
    meeting at t = 0 would be. Zero when the window starts late enough, or the streams are 1000 ft apart."""
    if abs(fl_b - cfg.fl) >= 10 or rate <= 0:
        return 0.0
    gs_a = groundspeed_kt(cfg.fl, cfg.mach, None, ctx.wind, cfg.track)
    gs_b = groundspeed_kt(fl_b, cfg.mach, None, ctx.wind, cfg.track + cfg.angle)
    clear = meeting_clear_s(gs_a, gs_b, cfg.angle)
    if not math.isfinite(clear):
        return 0.0  # one track, one speed: the streams fly on top of each other whatever the time
    return max(0.0, clear - active_window(cfg, ctx)[0])


@register("crossing", validate=_validate)
def build_crossing(cfg: CrossingConfig, ctx: Ctx) -> BlockOutput:
    rate = cfg.rate_per_h
    if rate is None:
        rate = lerp(cfg.rate_min, cfg.rate_max, effective_intensity(ctx.cfg, cfg))
    fl_b = cfg.fl if cfg.fl_b is None else cfg.fl_b
    t_ref = window_ref_times(cfg, ctx, rate, phase_s=_first_meeting_s(cfg, ctx, rate, fl_b))
    common = dict(id=cfg.id, through=cfg.at, mach=cfg.mach, typecode=cfg.typecode)
    arm_a = StreamConfig(track=cfg.track, fl=cfg.fl, **common)
    arm_b = StreamConfig(track=(cfg.track + cfg.angle) % 360.0, fl=fl_b, **common)
    flights = make_stream(arm_a, ctx, t_ref) + make_stream(arm_b, ctx, t_ref)
    if not flights:
        return BlockOutput([], [])
    radius = interaction_radius_nm(cfg.angle) if cfg.radius_nm is None else cfg.radius_nm
    params = {
        "at": list(cfg.at), "track": cfg.track, "angle": cfg.angle, "fl": cfg.fl, "fl_b": fl_b,
        "rate_per_h": rate, "spacing": cfg.spacing, "radius_nm": radius,
    }
    hotspot = hotspot_for_point(
        cfg, ctx, ["crossing"], cfg.at, radius, [cfg.fl, fl_b], t_ref,
        [f.callsign for f in flights], params,
    )
    return BlockOutput(flights, [hotspot])

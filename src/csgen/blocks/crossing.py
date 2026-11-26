"""Crossing block: two streams whose aircraft reach the crossing point at the same times."""

from __future__ import annotations

from typing import Literal

import numpy as np

from csgen.blocks.common import hotspot_for_point
from csgen.blocks.stream import StreamConfig, make_stream, ref_times
from csgen.compose import BlockOutput, Ctx, register
from csgen.config import BlockBase, ScenarioConfig, check_fl, check_point, effective_intensity, lerp, register_block


@register_block
class CrossingConfig(BlockBase):
    type: Literal["crossing"] = "crossing"
    at: tuple[float, float]
    track: float = 90
    angle: float = 90  # second stream track = track + angle
    fl: int = 350
    fl_b: int | None = None  # second stream level; None -> fl
    rate_per_h: float | None = None  # per stream; None -> lerp(4, 30, intensity)
    mach: float = 0.78
    typecode: str = "A320"
    spacing: Literal["even", "poisson", "bunched"] = "even"
    radius_nm: float = 15
    t_start_min: float = 0
    t_end_min: float | None = None  # None -> scenario duration


def _validate(cfg: ScenarioConfig, block: CrossingConfig) -> None:
    check_point(cfg, block.id, "at", block.at)
    check_fl(cfg, block.id, "fl", block.fl)
    if block.fl_b is not None:
        check_fl(cfg, block.id, "fl_b", block.fl_b)


@register("crossing", validate=_validate)
def build_crossing(cfg: CrossingConfig, ctx: Ctx) -> BlockOutput:
    rate = cfg.rate_per_h
    if rate is None:
        rate = lerp(4, 30, effective_intensity(ctx.cfg, cfg))
    t0 = cfg.t_start_min * 60.0
    t1 = ctx.duration_s if cfg.t_end_min is None else min(cfg.t_end_min * 60.0, ctx.duration_s)
    t_ref = t0 + ref_times(rate, max(0.0, t1 - t0), cfg.spacing, 4, ctx.rng)
    fl_b = cfg.fl if cfg.fl_b is None else cfg.fl_b
    common = dict(id=cfg.id, through=cfg.at, mach=cfg.mach, typecode=cfg.typecode)
    arm_a = StreamConfig(track=cfg.track, fl=cfg.fl, **common)
    arm_b = StreamConfig(track=(cfg.track + cfg.angle) % 360.0, fl=fl_b, **common)
    flights = make_stream(arm_a, ctx, t_ref) + make_stream(arm_b, ctx, t_ref)
    if not flights:
        return BlockOutput([], [])
    params = {
        "at": list(cfg.at), "track": cfg.track, "angle": cfg.angle, "fl": cfg.fl, "fl_b": fl_b,
        "rate_per_h": rate, "spacing": cfg.spacing,
    }
    hotspot = hotspot_for_point(
        cfg, ctx, ["crossing"], cfg.at, cfg.radius_nm, [cfg.fl, fl_b], t_ref,
        [f.callsign for f in flights], params,
    )
    return BlockOutput(flights, [hotspot])

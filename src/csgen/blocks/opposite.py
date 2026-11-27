"""Opposite block: two streams head-on on the same line and level."""

from __future__ import annotations

from typing import Literal

from csgen.blocks.common import active_window, check_timing, corridor_hotspot, window_ref_times
from csgen.blocks.stream import entry_offset_s, flights_on_route, straight_route
from csgen.compose import BlockOutput, Ctx, register
from csgen.config import BlockBase, Typecode, ScenarioConfig, check_fl, check_point, effective_intensity, lerp, register_block


@register_block
class OppositeConfig(BlockBase):
    type: Literal["opposite"] = "opposite"
    through: tuple[float, float]
    track: float
    fl: int = 350
    rate_per_h: float | None = None  # per direction; None -> lerp(4, 30, intensity)
    mach: float = 0.78
    typecode: Typecode = "A320"
    spacing: Literal["even", "poisson", "bunched"] = "even"
    half_width_nm: float = 5
    t_start_min: float = 0
    t_end_min: float | None = None  # None -> scenario duration


def _validate(cfg: ScenarioConfig, block: OppositeConfig) -> None:
    check_timing(block, positive=("half_width_nm",), rates=("rate_per_h",))
    check_point(cfg, block.id, "through", block.through)
    check_fl(cfg, block.id, "fl", block.fl)


@register("opposite", validate=_validate)
def build_opposite(cfg: OppositeConfig, ctx: Ctx) -> BlockOutput:
    rate = cfg.rate_per_h
    if rate is None:
        rate = lerp(4, 30, effective_intensity(ctx.cfg, cfg))
    flights = []
    routes = [straight_route(ctx.airspace, cfg.through, track, cfg.fl, cfg.mach, None)
              for track in (cfg.track, (cfg.track + 180.0) % 360.0)]
    for route in routes:
        t_ref = window_ref_times(cfg, ctx, rate)  # independent per direction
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

"""Merge block: two to four inbound streams reach one fix at the same times and leave on one track."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from csgen.blocks.common import check_timing, hotspot_for_point, window_ref_times
from csgen.blocks.stream import along, chord_ends, flights_on_route, local_route
from csgen.compose import EXTEND_NM, BlockOutput, Ctx, register
from csgen.config import BlockBase, ScenarioConfig, check_fl, check_point, effective_intensity, lerp, register_block


@register_block
class MergeConfig(BlockBase):
    type: Literal["merge"] = "merge"
    at: tuple[float, float]
    out_track: float
    in_tracks: list[float] = Field(min_length=2, max_length=4)
    fl: int = 350
    rate_per_h: float | None = None  # per inbound stream; None -> lerp(4, 20, intensity)
    mach: float = 0.78
    typecode: str = "A320"
    spacing: Literal["even", "poisson", "bunched"] = "even"
    radius_nm: float = 15
    t_start_min: float = 0
    t_end_min: float | None = None  # None -> scenario duration


def _validate(cfg: ScenarioConfig, block: MergeConfig) -> None:
    check_timing(block, positive=("radius_nm",), rates=("rate_per_h",))
    check_point(cfg, block.id, "at", block.at)
    check_fl(cfg, block.id, "fl", block.fl)


def merge_route(cfg: MergeConfig, ctx: Ctx, in_track: float):
    """Entry (EXTEND_NM outside) along `in_track` -> the fix -> exit (EXTEND_NM outside) along `out_track`."""
    enter, _ = chord_ends(ctx.airspace, cfg.at, in_track)
    _, leave = chord_ends(ctx.airspace, cfg.at, cfg.out_track)
    points = [along(enter, in_track, -EXTEND_NM), cfg.at, along(leave, cfg.out_track, EXTEND_NM)]
    return local_route(ctx.airspace, [(x, y, cfg.fl) for x, y in points], cfg.mach, None)


@register("merge", validate=_validate)
def build_merge(cfg: MergeConfig, ctx: Ctx) -> BlockOutput:
    rate = cfg.rate_per_h
    if rate is None:
        rate = lerp(4, 20, effective_intensity(ctx.cfg, cfg))
    t_ref = window_ref_times(cfg, ctx, rate)
    flights = []
    for track in cfg.in_tracks:
        flights += flights_on_route(merge_route(cfg, ctx, track), ctx, t_ref, block_id=cfg.id, typecode=cfg.typecode)
    if not flights:
        return BlockOutput([], [])
    params = {
        "at": list(cfg.at), "out_track": cfg.out_track, "in_tracks": list(cfg.in_tracks), "fl": cfg.fl,
        "rate_per_h": rate, "spacing": cfg.spacing,
    }
    hotspot = hotspot_for_point(
        cfg, ctx, ["merge"], cfg.at, cfg.radius_nm, [cfg.fl], t_ref, [f.callsign for f in flights], params,
    )
    return BlockOutput(flights, [hotspot])

"""Merge block: two to four inbound streams converge on one fix and leave interleaved on one track."""

from __future__ import annotations

import itertools
from typing import Literal

import numpy as np
from pydantic import Field

from csgen.blocks.common import (
    active_window, check_timing, fold_angle, hotspot_for_point, interaction_radius_nm, window_ref_times,
)
from csgen.blocks.stream import MIN_GAP_S, along, check_line, chord_ends, flights_on_route, local_route
from csgen.compose import EXTEND_NM, BlockOutput, Ctx, register
from csgen.config import (
    BlockBase, Mach, Typecode, ConfigError, ScenarioConfig, check_fl, check_point, effective_intensity, lerp, register_block,
)


@register_block
class MergeConfig(BlockBase):
    type: Literal["merge"] = "merge"
    at: tuple[float, float]
    out_track: float
    in_tracks: list[float] = Field(min_length=2, max_length=4)
    fl: int = 350
    # Per inbound stream; None -> lerp(4, min(20, max_rate_per_h(n)), intensity) for n inbound streams.
    rate_per_h: float | None = None
    mach: Mach = 0.78
    typecode: Typecode = "A320"
    spacing: Literal["even", "poisson", "bunched"] = "even"
    # Sigma of the normal jitter on each aircraft's time at the fix, clipped so neighbours in the merged
    # flow stay at least MIN_GAP_S apart; 0 disables.
    jitter_s: float = 20
    radius_nm: float | None = None  # None -> interaction_radius_nm(closest pair of inbound tracks)
    t_start_min: float = 0
    t_end_min: float | None = None  # None -> scenario duration


RATE_MIN, RATE_MAX = 4.0, 20.0  # per inbound stream, for intensity 0 and 1


def max_rate_per_h(n_streams: int) -> float:
    """Highest rate per inbound stream that keeps the merged flow at one aircraft per MIN_GAP_S."""
    return 3600.0 / (n_streams * MIN_GAP_S)


def _validate(cfg: ScenarioConfig, block: MergeConfig) -> None:
    check_timing(block, positive=("radius_nm",), rates=("rate_per_h", "jitter_s"))
    check_point(cfg, block.id, "at", block.at)
    for track in (*block.in_tracks, block.out_track):
        check_line(cfg, block.id, "at", block.at, track)
    check_fl(cfg, block.id, "fl", block.fl)
    n = len(block.in_tracks)
    if block.rate_per_h is not None and block.rate_per_h > max_rate_per_h(n):
        raise ConfigError(
            f"{block.id}.rate_per_h: {block.rate_per_h:g}/h per stream would put more than one aircraft per "
            f"{MIN_GAP_S:g} s in the merged flow; with {n} inbound streams the maximum is "
            f"{max_rate_per_h(n):g}/h"
        )


def merge_route(cfg: MergeConfig, ctx: Ctx, in_track: float):
    """Entry (EXTEND_NM outside) along `in_track` -> the fix -> exit (EXTEND_NM outside) along `out_track`."""
    enter, _ = chord_ends(ctx.airspace, cfg.at, in_track)
    _, leave = chord_ends(ctx.airspace, cfg.at, cfg.out_track)
    points = [along(enter, in_track, -EXTEND_NM), cfg.at, along(leave, cfg.out_track, EXTEND_NM)]
    return local_route(ctx.airspace, [(x, y, cfg.fl) for x, y in points], cfg.mach, None)


def stream_ref_times(cfg: MergeConfig, ctx: Ctx, base: np.ndarray, rate: float, k: int) -> np.ndarray:
    """Times inbound stream k reaches the fix, so the merged flow leaves interleaved, never in formation.

    Stream k is staggered by k/n of the headway (gap = headway / n between neighbours in the merged flow),
    plus normal jitter clipped to +/-(gap - MIN_GAP_S)/2 so neighbours stay at least MIN_GAP_S apart.
    Times are kept inside the active window: a slot pushed past its end is dropped, not wrapped.
    """
    if rate <= 0:
        return base
    gap = 3600.0 / rate / len(cfg.in_tracks)
    t = base + k * gap
    if cfg.jitter_s > 0:
        limit = max(0.0, (gap - MIN_GAP_S) / 2.0)
        t = t + np.clip(ctx.rng.normal(0.0, cfg.jitter_s, size=len(t)), -limit, limit)
    t0, t1 = active_window(cfg, ctx)
    t = np.maximum(t, t0)
    return t[t < t1]


def default_radius_nm(cfg: MergeConfig) -> float:
    theta = min(fold_angle(a - b) for a, b in itertools.combinations(cfg.in_tracks, 2))
    return interaction_radius_nm(theta)


@register("merge", validate=_validate)
def build_merge(cfg: MergeConfig, ctx: Ctx) -> BlockOutput:
    rate = cfg.rate_per_h
    if rate is None:
        rate_max = min(RATE_MAX, max_rate_per_h(len(cfg.in_tracks)))
        rate = lerp(RATE_MIN, rate_max, effective_intensity(ctx.cfg, cfg))
    base = window_ref_times(cfg, ctx, rate)
    flights, all_ref = [], []
    for k, track in enumerate(cfg.in_tracks):
        t_ref = stream_ref_times(cfg, ctx, base, rate, k)
        all_ref.append(t_ref)
        flights += flights_on_route(merge_route(cfg, ctx, track), ctx, t_ref, block_id=cfg.id, typecode=cfg.typecode)
    if not flights:
        return BlockOutput([], [])
    radius = default_radius_nm(cfg) if cfg.radius_nm is None else cfg.radius_nm
    params = {
        "at": list(cfg.at), "out_track": cfg.out_track, "in_tracks": list(cfg.in_tracks), "fl": cfg.fl,
        "rate_per_h": rate, "spacing": cfg.spacing, "jitter_s": cfg.jitter_s, "radius_nm": radius,
    }
    hotspot = hotspot_for_point(
        cfg, ctx, ["merge"], cfg.at, radius, [cfg.fl], np.concatenate(all_ref),
        [f.callsign for f in flights], params,
    )
    return BlockOutput(flights, [hotspot])

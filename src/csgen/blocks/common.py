"""Helpers shared by blocks."""

from __future__ import annotations

import math

import numpy as np

from csgen import geo
from csgen.blocks.stream import note_burst, ref_times, stream_spacing
from csgen.compose import CREATION_SEP_NM, Ctx
from csgen.config import BlockBase, ConfigError, effective_intensity
from csgen.model import Hotspot, RoutePoint

HOTSPOT_TIME_MARGIN_S = 120.0
HOTSPOT_TIME_MARGIN_S_PER_NM = 8.0  # about the time to cross one NM at 450 kt
HOTSPOT_FL_MARGIN = 10
INTERACTION_HALF_RANGE_NM = 10.0  # half the 20 NM interaction distance of `metrics.interactions`
RADIUS_MIN_NM, RADIUS_MAX_NM = 15.0, 60.0
# Aircraft a block plans to meet are created at least this far apart (compose drops a flight created within
# CREATION_SEP_NM of another): with the warm start, a meeting planned at t = 0 would create both on one spot.
CREATION_CLEAR_NM = 1.3 * CREATION_SEP_NM


def meeting_clear_s(gs_a_kt: float, gs_b_kt: float, theta_deg: float) -> float:
    """Time before two aircraft meet at a point, on tracks `theta_deg` apart, at which they are still
    CREATION_CLEAR_NM apart (infinite for one track and one speed)."""
    theta = math.radians(fold_angle(theta_deg))
    closing = math.sqrt(max(gs_a_kt ** 2 + gs_b_kt ** 2 - 2.0 * gs_a_kt * gs_b_kt * math.cos(theta), 0.0))
    return math.inf if closing < 1e-9 else CREATION_CLEAR_NM / closing * 3600.0


def fold_angle(deg: float) -> float:
    """Angle between two tracks folded into [0, 180]."""
    a = deg % 360.0
    return min(a, 360.0 - a)


def interaction_radius_nm(theta_deg: float) -> float:
    """Default hotspot radius for traffic converging on a point along tracks `theta_deg` apart.

    Two such aircraft are within 20 NM of each other once each is within 10 / sin(theta / 2) NM of the
    point; clamped to 15..60 NM.
    """
    s = math.sin(math.radians(fold_angle(theta_deg)) / 2.0)
    if s <= 0:
        return RADIUS_MAX_NM
    return min(max(INTERACTION_HALF_RANGE_NM / s, RADIUS_MIN_NM), RADIUS_MAX_NM)


def check_timing(block: BlockBase, *, positive: tuple[str, ...] = (), rates: tuple[str, ...] = ()) -> None:
    """Validate a timed block: active window, strictly positive sizes and non-negative rates (None allowed)."""
    if block.t_start_min < 0:
        raise ConfigError(f"{block.id}.t_start_min: must be >= 0, got {block.t_start_min:g}")
    if block.t_end_min is not None and block.t_end_min <= block.t_start_min:
        raise ConfigError(
            f"{block.id}.t_end_min: must be after t_start_min ({block.t_start_min:g}), got {block.t_end_min:g}"
        )
    for name in positive:
        value = getattr(block, name)
        if value is not None and not value > 0:
            raise ConfigError(f"{block.id}.{name}: must be > 0, got {value:g}")
    for name in rates:
        value = getattr(block, name)
        if value is not None and value < 0:
            raise ConfigError(f"{block.id}.{name}: must be >= 0, got {value:g}")


def active_window(block: BlockBase, ctx: Ctx) -> tuple[float, float]:
    """(start, end) in seconds of a timed block's reference times."""
    t0 = block.t_start_min * 60.0
    t1 = ctx.duration_s if block.t_end_min is None else min(block.t_end_min * 60.0, ctx.duration_s)
    return t0, max(t0, t1)


def window_ref_times(
    block: BlockBase, ctx: Ctx, rate_per_h: float, phase_s: float = 0.0, field: str = "rate_per_h"
) -> np.ndarray:
    """Reference times at `rate_per_h` (the block's field `field`) within the block's active window, with
    its spacing (or a bunching modifier's), shifted by `phase_s`; a time shifted past the end of the window
    is dropped."""
    t0, t1 = active_window(block, ctx)
    spacing, burst = stream_spacing(block, ctx)
    note_burst(block, ctx, spacing, rate_per_h, t1 - t0, burst)
    t = t0 + ref_times(rate_per_h, t1 - t0, spacing, burst, ctx.rng, field=f"{block.id}.{field}") + phase_s
    return t[t < t1]


def corridor_hotspot(
    block: BlockBase,
    ctx: Ctx,
    drivers: list[str],
    route: list[RoutePoint],
    half_width_nm: float,
    fl: int,
    window: tuple[float, float],
    callsigns: list[str],
    params: dict,
) -> Hotspot:
    """Hotspot along a route: corridor clipped to the airspace, level band fl-10..fl+10, the given window.
    Flagged `no_drift_check`: a corridor has no single point the flights pass."""
    polygon = geo.corridor([(p.lat, p.lon) for p in route], half_width_nm).intersection(ctx.airspace.polygon)
    return Hotspot(
        id=block.id, block_id=block.id, drivers=list(drivers), polygon=polygon,
        fl_min=fl - HOTSPOT_FL_MARGIN, fl_max=fl + HOTSPOT_FL_MARGIN,
        t_start=max(0.0, window[0]), t_end=min(ctx.duration_s, window[1]),
        intensity=effective_intensity(ctx.cfg, block),
        params={**params, "no_drift_check": True}, callsigns=list(callsigns),
    )


def hotspot_for_point(
    block: BlockBase,
    ctx: Ctx,
    drivers: list[str],
    at_xy: tuple[float, float],
    radius_nm: float,
    fls: list[int],
    t_ref: np.ndarray,
    callsigns: list[str],
    params: dict,
    fl_margin: int = HOTSPOT_FL_MARGIN,
) -> Hotspot:
    """Hotspot around a point: disc clipped to the airspace, level band
    min(fls)-fl_margin..max(fls)+fl_margin, reference times
    -/+ the time to cross the radius (at least 120 s)."""
    lat, lon = geo.to_latlon(ctx.airspace.center, *at_xy)
    margin_s = max(HOTSPOT_TIME_MARGIN_S, HOTSPOT_TIME_MARGIN_S_PER_NM * radius_nm)
    return Hotspot(
        id=block.id, block_id=block.id, drivers=list(drivers),
        polygon=geo.disc(lat, lon, radius_nm).intersection(ctx.airspace.polygon),
        fl_min=min(fls) - fl_margin, fl_max=max(fls) + fl_margin,
        t_start=max(0.0, float(np.min(t_ref)) - margin_s),
        t_end=min(ctx.duration_s, float(np.max(t_ref)) + margin_s),
        intensity=effective_intensity(ctx.cfg, block),
        params=params, callsigns=list(callsigns),
    )

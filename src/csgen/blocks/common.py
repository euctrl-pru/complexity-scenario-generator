"""Helpers shared by blocks."""

from __future__ import annotations

import numpy as np

from csgen import geo
from csgen.compose import Ctx
from csgen.config import BlockBase, effective_intensity
from csgen.model import Hotspot

HOTSPOT_TIME_MARGIN_S = 120.0
HOTSPOT_FL_MARGIN = 10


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
) -> Hotspot:
    """Hotspot around a point: disc, level band min(fls)-10..max(fls)+10, reference times -/+ 120 s."""
    lat, lon = geo.to_latlon(ctx.airspace.center, *at_xy)
    return Hotspot(
        id=block.id, block_id=block.id, drivers=list(drivers),
        polygon=geo.disc(lat, lon, radius_nm),
        fl_min=min(fls) - HOTSPOT_FL_MARGIN, fl_max=max(fls) + HOTSPOT_FL_MARGIN,
        t_start=max(0.0, float(np.min(t_ref)) - HOTSPOT_TIME_MARGIN_S),
        t_end=min(ctx.duration_s, float(np.max(t_ref)) + HOTSPOT_TIME_MARGIN_S),
        intensity=effective_intensity(ctx.cfg, block),
        params=params, callsigns=list(callsigns),
    )

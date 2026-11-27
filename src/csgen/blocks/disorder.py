"""Disorder block: free-route traffic with random points, tracks and levels, confined to a region."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import Field
from shapely.geometry import LineString, Polygon, box

from csgen import geo
from csgen.blocks.common import HOTSPOT_FL_MARGIN
from csgen.blocks.stream import along, check_count, flights_on_route, local_route
from csgen.compose import EXTEND_NM, BlockOutput, Ctx, register
from csgen.config import (
    BlockBase, Mach, Typecode, ConfigError, ScenarioConfig, check_fl, effective_intensity, lerp, register_block,
)
from csgen.model import Hotspot


@register_block
class DisorderConfig(BlockBase):
    type: Literal["disorder"] = "disorder"
    center: tuple[float, float] = (0, 0)
    width_nm: float | None = None  # None -> the airspace's width
    height_nm: float | None = None  # None -> the airspace's height
    fls: list[int] = Field(default_factory=lambda: [330, 340, 350, 360, 370], min_length=1)
    per_h: float | None = None  # None -> lerp(per_h_min, per_h_max, intensity)
    per_h_min: float = 10  # used only when per_h is None
    per_h_max: float = 120
    mach: Mach = 0.78
    typecode: Typecode = "B738"  # holds FL370 at M0.78 in minisky; the A320 tops out near FL363
    # Times at the random points: uniformly random, or evenly spread over the run (which keeps the number of
    # aircraft in the region steady, e.g. to match another run's density).
    times: Literal["random", "even"] = "random"


def _region_size(cfg: ScenarioConfig, block: DisorderConfig) -> tuple[float, float]:
    w = cfg.airspace.width_nm if block.width_nm is None else block.width_nm
    h = cfg.airspace.height_nm if block.height_nm is None else block.height_nm
    return w, h


def _validate(cfg: ScenarioConfig, block: DisorderConfig) -> None:
    for name in ("width_nm", "height_nm"):
        value = getattr(block, name)
        if value is not None and not value > 0:
            raise ConfigError(f"{block.id}.{name}: must be > 0, got {value:g}")
    for name in ("per_h", "per_h_min", "per_h_max"):
        value = getattr(block, name)
        if value is not None and value < 0:
            raise ConfigError(f"{block.id}.{name}: must be >= 0, got {value:g}")
    w, h = _region_size(cfg, block)
    cx, cy = block.center
    a = cfg.airspace
    if abs(cx) + w / 2.0 > a.width_nm / 2.0 + 1e-9 or abs(cy) + h / 2.0 > a.height_nm / 2.0 + 1e-9:
        field = "width_nm" if block.width_nm is not None else "height_nm" if block.height_nm is not None else "center"
        raise ConfigError(
            f"{block.id}.{field}: the {w:g} x {h:g} NM region at {list(block.center)} extends outside the "
            f"airspace ({a.width_nm:g} x {a.height_nm:g} NM)"
        )
    for fl in block.fls:
        check_fl(cfg, block.id, "fls", fl)


def region(cfg: DisorderConfig, ctx: Ctx) -> Polygon:
    """The region as a local (x_nm, y_nm) rectangle."""
    w, h = _region_size(ctx.cfg, cfg)
    cx, cy = cfg.center
    return box(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)


def region_chord(local_region: Polygon, through_xy: tuple[float, float], track: float):
    """Local points where the line along `track` through `through_xy` enters and leaves the region."""
    ux, uy = math.sin(math.radians(track)), math.cos(math.radians(track))
    x0, y0 = through_xy
    minx, miny, maxx, maxy = local_region.bounds
    reach = 2.0 * math.hypot(maxx - minx, maxy - miny)
    chord = LineString([(x0 - ux * reach, y0 - uy * reach), (x0 + ux * reach, y0 + uy * reach)])
    chord = chord.intersection(local_region)
    return chord.coords[0], chord.coords[-1]


def _local_to_latlon(ctx: Ctx, poly: Polygon) -> Polygon:
    return Polygon([geo.to_latlon(ctx.airspace.center, x, y)[::-1] for x, y in poly.exterior.coords])


@register("disorder", validate=_validate)
def build_disorder(cfg: DisorderConfig, ctx: Ctx) -> BlockOutput:
    """Each aircraft: a uniformly random point in the region, track and level, and a time at that point
    (uniformly random, or evenly spread with `times: even`). Its route is the region's chord through the
    point, extended EXTEND_NM at both ends."""
    rate = cfg.per_h
    if rate is None:
        rate = lerp(cfg.per_h_min, cfg.per_h_max, effective_intensity(ctx.cfg, cfg))
    check_count(rate * ctx.duration_s / 3600.0, f"{cfg.id}.per_h", f"{rate:g}/h over {ctx.duration_s / 3600.0:g} h")
    n = int(round(rate * ctx.duration_s / 3600.0))
    local_region = region(cfg, ctx)
    minx, miny, maxx, maxy = local_region.bounds
    xs = ctx.rng.uniform(minx, maxx, n)
    ys = ctx.rng.uniform(miny, maxy, n)
    tracks = ctx.rng.uniform(0.0, 360.0, n)
    levels = ctx.rng.choice(np.asarray(cfg.fls), n)
    if cfg.times == "random":
        t_ref = ctx.rng.uniform(0.0, ctx.duration_s, n)
    else:
        t_ref = (np.arange(n) + 0.5) * (ctx.duration_s / max(n, 1))
    flights = []
    for x, y, track, fl, t in zip(xs, ys, tracks, levels, t_ref):
        enter, leave = region_chord(local_region, (x, y), track)
        points = [along(enter, track, -EXTEND_NM), (x, y), along(leave, track, EXTEND_NM)]
        route = local_route(ctx.airspace, [(px, py, int(fl)) for px, py in points], cfg.mach, None)
        flights += flights_on_route(route, ctx, np.array([t]), block_id=cfg.id, typecode=cfg.typecode)
    if not flights:
        return BlockOutput([], [])
    w, h = _region_size(ctx.cfg, cfg)
    polygon = _local_to_latlon(ctx, local_region.buffer(EXTEND_NM)).intersection(ctx.airspace.polygon)
    hotspot = Hotspot(
        id=cfg.id, block_id=cfg.id, drivers=["disorder"], polygon=polygon,
        fl_min=min(cfg.fls) - HOTSPOT_FL_MARGIN, fl_max=max(cfg.fls) + HOTSPOT_FL_MARGIN,
        t_start=0.0, t_end=ctx.duration_s, intensity=effective_intensity(ctx.cfg, cfg),
        params={"center": list(cfg.center), "width_nm": w, "height_nm": h, "fls": list(cfg.fls),
                "per_h": rate, "mach": cfg.mach, "times": cfg.times},
        callsigns=[f.callsign for f in flights],
    )
    return BlockOutput(flights, [hotspot])

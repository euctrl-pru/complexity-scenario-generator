"""Event block: one aircraft descends rapidly through occupied levels.

The design rate is 6000 ft/min, but minisky caps every descent at its performance model's minimum vertical
speed for the type (at most about 3300 ft/min, see `ACHIEVED_DESCENT_FPM`), and VNAV only flies its fixed
3000 ft per 10 NM path (about 2250 ft/min). The descent is therefore commanded with a timed
`ALT <cs> <fl> <rate>` at the steepest rate minisky achieves for the type, and planned at that rate.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from csgen import geo
from csgen.blocks.common import HOTSPOT_TIME_MARGIN_S
from csgen.blocks.stream import along, check_line, chord_ends, flights_on_route, local_route
from csgen.compose import EXTEND_NM, BlockOutput, Ctx, register, wind_of
from csgen.config import BlockBase, Mach, Typecode, ConfigError, ScenarioConfig, check_fl, check_point, register_block
from csgen.model import Hotspot, Wind
from csgen.timing import groundspeed_kt

PAIR_MARGIN_NM = 5.0
DESCENT_RATE_FPM = 6000.0  # design intent; not achievable in minisky
# Steepest descent minisky 0.0.2 flies per type (its performance envelope's minimum vertical speed),
# measured with `ALT <cs> FL250 6000FT/MIN` from FL390 at M0.78. Only the A333, A359, B38M and B788 of
# these hold FL390 at M0.78.
ACHIEVED_DESCENT_FPM = {
    "A320": 3157.0, "A333": 3171.0, "A359": 2901.0, "B38M": 3116.0, "B738": 3200.0,
    "B744": 2704.0, "B77W": 3220.0, "B788": 2844.0, "E190": 3271.0,
}


@register_block
class EventConfig(BlockBase):
    type: Literal["event"] = "event"
    at: tuple[float, float]  # where the descent starts
    track: float
    from_fl: int = 390
    to_fl: int = 250
    t_min: float  # time the descent starts, at `at`
    typecode: Typecode = "A333"  # holds FL390 at M0.78 and descends steepest of the types that do
    mach: Mach = 0.78
    radius_nm: float = 15


def descent_rate_fpm(typecode: str) -> float:
    return min(DESCENT_RATE_FPM, ACHIEVED_DESCENT_FPM[typecode])


def descent_nm(cfg: EventConfig, wind: Wind | None = None) -> float:
    """Ground distance of the descent at the achieved rate and the groundspeed at from_fl along `track`."""
    minutes = (cfg.from_fl - cfg.to_fl) * 100.0 / descent_rate_fpm(cfg.typecode)
    return groundspeed_kt(cfg.from_fl, cfg.mach, None, wind, cfg.track) * minutes / 60.0


def _validate(cfg: ScenarioConfig, block: EventConfig) -> None:
    if block.typecode not in ACHIEVED_DESCENT_FPM:
        raise ConfigError(
            f"{block.id}.typecode: no measured descent rate for {block.typecode!r} "
            f"(known: {', '.join(sorted(ACHIEVED_DESCENT_FPM))})"
        )
    for name in ("radius_nm", "mach"):
        if not getattr(block, name) > 0:
            raise ConfigError(f"{block.id}.{name}: must be > 0, got {getattr(block, name):g}")
    if block.t_min < 0:
        raise ConfigError(f"{block.id}.t_min: must be >= 0, got {block.t_min:g}")
    check_point(cfg, block.id, "at", block.at)
    check_line(cfg, block.id, "at", block.at, block.track)
    check_fl(cfg, block.id, "from_fl", block.from_fl)
    check_fl(cfg, block.id, "to_fl", block.to_fl)
    if block.to_fl >= block.from_fl:
        raise ConfigError(f"{block.id}.to_fl: must be below from_fl (FL{block.from_fl}), got FL{block.to_fl}")
    dist = descent_nm(block, wind_of(cfg))
    end = along(block.at, block.track, dist)
    try:
        check_point(cfg, block.id, "at", end)
    except ConfigError:
        raise ConfigError(
            f"{block.id}.at: the {dist:.0f} NM descent from {list(block.at)} along track "
            f"{block.track:g} would end outside the airspace"
        ) from None


@register("event", validate=_validate)
def build_event(cfg: EventConfig, ctx: Ctx) -> BlockOutput:
    dist = descent_nm(cfg, ctx.wind)
    rate = descent_rate_fpm(cfg.typecode)
    enter, leave = chord_ends(ctx.airspace, cfg.at, cfg.track)
    end = along(cfg.at, cfg.track, dist)
    points = [
        (*along(enter, cfg.track, -EXTEND_NM), cfg.from_fl), (*cfg.at, cfg.from_fl),
        (*end, cfg.to_fl), (*along(leave, cfg.track, EXTEND_NM), cfg.to_fl),
    ]
    route = local_route(ctx.airspace, points, cfg.mach, None)
    route[2].vs_fpm = rate
    t_start = cfg.t_min * 60.0
    flights = flights_on_route(route, ctx, np.array([t_start]), block_id=cfg.id, typecode=cfg.typecode)
    if not flights:
        return BlockOutput([], [])
    t_end = t_start + (cfg.from_fl - cfg.to_fl) * 100.0 / rate * 60.0
    mid = along(cfg.at, cfg.track, dist / 2.0)
    # Half the descent plus 5 NM: pairs near either end of the descent have their midpoint inside the disc.
    radius = max(cfg.radius_nm, dist / 2.0 + PAIR_MARGIN_NM)
    lat, lon = geo.to_latlon(ctx.airspace.center, *mid)
    hotspot = Hotspot(
        id=cfg.id, block_id=cfg.id, drivers=["event"],
        polygon=geo.disc(lat, lon, radius).intersection(ctx.airspace.polygon),
        fl_min=cfg.to_fl, fl_max=cfg.from_fl,
        t_start=max(0.0, t_start - HOTSPOT_TIME_MARGIN_S),
        t_end=min(ctx.duration_s, t_end + HOTSPOT_TIME_MARGIN_S),
        intensity=1.0,  # fixed: an event either happens or not
        params={
            "at": list(cfg.at), "track": cfg.track, "from_fl": cfg.from_fl, "to_fl": cfg.to_fl,
            "t_min": cfg.t_min, "design_descent_fpm": DESCENT_RATE_FPM, "achieved_descent_fpm": rate,
            "descent_nm": dist, "radius_nm": radius,
        },
        callsigns=[f.callsign for f in flights],
    )
    return BlockOutput(flights, [hotspot])

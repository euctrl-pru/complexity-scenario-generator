"""Plain data model shared by the generator, simulator and labelling stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from shapely.geometry import Polygon

from csgen.geo import to_latlon

DRIVERS = (
    "density", "crossing", "merge", "opposite", "vertical", "overtake", "disorder", "hold",
    "event", "fleet_mix", "wrong_level", "bunching", "turn", "nonconformance",
    "blocked_area", "wind",
)


@dataclass
class Airspace:
    center: tuple[float, float]  # (lat, lon)
    polygon: Polygon  # (lon, lat)
    fl_min: int
    fl_max: int

    @classmethod
    def rectangle(
        cls, center: tuple[float, float], width_nm: float, height_nm: float, fl_min: int, fl_max: int
    ) -> Airspace:
        hw, hh = width_nm / 2.0, height_nm / 2.0
        corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        pts = []
        for x, y in corners:
            lat, lon = to_latlon(center, x, y)
            pts.append((lon, lat))
        return cls(center, Polygon(pts), fl_min, fl_max)


@dataclass
class RoutePoint:
    lat: float
    lon: float
    fl: int | None = None
    mach: float | None = None
    cas_kt: float | None = None
    # Level change on the leg into this point flown at this commanded vertical rate (ft/min) instead of
    # the VNAV path; the point and every later one must keep this level.
    vs_fpm: float | None = None
    # Fly-turn waypoint: the turn at this point is flown on an arc of this radius; None -> fly-by.
    turn_radius_nm: float | None = None


@dataclass
class Flight:
    callsign: str
    typecode: str
    t_entry: float
    route: list[RoutePoint]  # route[0] is the creation point and must have fl and a speed
    block_id: str
    # The route the flight was meant to fly, when `route` deviates from it on purpose (non-conformance);
    # None means equal to `route`. Deviation metrics measure against it.
    planned_route: list[RoutePoint] | None = None


@dataclass
class Hotspot:
    id: str
    block_id: str
    drivers: list[str]
    polygon: Polygon
    fl_min: int
    fl_max: int
    t_start: float
    t_end: float
    intensity: float
    params: dict
    callsigns: list[str]


@dataclass
class BlockedArea:
    id: str
    polygon: Polygon
    fl_min: int
    fl_max: int
    t_start: float
    t_end: float
    margin_nm: float = 5.0  # detours keep this far from the polygon


@dataclass
class Wind:
    direction_deg: float
    speed_kt: float


@dataclass
class Options:
    resolution: bool = False
    sim_dt_s: float = 5
    sample_s: float = 5
    start_time: datetime = field(default_factory=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc))
    wind: Wind | None = None


@dataclass
class Plan:
    name: str
    seed: int
    airspace: Airspace
    duration_s: float
    flights: list[Flight]
    hotspots: list[Hotspot]
    blocked_areas: list[BlockedArea]
    options: Options
    warnings: list[str] = field(default_factory=list)  # from compose, e.g. flights that could not be rerouted
    notes: list[str] = field(default_factory=list)  # informational, e.g. flights not created (see compose)

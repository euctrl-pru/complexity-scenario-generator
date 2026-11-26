"""Geometry helpers. Distances in NM; shapely geometries are (lon, lat)."""

from __future__ import annotations

import math

from shapely.geometry import Polygon

NM_PER_DEG_LAT = 60.0
EARTH_RADIUS_NM = 3440.065


def to_latlon(center: tuple[float, float], x_nm: float, y_nm: float) -> tuple[float, float]:
    """Local (east, north) NM offsets from `center` (lat, lon) to (lat, lon)."""
    lat0, lon0 = center
    lat = lat0 + y_nm / NM_PER_DEG_LAT
    lon = lon0 + x_nm / (NM_PER_DEG_LAT * math.cos(math.radians(lat0)))
    return lat, lon


def to_local(center: tuple[float, float], lat: float, lon: float) -> tuple[float, float]:
    """Inverse of `to_latlon`: (lat, lon) to local (east, north) NM."""
    lat0, lon0 = center
    x = (lon - lon0) * NM_PER_DEG_LAT * math.cos(math.radians(lat0))
    y = (lat - lat0) * NM_PER_DEG_LAT
    return x, y


def distance_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance (haversine)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_NM * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial great-circle bearing in degrees, 0..360."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    y = math.sin(dlam) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dlam)
    return math.degrees(math.atan2(y, x)) % 360.0


def destination(lat: float, lon: float, bearing: float, dist_nm: float) -> tuple[float, float]:
    """Point reached from (lat, lon) along a great circle; returns (lat, lon)."""
    p1, lam1 = math.radians(lat), math.radians(lon)
    th = math.radians(bearing)
    d = dist_nm / EARTH_RADIUS_NM
    p2 = math.asin(math.sin(p1) * math.cos(d) + math.cos(p1) * math.sin(d) * math.cos(th))
    lam2 = lam1 + math.atan2(
        math.sin(th) * math.sin(d) * math.cos(p1),
        math.cos(d) - math.sin(p1) * math.sin(p2),
    )
    return math.degrees(p2), (math.degrees(lam2) + 540.0) % 360.0 - 180.0


def disc(lat: float, lon: float, radius_nm: float, n: int = 48) -> Polygon:
    """Polygon approximating a circle of `radius_nm` around (lat, lon)."""
    pts = []
    for i in range(n):
        plat, plon = destination(lat, lon, 360.0 * i / n, radius_nm)
        pts.append((plon, plat))
    return Polygon(pts)


def corridor(points: list[tuple[float, float]], half_width_nm: float) -> Polygon:
    """Polygon of half-width `half_width_nm` around a polyline of (lat, lon) points."""
    if len(points) < 2:
        raise ValueError("corridor needs at least two points")
    left: list[tuple[float, float]] = []
    right: list[tuple[float, float]] = []
    n = len(points)
    for i, (lat, lon) in enumerate(points):
        if i == 0:
            b = bearing_deg(*points[0], *points[1])
        elif i == n - 1:
            b = bearing_deg(*points[-2], *points[-1])
        else:
            # bisector of the incoming and outgoing bearings
            b_in = bearing_deg(*points[i - 1], lat, lon)
            b_out = bearing_deg(lat, lon, *points[i + 1])
            diff = (b_out - b_in + 180.0) % 360.0 - 180.0
            b = (b_in + diff / 2.0) % 360.0
        llat, llon = destination(lat, lon, b - 90.0, half_width_nm)
        rlat, rlon = destination(lat, lon, b + 90.0, half_width_nm)
        left.append((llon, llat))
        right.append((rlon, rlat))
    return Polygon(left + right[::-1])

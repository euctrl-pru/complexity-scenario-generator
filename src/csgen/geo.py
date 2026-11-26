"""Geometry helpers. Distances in NM; shapely geometries are (lon, lat)."""

from __future__ import annotations

import math

import shapely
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


MITRE_LIMIT = 3.0  # the outer corner of a turn reaches at most this many half-widths from the vertex


def _strip(a: tuple[float, float], b: tuple[float, float], half_width_nm: float) -> Polygon:
    """Rectangle of half-width `half_width_nm` around the segment a -> b ((lat, lon) points)."""
    at_a = bearing_deg(*a, *b)
    at_b = (bearing_deg(*b, *a) + 180.0) % 360.0  # the track on arrival at b
    corners = [
        destination(*a, at_a - 90.0, half_width_nm), destination(*b, at_b - 90.0, half_width_nm),
        destination(*b, at_b + 90.0, half_width_nm), destination(*a, at_a + 90.0, half_width_nm),
    ]
    return Polygon([(lon, lat) for lat, lon in corners])


def corridor(points: list[tuple[float, float]], half_width_nm: float) -> Polygon:
    """Polygon of half-width `half_width_nm` around a polyline of (lat, lon) points.

    The union of one rectangle per segment and, on the outside of each turn, a mitred corner whose point
    lies half_width / cos(turn / 2) from the vertex (at most MITRE_LIMIT half-widths), so the corridor keeps
    its half-width through turns and is always a valid polygon.
    """
    if len(points) < 2:
        raise ValueError("corridor needs at least two points")
    points = [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]
    if len(points) < 2:
        raise ValueError("corridor needs at least two distinct points")
    pieces = [_strip(a, b, half_width_nm) for a, b in zip(points, points[1:])]
    for prev, (lat, lon), nxt in zip(points, points[1:], points[2:]):
        b_in = (bearing_deg(lat, lon, *prev) + 180.0) % 360.0  # the track on arrival
        b_out = bearing_deg(lat, lon, *nxt)
        turn = (b_out - b_in + 180.0) % 360.0 - 180.0
        if abs(turn) < 1e-6:
            continue
        outer = -90.0 if turn > 0 else 90.0  # a right turn's outside is on the left
        bisector = b_in + turn / 2.0
        reach = half_width_nm * min(1.0 / max(math.cos(math.radians(turn / 2.0)), 1e-9), MITRE_LIMIT)
        corner = [
            destination(lat, lon, b_in + outer, half_width_nm),
            destination(lat, lon, bisector + outer, reach),
            destination(lat, lon, b_out + outer, half_width_nm),
        ]
        # The corner's base reaches a little into the turn's inside, where both strips are, so it overlaps them
        # instead of only sharing an edge (which rounding can leave as a gap).
        base = destination(lat, lon, bisector - outer, 0.5 * half_width_nm)
        pieces.append(Polygon([(plon, plat) for plat, plon in [base] + corner]))
    return shapely.union_all(pieces)

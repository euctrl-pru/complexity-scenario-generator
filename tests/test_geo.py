import math

import pytest
from shapely.geometry import Point

from csgen.geo import (
    bearing_deg,
    corridor,
    destination,
    disc,
    distance_nm,
    to_latlon,
    to_local,
)

C = (50.0, 5.0)


def test_local_roundtrip():
    lat, lon = to_latlon(C, 30, -40)
    x, y = to_local(C, lat, lon)
    assert abs(x - 30) < 0.05 and abs(y + 40) < 0.05


def test_north_offset_is_60nm_per_degree():
    assert to_latlon(C, 0, 60)[0] == pytest.approx(51.0, abs=1e-3)


def test_destination_matches_distance_and_bearing():
    lat, lon = destination(50, 5, 90, 100)
    assert distance_nm(50, 5, lat, lon) == pytest.approx(100, rel=1e-3)
    assert bearing_deg(50, 5, lat, lon) == pytest.approx(90, abs=1.0)


def test_disc_contains_centre_and_has_radius():
    d = disc(50, 5, 15)
    assert d.contains(Point(5, 50))
    lon0, lat0 = d.exterior.coords[0]
    assert distance_nm(50, 5, lat0, lon0) == pytest.approx(15, rel=0.01)


def test_corridor_contains_route_points():
    c = corridor([(50, 4), (50, 6)], 5)
    assert c.contains(Point(5, 50)) and not c.contains(Point(5, 50.2))


def _bent(turn_deg, leg_nm=40.0):
    """(lat, lon) polyline: east for leg_nm to the centre, then leg_nm on a track turned right by turn_deg."""
    mid = to_latlon(C, 0, 0)
    start = destination(*mid, 270.0, leg_nm)
    end = destination(*mid, 90.0 + turn_deg, leg_nm)
    return [start, mid, end]


@pytest.mark.parametrize("turn", [30, 90, 150])
def test_corridor_keeps_its_half_width_through_a_turn(turn):
    import shapely

    pts = _bent(turn)
    c = corridor(pts, 5)
    assert shapely.is_valid(c)
    mid = pts[1]
    # Points 4.5 NM either side of each leg, close to the turn, are inside; 5.5 NM outside are not.
    for (a, b) in ((pts[0], mid), (mid, pts[2])):
        brg = bearing_deg(*a, *b)
        for frac in (0.3, 0.7):
            on = destination(*a, brg, distance_nm(*a, *b) * frac)
            for side in (-90.0, 90.0):
                lat, lon = destination(*on, brg + side, 4.5)
                assert c.contains(Point(lon, lat))
                lat, lon = destination(*on, brg + side, 5.5)
                if side < 0:  # outside of the right turn (inside it, a sharp turn's other leg is near)
                    assert not c.contains(Point(lon, lat))
    # On the outside of the turn the corridor reaches the mitre point, 5 / cos(turn / 2) NM from the vertex
    # along the bisector's normal (capped at 3 x 5 NM), so it keeps its half-width perpendicular to both legs.
    outside = turn / 2.0  # the outside of a right turn: left of the bisector track 90 + turn / 2
    reach = 5.0 * min(1.0 / math.cos(math.radians(turn / 2.0)), 3.0)
    lat, lon = destination(*mid, outside, 0.97 * reach)
    assert c.contains(Point(lon, lat))


def test_corridor_of_a_straight_polyline_is_unchanged_by_interior_points():
    straight = corridor([(50, 4), (50, 6)], 5)
    with_mid = corridor([(50, 4), (50, 5), (50, 6)], 5)
    assert straight.symmetric_difference(with_mid).area < 1e-3 * straight.area

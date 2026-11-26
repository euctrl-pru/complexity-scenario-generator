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

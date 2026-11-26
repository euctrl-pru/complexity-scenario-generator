import pytest

from csgen import geo
from csgen.model import Flight, RoutePoint, Wind
from csgen.timing import groundspeed_kt, leg_times, position_at, t_end

CENTER = (50.0, 5.0)


def pt(x, y, fl=None, mach=None, cas_kt=None):
    lat, lon = geo.to_latlon(CENTER, x, y)
    return RoutePoint(lat, lon, fl, mach, cas_kt)


def flight(route, t_entry=100.0):
    return Flight("TST001", "A320", t_entry, route, "b")


def test_mach_078_at_fl350_is_about_450kt():
    assert groundspeed_kt(350, 0.78, None) == pytest.approx(450, abs=8)


def test_cas_is_used_when_given():
    assert groundspeed_kt(350, None, 250.0) == pytest.approx(427, abs=5)


def test_tailwind_adds_to_groundspeed():
    base = groundspeed_kt(350, 0.78, None)
    assert groundspeed_kt(350, 0.78, None, Wind(270, 40), track_deg=90) == pytest.approx(base + 40, abs=1)


def test_headwind_subtracts_from_groundspeed():
    base = groundspeed_kt(350, 0.78, None)
    assert groundspeed_kt(350, 0.78, None, Wind(270, 40), track_deg=270) == pytest.approx(base - 40, abs=1)


def test_position_at_midpoint_of_single_leg():
    f = flight([pt(0, 0, 350, mach=0.78), pt(90, 0, 350)])
    times = leg_times(f)
    assert times[0] == 100.0
    mid = (times[0] + times[1]) / 2
    lat, lon, fl = position_at(f, mid)
    assert geo.to_local(CENTER, lat, lon)[0] == pytest.approx(45, abs=0.5)
    assert fl == pytest.approx(350)
    assert t_end(f) == times[1]


def test_position_none_before_entry_and_after_end():
    f = flight([pt(0, 0, 350, mach=0.78), pt(90, 0, 350)])
    assert position_at(f, 99.0) is None
    assert position_at(f, t_end(f) + 1) is None
    assert position_at(f, 100.0) is not None and position_at(f, t_end(f)) is not None


def test_level_change_follows_300_ft_per_nm():
    # minisky's VNAV climbs and descends on a 3000 ft per 10 NM path: 4000 ft takes 13.3 NM
    f = flight([pt(0, 0, 350, mach=0.78), pt(90, 0, 310)])
    gs = groundspeed_kt(350, 0.78, None)
    t_half = 2000 / 300 / gs * 3600  # 2000 ft down
    assert position_at(f, 100.0 + t_half)[2] == pytest.approx(330)
    lat, lon, fl = position_at(f, 100.0 + 2 * t_half)
    assert fl == pytest.approx(310)
    assert geo.to_local(CENTER, lat, lon)[0] == pytest.approx(4000 / 300, abs=0.2)


def test_short_leg_with_big_level_change_takes_vertical_time():
    f = flight([pt(0, 0, 350, mach=0.78), pt(5, 0, 310)])
    gs = groundspeed_kt(350, 0.78, None)
    assert leg_times(f)[1] - 100.0 == pytest.approx(4000 / 300 / gs * 3600)


def test_speed_is_inherited_by_later_points():
    f = flight([pt(0, 0, 350, mach=0.78), pt(50, 0, 350), pt(100, 0, 350)])
    t = leg_times(f)
    assert t[2] - t[1] == pytest.approx(t[1] - t[0], rel=0.01)

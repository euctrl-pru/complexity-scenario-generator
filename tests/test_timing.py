import math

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


def test_commanded_vertical_rate_sets_the_level_change_time():
    descent = pt(30, 0, 250)
    descent.vs_fpm = 3000.0
    f = flight([pt(0, 0, 390, mach=0.78), pt(10, 0), descent, pt(80, 0)])
    t = leg_times(f)
    assert t[2] - t[1] == pytest.approx(14000 / 3000 * 60)  # longer than the 20 NM leg at ~450 kt
    assert position_at(f, t[1] + 60)[2] == pytest.approx(390 - 30)


def test_fly_turn_point_shortens_the_path_by_the_cut_corner():
    corner = pt(20, 0)
    corner.turn_radius_nm = 2.0
    f = flight([pt(0, 0, 310, cas_kt=230), corner, pt(20, -20)])
    gs = groundspeed_kt(310, None, 230)
    flown_nm = 40 - 2.0 * (2 - math.pi / 2)  # two 2 NM tangents replaced by a quarter circle
    assert t_end(f) - 100.0 == pytest.approx(flown_nm / gs * 3600, rel=1e-3)


def test_positions_at_matches_position_at_on_every_leg():
    import numpy as np

    from csgen.timing import positions_at

    route = [pt(-120, 0, 350, 0.78), pt(0, 0), pt(30, 40, 370), RoutePoint(*geo.to_latlon(CENTER, 60, 40), 370,
             turn_radius_nm=8), pt(100, -20)]
    f = flight(route)
    times = leg_times(f, Wind(250, 40))
    ts = np.concatenate([np.linspace(times[0], times[-1], 200), times])
    lat, lon = positions_at(f, ts, Wind(250, 40))
    for t, a, b in zip(ts, lat, lon):
        ref = position_at(f, float(t), Wind(250, 40))
        assert (a, b) == pytest.approx(ref[:2], abs=1e-9)

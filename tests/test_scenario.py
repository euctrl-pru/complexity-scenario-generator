import re

import pytest

from csgen.compose import DEL_MARGIN_S
from csgen.model import Airspace, Flight, Options, Plan, RoutePoint, Wind
from csgen.scenario import to_commands, to_scn
from csgen.timing import leg_times, t_end

CENTER = (50.0, 5.0)


def make_plan(flights, duration_s=3600.0, **options):
    airspace = Airspace.rectangle(CENTER, 100, 100, 200, 400)
    return Plan("t", 0, airspace, duration_s, flights, [], [], Options(**options))


def one_flight(t_entry=65.0):
    route = [
        RoutePoint(50.0, 4.0, fl=350, mach=0.78),
        RoutePoint(50.0, 5.0),
        RoutePoint(50.0, 6.0),
    ]
    return Flight("STR001", "A320", t_entry, route, "s")


def turboprop():
    route = [RoutePoint(50.0, 4.0, fl=200, cas_kt=220), RoutePoint(50.0, 5.0)]
    return Flight("TRB001", "AT76", 0.0, route, "t")


def lines_of(scn):
    return [ln for ln in scn.splitlines() if ln]


def test_flight_renders_expected_lines():
    scn = to_scn(make_plan([one_flight()]))
    assert "00:00:00.00>ASAS ON" in scn and "00:00:00.00>RESO OFF" in scn
    assert re.search(r"00:01:05\.00>CRE STR001 A320 \d+\.\d{5} -?\d+\.\d{5} \d+ FL350 M0\.78", scn)
    assert scn.count("ADDWPT STR001") == 2 and "LNAV STR001 ON" in scn and "VNAV STR001 ON" in scn
    assert "WIND" not in scn


def test_flight_command_order_and_heading():
    cmds = [c for _, c in to_commands(make_plan([one_flight()])) if "STR001" in c]
    assert [c.split()[0] for c in cmds] == ["CRE", "ADDWPT", "ADDWPT", "LNAV", "VNAV", "DEL"]
    assert cmds[0] == "CRE STR001 A320 50.00000 4.00000 90 FL350 M0.78"
    assert cmds[1] == "ADDWPT STR001 50.00000 5.00000"


def test_cas_speed_format():
    assert "220KT[CAS]" in to_scn(make_plan([turboprop()]))


def test_cas_wins_over_mach():
    f = turboprop()
    f.route[0].mach = 0.5
    f.route[1].mach, f.route[1].cas_kt = 0.6, 210
    cmds = [c for _, c in to_commands(make_plan([f]))]
    assert "CRE TRB001 AT76 50.00000 4.00000 90 FL200 220KT[CAS]" in cmds
    assert "ADDWPT TRB001 50.00000 5.00000,,210KT[CAS]" in cmds


def test_route_point_level_and_speed_constraints():
    f = one_flight()
    f.route[1].fl = 370
    f.route[2].fl, f.route[2].mach = 330, 0.8
    cmds = [c for _, c in to_commands(make_plan([f]))]
    assert "ADDWPT STR001 50.00000 5.00000 FL370" in cmds
    assert "ADDWPT STR001 50.00000 6.00000 FL330 M0.8" in cmds


def test_del_scheduled_after_planned_end():
    f = one_flight()
    f.route[2] = RoutePoint(50.0, 6.5)  # beyond the airspace boundary
    cmds = to_commands(make_plan([f]))
    (t_del,) = [t for t, c in cmds if c == "DEL STR001"]
    assert t_del == pytest.approx(t_end(f) + DEL_MARGIN_S, abs=0.01)


def test_flight_ending_inside_the_airspace_is_deleted_at_its_planned_end():
    f = one_flight()  # ends at 50N 6E, inside the 100 NM airspace: flying on would be unplanned traffic
    (t_del,) = [t for t, c in to_commands(make_plan([f])) if c == "DEL STR001"]
    assert t_del == pytest.approx(t_end(f), abs=0.01)


def test_del_omitted_beyond_duration():
    f = one_flight()
    f.route[2] = RoutePoint(50.0, 6.5)
    plan = make_plan([f], duration_s=t_end(f) + DEL_MARGIN_S - 10)
    assert not any(c.startswith("DEL") for _, c in to_commands(plan))


def test_resolution_on_and_wind_header():
    plan = make_plan([one_flight()], resolution=True, wind=Wind(270, 40))
    header = [ln for ln in lines_of(to_scn(plan)) if ln.startswith("00:00:00.00>")]
    assert header[:4] == [
        "00:00:00.00>ASAS ON",
        "00:00:00.00>RESO MVP",
        "00:00:00.00>ZONEDH 999FT",
        "00:00:00.00>WIND 50.00000 5.00000 270 40KT",
    ]
    assert "RESO OFF" not in to_scn(plan)


def test_warm_start_flight_created_at_zero():
    f = one_flight(t_entry=0.0)
    f.route[0] = RoutePoint(50.0, 4.8, fl=350, mach=0.78)  # already inside the airspace
    scn = to_scn(make_plan([f]))
    assert "00:00:00.00>CRE STR001 A320 50.00000 4.80000 90 FL350 M0.78" in scn


def test_commands_sorted_by_time():
    late, early = one_flight(t_entry=600.0), turboprop()
    late.callsign = "STR002"
    cmds = to_commands(make_plan([late, one_flight(t_entry=65.0), early]))
    times = [t for t, _ in cmds]
    assert times == sorted(times)
    assert cmds[0][1] == "ASAS ON"
    # stable: a flight's commands stay together and in order
    str2 = [c.split()[0] for _, c in cmds if "STR002" in c]
    assert str2 == ["CRE", "ADDWPT", "ADDWPT", "LNAV", "VNAV", "DEL"]
    scn_times = [ln.split(">")[0] for ln in lines_of(to_scn(make_plan([late, early])))]
    assert scn_times == sorted(scn_times)


def test_time_format_hours_and_fractions():
    f = one_flight(t_entry=3725.256)
    scn = to_scn(make_plan([f], duration_s=8000))
    assert "01:02:05.26>CRE STR001" in scn


@pytest.mark.parametrize("field", ["fl", "speed"])
def test_first_point_without_level_or_speed_rejected(field):
    f = one_flight()
    if field == "fl":
        f.route[0].fl = None
    else:
        f.route[0].mach = None
    with pytest.raises(ValueError, match="STR001"):
        to_commands(make_plan([f]))


def test_single_point_route_rejected():
    f = one_flight()
    f.route = f.route[:1]
    with pytest.raises(ValueError, match="STR001"):
        to_commands(make_plan([f]))


def descender():
    """Level at FL390, then a commanded 3000 ft/min descent to FL250 on the leg into the third point."""
    route = [
        RoutePoint(50.0, 4.0, fl=390, mach=0.78),
        RoutePoint(50.0, 4.5, fl=390),
        RoutePoint(50.0, 5.0, fl=250, vs_fpm=3000.0),
        RoutePoint(50.0, 6.0, fl=250),
    ]
    return Flight("EVT001", "A333", 60.0, route, "e")


def test_commanded_descent_is_a_timed_alt_command_at_the_start_of_its_leg():
    f = descender()
    cmds = to_commands(make_plan([f]))
    t_start = leg_times(f)[1]
    alt = [(t, c) for t, c in cmds if c.startswith("ALT ")]
    assert alt == [(round(t_start, 2), "ALT EVT001 FL250 -3000FT/MIN")]
    # no altitude constraint from the descent point on, so VNAV does not start the descent early
    assert "ADDWPT EVT001 50.00000 4.50000 FL390" in [c for _, c in cmds]
    assert "ADDWPT EVT001 50.00000 5.00000" in [c for _, c in cmds]
    assert "ADDWPT EVT001 50.00000 6.00000" in [c for _, c in cmds]


def test_level_change_after_a_commanded_one_rejected():
    f = descender()
    f.route[3].fl = 300
    with pytest.raises(ValueError, match="EVT001"):
        to_commands(make_plan([f]))


def test_fly_turn_points_switch_the_waypoint_mode():
    route = [
        RoutePoint(50.0, 4.0, fl=310, cas_kt=230),
        RoutePoint(50.0, 5.0, turn_radius_nm=2.0),
        RoutePoint(49.9, 5.0, turn_radius_nm=2.0),
        RoutePoint(49.9, 6.0),
    ]
    cmds = [c for _, c in to_commands(make_plan([Flight("HLD001", "A320", 0.0, route, "h")]))]
    adds = [c for c in cmds if c.startswith("ADDWPT")]
    assert adds == [
        "ADDWPT HLD001 FLYTURN",
        "ADDWPT HLD001 TURNRAD 2NM",
        "ADDWPT HLD001 50.00000 5.00000",
        "ADDWPT HLD001 49.90000 5.00000",
        "ADDWPT HLD001 FLYBY",
        "ADDWPT HLD001 49.90000 6.00000",
    ]

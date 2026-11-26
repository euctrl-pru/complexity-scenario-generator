import math

import numpy as np
import pytest
from shapely.geometry import LineString, Point

from csgen import geo, timing
from csgen.compose import compose
from csgen.config import ConfigError, load_config
from csgen.model import Airspace, BlockedArea, Flight, RoutePoint
from csgen.reroute import apply_blocked_areas, avoid, latlon_polygon, local_polygon
from csgen.scenario import to_commands

CENTER = (50.0, 5.0)
AIRSPACE = Airspace.rectangle(CENTER, 200, 200, 245, 410)


def pt(x, y, fl=None, **kw):
    lat, lon = geo.to_latlon(CENTER, x, y)
    return RoutePoint(lat, lon, fl, **kw)


def east_route(y=0.0, fl=350):
    return [pt(-120, y, fl, mach=0.78), pt(0, y, fl), pt(120, y, fl)]


def disc(x, y, r):
    return latlon_polygon(Point(x, y).buffer(r, quad_segs=12), CENTER)


def local_xy(route):
    return [geo.to_local(CENTER, p.lat, p.lon) for p in route]


def min_dist(route, x, y):
    return LineString(local_xy(route)).distance(Point(x, y))


def area(poly, t_start=0.0, t_end=7200.0, fl_min=245, fl_max=410, id="area"):
    return BlockedArea(id, poly, fl_min, fl_max, t_start, t_end, 5.0)


def flight(route, t_entry=0.0, cs="AAA001"):
    return Flight(cs, "A320", t_entry, route, "s")


def test_avoid_leaves_clear_route_unchanged():
    route = east_route(y=40)
    assert avoid(route, disc(0, 0, 20), 5, CENTER) == route


def test_avoid_detours_around_disc_with_margin():
    route = east_route()
    new = avoid(route, disc(0, 0, 20), 5, CENTER)
    assert len(new) > len(route)
    assert min_dist(new, 0, 0) >= 20 + 5 - 0.5
    assert new[0] == route[0] and new[-1] == route[-1]
    assert all(p.fl == 350 for p in new)


def test_avoid_takes_nearer_side():
    new = avoid(east_route(), disc(0, 3, 20), 5, CENTER)  # disc centre 3 NM north of the route
    ys = [y for _, y in local_xy(new)]
    assert min(ys) < -20 and max(ys) < 1


def test_avoid_interpolates_a_level_change_and_keeps_kept_points():
    route = [pt(-35, 0, 330, mach=0.78), pt(120, 0, 410)]  # the climb (27 NM) ends on the detour
    new = avoid(route, disc(0, 0, 20), 5, CENTER)
    levels = [p.fl for p in new]
    assert levels[0] == 330 and levels[-1] == 410
    assert levels == sorted(levels) and len(set(levels)) > 2
    assert new[0] is route[0] and new[-1] is route[-1]


def test_avoid_refuses_a_hold_through_the_area():
    route = [pt(-120, 0, 350, mach=0.78), pt(0, 0, turn_radius_nm=5), pt(120, 0)]
    with pytest.raises(ValueError, match="fly-turn"):
        avoid(route, disc(0, 0, 20), 5, CENTER)


def test_enroute_flight_diverts_from_position_at_closure():
    f = flight(east_route())
    t_area = timing.position_at  # planned 30 NM before the area (edge at x = -20) at the closure
    times = timing.route_times(f.route)
    gs = timing.groundspeed_kt(350, 0.78, None)
    t_start = times[1] - (20 + 30) / gs * 3600
    pos = t_area(f, t_start)
    (moved,), rerouted = apply_blocked_areas([f], [area(disc(0, 0, 20), t_start=t_start)], AIRSPACE, None)
    assert rerouted == {"area": ["AAA001"]}
    assert min(geo.distance_nm(p.lat, p.lon, pos[0], pos[1]) for p in moved.route) < 0.5
    assert min_dist(moved.route, 0, 0) >= 20 + 5 - 0.5
    assert moved.planned_route == f.route
    # unchanged before the closure
    for t in (0, t_start / 2, t_start):
        a, b = timing.position_at(f, t), timing.position_at(moved, t)
        assert geo.distance_nm(a[0], a[1], b[0], b[1]) < 0.1


def test_flight_past_the_area_before_closure_untouched():
    f = flight(east_route())
    t_start = timing.route_times(f.route)[1] + 600  # 75 NM past the centre
    flights, rerouted = apply_blocked_areas([f], [area(disc(0, 0, 20), t_start=t_start)], AIRSPACE, None)
    assert flights == [f] and rerouted == {"area": []}


def test_flight_inside_at_closure_untouched_and_warned():
    f = flight(east_route())
    t_start = timing.route_times(f.route)[1]  # at the centre
    warnings = []
    flights, rerouted = apply_blocked_areas([f], [area(disc(0, 0, 20), t_start=t_start)], AIRSPACE, None, warnings)
    assert flights == [f] and rerouted == {"area": []}
    assert len(warnings) == 1 and "AAA001" in warnings[0] and warnings[0].startswith("area:")


def test_level_band_respected():
    f = flight(east_route(fl=390))
    flights, rerouted = apply_blocked_areas([f], [area(disc(0, 0, 20), fl_min=300, fl_max=360)], AIRSPACE, None)
    assert flights == [f] and rerouted == {"area": []}


def test_parallel_streams_keep_their_spacing_around_the_area():
    flights = [flight(east_route(y), cs=f"S{i}") for i, y in enumerate((-15, 0, 15))]
    moved, _ = apply_blocked_areas(flights, [area(disc(0, 0, 25))], AIRSPACE, None)
    lines = [LineString(local_xy(f.route)) for f in moved]
    assert all(min_dist(f.route, 0, 0) >= 30 - 0.5 for f in moved)
    for a in range(3):
        for b in range(a + 1, 3):
            assert lines[a].distance(lines[b]) > 10


def stream(id, y, **kw):
    return {"type": "stream", "id": id, "through": [-80, y], "track": 90, "fl": 350, "rate_per_h": 12, **kw}


def cfg_with(blocks, areas, duration_min=60, **kw):
    return load_config({"name": "t", "duration_min": duration_min, "airspace": {}, "options": {},
                        "blocks": blocks, "blocked_areas": areas, **kw})


def test_hotspot_ring_window_and_callsigns():
    plan = compose(cfg_with([stream("s", 0)], [{"id": "closed", "center": [0, 0], "radius_nm": 20,
                                                 "t_start_min": 20}]))
    (h,) = plan.hotspots
    assert h.id == "closed" and h.drivers == ["blocked_area"]
    assert (h.t_start, h.t_end) == (1200, 1200 + 1200)
    c = geo.to_latlon(CENTER, 0, 0)
    assert not h.polygon.contains(Point(c[1], c[0]))
    edge = geo.to_latlon(CENTER, 0, 30)
    assert h.polygon.contains(Point(edge[1], edge[0]))
    moved = [f.callsign for f in plan.flights if f.planned_route is not None]
    assert moved and sorted(h.callsigns) == sorted(moved)
    assert plan.blocked_areas[0].t_start == 1200


def test_area_outside_airspace_is_config_error():
    with pytest.raises(ConfigError, match=r"^far\.center: "):
        compose(cfg_with([stream("s", 0)], [{"id": "far", "center": [300, 0], "radius_nm": 20}]))
    with pytest.raises(ConfigError, match=r"^far\.polygon: "):
        compose(cfg_with([stream("s", 0)], [{"id": "far", "polygon": [[300, 0], [320, 0], [310, 20]]}]))


@pytest.mark.parametrize("raw, field", [
    ({"radius_nm": -1}, "a.radius_nm"),
    ({"t_start_min": 30, "t_end_min": 10}, "a.t_end_min"),
    ({"polygon": [[0, 0], [1, 1]]}, "a.polygon"),
    ({"fl_min": 100}, "a.fl_min"),
])
def test_blocked_area_validation_names_area_and_field(raw, field):
    with pytest.raises(ConfigError, match=rf"^{field}: "):
        compose(cfg_with([stream("s", 0)], [{"id": "a", "center": [0, 0], **raw}]))


def test_blocked_area_id_must_not_collide_with_a_block():
    with pytest.raises(ConfigError, match=r"^s\.id: "):
        cfg_with([stream("s", 0)], [{"id": "s", "center": [0, 0]}])


def test_radius_follows_intensity_and_the_knob_drives_a_main_area():
    cfg = cfg_with([stream("s", 0)], [{"id": "a", "center": [0, 0], "main": True}], intensity=0.0)
    poly = local_polygon(compose(cfg).blocked_areas[0].polygon, CENTER)
    assert math.sqrt(poly.area / math.pi) == pytest.approx(10, rel=0.01)


def test_block_hotspot_loses_flights_no_longer_passing_it():
    crossing = {"type": "crossing", "id": "x", "at": [0, 0], "rate_per_h": 12}
    plan = compose(cfg_with([crossing], [{"id": "a", "center": [0, 0], "radius_nm": 20}]))
    x, a = plan.hotspots
    # the two flights created at the crossing point at t=0 are inside the area and keep their route
    assert x.id == "x" and sorted(x.callsigns) == sorted(f.callsign for f in plan.flights if f.planned_route is None)
    assert len(x.callsigns) == 2 and x.params["n_rerouted_out"] == len(a.callsigns)
    assert plan.warnings[0].startswith("a: 2 flight(s) planned inside the area")


def test_block_hotspot_left_without_flights_is_dropped_and_warned():
    crossing = {"type": "crossing", "id": "x", "at": [0, 0], "rate_per_h": 12, "t_start_min": 10}
    plan = compose(cfg_with([crossing], [{"id": "a", "center": [0, 0], "radius_nm": 20}]))
    assert [h.id for h in plan.hotspots] == ["a"]
    assert plan.warnings == ["x: hotspot dropped: every flight in it was rerouted around a blocked area"]


def test_wind_keeps_crossing_meeting_point():
    crossing = {"type": "crossing", "id": "x", "at": [20, -10], "rate_per_h": 12}
    cfg = load_config({"name": "t", "duration_min": 60, "airspace": {}, "blocks": [crossing],
                       "options": {"wind": {"direction_deg": 270, "speed_kt": 80}}})
    plan = compose(cfg)
    wind = plan.options.wind
    assert (wind.direction_deg, wind.speed_kt) == (270, 80)
    at = geo.to_latlon(CENTER, 20, -10)
    (h_x, h_w) = plan.hotspots
    t_ref = np.arange(0, 3600, 300)  # 12/h, evenly spaced: both streams pass `at` at these times
    for f in plan.flights:
        planned = [timing.position_at(f, t, wind) for t in t_ref]
        best = min(geo.distance_nm(p[0], p[1], *at) for p in planned if p is not None)
        assert best < 1.0, f.callsign
    assert h_w.id == "wind" and h_w.drivers == ["wind"] and h_w.polygon.equals(plan.airspace.polygon)
    assert (h_w.fl_min, h_w.fl_max, h_w.t_start, h_w.t_end) == (245, 410, 0, 3600)
    assert any(c.startswith("WIND ") and c.endswith(" 270 80KT") for _, c in to_commands(plan))


def test_wind_speed_follows_intensity():
    cfg = load_config({"name": "t", "intensity": 0.5, "airspace": {}, "blocks": [stream("s", 0)],
                       "options": {"wind": {"direction_deg": 90, "main": True}}})
    assert compose(cfg).options.wind.speed_kt == pytest.approx(60)


def test_hold_and_commanded_descent_through_an_area_are_left_alone_and_named():
    hold = {"type": "hold", "id": "hold", "at": [10, -10], "inbound_track": 90, "bottom_fl": 310,
            "passing_track": 0, "passing_fl": 290, "intensity": 0.5}
    event = {"type": "event", "id": "event", "at": [-60, 16], "track": 180, "from_fl": 390, "to_fl": 250,
             "t_min": 15, "typecode": "A333"}
    areas = [{"id": "over_hold", "center": [10, -10], "radius_nm": 8},
             {"id": "over_descent", "center": [-60, 0], "radius_nm": 8}]
    plan = compose(cfg_with([hold, event], areas))
    holding = [f for f in plan.flights if f.block_id == "hold" and any(p.turn_radius_nm for p in f.route)]
    (descender,) = [f for f in plan.flights if f.block_id == "event"]
    for f in holding + [descender]:
        assert f.planned_route is None
        assert any(w.startswith(f"{f.callsign}: not rerouted") for w in plan.warnings), f.callsign
    assert any("commanded level change" in w for w in plan.warnings if w.startswith(descender.callsign))
    to_commands(plan)  # every route still writes


def test_rerouted_climber_keeps_its_levels_and_speeds():
    vertical = {"type": "vertical", "id": "v", "at": [0, 0], "cruise_track": 90, "cruise_fl": 350,
                "mover_track": 0, "from_fl": 290, "to_fl": 390, "typecode": "B38M"}
    before = {f.callsign: f for f in compose(cfg_with([vertical], [])).flights}
    plan = compose(cfg_with([vertical], [{"id": "a", "center": [0, -40], "radius_nm": 10}]))
    moved = [f for f in plan.flights if f.planned_route is not None]
    assert moved
    for f in moved:
        old = before[f.callsign]
        assert f.planned_route == old.route
        assert {p.fl for p in old.route} <= {p.fl for p in f.route}
        assert [(p.mach, p.cas_kt) for p in f.route if p.mach or p.cas_kt] == \
               [(p.mach, p.cas_kt) for p in old.route if p.mach or p.cas_kt]
        assert min_dist(f.route, 0, -40) >= 15 - 0.5
        kept = [(p.lat, p.lon) for p in old.route]
        assert {p.fl for p in f.route if (p.lat, p.lon) not in kept} == {290}  # the level of the leg replaced
        assert [p for p in f.route if (p.lat, p.lon) in kept] == old.route[-len(kept):]

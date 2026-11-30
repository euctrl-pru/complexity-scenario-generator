import math

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point

from csgen import geo, timing
from csgen.compose import compose
from csgen.config import ConfigError, load_config
from csgen.model import Airspace, BlockedArea, Flight, RoutePoint
from csgen.reroute import apply_blocked_areas, avoid, latlon_polygon, local_polygon, planned_inside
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
    # the label holds while the area is closed (to the end of the 60 min run); the transient is a parameter
    assert (h.t_start, h.t_end) == (1200, 3600) and h.params["settle_until"] == 1200 + 1200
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
    # the first pair, created at t=0 on its way to the crossing point 5 NM ahead, is inside the area and keeps
    # its route
    assert x.id == "x" and sorted(x.callsigns) == sorted(f.callsign for f in plan.flights if f.planned_route is None)
    assert len(x.callsigns) == 2 and "n_dropped_at_creation" not in x.params
    assert x.params["n_rerouted_out"] == len(a.callsigns)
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
    # 12/h, evenly spaced: both streams pass `at` every 300 s, from the first meeting on (some 30 s into the run)
    passes = []
    for f in plan.flights:
        ts = np.arange(max(f.t_entry, 0.0), timing.t_end(f, wind), 5.0)
        dist = [geo.distance_nm(*timing.position_at(f, t, wind)[:2], *at) for t in ts]
        assert min(dist) < 1.0, f.callsign
        passes.append(ts[int(np.argmin(dist))])
    phase = np.array(passes) % 300.0
    assert phase.max() - phase.min() <= 10.0 and 20.0 < phase.mean() < 60.0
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


# --- several areas, lanes and labels -------------------------------------------------------------------

def inside_any_area(plan, f):
    return [a.id for a in plan.blocked_areas
            if planned_inside_area(f, a, plan.options.wind)]


def planned_inside_area(f, a, wind=None):
    from csgen.reroute import planned_inside

    return planned_inside(f, a.polygon, a.fl_min, a.fl_max, a.t_start, a.t_end, wind)


def detour_arcs_inside_labels(plan):
    """Every sample (every 0.5 NM) of a rerouted route that lies more than 3 NM off its planned route and
    inside the airspace lies inside the labels of the areas the flight is listed for. Returns the number of
    rerouted flights checked; every rerouted flight must be listed by some area."""
    from csgen.reroute import off_route_points

    labels = {h.id: h.polygon.buffer(1e-6) for h in plan.hotspots if "blocked_area" in h.drivers}
    owner = {}
    for h in plan.hotspots:
        if "blocked_area" in h.drivers:
            for cs in h.callsigns:
                owner.setdefault(cs, []).append(h.id)
    airspace = plan.airspace.polygon
    checked = 0
    for f in plan.flights:
        if f.planned_route is None or f.planned_route == f.route:
            continue
        if f.callsign not in owner and not off_route_points(f, CENTER).size:
            continue  # a non-conformance planned_route only: not rerouted
        assert f.callsign in owner, f.callsign
        label = shapely.union_all([labels[i] for i in owner[f.callsign]])
        xy = off_route_points(f, CENTER)
        lat, lon = geo.to_latlon(CENTER, xy[:, 0], xy[:, 1]) if len(xy) else (np.array([]), np.array([]))
        inside = shapely.contains_xy(airspace, lon, lat)
        missed = inside & ~shapely.contains_xy(label, lon, lat)
        assert not missed.any(), (f.callsign, owner[f.callsign], int(missed.sum()))
        checked += 1
    return checked


def test_adjacent_areas_are_avoided_together():
    plan = compose(cfg_with([stream("s", 0)], [{"id": "A", "center": [0, 18], "radius_nm": 10},
                                               {"id": "B", "center": [0, -3], "radius_nm": 10}]))
    # Avoided as one obstacle, the pair is passed on the south (the side away from A): nobody enters either
    # area, and the true statement about A is the only warning.
    assert plan.flights and all(inside_any_area(plan, f) == [] for f in plan.flights)
    assert plan.warnings == ["A: no flight is planned through the blocked area while it is active"]
    (b,) = plan.hotspots
    moved = sorted(f.callsign for f in plan.flights if f.planned_route is not None)
    assert b.id == "B" and sorted(b.callsigns) == moved
    assert all(max(y for _, y in local_xy(f.route)) < 1 for f in plan.flights if f.planned_route is not None)
    assert detour_arcs_inside_labels(plan) == len(moved)


def test_adjacent_areas_labels_cover_a_detour_around_both():
    # the stream runs between the two discs: the pair's hull forces it round both, labelled by both
    plan = compose(cfg_with([stream("s", 0)], [{"id": "A", "center": [0, 12], "radius_nm": 10},
                                               {"id": "B", "center": [0, -12], "radius_nm": 10}]))
    assert all(inside_any_area(plan, f) == [] for f in plan.flights)
    assert plan.warnings == []
    a, b = plan.hotspots
    moved = sorted(f.callsign for f in plan.flights if f.planned_route is not None)
    assert sorted(a.callsigns) == sorted(b.callsigns) == moved
    assert detour_arcs_inside_labels(plan) == len(moved)


def test_a_route_through_two_areas_avoids_both():
    plan = compose(cfg_with([stream("s", 0)], [{"id": "A", "center": [-40, 0], "radius_nm": 10},
                                               {"id": "B", "center": [40, 0], "radius_nm": 10}]))
    assert all(inside_any_area(plan, f) == [] for f in plan.flights)
    a, b = (next(h for h in plan.hotspots if h.id == i) for i in "AB")
    assert b.callsigns and set(b.callsigns) <= set(a.callsigns)  # the last flights reach B after the run
    assert plan.warnings == []
    assert detour_arcs_inside_labels(plan) == len(a.callsigns)


def test_a_detour_into_another_area_is_reverted_and_named(monkeypatch):
    import csgen.reroute as reroute

    real = reroute._form_groups
    monkeypatch.setattr(reroute, "_form_groups", lambda areas, center: [g for a in areas for g in real([a], center)])
    plan = compose(cfg_with([stream("s", 0)], [{"id": "A", "center": [0, 18], "radius_nm": 10},
                                               {"id": "B", "center": [0, -3], "radius_nm": 10}]))
    reverted = [w for w in plan.warnings if "could not be rerouted around blocked area A" in w]
    assert reverted
    for w in reverted:
        f = next(f for f in plan.flights if f.callsign == w.split(":")[0])
        assert f.planned_route is None  # back on its planned route
    for w in plan.warnings:  # computed on the final plan
        if "no flight is planned through" in w:
            area = next(a for a in plan.blocked_areas if w.startswith(a.id + ":"))
            assert not any(planned_inside_area(f, area) for f in plan.flights)


def test_four_streams_around_a_large_disc_get_lanes_inside_the_label():
    blocks = [stream(f"s{y}", y) for y in (0, 15, 30, 50)]
    plan = compose(cfg_with(blocks, [{"id": "big", "center": [0, 0], "radius_nm": 40}], duration_min=90))
    assert plan.warnings == []  # includes planned_conflicts: no unlabelled planned loss of separation
    (h,) = plan.hotspots
    assert h.params["ring_nm"] > 20
    assert {f.block_id for f in plan.flights if f.planned_route is not None} == {"s0", "s15", "s30", "s50"}
    assert detour_arcs_inside_labels(plan) == len([f for f in plan.flights if f.planned_route is not None])


def test_opposite_flows_on_the_same_side_get_separate_lanes():
    east = stream("east", 2)
    west = {**stream("west", 9), "through": [80, 9], "track": 270}
    plan = compose(cfg_with([east, west], [{"id": "a", "center": [0, 0], "radius_nm": 15}]))
    assert plan.warnings == []
    arcs = {}
    for f in plan.flights:
        if f.planned_route is not None and f.t_entry > 0:
            planned = LineString(local_xy(f.planned_route))
            arc = [xy for xy in local_xy(f.route) if planned.distance(Point(xy)) > 3]
            arcs.setdefault(f.block_id, LineString(arc))
    assert set(arcs) == {"east", "west"}
    assert min(min(y for _, y in r.coords) for r in arcs.values()) > 15  # both pass north
    assert arcs["east"].distance(arcs["west"]) >= 9.5  # in separate lanes around the area
    assert detour_arcs_inside_labels(plan) > 0


def test_area_touching_the_airspace_boundary():
    north = {**stream("n", 0), "through": [85, -80], "track": 0}
    plan = compose(cfg_with([north], [{"id": "edge", "center": [95, 0], "radius_nm": 15}]))
    assert plan.warnings == []
    assert all(inside_any_area(plan, f) == [] for f in plan.flights)
    (h,) = plan.hotspots
    assert plan.airspace.polygon.buffer(1e-9).contains(h.polygon)
    assert detour_arcs_inside_labels(plan) > 0


def test_concave_user_polygon_is_avoided_around_its_hull():
    c_shape = [[-20, -20], [20, -20], [20, -10], [-10, -10], [-10, 10], [20, 10], [20, 20], [-20, 20]]
    plan = compose(cfg_with([stream("s", 0)], [{"id": "c", "polygon": c_shape}]))  # the stream runs into the notch
    assert plan.warnings == []
    poly = local_polygon(plan.blocked_areas[0].polygon, CENTER)
    moved = [f for f in plan.flights if f.planned_route is not None]
    assert len(moved) >= len(plan.flights) - 2  # the last ones reach the area after the run
    for f in moved:
        assert LineString(local_xy(f.route)).distance(poly) >= 5 - 0.5
    assert detour_arcs_inside_labels(plan) == len(moved)


def test_only_flights_whose_route_changed_count_as_rerouted():
    # Planned on great circles, the stream bows about 2.5 NM north over its 240 NM leg: it enters the disc's
    # 5 NM margin, but its route (a straight leg in the local frame) clears the detour obstacle: unchanged.
    plan = compose(cfg_with([stream("s", -16.5)], [{"id": "a", "center": [0, 0], "radius_nm": 10}]))
    area = plan.blocked_areas[0]
    guard = latlon_polygon(local_polygon(area.polygon, CENTER).buffer(5), CENTER)
    assert any(planned_inside(f, guard, 245, 410, 0, 3600, None) for f in plan.flights)
    assert all(f.planned_route is None for f in plan.flights)
    assert plan.hotspots == []
    assert plan.warnings == ["a: no flight is planned through the blocked area while it is active"]


def _same(a, b):
    return [(p.lat, p.lon, p.fl) for p in a] == [(p.lat, p.lon, p.fl) for p in b]


def test_split_at_rejects_a_time_past_the_route():
    from csgen.reroute import RerouteError, _split_at

    f = flight(east_route())
    with pytest.raises(RerouteError):
        _split_at(f, timing.t_end(f) + 10, None)


def test_vertically_separated_traffic_is_not_moved_or_labelled():
    a = {**stream("a", 0), "fl": 330}
    b = {**stream("b", 22), "fl": 350}  # 2000 ft above the lane, outside the area's band
    plan = compose(cfg_with([a, b], [{"id": "z", "center": [0, 0], "radius_nm": 15, "fl_min": 300,
                                      "fl_max": 340}]))
    (z,) = plan.hotspots
    assert all(f.planned_route is None for f in plan.flights if f.block_id == "b")
    assert not any(cs.startswith("B") for cs in z.callsigns) and z.callsigns
    assert plan.warnings == []


def test_ring_reaches_past_every_off_route_point():
    plan = compose(cfg_with([stream(f"s{y}", y) for y in (-15, 0, 15)], [{"id": "a", "center": [0, 0],
                                                                         "radius_nm": 37}]))
    (h,) = plan.hotspots
    area = local_polygon(plan.blocked_areas[0].polygon, CENTER)
    from csgen.reroute import off_route_points

    far = max(float(shapely.distance(shapely.points(off_route_points(f, CENTER)), area).max())
              for f in plan.flights if f.planned_route is not None)
    assert h.params["ring_nm"] == pytest.approx(max(20, far + 5), abs=1.0)  # far counts only inside the airspace
    assert detour_arcs_inside_labels(plan) > 0

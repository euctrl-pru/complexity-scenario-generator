"""Disorder, hold and event blocks, checked on the planning estimate (and the event once in minisky)."""

import math

import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from csgen import geo, timing
from csgen.blocks.event import ACHIEVED_DESCENT_FPM, DESCENT_RATE_FPM
from csgen.compose import EXTEND_NM, compose
from csgen.config import ConfigError, load_config
from csgen.run import generate
from csgen.scenario import to_commands

AT = (20.0, -10.0)
CENTER = (50.0, 5.0)


def cfg_for(block, duration_min=120, intensity=None, seed=0):
    if intensity is not None:
        block = {**block, "intensity": intensity}
    return load_config({"name": "t", "seed": seed, "duration_min": duration_min, "airspace": {}, "options": {},
                        "blocks": [block]})


def plan_for(block, **kw):
    return compose(cfg_for(block, **kw))


def local(p):
    return np.array(geo.to_local(CENTER, p.lat, p.lon))


def disorder(**kw):
    return {"type": "disorder", "id": "dis", **kw}


def hold(**kw):
    return {"type": "hold", "id": "hold", "at": list(AT), **kw}


def event(**kw):
    return {"type": "event", "id": "ev", "at": list(AT), "track": 180, "t_min": 15, **kw}


def n_dropped(plan) -> int:
    """Flights compose did not create because they would appear on top of another aircraft (its note)."""
    return sum(int(n.split(" ")[0]) for n in plan.notes if "not created" in n)


# --- disorder ---------------------------------------------------------------------------------------

def test_disorder_count_follows_intensity():
    for intensity, n in ((0.0, 20), (1.0, 240)):  # 10/h and 120/h over 2 h, with the flights not created
        plan = plan_for(disorder(), intensity=intensity)
        assert len(plan.flights) + n_dropped(plan) == n


def test_disorder_points_tracks_and_levels_are_random_inside_the_region():
    region = box(0, -30, 60, 10)  # 60 x 40 NM around (30, -10)
    plan = plan_for(disorder(center=[30, -10], width_nm=60, height_nm=40), intensity=1.0)
    tracks = []
    for f in plan.flights:
        assert len(f.route) == 3
        point = local(f.route[1])
        assert region.buffer(1e-6).contains(Point(point))
        assert {p.fl for p in f.route} <= {330, 340, 350, 360, 370} and len({p.fl for p in f.route}) == 1
        # created and deleted EXTEND_NM beyond the region along the track (unless warm-started inside it)
        ends = [f.route[-1]] + ([f.route[0]] if f.t_entry > 0 else [])
        for end in ends:
            leg = LineString([point, local(end)])
            assert leg.difference(region).length == pytest.approx(EXTEND_NM, abs=0.3)
        tracks.append(geo.bearing_deg(f.route[1].lat, f.route[1].lon, f.route[2].lat, f.route[2].lon))
    assert np.histogram(tracks, bins=4, range=(0, 360))[0].min() > 30
    assert len({f.route[0].fl for f in plan.flights}) == 5


def test_disorder_even_times_spread_evenly_over_the_run():
    plan = plan_for(disorder(times="even"), intensity=0.0)  # 20 aircraft over 2 h, one every 360 s
    assert len(plan.flights) == 20
    # time at the random point (route[1]) of the flights not warm-started past it
    t_ref = sorted(timing.leg_times(f)[1] for f in plan.flights if len(f.route) == 3)
    expected = (np.arange(20) + 0.5) * 360
    assert len(t_ref) >= 15
    assert all(np.abs(expected - t).min() < 1.0 for t in t_ref)
    assert plan.hotspots[0].params["times"] == "even"


def test_disorder_is_deterministic_per_seed():
    def routes(seed):
        return [(f.callsign, f.t_entry, [(p.lat, p.lon, p.fl) for p in f.route])
                for f in plan_for(disorder(), seed=seed).flights]

    assert routes(3) == routes(3)
    assert routes(3) != routes(4)


def test_disorder_hotspot_is_the_region_grown_by_the_extension_for_the_whole_run():
    plan = plan_for(disorder(center=[30, -10], width_nm=60, height_nm=40))
    (h,) = plan.hotspots
    assert h.drivers == ["disorder"]
    assert (h.fl_min, h.fl_max) == (320, 380)
    assert (h.t_start, h.t_end) == (0.0, plan.duration_s)
    assert set(h.callsigns) == {f.callsign for f in plan.flights}
    expected = box(0, -30, 60, 10).buffer(EXTEND_NM)
    got = [geo.to_local(CENTER, lat, lon) for lon, lat in h.polygon.exterior.coords]
    assert all(abs(expected.exterior.distance(Point(xy))) < 0.5 for xy in got)


def test_disorder_default_region_is_the_airspace():
    plan = plan_for(disorder())
    (h,) = plan.hotspots
    assert h.polygon.symmetric_difference(plan.airspace.polygon).area < 1e-6 * plan.airspace.polygon.area


@pytest.mark.parametrize("kw, field", [
    ({"center": [80, 0], "width_nm": 60}, "dis.width_nm"),
    ({"center": [0, 50]}, "dis.center"),
    ({"width_nm": 0}, "dis.width_nm"),
    ({"fls": [330, 430]}, "dis.fls"),
    ({"per_h": -1}, "dis.per_h"),
])
def test_disorder_validation(kw, field):
    with pytest.raises(ConfigError, match=field):
        plan_for(disorder(**kw))


# --- hold -------------------------------------------------------------------------------------------

def _holders(plan):
    return [f for f in plan.flights if any(p.turn_radius_nm for p in f.route)]


def _fix_times(f):
    at = geo.to_latlon(CENTER, *AT)
    return [t for p, t in zip(f.route, timing.leg_times(f)) if geo.distance_nm(p.lat, p.lon, *at) < 1e-6]


@pytest.mark.parametrize("intensity, n", [(0.0, 1), (0.5, 4), (1.0, 6)])
def test_hold_stacks_n_aircraft_10_fl_apart(intensity, n):
    holders = _holders(plan_for(hold(), intensity=intensity))
    assert sorted(f.route[0].fl for f in holders) == [310 + 10 * k for k in range(n)]
    for f in holders:
        assert {p.fl for p in f.route} == {f.route[0].fl}
        assert f.route[0].cas_kt == 230


def test_hold_routes_pass_the_fix_laps_plus_one_times_on_a_right_hand_racetrack():
    for f in _holders(plan_for(hold(laps=4, inbound_track=90), intensity=1.0)):
        assert len(_fix_times(f)) == 5
        lap = [local(p) for p in f.route[2:6]]
        x0, y0 = AT
        # abeam the fix 4 NM right (south of an eastbound inbound), the outbound end, the inbound start, the fix
        np.testing.assert_allclose(lap, [(x0, y0 - 4), (x0 - 8, y0 - 4), (x0 - 8, y0), (x0, y0)], atol=0.05)
        assert local(f.route[-1])[0] > 100  # leaves eastbound along the inbound track
        assert f.route[-1].turn_radius_nm is None and all(p.turn_radius_nm == 2.0 for p in f.route[1:-1])


def test_hold_hotspot_spans_first_arrival_to_last_departure():
    plan = plan_for(hold(passing_track=0, passing_fl=290), intensity=1.0)
    (h,) = plan.hotspots
    holders = _holders(plan)
    times = [_fix_times(f) for f in holders]
    # From 20 NM (the interaction distance) before the first arrival at the fix to 20 NM after the last
    # departure, at the bottom level's groundspeed: holders on their way in and out interact with traffic at
    # the fix. (Within 2 s: the warm-started flights are re-planned from their position at t=0.)
    lead = 20.0 / timing.groundspeed_kt(310, None, 230) * 3600
    assert 180 < lead < 200
    assert h.t_start == pytest.approx(min(t[0] for t in times) - lead, abs=2)
    assert h.t_end == pytest.approx(max(t[-1] for t in times) + lead, abs=2)
    # the stack's levels and the passing stream's, +-10 FL
    assert h.drivers == ["hold"] and (h.fl_min, h.fl_max) == (280, 370)
    assert set(h.callsigns) == {f.callsign for f in plan.flights}
    centre = geo.to_latlon(CENTER, *AT)
    assert h.polygon.centroid.distance(Point(centre[1], centre[0])) < 1e-3
    # arrivals at least 60 s apart, top of the stack first
    arrivals = sorted((t[0], f.route[0].fl) for t, f in zip(times, holders))
    assert np.diff([a for a, _ in arrivals]).min() >= 60 - 1
    assert [fl for _, fl in arrivals] == sorted((fl for _, fl in arrivals), reverse=True)


def test_hold_band_without_passing_stream_is_the_stack_plus_10_fl():
    (h,) = plan_for(hold(n=3)).hotspots
    assert (h.fl_min, h.fl_max) == (300, 340)


@pytest.mark.parametrize("leg_nm", [8, 12])
def test_hold_default_radius_contains_the_racetrack_with_margin(leg_nm):
    (h,) = plan_for(hold(leg_nm=leg_nm)).hotspots
    expected = math.hypot(leg_nm, 4) + 2 + 3
    assert h.params["radius_nm"] == pytest.approx(expected)
    c = geo.to_latlon(CENTER, *AT)
    far = h.polygon.exterior.coords[0]
    assert geo.distance_nm(c[0], c[1], far[1], far[0]) == pytest.approx(expected, rel=0.01)
    assert plan_for(hold(leg_nm=leg_nm, radius_nm=expected - 2)).hotspots[0].params["radius_nm"] == expected - 2


def test_hold_passing_stream_crosses_the_fix_at_its_level():
    plan = plan_for(hold(passing_track=0, passing_fl=290, passing_rate_per_h=12))
    passing = [f for f in plan.flights if f not in _holders(plan)]
    assert len(passing) == 24
    at = geo.to_latlon(CENTER, *AT)
    for f in passing:
        assert {p.fl for p in f.route} == {290}
        assert min(geo.distance_nm(p.lat, p.lon, *at) for p in f.route) < 1e-6


@pytest.mark.parametrize("kw, field", [
    ({"passing_track": 0}, "hold.passing_fl"),
    ({"bottom_fl": 390}, "hold.bottom_fl"),
    ({"n": 3, "bottom_fl": 400}, "hold.bottom_fl"),
    ({"at": [150, 0]}, "hold.at"),
    ({"leg_nm": 0}, "hold.leg_nm"),
    ({"radius_nm": 11}, "hold.radius_nm"),  # the racetrack reaches hypot(8, 4) + 2 = 10.9 NM
    ({"leg_nm": 12, "radius_nm": 14}, "hold.radius_nm"),
])
def test_hold_validation(kw, field):
    with pytest.raises(ConfigError, match=field):
        plan_for(hold(**kw))


# --- event ------------------------------------------------------------------------------------------

def _descent(f):
    i = next(i for i, p in enumerate(f.route) if p.vs_fpm is not None)
    return f.route[i - 1], f.route[i]


def test_event_descends_from_at_to_the_point_at_the_achieved_rate():
    plan = plan_for(event())
    (f,) = plan.flights
    start, end = _descent(f)
    rate = ACHIEVED_DESCENT_FPM["A333"]
    assert rate < DESCENT_RATE_FPM and end.vs_fpm == rate
    assert (start.fl, end.fl) == (390, 250)
    np.testing.assert_allclose(local(start), AT, atol=0.01)
    gs = timing.groundspeed_kt(390, 0.78, None)
    dist = 14000 / rate * gs / 60
    np.testing.assert_allclose(local(end), (AT[0], AT[1] - dist), atol=0.05)
    times = timing.leg_times(f)
    assert times[f.route.index(start)] == pytest.approx(15 * 60)
    assert times[f.route.index(end)] == pytest.approx(15 * 60 + 14000 / rate * 60, abs=1)


def test_event_hotspot_covers_the_descent():
    plan = plan_for(event(radius_nm=10))
    (h,) = plan.hotspots
    (f,) = plan.flights
    rate = ACHIEVED_DESCENT_FPM["A333"]
    dist = h.params["descent_nm"]
    assert (h.fl_min, h.fl_max) == (250, 390)
    assert h.drivers == ["event"] and h.intensity == 1.0 and h.callsigns == [f.callsign]
    assert (h.t_start, h.t_end) == pytest.approx((15 * 60 - 120, 15 * 60 + 14000 / rate * 60 + 120))
    assert h.params["design_descent_fpm"] == 6000 and h.params["achieved_descent_fpm"] == rate
    mid = geo.to_latlon(CENTER, AT[0], AT[1] - dist / 2)
    assert h.polygon.centroid.distance(Point(mid[1], mid[0])) < 1e-3
    radius = geo.distance_nm(mid[0], mid[1], h.polygon.exterior.coords[0][1], h.polygon.exterior.coords[0][0])
    assert radius == pytest.approx(max(10, dist / 2 + 5), rel=0.01)
    assert radius == pytest.approx(dist / 2 + 5, rel=0.01)  # 33 NM descent: half plus 5 NM wins over 10 NM


def test_event_intensity_is_fixed():
    assert plan_for(event(), intensity=0.2).hotspots[0].intensity == 1.0


@pytest.mark.parametrize("kw, field", [
    ({"typecode": "XXXX"}, "ev.typecode"),
    ({"to_fl": 400}, "ev.to_fl"),
    ({"to_fl": 200}, "ev.to_fl"),
    ({"at": [20, -90]}, "ev.at"),  # the 33 NM descent would end outside the airspace
    ({"t_min": -1}, "ev.t_min"),
])
def test_event_validation(kw, field):
    with pytest.raises(ConfigError, match=field):
        plan_for(event(**kw))


def wind_cfg(block, duration_min=120, wind=(270, 80)):
    cfg = cfg_for(block, duration_min=duration_min)
    cfg.options.wind = {"direction_deg": wind[0], "speed_kt": wind[1]}
    return cfg


EASTBOUND = {"at": [-60, 0], "track": 90}


def test_event_plans_its_descent_with_the_wind():
    calm = compose(cfg_for(event(**EASTBOUND)))
    windy = compose(wind_cfg(event(**EASTBOUND)))  # 80 kt from the west: a tailwind
    (f,) = windy.flights
    start, end = _descent(f)
    times = timing.leg_times(f, windy.options.wind)
    assert times[f.route.index(start)] == pytest.approx(15 * 60)
    alt = [t for t, c in to_commands(windy) if c.startswith("ALT ")]
    assert alt == [pytest.approx(times[f.route.index(start)], abs=0.01)]
    gs = timing.groundspeed_kt(390, 0.78, None, windy.options.wind, 90)
    assert windy.hotspots[0].params["descent_nm"] == pytest.approx(14000 / 3171 * gs / 60)
    assert windy.hotspots[0].params["descent_nm"] > calm.hotspots[0].params["descent_nm"] + 5
    assert geo.distance_nm(start.lat, start.lon, end.lat, end.lon) == pytest.approx(
        windy.hotspots[0].params["descent_nm"], rel=0.01)


def test_event_descent_starts_on_time_with_a_tailwind_in_minisky():
    run = generate(wind_cfg(event(**{**EASTBOUND, "t_min": 8}), duration_min=16))
    traj = run.trajectories
    t = (traj["timestamp"] - run.plan.options.start_time).dt.total_seconds().to_numpy()
    descending = traj["vertical_rate"].to_numpy() < -500
    assert t[descending].min() == pytest.approx(8 * 60, abs=10)
    (f,) = run.plan.flights
    start, _ = _descent(f)
    first = traj[descending].iloc[0]
    assert geo.distance_nm(first["latitude"], first["longitude"], start.lat, start.lon) < 2


def test_event_flies_the_planned_descent_in_minisky():
    run = generate(cfg_for(event(t_min=3), duration_min=15))
    assert run.warnings == []
    traj = run.trajectories
    t = (traj["timestamp"] - run.plan.options.start_time).dt.total_seconds().to_numpy()
    vr = traj["vertical_rate"].to_numpy()
    descending = vr < -500
    assert t[descending].min() == pytest.approx(180, abs=10)
    assert np.median(vr[descending]) == pytest.approx(-ACHIEVED_DESCENT_FPM["A333"], rel=0.02)
    (f,) = run.plan.flights
    _, end = _descent(f)
    level = traj[traj["altitude"] < 25000 + 50]
    first = level.iloc[0]
    # levels off within 2 NM of the planned end of the descent
    assert geo.distance_nm(first["latitude"], first["longitude"], end.lat, end.lon) < 2
    assert math.isclose(traj["altitude"].iloc[-1], 25000, abs_tol=50)


def test_hold_alone_flies_its_laps_in_minisky_without_warnings():
    """The check compares the first pass of the fix with the planned first arrival, not any later lap."""
    run = generate(cfg_for(hold(n=3, laps=3, t_start_min=2), duration_min=25))
    assert run.warnings == []

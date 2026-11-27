"""Merge, opposite, overtake and vertical blocks, checked on the planning estimate (and once in minisky)."""

import numpy as np
import pytest
from shapely.geometry import Point

from csgen import geo, timing
from csgen.compose import compose
from csgen.config import ConfigError, load_config
from csgen.sim import simulate

AT = (20.0, -10.0)
CENTER = (50.0, 5.0)


def cfg_for(block, duration_min=120, intensity=None):
    if intensity is not None:
        block = {**block, "intensity": intensity}
    return load_config({"name": "t", "duration_min": duration_min, "airspace": {}, "options": {}, "blocks": [block]})


def plan_for(block, **kw):
    return compose(cfg_for(block, **kw))


def merge(**kw):
    return {"type": "merge", "id": "merge", "at": list(AT), "out_track": 90, "in_tracks": [45, 90, 135], **kw}


def opposite(**kw):
    return {"type": "opposite", "id": "opp", "through": list(AT), "track": 60, **kw}


def overtake(**kw):
    return {"type": "overtake", "id": "ovt", "through": list(AT), "track": 90, **kw}


def vertical(**kw):
    base = {"type": "vertical", "id": "vert", "at": list(AT), "cruise_track": 90,
            "mover_track": 0, "from_fl": 290, "to_fl": 390}
    return {**base, **kw}


def at_latlon():
    return geo.to_latlon(CENTER, *AT)


def dist_to_at(f, t):
    pos = timing.position_at(f, t)
    return None if pos is None else geo.distance_nm(pos[0], pos[1], *at_latlon())


def pass_time(f, step=5.0):
    """Planned time of closest approach to AT."""
    times = timing.leg_times(f)
    ts = np.arange(times[0], times[-1], step)
    return float(ts[int(np.argmin([dist_to_at(f, t) for t in ts]))])


def last_track(f):
    a, b = f.route[-2], f.route[-1]
    return geo.bearing_deg(a.lat, a.lon, b.lat, b.lon)


def by_callsign(plan):
    return sorted(plan.flights, key=lambda f: f.callsign)


def n_dropped(plan) -> int:
    """Flights compose did not create because they would appear on top of another aircraft (its note)."""
    return sum(int(n.split(" ")[0]) for n in plan.notes if "not created" in n)


# --- (a) counts follow the lerp bounds over 2 h ---------------------------------------------------

@pytest.mark.parametrize("block, low, high", [
    (merge(), 3 * 8, 3 * 40),          # lerp(4, 20) per inbound stream, three inbound streams
    (opposite(), 2 * 8, 2 * 60),       # lerp(4, 30) per direction
    (overtake(), 24 + 4, 24 + 40),     # 12/h slow + lerp(2, 20) fast
    (vertical(), 24 + 4, 24 + 48),     # 12/h cruise + lerp(2, 24) movers
])
def test_counts_follow_intensity(block, low, high):
    # counted with the flights not created on top of another aircraft (shared reference times, warm start)
    for intensity, n in ((0.0, low), (1.0, high)):
        plan = plan_for(block, intensity=intensity)
        assert len(plan.flights) + n_dropped(plan) == n


# --- (b) the meeting condition holds ---------------------------------------------------------------

def test_merge_stream_k_meets_the_fix_at_its_own_staggered_times():
    plan = plan_for(merge(rate_per_h=6, jitter_s=0))
    flights = by_callsign(plan)
    assert len(flights) == 36
    for k in range(3):
        stream = flights[12 * k: 12 * (k + 1)]
        t_ref = np.arange(12) * 600.0 + k * 600.0 / 3  # headway 600 s, stream k staggered by k*h/n
        for f, t in zip(stream, t_ref):
            assert dist_to_at(f, float(t)) < 1.0
            assert abs(last_track(f) - 90) < 3
    first_legs = {round(geo.bearing_deg(f.route[0].lat, f.route[0].lon, f.route[1].lat, f.route[1].lon) / 5) * 5
                  for f in flights if f.t_entry > 0}
    assert len(first_legs) == 3


@pytest.mark.parametrize("rate", [6, 20])
def test_merged_aircraft_are_interleaved_on_the_exit_leg(rate):
    plan = plan_for(merge(rate_per_h=rate, jitter_s=0), duration_min=60)
    lat0, lon0 = at_latlon()
    for t in np.arange(0, 3600, 30.0):
        past = []
        for f in plan.flights:
            p = timing.position_at(f, t)
            if p is None:
                continue
            x, _ = geo.to_local(CENTER, p[0], p[1])
            if x > AT[0] + 1:  # on the exit leg (out_track 90)
                past.append(p)
        for i in range(len(past)):
            for j in range(i + 1, len(past)):
                assert geo.distance_nm(past[i][0], past[i][1], past[j][0], past[j][1]) > 1.0


def _exit_leg_min_separation_nm(plan, step=30.0):
    """Closest planned distance between two merged aircraft on the exit leg inside the airspace."""
    best = np.inf
    for t in np.arange(0, plan.duration_s, step):
        past = []
        for f in plan.flights:
            p = timing.position_at(f, t)
            if p is None or not _inside_airspace(plan, p[0], p[1]):
                continue
            if geo.to_local(CENTER, p[0], p[1])[0] > AT[0] + 1:  # past the fix, on out_track 90
                past.append(p)
        for i in range(len(past)):
            for j in range(i + 1, len(past)):
                best = min(best, geo.distance_nm(past[i][0], past[i][1], past[j][0], past[j][1]))
    return best


@pytest.mark.parametrize("in_tracks", [[45, 90, 135], [30, 60, 120, 150]])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_merged_flow_keeps_5nm_with_default_jitter_at_full_intensity(in_tracks, seed):
    cfg = load_config({"name": "t", "seed": seed, "duration_min": 120, "airspace": {}, "options": {},
                       "blocks": [merge(in_tracks=in_tracks, intensity=1.0, t_end_min=117)]})
    plan = compose(cfg)
    assert _exit_leg_min_separation_nm(plan, step=60.0) > 5.0


def test_merge_rate_is_capped_by_the_merged_flow():
    four = [30, 60, 120, 150]
    plan = plan_for(merge(in_tracks=four), intensity=1.0)
    assert plan.hotspots[0].params["rate_per_h"] == pytest.approx(18)  # 3600 / (4 * 50 s), below lerp's 20
    assert len(plan_for(merge(in_tracks=four, rate_per_h=18)).flights) > 0
    with pytest.raises(ConfigError, match=r"^merge\.rate_per_h: .*maximum is 18/h"):
        compose(cfg_for(merge(in_tracks=four, rate_per_h=19)))


def test_merge_times_stay_inside_the_window_without_wrapping():
    plan = plan_for(merge(rate_per_h=7, jitter_s=0, t_start_min=10, t_end_min=50))
    times = sorted(pass_time(f) for f in plan.flights)
    assert times[0] >= 600 - 5 and times[-1] < 3000 + 5
    assert min(np.diff(times)) > 3600 / 7 / 3 - 10  # evenly interleaved, no wrapped slot near the start


def test_merge_jitter_moves_times_but_stays_in_the_window():
    plan = plan_for(merge(rate_per_h=6, jitter_s=20, t_start_min=10, t_end_min=70))
    still = plan_for(merge(rate_per_h=6, jitter_s=0, t_start_min=10, t_end_min=70))
    assert len(plan.flights) == len(still.flights) == 18
    assert [f.t_entry for f in by_callsign(plan)] != [f.t_entry for f in by_callsign(still)]
    for f in plan.flights:
        t = pass_time(f)
        assert 600 - 5 <= t <= 4200 + 5


def test_opposite_streams_share_the_line_in_both_directions():
    plan = plan_for(opposite(rate_per_h=6))
    flights = by_callsign(plan)
    a, b = flights[:12], flights[12:]
    diffs = [(last_track(fa) - last_track(fb)) % 360 for fa, fb in zip(a, b)]
    assert all(abs(d - 180) < 3 for d in diffs)
    assert {p.fl for f in flights for p in f.route} == {350}
    for f in flights:
        t = pass_time(f)
        assert dist_to_at(f, t) < 1.0


def _inside_airspace(plan, lat, lon):
    return plan.airspace.polygon.contains(Point(lon, lat))


@pytest.mark.parametrize("intensity", [0.2, 1.0])
def test_overtake_each_fast_aircraft_catches_a_slow_one_inside_the_airspace(intensity):
    plan = plan_for(overtake(), intensity=intensity)
    slow = [f for f in plan.flights if f.route[0].mach == pytest.approx(0.70)]
    fast = [f for f in plan.flights if f.route[0].mach == pytest.approx(0.84)]
    assert len(slow) + len(fast) + n_dropped(plan) == 24 + round(2 * (2 + 18 * intensity))
    missed = []
    for f in fast:
        times = timing.leg_times(f)
        met = False
        for t in np.arange(max(times[0], 0.0), times[-1], 10.0):
            p = timing.position_at(f, t)
            if not _inside_airspace(plan, p[0], p[1]):
                continue
            for s in slow:
                q = timing.position_at(s, t)
                if q is not None and _inside_airspace(plan, q[0], q[1]) and \
                        geo.distance_nm(p[0], p[1], q[0], q[1]) < 2.0:
                    met = True
                    break
            if met:
                break
        if not met:
            missed.append(f.callsign)
    # a fast aircraft whose slow one was not created (it would have appeared on top of another) has nothing to
    # catch; every other fast aircraft catches one
    assert len(missed) <= n_dropped(plan), f"{missed} never catch a slow aircraft inside the airspace"


def _movers(plan, cruise_fl=350):
    return [f for f in plan.flights if any(p.fl != cruise_fl for p in f.route)]


@pytest.mark.parametrize("from_fl, to_fl", [(290, 390), (390, 290), (310, 340)])
def test_vertical_movers_pass_the_point_at_cruise_level(from_fl, to_fl):
    cruise = 350 if from_fl != 310 else 330
    plan = plan_for(vertical(from_fl=from_fl, to_fl=to_fl, cruise_fl=cruise, mover_rate_per_h=6))
    movers = _movers(plan, cruise)
    cruisers = [f for f in plan.flights if f not in movers]
    # the mover meeting a cruiser at the point at t = 0 would be created on top of it: not created
    assert len(movers) + n_dropped(plan) == 12 and len(cruisers) == 24
    for f in movers:
        assert f.route[0].fl in (from_fl,) or f.t_entry == 0
        assert f.route[-1].fl == to_fl
        t = pass_time(f)
        assert dist_to_at(f, t) < 1.0
        assert timing.position_at(f, t)[2] == pytest.approx(cruise, abs=5)
        # a cruiser is at the point at the same time
        assert min(d for c in cruisers if (d := dist_to_at(c, t)) is not None) < 1.0


def test_vertical_mover_warm_started_mid_climb():
    plan = plan_for(vertical(mover_rate_per_h=30, cruise_rate_per_h=30))
    movers = sorted(_movers(plan), key=lambda f: f.callsign)
    # the mover passing AT at t = 120 s starts the run mid-climb (climb starts 20 NM before AT)
    f = next(m for m in movers if (d := dist_to_at(m, 120.0)) is not None and d < 1.0)
    assert f.t_entry == 0.0
    assert 290 < f.route[0].fl < 350
    assert dist_to_at(f, 120.0) < 1.0
    assert timing.position_at(f, 120.0)[2] == pytest.approx(350, abs=5)


# --- (c) hotspot driver, level band and polygon --------------------------------------------------

@pytest.mark.parametrize("theta, radius", [(90, 15.0), (180, 15.0), (30, 38.64), (20, 57.59), (5, 60.0), (0, 60.0)])
def test_interaction_radius(theta, radius):
    from csgen.blocks.common import interaction_radius_nm
    assert interaction_radius_nm(theta) == pytest.approx(radius, abs=0.01)


@pytest.mark.parametrize("angle, radius", [(90, 15.0), (-90, 15.0), (20, 57.59), (340, 57.59), (160, 15.0)])
def test_crossing_default_radius_follows_the_angle(angle, radius):
    (h,) = plan_for({**CROSSING, "angle": angle, "rate_per_h": 6}).hotspots
    assert h.params["radius_nm"] == pytest.approx(radius, abs=0.01)
    lat, lon = at_latlon()
    inner_lat, inner_lon = geo.destination(lat, lon, 0, radius - 0.5)
    outer_lat, outer_lon = geo.destination(lat, lon, 0, radius + 0.5)
    assert h.polygon.contains(Point(inner_lon, inner_lat)) and not h.polygon.contains(Point(outer_lon, outer_lat))


def test_explicit_radius_is_kept_and_recorded():
    (h,) = plan_for({**CROSSING, "angle": 20, "rate_per_h": 6, "radius_nm": 25}).hotspots
    assert h.params["radius_nm"] == 25


@pytest.mark.parametrize("in_tracks, radius", [([60, 90, 120], 38.64), ([350, 30], 29.24), ([0, 180], 15.0)])
def test_merge_default_radius_follows_the_closest_inbound_tracks(in_tracks, radius):
    (h,) = plan_for(merge(in_tracks=in_tracks, rate_per_h=6)).hotspots
    assert h.params["radius_nm"] == pytest.approx(radius, abs=0.01)


def test_merge_hotspot_is_a_disc_at_the_fix():
    plan = plan_for(merge(rate_per_h=6, fl=360, radius_nm=25))
    (h,) = plan.hotspots
    lat, lon = at_latlon()
    assert h.drivers == ["merge"] and h.block_id == "merge"
    assert (h.fl_min, h.fl_max) == (350, 370)
    assert h.polygon.geom_type == "Polygon" and h.polygon.contains(Point(lon, lat))
    edge_lat, edge_lon = geo.destination(lat, lon, 0, 24)
    assert h.polygon.contains(Point(edge_lon, edge_lat))
    assert set(h.callsigns) == {f.callsign for f in plan.flights}


@pytest.mark.parametrize("block, driver", [(opposite(rate_per_h=6), "opposite"), (overtake(), "overtake")])
def test_line_hotspots_are_corridors_clipped_to_the_airspace(block, driver):
    plan = plan_for(block)
    (h,) = plan.hotspots
    assert h.drivers == [driver]
    assert (h.fl_min, h.fl_max) == (340, 360)
    assert h.polygon.geom_type == "Polygon"
    assert plan.airspace.polygon.buffer(1e-9).contains(h.polygon)
    lat, lon = at_latlon()
    assert h.polygon.contains(Point(lon, lat))
    # 5 NM half-width: 4 NM off the line is inside, 6 NM is not
    track = block["track"]
    for off, inside in ((4, True), (6, False)):
        plat, plon = geo.destination(lat, lon, track + 90, off)
        assert h.polygon.contains(Point(plon, plat)) is inside
    # whole active window
    assert h.t_start == 0.0 and h.t_end == plan.duration_s


def test_vertical_phase_shifts_reference_times():
    base = plan_for(vertical(mover_rate_per_h=6))
    shifted = plan_for(vertical(mover_rate_per_h=6, phase_s=100))
    a = sorted(f.t_entry for f in base.flights if f.t_entry > 0)
    b = sorted(f.t_entry for f in shifted.flights if f.t_entry > 100)
    assert np.allclose(np.array(b[:5]) - np.array(a[:5]), 100)
    with pytest.raises(ConfigError, match=r"^vert\.phase_s: "):
        compose(cfg_for(vertical(phase_s=-1)))


def test_vertical_hotspot_spans_the_movers_levels():
    plan = plan_for(vertical(from_fl=390, to_fl=290, mover_rate_per_h=6))
    (h,) = plan.hotspots
    lat, lon = at_latlon()
    assert h.drivers == ["vertical"]
    assert (h.fl_min, h.fl_max) == (290, 390)
    assert h.polygon.geom_type == "Polygon" and h.polygon.contains(Point(lon, lat))
    edge_lat, edge_lon = geo.destination(lat, lon, 90, 19)
    assert h.polygon.contains(Point(edge_lon, edge_lat))


# --- (d) validation ------------------------------------------------------------------------------

@pytest.mark.parametrize("block, field", [
    (merge(at=[500, 0]), "at"),
    (opposite(through=[0, 500]), "through"),
    (overtake(through=[-500, 0]), "through"),
    (vertical(at=[500, 500]), "at"),
])
def test_point_outside_airspace_is_rejected(block, field):
    with pytest.raises(ConfigError, match=rf"^{block['id']}\.{field}: "):
        compose(cfg_for(block))


CROSSING = {"type": "crossing", "id": "crossing", "at": list(AT)}


@pytest.mark.parametrize("block, field, value", [
    (CROSSING, "t_start_min", -1),
    (CROSSING, "t_end_min", 0),
    (CROSSING, "radius_nm", 0),
    (CROSSING, "rate_per_h", -1),
    (merge(), "t_end_min", 0),
    (merge(), "radius_nm", -5),
    (merge(), "rate_per_h", -1),
    (merge(), "jitter_s", -1),
    (opposite(), "t_start_min", -10),
    (opposite(), "half_width_nm", 0),
    (overtake(), "half_width_nm", -1),
    (overtake(), "slow_rate_per_h", -1),
    (overtake(), "fast_rate_per_h", -2),
    (vertical(), "radius_nm", 0),
    (vertical(), "cruise_rate_per_h", -1),
    (vertical(), "mover_rate_per_h", -1),
    (vertical(), "t_end_min", -3),
])
def test_window_radius_and_rates_are_validated(block, field, value):
    with pytest.raises(ConfigError, match=rf"^{block['id']}\.{field}: "):
        compose(cfg_for({**block, field: value}))


@pytest.mark.parametrize("kw, field", [
    ({"in_tracks": [90]}, "in_tracks"),
    ({"in_tracks": [10, 20, 30, 40, 50]}, "in_tracks"),
    ({"fl": 100}, "fl"),
])
def test_merge_specific_validation(kw, field):
    with pytest.raises(ConfigError, match=rf"^merge\.{field}: "):
        compose(cfg_for(merge(**kw)))


@pytest.mark.parametrize("kw, field", [
    ({"from_fl": 350, "to_fl": 350}, "to_fl"),
    ({"cruise_fl": 400}, "cruise_fl"),
    ({"to_fl": 450}, "to_fl"),
])
def test_vertical_specific_validation(kw, field):
    with pytest.raises(ConfigError, match=rf"^vert\.{field}: "):
        compose(cfg_for(vertical(**kw)))


def test_blocks_are_deterministic():
    for block in (merge(spacing="poisson"), opposite(spacing="poisson"), overtake(), vertical(spacing="poisson")):
        a, b = plan_for(block), plan_for(block)
        assert [(f.callsign, f.t_entry) for f in a.flights] == [(f.callsign, f.t_entry) for f in b.flights]


# --- minisky flies the vertical plan --------------------------------------------------------------

@pytest.fixture(scope="module")
def vertical_runs():
    blocks = [
        vertical(id="up", mover_rate_per_h=30, cruise_rate_per_h=0),
        vertical(id="down", at=[-20, 30], from_fl=390, to_fl=290, mover_rate_per_h=12, cruise_rate_per_h=0),
    ]
    cfg = load_config({"name": "t", "duration_min": 15, "airspace": {}, "options": {}, "blocks": blocks})
    plan = compose(cfg)
    return plan, simulate(plan).trajectories


def test_minisky_movers_cross_cruise_level_near_the_point(vertical_runs):
    plan, traj = vertical_runs
    points = {"up": geo.to_latlon(CENTER, *AT), "down": geo.to_latlon(CENTER, -20, 30)}
    checked = 0
    for f in plan.flights:
        g = traj[traj.callsign == f.callsign]
        alt = g.altitude.to_numpy() / 100
        sign = 1 if f.block_id == "up" else -1
        crossed = np.nonzero(sign * (alt - 350) >= 0)[0]
        if len(crossed) == 0 or crossed[0] == 0:
            continue  # did not reach cruise level within the run, or started past it
        k = crossed[0]
        d = geo.distance_nm(g.latitude.iloc[k], g.longitude.iloc[k], *points[f.block_id])
        assert d < 5.0, f"{f.callsign} crossed FL350 {d:.1f} NM from the point"
        checked += 1
    assert checked >= 4

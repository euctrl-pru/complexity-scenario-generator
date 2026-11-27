import numpy as np
import pytest
from shapely.geometry import Point

from csgen import geo, timing
from csgen.compose import compose
from csgen.config import ConfigError, load_config
from csgen.sim import simulate

AT = (20.0, -10.0)
# A right-angle crossing at one level starting at t = 0: the first pair meets when two M0.78 aircraft at FL350
# (449.7 kt) are 6.5 NM apart (1.3 x the 5 NM of the creation rule) at the start of the run.
FIRST_MEETING_S = 6.5 / (449.7 * 2 ** 0.5) * 3600


def cfg_for(duration_min=120, intensity=0.5, scenario_intensity=None, **kw):
    block = dict(type="crossing", id="crossing", at=list(AT), intensity=intensity)
    block.update(kw)
    d = {"name": "t", "duration_min": duration_min, "airspace": {}, "options": {}, "blocks": [block]}
    if scenario_intensity is not None:
        d["intensity"] = scenario_intensity
    return load_config(d)


def plan_for(**kw):
    return compose(cfg_for(**kw))


def split(plan):
    """The two streams, by track (the first callsign is in the first stream)."""
    flights = sorted(plan.flights, key=lambda f: f.callsign)
    first = track(flights[0])
    a = [f for f in flights if abs((track(f) - first + 180) % 360 - 180) < 20]
    return a, [f for f in flights if f not in a]


def track(f):
    a, b = f.route[-2], f.route[-1]
    return geo.bearing_deg(a.lat, a.lon, b.lat, b.lon)


def at_latlon(plan):
    return geo.to_latlon(plan.airspace.center, *AT)


def n_dropped(plan) -> int:
    """Flights compose did not create because they would appear on top of another aircraft (its note)."""
    return sum(int(n.split(" ")[0]) for n in plan.notes if "not created" in n)


def test_two_streams_with_given_angle():
    plan = plan_for(rate_per_h=6, track=30, angle=90)
    a, b = split(plan)
    # the first pair meets 37 s into the run, not at t = 0: nothing is created on top of another aircraft
    assert len(a) == 12 and len(b) == 12 and n_dropped(plan) == 0
    # local-plane tracks differ slightly from great-circle bearings, so compare the two groups
    assert all(abs(track(fa) - track(fb) + 90) < 1 for fa, fb in zip(a, b))
    assert all(abs(track(f) - 30) < 3 for f in a)


def test_aircraft_from_both_streams_meet_at_point():
    plan = plan_for(rate_per_h=6, track=30, angle=75, fl_b=370)
    a, b = split(plan)
    lat, lon = at_latlon(plan)
    t_ref = np.arange(12) * 600.0
    for fa, fb, t in zip(a, b, t_ref):
        for f in (fa, fb):
            pla, plo, _ = timing.position_at(f, float(t))
            assert geo.distance_nm(pla, plo, lat, lon) < 1.0


def test_hotspot_geometry_and_window():
    plan = plan_for(rate_per_h=6)
    out = plan.hotspots
    assert len(out) == 1
    h = out[0]
    lat, lon = at_latlon(plan)
    t_ref = np.arange(12) * 600.0 + FIRST_MEETING_S
    assert h.id == "crossing" and h.block_id == "crossing"
    assert h.drivers == ["crossing"] and (h.fl_min, h.fl_max) == (340, 360)
    assert h.polygon.contains(Point(lon, lat))
    assert h.t_start == 0.0 and h.t_end == pytest.approx(t_ref.max() + 120, abs=0.1)
    assert set(h.callsigns) == {f.callsign for f in plan.flights}
    assert h.intensity == 0.5


def test_hotspot_level_band_spans_both_streams():
    h = plan_for(rate_per_h=6, fl=350, fl_b=380).hotspots[0]
    assert (h.fl_min, h.fl_max) == (340, 390)


def test_intensity_drives_rate():
    for intensity, per_stream in ((0.0, 8), (1.0, 60)):
        plan = plan_for(intensity=intensity)
        assert len(plan.flights) == 2 * per_stream and n_dropped(plan) == 0


def test_scenario_intensity_overrides_main_block():
    plan = plan_for(main=True, intensity=0.0, scenario_intensity=1.0)
    assert len(plan.flights) == 120 and n_dropped(plan) == 0 and plan.hotspots[0].intensity == 1.0


def test_active_window_limits_traffic():
    plan = plan_for(rate_per_h=12, t_start_min=30, t_end_min=60)
    h = plan.hotspots[0]
    assert len(plan.flights) == 2 * 6
    assert 1800 - 120 <= h.t_start and h.t_end <= 3600 + 120
    assert h.t_start == pytest.approx(1800 - 120) and h.t_end < 3600 + 120


def test_no_traffic_gives_no_hotspot():
    plan = plan_for(rate_per_h=0)
    assert plan.flights == [] and plan.hotspots == []


def test_same_seed_same_plan():
    a = plan_for(spacing="poisson", rate_per_h=12)
    b = plan_for(spacing="poisson", rate_per_h=12)
    assert [(f.callsign, f.t_entry) for f in a.flights] == [(f.callsign, f.t_entry) for f in b.flights]


@pytest.mark.parametrize("field, value", [("at", [500, 0]), ("fl", 100), ("fl_b", 500)])
def test_invalid_fields_are_rejected_with_block_prefix(field, value):
    with pytest.raises(ConfigError, match=rf"^crossing\.{field}: "):
        compose(cfg_for(**{field: value}))


@pytest.fixture(scope="module")
def minisky_run():
    plan = plan_for(duration_min=30, intensity=1.0, rate_per_h=30)
    return plan, simulate(plan)


def test_crossing_in_minisky_produces_conflicts_inside_footprint(minisky_run):
    plan, res = minisky_run
    los = res.conflicts[res.conflicts.kind == "los"]
    assert len(los) >= 1
    lat0, lon0 = at_latlon(plan)
    traj = res.trajectories.set_index(["timestamp", "callsign"])
    for row in los.itertuples():
        pa = traj.loc[(row.timestamp, row.callsign_a)]
        pb = traj.loc[(row.timestamp, row.callsign_b)]
        mid_lat, mid_lon = (pa.latitude + pb.latitude) / 2, (pa.longitude + pb.longitude) / 2
        assert geo.distance_nm(mid_lat, mid_lon, lat0, lon0) < 20.0

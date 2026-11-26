import numpy as np
import pytest

from csgen import geo, timing
from csgen.compose import Ctx
from csgen.config import load_config
from csgen.model import Airspace
from csgen.blocks.stream import StreamConfig, entry_offset_s, make_stream, ref_times, straight_route

AS = Airspace.rectangle((50.0, 5.0), 200, 200, 245, 410)


def make_ctx(duration_s=7200, seed=0):
    cfg = load_config({"name": "t", "airspace": {}, "options": {}, "blocks": []})
    return Ctx(cfg, AS, duration_s, np.random.default_rng(seed), None)


def stream_cfg(**kw):
    base = dict(id="s", through=(0, 0), track=90, fl=350, rate_per_h=12)
    base.update(kw)
    return StreamConfig(**base)


def test_route_passes_through_point_and_extends_20nm_outside():
    r = straight_route(AS, (0, 0), 90, 350, 0.78, None)
    assert len(r) == 3
    assert geo.to_local(AS.center, r[0].lat, r[0].lon)[0] == pytest.approx(-120, abs=1)
    assert geo.to_local(AS.center, r[1].lat, r[1].lon) == pytest.approx((0, 0), abs=1e-6)
    assert geo.to_local(AS.center, r[-1].lat, r[-1].lon)[0] == pytest.approx(120, abs=1)
    assert r[0].mach == 0.78 and r[0].fl == 350


def test_diagonal_route_ends_outside_airspace():
    r = straight_route(AS, (10, -20), 45, 350, 0.78, None)
    for p in (r[0], r[-1]):
        x, y = geo.to_local(AS.center, p.lat, p.lon)
        assert max(abs(x), abs(y)) > 100


def test_even_spacing_count_and_gaps():
    t = ref_times(12, 7200, "even", 4, np.random.default_rng(0))
    assert len(t) == 24 and np.allclose(np.diff(t), 300)


def test_offset_shifts_times():
    t = ref_times(12, 7200, "even", 4, np.random.default_rng(0), offset_s=500)
    assert t[0] == 500


def test_bunched_has_same_count_as_even_and_bursts():
    t = ref_times(12, 7200, "bunched", 4, np.random.default_rng(0))
    assert len(t) == 24 and (np.diff(t) < 120).sum() >= 12
    assert np.all(np.diff(t) > 0) and t[0] >= 0 and t[-1] < 7200


def test_poisson_count_near_expectation():
    t = ref_times(12, 7200, "poisson", 4, np.random.default_rng(0))
    assert 0.6 * 24 <= len(t) <= 1.4 * 24
    assert np.all(np.diff(t) >= 0) and t[-1] < 7200


def test_zero_rate_gives_no_times():
    assert len(ref_times(0, 7200, "even", 4, np.random.default_rng(0))) == 0


def test_aircraft_pass_through_point_at_ref_time():
    ctx = make_ctx()
    cfg = stream_cfg()
    off = entry_offset_s(straight_route(AS, (0, 0), 90, 350, 0.78, None))
    flights = make_stream(cfg, ctx)
    assert len(flights) == 24
    f = flights[3]
    assert f.t_entry == pytest.approx(900.0)
    lat, lon, _ = timing.position_at(f, 900.0 + off)
    assert geo.distance_nm(lat, lon, *geo.to_latlon(AS.center, 0, 0)) < 1.0


def test_entry_offset_is_about_half_the_route():
    r = straight_route(AS, (0, 0), 90, 350, 0.78, None)
    assert entry_offset_s(r) == pytest.approx(120 / 450 * 3600, rel=0.03)


def test_t_ref_given_drops_flights_with_negative_entry():
    ctx = make_ctx()
    off = entry_offset_s(straight_route(AS, (0, 0), 90, 350, 0.78, None))
    t_ref = np.array([off - 10, off + 100, off + 400])
    flights = make_stream(stream_cfg(), ctx, t_ref=t_ref)
    assert [f.t_entry for f in flights] == pytest.approx([100.0, 400.0])


def test_default_rate_from_intensity():
    ctx = make_ctx()
    n = len(make_stream(stream_cfg(rate_per_h=None, intensity=1.0), ctx))
    assert n == 60  # lerp(4, 30, 1.0) = 30/h over 2 h


def test_zero_rate_gives_no_flights():
    assert make_stream(stream_cfg(rate_per_h=0), make_ctx()) == []

import re
import subprocess
import sys

import pytest

from csgen.compose import compose
from csgen.config import ConfigError, list_presets, load_config, load_preset, variant_config


def stream(id="s", **kw):
    d = {"type": "stream", "id": id, "through": [0, 0], "track": 90, "fl": 350, "rate_per_h": 12}
    d.update(kw)
    return d


def cfg_of(blocks, **kw):
    d = {"name": "t", "airspace": {}, "options": {}, "blocks": blocks}
    d.update(kw)
    return load_config(d)


def sig(plan):
    return [(f.callsign, f.t_entry, [(p.lat, p.lon, p.fl) for p in f.route]) for f in plan.flights]


def test_load_config_knows_stream_without_importing_blocks():
    code = (
        "from csgen.config import load_config\n"
        "c = load_config('name: t\\nairspace: {}\\noptions: {}\\nblocks:\\n"
        "  - {type: stream, id: s, through: [0, 0], track: 90, fl: 350}\\n')\n"
        "print(type(c.blocks[0]).__name__)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "StreamConfig"


def test_same_seed_same_plan():
    cfg = cfg_of([stream(spacing="poisson")], seed=5)
    assert sig(compose(cfg)) == sig(compose(cfg))


def test_different_seed_differs_for_poisson():
    a = compose(cfg_of([stream(spacing="poisson")], seed=1))
    b = compose(cfg_of([stream(spacing="poisson")], seed=2))
    assert sig(a) != sig(b)


def test_callsigns_unique_past_999():
    # 72/h (50 s, ~6 NM in trail) for 1000 min: closer spacing would drop flights created on top of others
    plan = compose(cfg_of([stream(rate_per_h=72)], duration_min=1000))
    names = [f.callsign for f in plan.flights]
    assert len(names) == 1200 and len(set(names)) == 1200
    assert all(re.fullmatch(r"[A-Z0-9]+", n) for n in names)
    assert any(len(n) > len(names[0]) for n in names)


def test_two_blocks_with_similar_ids_get_distinct_prefixes():
    plan = compose(cfg_of([stream("cross_a"), stream("cross_b", through=[0, 20])]))
    by_block = {}
    for f in plan.flights:
        by_block.setdefault(f.block_id, set()).add(f.callsign.rstrip("0123456789")[:3])
    assert by_block["cross_a"].isdisjoint(by_block["cross_b"])
    assert len({f.callsign for f in plan.flights}) == len(plan.flights)


def test_flights_sorted_by_entry_time():
    plan = compose(cfg_of([stream("a"), stream("b", through=[0, 20], spacing="poisson")]))
    ts = [f.t_entry for f in plan.flights]
    assert ts == sorted(ts)


def test_stream_emits_no_hotspot_by_default_and_density_label_on_request():
    assert compose(cfg_of([stream()])).hotspots == []
    plan = compose(cfg_of([stream(label_density=True)]))
    assert len(plan.hotspots) == 1
    h = plan.hotspots[0]
    assert h.drivers == ["density"] and h.block_id == "s"
    assert (h.fl_min, h.fl_max) == (340, 360)
    assert h.callsigns == [f.callsign for f in plan.flights]
    assert h.polygon.within(plan.airspace.polygon.buffer(1e-9))
    # 5 NM corridor along a 200 NM crossing: about 200 x 10 NM (half-width 5)
    nm2 = h.polygon.area * 60 * 60 * 0.6428
    assert nm2 == pytest.approx(2000, rel=0.1)
    assert 0 <= h.t_start < h.t_end <= plan.duration_s
    # while its traffic is inside the airspace: from t = 0 (warm start) to the end of the run (the last
    # aircraft passes the centre at 6900 s and leaves the airspace after the run ends)
    assert (h.t_start, h.t_end) == (0.0, 7200.0)


def test_zero_rate_gives_empty_plan():
    plan = compose(cfg_of([stream(rate_per_h=0, label_density=True)]))
    assert plan.flights == [] and plan.hotspots == []


def test_stream_fl_outside_band_raises():
    with pytest.raises(ConfigError, match=r"^s\.fl: "):
        compose(cfg_of([stream(fl=200)]))


def test_stream_through_outside_airspace_raises():
    with pytest.raises(ConfigError, match=r"^s\.through: "):
        compose(cfg_of([stream(through=[500, 0])]))


def test_plan_carries_options_and_metadata():
    plan = compose(cfg_of([stream()], seed=3, duration_min=60))
    assert plan.seed == 3 and plan.duration_s == 3600 and plan.name == "t"
    assert plan.options.resolution is False


# --- no aircraft created on top of another ---------------------------------------------------------------

def creation_conflicts(plan):
    """Pairs (earlier, later) where `later` is created within 5 NM and less than 1000 ft of `earlier`, which is
    created at that instant, or was created before and has not left the airspace: a brute-force check with
    the planning estimate."""
    from csgen import geo
    from csgen.timing import position_at

    from csgen.compose import left_airspace_time

    found = []
    for k, late in enumerate(plan.flights):
        p = position_at(late, late.t_entry, plan.options.wind)
        for early in plan.flights[:k]:
            q = position_at(early, late.t_entry, plan.options.wind)
            if q is None:
                continue
            # an earlier flight that has left the airspace for good no longer counts as airborne
            if early.t_entry < late.t_entry and \
                    left_airspace_time(early, plan.airspace, plan.options.wind) < late.t_entry:
                continue
            if geo.distance_nm(p[0], p[1], q[0], q[1]) < 5.0 and abs(p[2] - q[2]) < 10:
                found.append((early.callsign, late.callsign))
    return found


def crossing_cfg(**kw):
    # a crossing whose first pair meets at t = 60 s, and a lone aircraft on one of its arms where the warm
    # start creates that arm's first aircraft at t = 0 (7.5 NM before the point)
    blocks = [stream("lone", through=[-7.5, 0], rate_per_h=0.5),
              {"type": "crossing", "id": "x", "at": [0, 0], "rate_per_h": 12, "t_start_min": 1}]
    return cfg_of(blocks, **kw)


def test_aircraft_created_on_top_of_another_is_dropped_with_a_note():
    plan = compose(crossing_cfg())
    assert creation_conflicts(plan) == []
    assert plan.warnings == []
    assert len(plan.notes) == 1 and "1 flight" in plan.notes[0] and "5 NM" in plan.notes[0]
    h = next(h for h in plan.hotspots if h.id == "x")
    assert h.params["n_dropped_at_creation"] == 1
    assert set(h.callsigns) == {f.callsign for f in plan.flights if f.block_id == "x"} and len(h.callsigns) == 47


def test_dropped_flight_is_the_later_one_in_plan_order():
    from csgen.compose import drop_creation_conflicts
    from csgen.model import Flight, RoutePoint

    def flight(cs, t, lon0, fl=350):
        return Flight(cs, "A320", t, [RoutePoint(50.0, lon0, fl=fl, mach=0.78), RoutePoint(50.0, lon0 + 3.0)], "s")

    from csgen.timing import position_at

    a1 = flight("A1", 0.0, 4.0)
    _, lon_600, _ = position_at(a1, 600.0)
    flights = [a1, flight("B1", 0.0, 4.0),  # same point, same instant: B1 goes
               flight("C1", 0.0, 4.0, fl=360),  # 1000 ft above: kept
               flight("D1", 600.0, 4.0),  # where A1 was 10 min earlier: kept
               flight("E1", 600.0, lon_600 + 0.05)]  # 2 NM ahead of A1 at 600 s: goes
    kept, dropped = drop_creation_conflicts(flights, None)
    assert [f.callsign for f in kept] == ["A1", "C1", "D1"]
    assert [f.callsign for f in dropped] == ["B1", "E1"]


def test_creation_conflicts_do_not_depend_on_resolution():
    on, off = compose(crossing_cfg(options={"resolution": True})), compose(crossing_cfg())
    assert sig(on) == sig(off)


def test_aircraft_stacked_1000ft_apart_are_kept():
    blocks = [stream("a", fl=350, rate_per_h=12), stream("b", fl=360, rate_per_h=12)]
    plan = compose(cfg_of(blocks, duration_min=30))
    assert plan.notes == []
    assert len(plan.flights) == 2 * len([f for f in plan.flights if f.block_id == "a"])


@pytest.mark.parametrize("name", list_presets())
def test_no_preset_creates_an_aircraft_on_top_of_another(name):
    cfg = load_preset(name)
    for c in [cfg] if cfg.variants is None else [variant_config(cfg, k) for k in cfg.variants]:
        assert creation_conflicts(compose(c)) == []

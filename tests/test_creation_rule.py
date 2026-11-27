"""The creation rule (no aircraft is created on top of another) and the blocks built so that it has nothing
to drop (final review C2)."""

import numpy as np
import pytest

from csgen import compose as compose_module
from csgen import geo, timing
from csgen.compose import (
    CREATION_SEP_NM, compose, drop_creation_conflicts, left_airspace_time,
)
from csgen.config import load_config, load_preset, with_overrides
from csgen.model import Airspace, Flight, RoutePoint

CENTER = (50.0, 5.0)
AIRSPACE = Airspace.rectangle(CENTER, 200, 200, 245, 410)
INTENSITIES = [round(0.1 * k, 1) for k in range(11)]


def _point(x, y, **kw):
    lat, lon = geo.to_latlon(CENTER, x, y)
    return RoutePoint(lat, lon, **kw)


def _eastbound(callsign, t_entry, y=0.0, x0=-120.0, x1=120.0, fl=350):
    return Flight(callsign, "A320", t_entry, [_point(x0, y, fl=fl, mach=0.78), _point(x1, y)], "east")


def _westbound(callsign, t_entry, y=0.0, x0=120.0, x1=-120.0, fl=350):
    return Flight(callsign, "A320", t_entry, [_point(x0, y, fl=fl, mach=0.78), _point(x1, y)], "west")


def _cfg(block, duration_min=120, intensity=None):
    data = {"name": "t", "duration_min": duration_min, "airspace": {}, "options": {}, "blocks": [block]}
    if intensity is not None:
        data["intensity"] = intensity
        block["main"] = True
    return load_config(data)


def n_dropped(plan) -> int:
    return sum(int(n.split(" ")[0]) for n in plan.notes if "not created" in n)


# --- the rule ---------------------------------------------------------------------------------------------

def test_left_airspace_time_is_the_last_boundary_crossing():
    f = _eastbound("E1", 100.0)
    times = timing.leg_times(f)
    left = left_airspace_time(f, AIRSPACE, None)
    assert times[0] < left < times[-1]
    lat, lon, _ = timing.position_at(f, left)
    assert geo.to_local(CENTER, lat, lon)[0] == pytest.approx(100.0, abs=0.5)  # the east boundary


def test_left_airspace_time_of_a_route_ending_inside_is_its_end():
    f = Flight("D1", "A320", 0.0, [_point(-50, 0, fl=350, mach=0.78), _point(50, 0)], "d")
    assert left_airspace_time(f, AIRSPACE, None) == pytest.approx(timing.t_end(f))


def test_left_airspace_time_of_a_flight_already_in_its_run_out_is_its_creation():
    f = Flight("R1", "A320", 0.0, [_point(105, 0, fl=350, mach=0.78), _point(120, 0)], "r")
    assert left_airspace_time(f, AIRSPACE, None) == 0.0


def test_an_aircraft_that_left_the_airspace_does_not_block_a_creation():
    east = _eastbound("E1", 0.0)
    at_end = timing.t_end(east) - 5.0  # the eastbound is then a few NM from its route end, beyond the boundary
    west = _westbound("W1", at_end)  # created there, head-on
    kept, dropped = drop_creation_conflicts([east, west], None, AIRSPACE)
    assert [f.callsign for f in kept] == ["E1", "W1"] and dropped == []
    kept, dropped = drop_creation_conflicts([east, west], None)  # without an airspace: airborne to its end
    assert [f.callsign for f in dropped] == ["W1"]


def test_an_aircraft_still_inside_the_airspace_blocks_a_creation():
    east = _eastbound("E1", 0.0)
    lat, lon, _ = timing.position_at(east, 600.0)
    here = Flight("X1", "A320", 600.0, [RoutePoint(lat, lon, fl=350, mach=0.78), _point(0, 120)], "x")
    kept, dropped = drop_creation_conflicts([east, here], None, AIRSPACE)
    assert [f.callsign for f in dropped] == ["X1"]


def test_aircraft_created_at_one_instant_on_one_spot_are_dropped_even_outside_the_airspace():
    a, b = _eastbound("A1", 50.0), _eastbound("B1", 50.0)  # both created 20 NM outside the boundary
    kept, dropped = drop_creation_conflicts([a, b], None, AIRSPACE)
    assert [f.callsign for f in kept] == ["A1"] and [f.callsign for f in dropped] == ["B1"]


def test_levels_1000_ft_apart_do_not_conflict():
    a, b = _eastbound("A1", 50.0, fl=350), _eastbound("B1", 50.0, fl=360)
    assert drop_creation_conflicts([a, b], None, AIRSPACE)[1] == []


def test_chunked_processing_gives_the_same_result(monkeypatch):
    cfg = with_overrides(load_preset("disordered"), intensity=1.0, seed=3)
    monkeypatch.setattr(compose_module, "drop_creation_conflicts", lambda fl, w, a=None: (fl, []))
    flights = compose(cfg).flights
    monkeypatch.undo()
    whole = drop_creation_conflicts(flights, None, AIRSPACE)
    monkeypatch.setattr(compose_module, "_CREATION_ROWS", 500)  # a few creation instants per chunk
    chunked = drop_creation_conflicts(flights, None, AIRSPACE)
    assert [f.callsign for f in chunked[1]] == [f.callsign for f in whole[1]] and len(whole[1]) > 0
    assert [f.callsign for f in chunked[0]] == [f.callsign for f in whole[0]]


def _stacked_streams(n_streams, rate=6):
    blocks = [dict(type="stream", id=f"s{k}", through=[0, 0], track=90, fl=350, rate_per_h=rate)
              for k in range(n_streams)]
    return load_config({"name": "t", "duration_min": 120, "airspace": {}, "options": {}, "blocks": blocks})


def test_a_block_losing_more_than_5_percent_of_its_flights_is_a_warning():
    plan = compose(_stacked_streams(2))  # the second stream is created on top of the first, every time
    assert n_dropped(plan) == 12 and {f.block_id for f in plan.flights} == {"s0"}
    assert [w for w in plan.warnings if "not created" in w] == [
        "s1: 12 of its 12 flights were not created (each would have appeared within 5 NM and 1000 ft of another "
        "aircraft), so the block has less traffic than configured"]


def test_a_block_losing_a_few_flights_is_a_note_only():
    plan = compose(with_overrides(load_preset("disordered"), intensity=1.0, seed=3))
    assert 0 < n_dropped(plan) <= 0.05 * (len(plan.flights) + n_dropped(plan))
    assert not any("not created" in w for w in plan.warnings)


def test_the_note_names_at_most_ten_callsigns():
    note = next(n for n in compose(_stacked_streams(2)).notes if "not created" in n)
    assert note.startswith("12 flight(s) not created:") and note.endswith("… and 2 more")
    assert note.split(": ")[-1].count(",") == 9
    short = next(n for n in compose(_stacked_streams(2, rate=2)).notes if "not created" in n)
    assert short.startswith("4 flight(s) not created:") and "more" not in short


# --- blocks built so that nothing is dropped -----------------------------------------------------------------

def _creation_clearance_nm(plan, other_of) -> float:
    """Smallest distance, over the plan's flights, between a flight at its creation and any flight of
    `other_of(flight)` airborne then (at any level)."""
    best = np.inf
    for f in plan.flights:
        p = f.route[0]
        for g in other_of(f):
            if g is f or g.t_entry > f.t_entry:
                continue
            q = timing.position_at(g, f.t_entry)
            if q is not None:
                best = min(best, geo.distance_nm(p.lat, p.lon, q[0], q[1]))
    return best


@pytest.mark.parametrize("intensity", INTENSITIES)
def test_opposite_directions_are_never_created_in_each_others_protected_zone(intensity, monkeypatch):
    block = dict(type="opposite", id="opp", through=[0, 0], track=90)
    plan = compose(_cfg(dict(block), intensity=intensity))
    rate = 4 + 26 * intensity
    assert n_dropped(plan) == 0 and len(plan.flights) >= 2 * round(2 * rate) - 1
    eastbound = {f.callsign for f in plan.flights if f.route[0].lon < f.route[-1].lon}
    others = lambda f: [g for g in plan.flights if (g.callsign in eastbound) != (f.callsign in eastbound)]  # noqa: E731
    # even an opposite aircraft already beyond the boundary, at its route end, is clear of every creation
    assert _creation_clearance_nm(plan, others) > CREATION_SEP_NM
    # and the de-phasing is not the only protection: the old rule (airborne to the route end) drops nothing
    # either, nor does the new rule without the de-phasing drop more than the pair created at t = 0
    monkeypatch.setattr(compose_module, "drop_creation_conflicts",
                        lambda fl, w, a=None: drop_creation_conflicts(fl, w, None))
    assert n_dropped(compose(_cfg(dict(block), intensity=intensity))) == 0


@pytest.mark.parametrize("intensity", INTENSITIES)
def test_opposite_flows_without_de_phasing_lose_only_the_pair_created_at_t0(intensity, monkeypatch):
    from csgen.blocks import opposite

    monkeypatch.setattr(opposite, "direction_phases", lambda routes, ctx, rate: (0.0, 0.0))
    plan = compose(_cfg(dict(type="opposite", id="opp", through=[0, 0], track=90), intensity=intensity))
    assert n_dropped(plan) == 1  # the two first aircraft, both at the through point at t = 0


@pytest.mark.parametrize("track, through", [(60, [10, -20]), (0, [-40, 0]), (135, [0, 0])])
@pytest.mark.parametrize("rate", [5, 13, 22, 30])
def test_opposite_block_drops_nothing_on_other_lines(track, through, rate):
    plan = compose(_cfg(dict(type="opposite", id="opp", through=through, track=track, rate_per_h=rate)))
    assert n_dropped(plan) == 0 and plan.warnings == []


def test_opposite_block_with_wind_drops_nothing():
    cfg = load_config({
        "name": "t", "airspace": {}, "options": {"wind": {"direction_deg": 270, "speed_kt": 80}},
        "blocks": [dict(type="opposite", id="opp", through=[0, 0], track=90, rate_per_h=17)],
    })
    plan = compose(cfg)
    assert n_dropped(plan) == 0


@pytest.mark.parametrize("intensity", INTENSITIES)
def test_overtake_creates_no_aircraft_on_top_of_another(intensity):
    plan = compose(_cfg(dict(type="overtake", id="ovt", through=[0, 0], track=90), intensity=intensity))
    assert n_dropped(plan) == 0
    assert len(plan.flights) == 24 + round(2 * (2 + 18 * intensity))
    fast = [f for f in plan.flights if f.route[0].mach == pytest.approx(0.84)]
    slow = [f for f in plan.flights if f.route[0].mach == pytest.approx(0.70)]
    assert _creation_clearance_nm(plan, lambda f: slow if f in fast else fast) > CREATION_SEP_NM


@pytest.mark.parametrize("angle", [20, 30, 60, 90, 150])
def test_crossing_first_pair_is_created_apart(angle):
    plan = compose(_cfg(dict(type="crossing", id="x", at=[0, 0], track=90, angle=angle, rate_per_h=10)))
    assert n_dropped(plan) == 0 and len(plan.flights) == 40
    a, b = (next(f for f in plan.flights if f.callsign == cs) for cs in ("X001", "X021"))
    assert a.t_entry == b.t_entry == 0.0
    apart = geo.distance_nm(a.route[0].lat, a.route[0].lon, b.route[0].lat, b.route[0].lon)
    assert apart == pytest.approx(1.3 * CREATION_SEP_NM, abs=0.3)


def test_crossing_window_starting_later_keeps_its_exact_times():
    block = dict(type="crossing", id="x", at=[0, 0], rate_per_h=6, t_start_min=10)
    h = next(h for h in compose(_cfg(block)).hotspots if h.id == "x")
    assert h.t_start == pytest.approx(600.0 - 120.0)  # first reference time 600 s, minus the time margin


def test_crossing_at_levels_1000_ft_apart_is_not_shifted():
    block = dict(type="crossing", id="x", at=[0, 0], rate_per_h=6, fl=350, fl_b=360)
    plan = compose(_cfg(block))
    assert n_dropped(plan) == 0
    assert next(h for h in plan.hotspots if h.id == "x").t_start == 0.0
    first = next(f for f in plan.flights if f.callsign == "X001")
    assert geo.to_local(CENTER, first.route[0].lat, first.route[0].lon) == pytest.approx((0.0, 0.0), abs=0.2)


@pytest.mark.parametrize("mover_track", [0, 45, 90])
def test_vertical_first_mover_and_cruiser_are_not_created_on_one_spot(mover_track):
    block = dict(type="vertical", id="v", at=[0, 0], cruise_track=90, mover_track=mover_track, from_fl=290,
                 to_fl=390, mover_rate_per_h=12)
    plan = compose(_cfg(block))
    assert n_dropped(plan) == 0 and len(plan.flights) == 48

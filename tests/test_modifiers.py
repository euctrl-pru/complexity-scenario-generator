import math

import numpy as np
import pytest
from shapely.geometry import Point

from csgen import geo
from csgen.app_view import config_yaml
from csgen.compose import compose
from csgen.config import ConfigError, load_config
from csgen.timing import route_times

CENTER = (50.0, 5.0)


def cfg_of(blocks, seed=0, duration_min=120, airspace=None):
    return load_config({"name": "t", "seed": seed, "duration_min": duration_min, "airspace": airspace or {},
                        "options": {}, "blocks": blocks})


def stream(mods=(), **kw):
    b = {"type": "stream", "id": "s", "through": [0, 0], "track": 90, "fl": 350, "rate_per_h": 20,
         "modifiers": list(mods)}
    b.update(kw)
    return b


def crossing(mods=(), **kw):
    b = {"type": "crossing", "id": "x", "at": [0, 0], "rate_per_h": 12, "modifiers": list(mods)}
    b.update(kw)
    return b


def plan_of(*blocks, **kw):
    return compose(cfg_of(list(blocks), **kw))


def xy(p):
    return geo.to_local(CENTER, p.lat, p.lon)


def hotspot(plan, hid):
    return next(h for h in plan.hotspots if h.id == hid)


# --- config ---------------------------------------------------------------------------------------------

def test_modifiers_are_typed_and_round_trip_through_yaml():
    cfg = cfg_of([stream([{"type": "turn", "at": [20, 0]}, {"type": "fleet_mix", "share": 0.3}])])
    turn, mix = cfg.blocks[0].modifiers
    assert (turn.type, turn.at, turn.angle) == ("turn", (20, 0), None)
    assert (mix.share, mix.types) == (0.3, {"AT76": 0.5, "B77W": 0.5})
    again = load_config(config_yaml(cfg))
    assert again.model_dump() == cfg.model_dump()


@pytest.mark.parametrize("mods, message", [
    ([{"type": "warp"}], r"^s\.modifiers\[0\]\.type: unknown modifier type 'warp'"),
    ([{"type": "bunching"}, {"type": "wrong_level", "share": 2}], r"^s\.modifiers\[1\]\.share: "),
    ([{"type": "fleet_mix", "types": {"C172": 1}}], r"^s\.modifiers\[0\]\.types: unknown type 'C172'"),
    ([{"type": "turn", "at": [20, 0], "angle": 120}], r"^s\.modifiers\[0\]\.angle: "),
    ([{"type": "nonconformance", "colour": 1}], r"^s\.modifiers\[0\]\.colour: "),
])
def test_modifier_field_errors_name_the_block_and_position(mods, message):
    with pytest.raises(ConfigError, match=message):
        cfg_of([stream(mods)])


@pytest.mark.parametrize("block, message", [
    (stream([{"type": "turn", "at": [20, 5]}]), r"^s\.modifiers\[0\]\.at: .*on the stream's line"),
    (stream([{"type": "turn", "at": [-20, 0]}]), r"^s\.modifiers\[0\]\.at: .*after its through point"),
    (stream([{"type": "turn", "at": [150, 0]}]), r"^s\.modifiers\[0\]\.at: .*outside the airspace"),
    (crossing([{"type": "turn", "at": [0, 0]}]), r"^x\.modifiers\[0\]\.type: turn applies to stream blocks"),
    ({"type": "disorder", "id": "d", "modifiers": [{"type": "bunching"}]}, r"^d\.modifiers\[0\]\.type: bunching"),
    (stream([{"type": "bunching"}, {"type": "bunching"}]), r"^s\.modifiers\[1\]\.type: .*already has"),
])
def test_modifier_checks_against_the_block_and_airspace(block, message):
    with pytest.raises(ConfigError, match=message):
        compose(cfg_of([block]))


# --- shared rules ---------------------------------------------------------------------------------------

ALL = [
    {"type": "fleet_mix"}, {"type": "wrong_level"}, {"type": "bunching"}, {"type": "turn", "at": [20, 0]},
    {"type": "nonconformance"},
]


@pytest.mark.parametrize("mod", ALL, ids=lambda m: m["type"])
def test_intensity_zero_leaves_the_flights_and_labels_unchanged(mod):
    base = plan_of(stream(label_density=True))
    zero = plan_of(stream([{**mod, "intensity": 0.0}], label_density=True))
    assert zero.flights == base.flights
    assert [h.id for h in zero.hotspots] == ["s:density"]
    assert zero.hotspots[0].drivers == ["density"]


@pytest.mark.parametrize("mod", ALL, ids=lambda m: m["type"])
def test_bare_stream_gets_a_hotspot_named_after_block_and_modifier(mod):
    plan = plan_of(stream([{**mod, "intensity": 1.0}]))
    (h,) = plan.hotspots
    assert h.id == f"s.{mod['type']}" and h.block_id == "s" and h.drivers == [mod["type"]]
    assert h.intensity == 1.0
    assert plan.airspace.polygon.buffer(1e-9).contains(h.polygon)
    assert h.callsigns and set(h.callsigns) <= {f.callsign for f in plan.flights}
    levels = [p.fl for f in plan.flights if f.callsign in h.callsigns for p in f.route if p.fl is not None]
    assert (h.fl_min, h.fl_max) == (min(levels) - 10, max(levels) + 10)


@pytest.mark.parametrize("mod", ALL, ids=lambda m: m["type"])
def test_driver_is_appended_to_the_blocks_hotspot(mod):
    plan = plan_of(stream([{**mod, "intensity": 1.0}], label_density=True))
    density = hotspot(plan, "s:density")
    assert density.drivers == ["density", mod["type"]]
    assert density.params["modifiers"][0]["type"] == mod["type"]
    assert hotspot(plan, f"s.{mod['type']}").drivers == [mod["type"]]


@pytest.mark.parametrize("mod", ALL, ids=lambda m: m["type"])
def test_same_config_and_seed_give_the_same_plan(mod):
    def snapshot(plan):
        return plan.flights, [(h.id, h.drivers, h.polygon.wkt, h.fl_min, h.fl_max, h.t_start, h.t_end,
                               h.callsigns) for h in plan.hotspots]

    blocks = [stream([{**mod, "intensity": 0.8}], spacing="poisson"), stream(id="t", through=[0, 60],
                                                                            spacing="poisson")]
    assert snapshot(plan_of(*blocks, seed=3)) == snapshot(plan_of(*blocks, seed=3))


def test_corridor_hotspot_covers_the_route_inside_the_airspace_while_the_flights_fly():
    plan = plan_of(stream([{"type": "bunching", "intensity": 1.0}]))
    (h,) = plan.hotspots
    for x in (-95, -50, 0, 50, 95):
        for y, inside in ((4, True), (-4, True), (6, False)):
            lat, lon = geo.to_latlon(CENTER, x, y)
            assert h.polygon.contains(Point(lon, lat)) is inside
    assert h.t_start == 0.0 and h.t_end == plan.duration_s


def test_crossing_with_fleet_mix_labels_both_arms_end_to_end():
    plan = plan_of(crossing([{"type": "fleet_mix", "intensity": 1.0}]))
    assert hotspot(plan, "x").drivers == ["crossing", "fleet_mix"]
    corridor = hotspot(plan, "x.fleet_mix")
    for px, py in ((-90, 0), (90, 0), (0, -90), (0, 90)):  # far from the 15 NM crossing disc
        lat, lon = geo.to_latlon(CENTER, px, py)
        assert corridor.polygon.contains(Point(lon, lat))
    assert set(corridor.callsigns) == {f.callsign for f in plan.flights}


# --- fleet_mix -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("intensity, share", [(1.0, 0.6), (0.5, 0.3)])
def test_fleet_mix_replaces_the_lerped_share(intensity, share):
    plan = plan_of(stream([{"type": "fleet_mix", "intensity": intensity, "types": {"B77W": 1}}]))
    n = len(plan.flights)
    assert sum(f.typecode == "B77W" for f in plan.flights) == round(share * n)


def test_fleet_mix_at76_flies_220_kt_cas_at_fl250():
    plan = plan_of(stream([{"type": "fleet_mix", "share": 1.0, "types": {"AT76": 1}}]))
    assert {f.typecode for f in plan.flights} == {"AT76"}
    for f in plan.flights:
        assert (f.route[0].cas_kt, f.route[0].mach) == (220, None)
        assert {p.fl for p in f.route} == {250}  # moved down from FL350, inside the FL245-FL410 band
    assert (plan.hotspots[0].fl_min, plan.hotspots[0].fl_max) == (240, 260)


def test_fleet_mix_at76_keeps_the_type_when_fl250_is_outside_the_band():
    plan = plan_of(stream([{"type": "fleet_mix", "share": 1.0, "types": {"AT76": 1}}]),
                   airspace={"fl_min": 300})
    assert {f.typecode for f in plan.flights} == {"A320"}
    assert plan.hotspots == []


def test_fleet_mix_jets_fly_cas_below_their_crossover_and_mach_above():
    low = plan_of(stream([{"type": "fleet_mix", "share": 1.0, "types": {"B77W": 1}}], fl=250))
    high = plan_of(stream([{"type": "fleet_mix", "share": 1.0, "types": {"B77W": 1}}], fl=350))
    assert {(f.route[0].mach, f.route[0].cas_kt) for f in low.flights} == {(None, 320)}
    assert {(f.route[0].mach, f.route[0].cas_kt) for f in high.flights} == {(0.84, None)}


# --- wrong_level -----------------------------------------------------------------------------------------

def test_wrong_level_shifts_the_lerped_share_by_the_offset():
    base = plan_of(stream())
    plan = plan_of(stream([{"type": "wrong_level", "intensity": 1.0}]))
    shifted = [f for f in plan.flights if f.route[0].fl == 360]
    assert len(shifted) == round(0.5 * len(base.flights))
    assert {p.fl for f in plan.flights for p in f.route} == {350, 360}
    (h,) = plan.hotspots
    assert set(h.callsigns) == {f.callsign for f in shifted} and (h.fl_min, h.fl_max) == (350, 370)


@pytest.mark.parametrize("fl, offset", [(400, 30), (260, -30)])
def test_wrong_level_never_leaves_the_airspace_band(fl, offset):
    plan = plan_of(stream([{"type": "wrong_level", "share": 1.0, "offset_fl": offset}], fl=fl))
    levels = {p.fl for f in plan.flights for p in f.route}
    assert levels == {410 if offset > 0 else 245}


# --- bunching --------------------------------------------------------------------------------------------

def test_bunching_bursts_of_the_lerped_size_at_the_same_rate():
    base = plan_of(stream())
    plan = plan_of(stream([{"type": "bunching", "intensity": 1.0}]))
    assert len(plan.flights) == len(base.flights)
    t = np.array(sorted(route_times(f.route, None, f.t_entry)[-2] for f in plan.flights))  # at the exit edge
    gaps = np.diff(t)
    assert gaps.min() == pytest.approx(60, abs=1)
    runs = np.split(t, np.where(gaps > 61)[0] + 1)
    assert max(len(r) for r in runs) == 8  # round(lerp(1, 8, 1))
    assert plan.hotspots[0].params["burst"] == 8


def test_bunching_applies_to_every_stream_of_a_block():
    plan = plan_of(crossing([{"type": "bunching", "burst": 4}]))
    assert hotspot(plan, "x").params["modifiers"] == [{"type": "bunching", "burst": 4}]
    base = plan_of(crossing())
    assert [f.t_entry for f in plan.flights] != [f.t_entry for f in base.flights]


# --- turn ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("intensity, angle", [(1.0, 90.0), (0.5, 45.0)])
def test_turn_changes_the_bearing_by_the_angle_at_the_turn_point(intensity, angle):
    plan = plan_of(stream([{"type": "turn", "at": [20, 0], "intensity": intensity}]))
    turned = [f for f in plan.flights if f.t_entry > 0]
    assert turned
    for f in turned:
        i = next(i for i, p in enumerate(f.route) if np.allclose(xy(p), (20, 0), atol=1e-6))
        a, b, c = f.route[i - 1], f.route[i], f.route[i + 1]
        b_in = (geo.bearing_deg(b.lat, b.lon, a.lat, a.lon) + 180) % 360
        b_out = geo.bearing_deg(b.lat, b.lon, c.lat, c.lon)
        assert (b_out - b_in + 180) % 360 - 180 == pytest.approx(angle, abs=1)
        assert max(abs(c) for c in xy(f.route[-1])) > 110  # ends outside the airspace (20 NM beyond)


def test_turn_hotspot_is_a_10nm_disc_at_the_turn_point_while_flights_pass():
    plan = plan_of(stream([{"type": "turn", "at": [20, 0], "intensity": 1.0}]))
    (h,) = plan.hotspots
    lat, lon = geo.to_latlon(CENTER, 20, 0)
    assert h.polygon.contains(Point(lon, lat))
    edge = h.polygon.exterior.coords[0]
    assert geo.distance_nm(lat, lon, edge[1], edge[0]) == pytest.approx(10, rel=0.01)
    passes = []
    for f in plan.flights:
        if f.callsign in h.callsigns:
            i = next(i for i, p in enumerate(f.route) if np.allclose(xy(p), (20, 0), atol=1e-6))
            passes.append(route_times(f.route, None, f.t_entry)[i])
    assert h.t_start == pytest.approx(max(0, min(passes) - 120))
    assert h.t_end == pytest.approx(min(plan.duration_s, max(passes) + 120))


def test_turn_at_the_through_point_keeps_the_flights_timed_there():
    plan = plan_of(stream([{"type": "turn", "at": [0, 0], "angle": 60}]))
    f = next(f for f in plan.flights if f.t_entry > 0)
    assert len(f.route) == 3 and np.allclose(xy(f.route[1]), (0, 0), atol=1e-6)


def test_turned_density_label_follows_the_turned_route():
    plan = plan_of(stream([{"type": "turn", "at": [20, 0], "angle": 90}], label_density=True))
    density = hotspot(plan, "s:density")
    lat, lon = geo.to_latlon(CENTER, 20, -60)
    assert density.polygon.contains(Point(lon, lat))


# --- nonconformance --------------------------------------------------------------------------------------

def test_nonconformance_moves_interior_points_and_keeps_the_planned_route():
    base = plan_of(stream(rate_per_h=60))
    plan = plan_of(stream([{"type": "nonconformance", "intensity": 1.0}], rate_per_h=60))
    by_cs = {f.callsign: f for f in base.flights}
    lateral, shifts = [], []
    for f in plan.flights:
        orig = by_cs[f.callsign]
        assert f.planned_route == orig.route
        assert (f.route[0], f.route[-1]) == (orig.route[0], orig.route[-1])
        for p, q in zip(f.route[1:-1], orig.route[1:-1]):
            (x1, y1), (x0, y0) = xy(p), xy(q)
            assert x1 == pytest.approx(x0, abs=0.05)  # moved across the eastbound track only
            lateral.append(y1 - y0)
        if orig.t_entry > 0 and f.t_entry > 0:
            shifts.append(f.t_entry - orig.t_entry)
        if orig.t_entry == 0:
            assert f.t_entry == 0  # warm-started flights keep their time
    assert np.std(lateral) == pytest.approx(5, rel=0.25)
    assert np.std(shifts) == pytest.approx(120, rel=0.25)


def test_nonconformance_label_covers_the_deviated_routes():
    plan = plan_of(stream([{"type": "nonconformance", "lateral_sigma_nm": 8, "time_sigma_s": 0}]))
    (h,) = plan.hotspots
    for f in plan.flights:
        for p in f.route[1:-1]:
            assert h.polygon.contains(Point(p.lon, p.lat))


def test_grid_measures_deviation_from_the_planned_route():
    from csgen.grid import _route_deviation, Grid
    import pandas as pd

    plan = plan_of(stream([{"type": "nonconformance", "lateral_sigma_nm": 5, "time_sigma_s": 0}], rate_per_h=4))
    f = next(f for f in plan.flights if len(f.route) == 3)
    grid = Grid(plan.airspace, plan.duration_s, plan.options.start_time)
    p = f.route[1]  # the moved through point
    traj = pd.DataFrame({"callsign": [f.callsign]})
    x, y = geo.to_local(CENTER, p.lat, p.lon)
    dev = _route_deviation(traj, np.array([x]), np.array([y]), grid, [f])
    assert dev[0] == pytest.approx(abs(y), abs=0.05) and dev[0] > 0
    assert math.isfinite(dev[0])

import numpy as np
import pandas as pd

from csgen.metrics import INTERACTION_COLUMNS, interactions, phase

T0 = pd.Timestamp("2026-01-01", tz="UTC")
NM_DEG = 1 / 60.0


def ac(cs, t_s, east_nm=0.0, alt=35000.0, gs=440.0, trk=90.0, vr=0.0):
    return {"timestamp": T0 + pd.Timedelta(seconds=t_s), "callsign": cs,
            "latitude": 50.0, "longitude": 4.0 + east_nm * NM_DEG / np.cos(np.radians(50.0)),
            "altitude": alt, "groundspeed": gs, "track": trk, "vertical_rate": vr}


def pair(a=None, b=None, times=(0, 30, 60), sep=10.0):
    a, b = a or {}, b or {}
    rows = []
    for t in times:
        rows.append(ac("AAA", t, 0.0, **a))
        rows.append(ac("BBB", t, sep, **b))
    return pd.DataFrame(rows)


def flags(df):
    r = df.iloc[0]
    return bool(r.horizontal), bool(r.vertical), bool(r.speed)


def test_pair_within_box_is_reported_once_per_step():
    out = interactions(pair())
    assert len(out) == 3
    assert list(out.columns) == INTERACTION_COLUMNS
    assert abs(out["h_sep_nm"].iloc[0] - 10.0) < 0.1


def test_step_subsamples_timestamps():
    df = pair(times=range(0, 65, 5))
    assert len(interactions(df, step_s=30)) == 3
    assert len(interactions(df, step_s=5)) == 13


def test_pair_outside_horizontal_or_vertical_box_ignored():
    assert len(interactions(pair(sep=25.0))) == 0
    assert len(interactions(pair(b={"alt": 39000.0}))) == 0


def test_classification():
    assert flags(interactions(pair(a={"trk": 90}, b={"trk": 180}))) == (True, False, False)
    assert flags(interactions(pair(b={"vr": 1500}))) == (False, True, False)
    assert flags(interactions(pair(a={"gs": 440}, b={"gs": 480}))) == (False, False, True)
    out = interactions(pair(a={"gs": 440}, b={"gs": 460}))
    assert len(out) == 3 and flags(out) == (False, False, False)


def test_track_difference_wraps():
    out = interactions(pair(a={"trk": 350}, b={"trk": 10}))
    assert out["track_diff"].iloc[0] == 20 and not out["horizontal"].iloc[0]
    out = interactions(pair(a={"trk": 350}, b={"trk": 15}))
    assert out["track_diff"].iloc[0] == 25 and out["horizontal"].iloc[0]


def test_closure_sign():
    # A is west of B (B is 10 NM east)
    closing = interactions(pair(a={"trk": 90}, b={"trk": 270}))
    assert closing["closure_kt"].iloc[0] > 0
    diverging = interactions(pair(a={"trk": 270}, b={"trk": 90}))
    assert diverging["closure_kt"].iloc[0] < 0
    assert abs(closing["closure_kt"].iloc[0] - 880) < 1


def test_conflict_flags_joined():
    conf = pd.DataFrame({"timestamp": [T0 + pd.Timedelta(seconds=30)],
                         "callsign_a": ["AAA"], "callsign_b": ["BBB"], "kind": ["los"]})
    out = interactions(pair(), conf)
    assert out["los"].tolist() == [False, True, False]
    assert not out["conflict"].any()
    for c in (None, conf.iloc[0:0]):
        o = interactions(pair(), c)
        assert not o["los"].any() and not o["conflict"].any()


def test_pair_order_is_canonical():
    df = pair().replace({"AAA": "ZZZ"})
    out = interactions(df)
    assert (out["callsign_a"] < out["callsign_b"]).all()
    assert out["callsign_a"].iloc[0] == "BBB"


def test_rows_are_sorted_by_time_and_callsigns():
    # scipy's query_pairs returns pairs in an order that depends on the process's hash seed; the table must not
    rng = np.random.default_rng(0)
    rows = [ac(f"A{k:03d}", t, east_nm=e, alt=35000.0 + 1000.0 * (k % 3))
            for t in (0, 30) for k, e in enumerate(rng.uniform(0, 60, 40))]
    out = interactions(pd.DataFrame(rows))
    assert len(out) > 50
    keys = ["timestamp", "callsign_a", "callsign_b"]
    pd.testing.assert_frame_equal(out, out.sort_values(keys).reset_index(drop=True))


def test_empty_and_single_aircraft_input():
    single = pair().query("callsign == 'AAA'")
    for df in (single, pair().iloc[0:0]):
        out = interactions(df)
        assert list(out.columns) == INTERACTION_COLUMNS and len(out) == 0
        assert str(out["timestamp"].dtype) == str(df["timestamp"].dtype)
        for c in ("horizontal", "vertical", "speed", "conflict", "los"):
            assert out[c].dtype == bool


def test_output_dtypes_with_rows():
    out = interactions(pair())
    for c in ("horizontal", "vertical", "speed", "conflict", "los"):
        assert out[c].dtype == bool
    assert out["timestamp"].dt.tz is not None


def test_phase():
    p = phase(pd.Series([600.0, 500.0, 0.0, -500.0, -700.0]))
    assert p.tolist() == ["climb", "level", "level", "level", "descent"]


def test_coarse_irregular_sampling_uses_every_sample():
    assert len(interactions(pair(times=(0, 40, 80, 120)), step_s=30)) == 4


def test_conflict_kind_flagged_separately():
    conf = pd.DataFrame({"timestamp": [T0], "callsign_a": ["BBB"], "callsign_b": ["AAA"],
                         "kind": ["conflict"]})
    out = interactions(pair(), conf)
    assert out["conflict"].tolist() == [True, False, False]
    assert not out["los"].any()


def test_midpoint_values():
    out = interactions(pair(a={"alt": 34000.0}, b={"alt": 36000.0}, times=(0,)))
    r = out.iloc[0]
    assert r.altitude == 35000.0 and r.v_sep_ft == 2000.0
    assert abs(r.latitude - 50.0) < 1e-9
    assert abs(r.longitude - (4.0 + 5.0 * NM_DEG / np.cos(np.radians(50.0)))) < 1e-9


def test_box_boundaries():
    assert len(interactions(pair(sep=19.9, times=(0,)))) == 1
    assert len(interactions(pair(sep=20.1, times=(0,)))) == 0
    # the vertical bound is exclusive: three flight levels apart is not an interaction, whatever the rounding
    assert len(interactions(pair(b={"alt": 35000.0 + 2999.0}, times=(0,)))) == 1
    for alt in (3000.0, 3000.0 - 1e-9, 3000.0 + 1e-9, 2999.6, 3001.0):
        assert len(interactions(pair(b={"alt": 35000.0 + alt}, times=(0,)))) == 0, alt
    assert len(interactions(pair(b={"alt": 35000.0 - 2999.0}, times=(0,)))) == 1
    assert len(interactions(pair(b={"alt": 35000.0 - 3000.0}, times=(0,)))) == 0
    assert len(interactions(pair(b={"alt": 35000.0 + 2000.0}, times=(0,)), v_ft=2000)) == 0


def test_north_south_pair():
    rows = [ac("AAA", 0, trk=0.0), ac("BBB", 0, trk=180.0)]
    rows[1]["latitude"] = 50.0 + 10 * NM_DEG  # B is 10 NM north of A
    out = interactions(pd.DataFrame(rows))
    assert abs(out["h_sep_nm"].iloc[0] - 10.0) < 0.05
    assert out["closure_kt"].iloc[0] > 0  # A north-bound, B south-bound: closing
    rows[0]["track"], rows[1]["track"] = 180.0, 0.0
    assert interactions(pd.DataFrame(rows))["closure_kt"].iloc[0] < 0


def test_duplicate_callsign_keeps_first_row():
    df = pair(times=(0,))
    dup = df.iloc[[0]].copy()
    dup["longitude"] += 5.0  # a second AAA row 5 NM+ away, would change the separation
    out = interactions(pd.concat([df, dup], ignore_index=True))
    assert len(out) == 1 and abs(out["h_sep_nm"].iloc[0] - 10.0) < 0.1

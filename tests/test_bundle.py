import io
import json
import zipfile

import pandas as pd
import pytest
import yaml

from csgen.bundle import resolved_config, write_bundle, zip_bundle
from csgen.config import load_config
from csgen.run import generate

NAMES_PARQUET = {
    "trajectories.parquet", "interactions.parquet", "conflicts.parquet", "flights.parquet",
    "labels.geojson", "scenario.scn", "config.yaml",
}


def test_bundle_contents_and_roundtrip(tmp_path, crossing_run):
    p = write_bundle(crossing_run, tmp_path / "out")
    assert {f.name for f in p.iterdir()} == NAMES_PARQUET
    traj = pd.read_parquet(p / "trajectories.parquet")
    # pandas 3 reads strings back as its string dtype; everything else must match exactly
    pd.testing.assert_frame_equal(traj, crossing_run.trajectories, check_dtype=False)
    assert traj.timestamp.dtype == crossing_run.trajectories.timestamp.dtype
    assert str(traj.timestamp.dt.tz) == "UTC"
    pd.testing.assert_frame_equal(
        pd.read_parquet(p / "interactions.parquet"), crossing_run.interactions, check_dtype=False
    )
    flights = pd.read_parquet(p / "flights.parquet")
    assert list(flights.columns) == ["callsign", "typecode", "t_entry", "block_id", "route", "planned_route"]
    assert len(flights) == len(crossing_run.plan.flights)
    assert json.loads(flights.route.iloc[0])[0]["fl"] is not None
    assert (flights.planned_route == flights.route).all()  # no modifier: the planned route is the flown one
    assert (p / "scenario.scn").read_text() == crossing_run.scn
    assert len(json.loads((p / "labels.geojson").read_text())["features"]) == len(crossing_run.plan.hotspots)

    raw = yaml.safe_load((p / "config.yaml").read_text())
    assert raw["meta"]["versions"]["minisky"] == "0.0.2"
    assert raw["meta"]["warnings"] == []
    assert raw["meta"]["notes"] == crossing_run.plan.notes == []
    cfg = load_config(p / "config.yaml")
    again = generate(cfg)
    pd.testing.assert_frame_equal(again.trajectories, crossing_run.trajectories)
    assert again.scn == crossing_run.scn


def test_write_bundle_keeps_other_files_and_overwrites(tmp_path, crossing_run):
    (tmp_path / "notes.txt").write_text("keep")
    (tmp_path / "scenario.scn").write_text("old")
    write_bundle(crossing_run, tmp_path)
    assert (tmp_path / "notes.txt").read_text() == "keep"
    assert (tmp_path / "scenario.scn").read_text() == crossing_run.scn


def test_csv_format(tmp_path, crossing_run):
    p = write_bundle(crossing_run, tmp_path, fmt="csv")
    assert {f.name for f in p.iterdir()} == {n.replace(".parquet", ".csv") for n in NAMES_PARQUET}
    traj = pd.read_csv(p / "trajectories.csv")
    assert list(traj.columns) == list(crossing_run.trajectories.columns)
    assert traj.timestamp.iloc[0] == "2026-01-01T00:00:00+00:00"
    assert len(traj) == len(crossing_run.trajectories)


def test_empty_frames_roundtrip(tmp_path, crossing_run):
    from dataclasses import replace

    empty = replace(
        crossing_run,
        trajectories=crossing_run.trajectories.iloc[0:0],
        interactions=crossing_run.interactions.iloc[0:0],
        conflicts=crossing_run.conflicts.iloc[0:0],
    )
    for fmt in ("parquet", "csv"):
        p = write_bundle(empty, tmp_path / fmt, fmt=fmt)
        read = pd.read_parquet if fmt == "parquet" else pd.read_csv
        for name in ("trajectories", "interactions", "conflicts"):
            df = read(p / f"{name}.{fmt}")
            assert df.empty and list(df.columns) == list(getattr(empty, name).columns)


def test_zip_contains_same_names(crossing_run):
    z = zipfile.ZipFile(io.BytesIO(zip_bundle(crossing_run)))
    assert set(z.namelist()) == NAMES_PARQUET
    assert z.read("scenario.scn").decode() == crossing_run.scn


def test_resolved_config_reloads(crossing_run):
    d = resolved_config(crossing_run)
    assert d["meta"]["versions"]["csgen"]
    assert load_config(d).seed == crossing_run.config.seed


def test_flights_table_keeps_the_planned_and_the_flown_route(crossing_run):
    import dataclasses

    from csgen.bundle import _flights_frame
    from csgen.model import RoutePoint

    f = crossing_run.plan.flights[0]
    moved = dataclasses.replace(f, route=[RoutePoint(p.lat + 0.1, p.lon, p.fl, p.mach, p.cas_kt) for p in f.route],
                                planned_route=f.route)
    plan = dataclasses.replace(crossing_run.plan, flights=[moved])
    row = _flights_frame(dataclasses.replace(crossing_run, plan=plan)).iloc[0]
    assert json.loads(row.route)[0]["lat"] == pytest.approx(f.route[0].lat + 0.1)
    assert json.loads(row.planned_route)[0]["lat"] == pytest.approx(f.route[0].lat)


def test_flights_table_routes_can_be_rebuilt():
    """Every field of a route point is in the JSON, so a hold's fly-turn points and an event's commanded
    descent survive the bundle."""
    from csgen.bundle import _flights_frame
    from csgen.compose import compose
    from csgen.config import load_preset, with_overrides
    from csgen.model import RoutePoint
    from csgen.run import Run

    for name in ("holding_stack", "non_nominal_event"):
        cfg = with_overrides(load_preset(name), duration_min=40)
        plan = compose(cfg)
        frame = _flights_frame(Run(cfg, plan, "", None, None, None, []))
        for f, text in zip(plan.flights, frame["route"]):
            assert [RoutePoint(**point) for point in json.loads(text)] == f.route
    hold = compose(with_overrides(load_preset("holding_stack"), duration_min=40))
    event = compose(with_overrides(load_preset("non_nominal_event"), duration_min=40))
    assert any(p.turn_radius_nm for f in hold.flights for p in f.route)
    assert any(p.vs_fpm for f in event.flights for p in f.route)

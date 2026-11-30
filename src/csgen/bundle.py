"""Write a run as a bundle of data files, labels, scenario text and resolved config."""

from __future__ import annotations

import io
import json
import zipfile
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import pandas as pd
import yaml

from csgen.labels import to_geojson
from csgen.run import Pair, Run, match_report

FLIGHT_COLUMNS = ["callsign", "typecode", "t_entry", "block_id", "route", "planned_route"]


def resolved_config(run: Run | Pair) -> dict:
    """Full config plus versions, warnings and notes under `meta` (which `load_config` accepts). A pair's
    warnings and notes are prefixed with their variant ('a: ...')."""
    d = run.config.model_dump(mode="json")
    if isinstance(run, Pair):
        warnings = [f"{key}: {w}" for key, r in run.items() for w in r.warnings]
        notes = [f"{key}: {n}" for key, r in run.items() for n in r.plan.notes]
    else:
        warnings, notes = list(run.warnings), list(run.plan.notes)
    d["meta"] = {"versions": {"csgen": version("csgen"), "minisky": version("minisky")}, "warnings": warnings,
                 "notes": notes}
    return d


def _route_json(route) -> str:
    """A route as a JSON list of points; every field of `model.RoutePoint`, so the route can be rebuilt
    (`vs_fpm`: the commanded rate of the level change into the point; `turn_radius_nm`: a fly-turn point)."""
    return json.dumps([
        {"lat": p.lat, "lon": p.lon, "fl": p.fl, "mach": p.mach, "cas_kt": p.cas_kt, "vs_fpm": p.vs_fpm,
         "turn_radius_nm": p.turn_radius_nm}
        for p in route
    ])


def _flights_frame(run: Run) -> pd.DataFrame:
    """One row per flight: `route` is what the simulator is given; `planned_route` is the route before
    non-conformance offsets or a reroute around a blocked area (equal to `route` otherwise)."""
    rows = [
        {
            "callsign": f.callsign, "typecode": f.typecode, "t_entry": f.t_entry, "block_id": f.block_id,
            "route": _route_json(f.route), "planned_route": _route_json(f.planned_route or f.route),
        }
        for f in run.plan.flights
    ]
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype=object) for c in FLIGHT_COLUMNS})
    return pd.DataFrame(rows, columns=FLIGHT_COLUMNS)


def _files(run: Run, fmt: str) -> dict[str, bytes]:
    if fmt not in ("parquet", "csv"):
        raise ValueError(f"fmt must be 'parquet' or 'csv', got {fmt!r}")
    frames = {
        "trajectories": run.trajectories, "interactions": run.interactions,
        "conflicts": run.conflicts, "flights": _flights_frame(run),
    }
    files: dict[str, bytes] = {}
    for name, df in frames.items():
        buf = io.BytesIO()
        if fmt == "parquet":
            df.to_parquet(buf, index=False)
        else:
            out = df.copy()
            if "timestamp" in out.columns:
                out["timestamp"] = out["timestamp"].map(lambda t: t.isoformat()).astype(object)
            out.to_csv(buf, index=False)
        files[f"{name}.{fmt}"] = buf.getvalue()
    files["labels.geojson"] = json.dumps(to_geojson(run.plan)).encode()
    files["scenario.scn"] = run.scn.encode()
    files["config.yaml"] = yaml.safe_dump(resolved_config(run), sort_keys=False).encode()
    return files


def _pair_files(pair: Pair, fmt: str) -> dict[str, bytes]:
    """Each variant's files under '<variant>/', plus match.json and the pair's config.yaml."""
    files = {f"{key}/{name}": data for key, run in pair.items() for name, data in _files(run, fmt).items()}
    files["match.json"] = json.dumps(match_report(pair, pair.config.match), indent=2).encode()
    files["config.yaml"] = yaml.safe_dump(resolved_config(pair), sort_keys=False).encode()
    return files


def bundle_files(run: Run | Pair, fmt: Literal["parquet", "csv"] = "parquet") -> dict[str, bytes]:
    """The bundle's files by relative path: a run's 7 files, or a pair's (see `_pair_files`)."""
    return _pair_files(run, fmt) if isinstance(run, Pair) else _files(run, fmt)


def write_bundle(run: Run | Pair, outdir: Path, fmt: Literal["parquet", "csv"] = "parquet") -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, data in bundle_files(run, fmt).items():
        (outdir / name).parent.mkdir(parents=True, exist_ok=True)
        (outdir / name).write_bytes(data)
    return outdir


def zip_bundle(run: Run | Pair, fmt: Literal["parquet", "csv"] = "parquet") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in bundle_files(run, fmt).items():
            z.writestr(name, data)
    return buf.getvalue()

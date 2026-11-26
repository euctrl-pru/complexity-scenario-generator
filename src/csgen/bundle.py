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
from csgen.run import Run

FLIGHT_COLUMNS = ["callsign", "typecode", "t_entry", "block_id", "route", "planned_route"]


def resolved_config(run: Run) -> dict:
    """Full config plus versions and warnings under `meta` (which `load_config` accepts)."""
    d = run.config.model_dump(mode="json")
    d["meta"] = {
        "versions": {"csgen": version("csgen"), "minisky": version("minisky")},
        "warnings": list(run.warnings),
    }
    return d


def _route_json(route) -> str:
    return json.dumps([{"lat": p.lat, "lon": p.lon, "fl": p.fl, "mach": p.mach, "cas_kt": p.cas_kt} for p in route])


def _flights_frame(run: Run) -> pd.DataFrame:
    """One row per flight: `route` as flown, `planned_route` as meant (they differ under non-conformance)."""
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


def write_bundle(run: Run, outdir: Path, fmt: Literal["parquet", "csv"] = "parquet") -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, data in _files(run, fmt).items():
        (outdir / name).write_bytes(data)
    return outdir


def zip_bundle(run: Run, fmt: Literal["parquet", "csv"] = "parquet") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in _files(run, fmt).items():
            z.writestr(name, data)
    return buf.getvalue()

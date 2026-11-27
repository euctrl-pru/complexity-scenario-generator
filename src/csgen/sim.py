"""minisky adapter: the only module that imports minisky.

Runs a scenario text headless, samples every aircraft's state at a fixed
interval and records minisky's predicted conflicts and losses of separation.
"""

from __future__ import annotations

import contextlib
import io
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd
from minisky import MiniSky

from csgen.model import Plan
from csgen.scenario import to_scn

TRAJ_COLUMNS = [
    "timestamp", "callsign", "icao24", "typecode", "latitude", "longitude", "altitude",
    "groundspeed", "track", "vertical_rate", "flight_id", "block_id",
]
CONFLICT_COLUMNS = ["timestamp", "callsign_a", "callsign_b", "kind"]

FT_PER_M = 1 / 0.3048
KT_PER_MPS = 3600 / 1852
FPM_PER_MPS = FT_PER_M * 60

# Console diagnostics minisky emits for a command it did not accept.
_ERROR_PREFIXES = ("error:", "Error calling function implementation", "Skipping invalid scenario line")


class SimError(RuntimeError):
    """minisky rejected a command, or failed while simulating. `.command` is the rejected command line ('' for
    a failure), `.message` minisky's diagnostic, `.simt` the simulation time of a failure (s)."""

    def __init__(self, command: str, message: str, simt: float | None = None) -> None:
        self.command = command
        self.message = message
        self.simt = simt
        first = message.splitlines()[0] if message else ""
        super().__init__(f"minisky rejected {command!r}: {first}" if command else f"minisky failed: {first}")


def _guarded(what: str, simt: float, call: Callable[[], object]) -> object:
    """`call()`, with any exception from inside minisky raised as a SimError."""
    try:
        return call()
    except SimError:
        raise
    except Exception as exc:
        text = f"{type(exc).__name__}: {exc}".splitlines()[0]
        raise SimError("", f"{text} (while {what} at T+{simt:g} s)", simt=simt) from exc


@dataclass
class SimResult:
    trajectories: pd.DataFrame
    conflicts: pd.DataFrame


def run_scn(
    scn: str,
    *,
    duration_s: float,
    sim_dt_s: float = 5,
    sample_s: float = 5,
    start_time: datetime,
    seed: int = 0,
    block_of: dict[str, str] | None = None,
    progress: Callable[[float], None] | None = None,
) -> SimResult:
    """Fly `scn` in minisky for `duration_s`. Raises SimError on the first rejected command.

    Samples are taken at t = 0, sample_s, 2*sample_s, ... up to `duration_s`, after the
    commands due at that time have been processed (so an aircraft is sampled at its
    creation point at its creation time, and is gone at its DEL time).
    """
    every = round(sample_s / sim_dt_s)
    if every < 1 or not np.isclose(every * sim_dt_s, sample_s):
        raise ValueError(f"sample_s ({sample_s}) must be a positive multiple of sim_dt_s ({sim_dt_s})")
    progress_every = max(1, round(60 / sim_dt_s))
    n_steps = int(np.ceil(duration_s / sim_dt_s - 1e-9))

    traj: dict[str, list[np.ndarray]] = {k: [] for k in ("t", "cs", "type", "lat", "lon", "alt", "gs", "trk", "vs")}
    conflicts: list[tuple[float, str, str, str]] = []
    errors: list[tuple[str, str]] = []

    # minisky prints every console message (and tracebacks) itself; keep the adapter quiet.
    # The caller's streams, restored around `progress` so a progress bar stays visible.
    out, err = sys.stdout, sys.stderr
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink), warnings.catch_warnings(), MiniSky() as rt:
        # minisky's waypoint switching computes a bearing to dummy coordinates for aircraft without a next
        # leg; arccos of 1 + 1e-16 there gives a NaN it discards. Silence just that warning.
        warnings.filterwarnings(
            "ignore", message="invalid value encountered in arccos", category=RuntimeWarning, module="minisky.geo"
        )
        # MVP resolution divides by a zero vertical solution time for some level pairs; the result is discarded
        # by minisky (a NaN that reaches a state still raises, see `_raise_on_nan`).
        warnings.filterwarnings("ignore", message="divide by zero", category=RuntimeWarning,
                                module=r"minisky\._internal\.conflict\.mvp")
        sim, stack, traffic = rt.simulation, rt.commands, rt.traffic

        def on_echo(text: str) -> None:
            if text.startswith(_ERROR_PREFIXES):
                errors.append((stack.current, text))

        with rt.console.subscribe(on_echo):
            _guarded("loading the scenario", 0.0, lambda: stack.load_scenario_text(scn, name="csgen"))
            _raise_first(errors)
            sim.setseed(seed)
            sim.op()
            sim.simdt = sim_dt_s
            for i in range(n_steps + 1):
                _guarded("processing commands", sim.simt, stack.process)  # commands due at the current simt
                _raise_first(errors)
                if i % every == 0:
                    _sample(sim.simt, traffic, traj, conflicts)
                if progress is not None and i % progress_every == 0 and i < n_steps:
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                        progress(min(sim.simt / duration_s, 1.0) if duration_s else 1.0)
                if i == n_steps:
                    break
                _guarded("stepping", sim.simt, sim.step)
                _raise_first(errors)
    if progress is not None:
        progress(1.0)
    frame = _traj_frame(traj, start_time, block_of)
    _raise_on_nan(frame)
    return SimResult(frame, _conflict_frame(conflicts, start_time))


def _raise_on_nan(frame: pd.DataFrame) -> None:
    """minisky's arccos warning is silenced in `run_scn`; a NaN that reaches an aircraft's state is not."""
    bad = frame[["latitude", "longitude", "altitude"]].isna().any(axis=1)
    if bad.any():
        row = frame[bad].iloc[0]
        raise SimError("", f"NaN position or altitude for {row['callsign']} at {row['timestamp']}")


def simulate(plan: Plan, progress: Callable[[float], None] | None = None) -> SimResult:
    o = plan.options
    return run_scn(
        to_scn(plan), duration_s=plan.duration_s, sim_dt_s=o.sim_dt_s, sample_s=o.sample_s,
        start_time=o.start_time, seed=plan.seed,
        block_of={f.callsign: f.block_id for f in plan.flights}, progress=progress,
    )


def _raise_first(errors: list[tuple[str, str]]) -> None:
    if errors:
        command, text = errors[0]
        if not command and text.startswith("Skipping invalid scenario line"):
            command = text.split(":", 1)[1].strip()
        raise SimError(command, text)


def _sample(simt: float, traffic, traj: dict[str, list[np.ndarray]], conflicts: list) -> None:
    n = traffic.ntraf
    if n == 0:
        return
    callsigns = np.asarray(traffic.callsign[:n], dtype=object).astype(str)
    traj["t"].append(np.full(n, float(simt)))
    traj["cs"].append(callsigns)
    traj["type"].append(np.asarray(traffic.typecode[:n], dtype=object).astype(str))
    for key, attr in (("lat", "lat"), ("lon", "lon"), ("alt", "alt"), ("gs", "gs"), ("trk", "trk"), ("vs", "vs")):
        traj[key].append(np.array(getattr(traffic, attr)[:n], dtype=float))
    # minisky's detection keeps pairs from its last update; drop aircraft deleted since.
    present = set(callsigns)
    for kind, pairs in (("conflict", traffic.cd.confpairs_unique), ("los", traffic.cd.lospairs_unique)):
        # sorted: minisky keeps the pairs in sets, whose order depends on the process's hash seed
        for a, b in sorted(tuple(sorted(str(c) for c in pair)) for pair in pairs):
            if a in present and b in present:
                conflicts.append((float(simt), a, b, kind))


def _timestamps(seconds: np.ndarray | list[float], start_time: datetime) -> pd.Series:
    start = start_time if start_time.tzinfo else start_time.replace(tzinfo=timezone.utc)
    t0 = pd.Timestamp(start).tz_convert("UTC")
    return pd.Series(t0 + pd.to_timedelta(np.asarray(seconds, dtype=float), unit="s"))


def _traj_frame(traj: dict[str, list[np.ndarray]], start_time: datetime, block_of: dict[str, str] | None) -> pd.DataFrame:
    if not traj["t"]:
        return _empty(TRAJ_COLUMNS, start_time)
    cat = {k: np.concatenate(v) for k, v in traj.items()}
    codes, _ = pd.factorize(cat["cs"], sort=False)  # order of first appearance
    callsign = pd.Series(cat["cs"], dtype=object)
    df = pd.DataFrame({
        "timestamp": _timestamps(cat["t"], start_time),
        "callsign": callsign,
        "icao24": [f"{0xC50000 + n:06x}" for n in codes],
        "typecode": pd.Series(cat["type"], dtype=object),
        "latitude": cat["lat"],
        "longitude": cat["lon"],
        "altitude": cat["alt"] * FT_PER_M,
        "groundspeed": cat["gs"] * KT_PER_MPS,
        "track": cat["trk"],
        "vertical_rate": cat["vs"] * FPM_PER_MPS,
        "flight_id": callsign,
        "block_id": callsign.map(block_of).fillna("") if block_of is not None else "",
    })
    return df[TRAJ_COLUMNS]


def _conflict_frame(rows: list[tuple[float, str, str, str]], start_time: datetime) -> pd.DataFrame:
    if not rows:
        return _empty(CONFLICT_COLUMNS, start_time)
    t, a, b, kind = zip(*rows)
    return pd.DataFrame({
        "timestamp": _timestamps(t, start_time),
        "callsign_a": list(a), "callsign_b": list(b), "kind": list(kind),
    })


def _empty(columns: list[str], start_time: datetime) -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype=object) for c in columns})
    df["timestamp"] = _timestamps([], start_time)
    return df

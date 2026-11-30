"""Command line: `csgen list` and `csgen generate`."""

from __future__ import annotations

import argparse
import math
import sys
import traceback
from pathlib import Path

from csgen.bundle import write_bundle
from csgen.config import ConfigError, list_presets, load_config, load_preset, with_overrides
from csgen.metrics import interaction_pairs
from csgen.run import generate, generate_pair, match_report
from csgen.sim import SimError


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="csgen", description="Synthetic air traffic scenarios with labelled complexity.")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list the built-in presets")
    g = sub.add_parser("generate", help="generate a scenario bundle")
    g.add_argument("source", help="preset name or path to a YAML config")
    g.add_argument("--seed", type=int)
    g.add_argument("--intensity", type=float, help="0..1, drives the main blocks")
    g.add_argument("--duration-min", type=float, help="scenario duration in minutes (> 0)")
    g.add_argument("--resolution", action=argparse.BooleanOptionalAction, default=None,
                   help="enable or disable conflict resolution")
    g.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    g.add_argument("--out", type=Path, help="output directory (default runs/<name>-seed<seed>)")
    g.add_argument("--debug", action="store_true", help="show the traceback of an internal error")
    return p


def _load(source: str):
    if source.endswith((".yaml", ".yml")) or Path(source).is_file():
        return load_config(Path(source))
    return load_preset(source)


def _progress(fraction: float) -> None:
    sys.stderr.write(f"\rsimulating {fraction * 100:3.0f}%")
    if fraction >= 1.0:
        sys.stderr.write("\n")
    sys.stderr.flush()


def _generate(args: argparse.Namespace) -> int:
    if args.intensity is not None and not 0.0 <= args.intensity <= 1.0:
        raise ConfigError(f"intensity: must be within 0..1, got {args.intensity}")
    if args.duration_min is not None and not (math.isfinite(args.duration_min) and args.duration_min > 0):
        raise ConfigError(f"duration-min: must be a number greater than 0, got {args.duration_min}")
    if args.seed is not None and args.seed < 0:
        raise ConfigError(f"seed: must be 0 or greater, got {args.seed}")
    cfg = with_overrides(
        _load(args.source), seed=args.seed, intensity=args.intensity,
        duration_min=args.duration_min, resolution=args.resolution,
    )
    progress = _progress if sys.stderr.isatty() else None
    out = args.out or Path("runs") / f"{cfg.name}-seed{cfg.seed}"
    if cfg.variants is not None:
        pair = generate_pair(cfg, progress=progress)
        path = write_bundle(pair, out, args.format)
        print(f"bundle: {path}")
        for key, run in pair.items():
            _print_run(run, prefix=f"{key}: ")
        report = match_report(pair, cfg.match)
        values = ", ".join(f"{k} {v}" for k, v in report["values"].items())
        print(f"match: {report['quantity']}: {values}; relative difference {report['relative_difference']:.3f}")
        return 0
    run = generate(cfg, progress=progress)
    path = write_bundle(run, out, args.format)
    print(f"bundle: {path}")
    _print_run(run)
    return 0


def _print_run(run, prefix: str = "") -> None:
    print(f"{prefix}aircraft: {len(run.plan.flights)}")
    print(f"{prefix}interacting pairs: {interaction_pairs(run.interactions)}")
    for w in run.warnings:
        print(f"{prefix}warning: {w}")
    for n in run.plan.notes:
        print(f"{prefix}note: {n}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "list":
        for name in list_presets():
            print(name)
        return 0
    try:
        return _generate(args)
    except (ConfigError, SimError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # last line of defence: one line, not a traceback (unless --debug)
        if args.debug:
            traceback.print_exc()
        first = (str(exc).splitlines() or [""])[0]
        print(f"internal error: {type(exc).__name__}: {first}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

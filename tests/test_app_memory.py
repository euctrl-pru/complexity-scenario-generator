"""Hosted budget: a cap-sized run, its map data and its zip within the memory a ~1 GB instance allows."""

import json
import subprocess
import sys
import textwrap

import pytest

SCRIPT = textwrap.dedent("""
    import json, resource, sys, time
    from datetime import timedelta

    from csgen import app_view
    from csgen.bundle import zip_bundle
    from csgen.compose import compose
    from csgen.config import load_config
    from csgen.run import Cap, generate, planned_peak

    blocks = []
    for i, fl in enumerate(range(250, 410, 10)):  # 16 parallel streams on 8 tracks, FL250-FL400
        blocks.append({"type": "stream", "id": f"s{i}", "through": [(-1) ** i * 5 * (i % 4), 6 * (i % 5) - 12],
                       "track": (i * 45) % 360, "fl": fl, "rate_per_h": 22.5, "spacing": "even",
                       "typecode": "B738" if fl > 360 else "A320"})
    cfg = load_config({"name": "cap", "duration_min": 180, "airspace": {}, "options": {"resolution": False},
                       "blocks": blocks})
    peak = planned_peak(compose(cfg))
    t0 = time.perf_counter()
    run = generate(cfg, cap=Cap())
    t_sim = time.perf_counter() - t0
    points = app_view.track_points(run.trajectories)
    summary = app_view.summary(run)
    band = (run.plan.airspace.fl_min, run.plan.airspace.fl_max)
    mid = run.plan.options.start_time + timedelta(minutes=90)
    paths = app_view.paths_frame(points, mid, band)
    positions = app_view.positions_frame(run.trajectories, mid, band)
    zipped = zip_bundle(run)
    wall = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 2**20 if sys.platform == "darwin" else rss / 2**10  # bytes on macOS, KiB on Linux
    print(json.dumps({"planned_peak": peak, "rows": len(run.trajectories), "points": len(points),
                      "traj_mb": run.trajectories.memory_usage(deep=True).sum() / 2**20,
                      "interactions_mb": run.interactions.memory_usage(deep=True).sum() / 2**20,
                      "points_mb": points.memory_usage(deep=True).sum() / 2**20,
                      "aircraft": summary["aircraft"], "peak_simultaneous": summary["peak_simultaneous"],
                      "paths": len(paths), "positions": len(positions), "zip_mb": len(zipped) / 2**20,
                      "sim_s": t_sim, "wall_s": wall, "peak_rss_mb": rss_mb}))
""")


@pytest.mark.slow
def test_cap_sized_run_fits_hosted_memory():
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, timeout=1800)
    m = json.loads(out.stdout.strip().splitlines()[-1])
    print(f"\ncap-sized run: {m}")
    assert 230 <= m["planned_peak"] <= 250
    assert m["rows"] > 400_000
    assert m["peak_rss_mb"] < 700

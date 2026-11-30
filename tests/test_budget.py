"""Hosted budget: a cap-sized free-route run generates within the time, memory and download size the hosted
app allows. tests/test_app_memory.py measures the app's side (a cap-sized run of parallel streams plus the
map data the page builds from it); this one measures `generate` and the zipped bundle on the densest kind of
traffic, a disorder block, whose interactions are the most numerous."""

import json
import subprocess
import sys
import textwrap

import pytest

SCRIPT = textwrap.dedent("""
    import json, resource, sys, time

    from csgen.bundle import zip_bundle
    from csgen.compose import compose
    from csgen.config import load_config
    from csgen.run import Cap, generate, planned_peak

    # Free-route traffic over the whole airspace on FL250-FL390 for the cap's 3 h, at the rate whose planned
    # peak is just under the cap's 250 simultaneous aircraft.
    cfg = load_config({"name": "budget", "duration_min": 180, "airspace": {}, "options": {},
                       "blocks": [{"type": "disorder", "id": "disorder", "fls": list(range(250, 400, 10)),
                                   "per_h": 390, "times": "even", "typecode": "B38M"}]})
    peak = planned_peak(compose(cfg))
    t0 = time.perf_counter()
    run = generate(cfg, cap=Cap())
    generate_s = time.perf_counter() - t0
    zipped = zip_bundle(run)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 2**20 if sys.platform == "darwin" else rss / 2**10  # bytes on macOS, KiB on Linux
    print(json.dumps({"planned_peak": peak, "aircraft": len(run.plan.flights), "rows": len(run.trajectories),
                      "interactions": len(run.interactions), "generate_s": generate_s,
                      "peak_rss_mb": rss_mb, "zip_mb": len(zipped) / 2**20}))
""")


@pytest.mark.slow
def test_cap_sized_disorder_run_fits_the_hosted_budget():
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, timeout=1800)
    m = json.loads(out.stdout.strip().splitlines()[-1])
    print(f"\ncap-sized disorder run: {m}")
    assert 230 <= m["planned_peak"] <= 250
    assert m["rows"] > 400_000
    assert m["generate_s"] < 60
    assert m["peak_rss_mb"] < 700
    assert m["zip_mb"] < 100

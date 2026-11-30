"""A very large local compose stays within bounded memory (final review I3): the creation rule and the
planned-conflict check work through the plan in pieces instead of holding every pair at once."""

import json
import subprocess
import sys
import textwrap

import pytest

SCRIPT = textwrap.dedent("""
    import json, resource, sys, time

    from csgen.compose import compose
    from csgen.config import load_config

    # One stream at 8000 aircraft/h for 2 h: 16,000 flights nose to tail (about 4,000 airborne at once), which
    # made the creation rule hold 8.6 GB before it worked in chunks. No cap: a local run.
    cfg = load_config({"name": "huge", "duration_min": 120, "airspace": {}, "options": {},
                       "blocks": [{"type": "stream", "id": "s", "through": [0, 0], "track": 90, "fl": 350,
                                   "rate_per_h": 8000}]})
    t0 = time.perf_counter()
    plan = compose(cfg)
    compose_s = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 2**20 if sys.platform == "darwin" else rss / 2**10  # bytes on macOS, KiB on Linux
    print(json.dumps({"flights": len(plan.flights), "notes": plan.notes, "warnings": plan.warnings,
                      "compose_s": compose_s, "peak_rss_mb": rss_mb}))
""")


@pytest.mark.slow
def test_large_local_compose_is_memory_bounded():
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, timeout=1800)
    m = json.loads(out.stdout.strip().splitlines()[-1])
    print(f"\nlarge local compose: { {k: v for k, v in m.items() if k not in ('notes', 'warnings')} }")
    assert m["peak_rss_mb"] < 1000
    assert m["compose_s"] < 300
    # at 0.45 s headway only every 97th aircraft is 5 NM behind the one kept before it: the rest is dropped,
    # and the run says so
    assert 100 < m["flights"] < 400
    assert any("not created" in n and "more" in n for n in m["notes"])
    assert any(w.startswith("s: ") and "were not created" in w for w in m["warnings"])

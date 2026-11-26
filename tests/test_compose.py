import re
import subprocess
import sys

import pytest

from csgen.compose import compose
from csgen.config import ConfigError, load_config


def stream(id="s", **kw):
    d = {"type": "stream", "id": id, "through": [0, 0], "track": 90, "fl": 350, "rate_per_h": 12}
    d.update(kw)
    return d


def cfg_of(blocks, **kw):
    d = {"name": "t", "airspace": {}, "options": {}, "blocks": blocks}
    d.update(kw)
    return load_config(d)


def sig(plan):
    return [(f.callsign, f.t_entry, [(p.lat, p.lon, p.fl) for p in f.route]) for f in plan.flights]


def test_load_config_knows_stream_without_importing_blocks():
    code = (
        "from csgen.config import load_config\n"
        "c = load_config('name: t\\nairspace: {}\\noptions: {}\\nblocks:\\n"
        "  - {type: stream, id: s, through: [0, 0], track: 90, fl: 350}\\n')\n"
        "print(type(c.blocks[0]).__name__)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "StreamConfig"


def test_same_seed_same_plan():
    cfg = cfg_of([stream(spacing="poisson")], seed=5)
    assert sig(compose(cfg)) == sig(compose(cfg))


def test_different_seed_differs_for_poisson():
    a = compose(cfg_of([stream(spacing="poisson")], seed=1))
    b = compose(cfg_of([stream(spacing="poisson")], seed=2))
    assert sig(a) != sig(b)


def test_callsigns_unique_past_999():
    plan = compose(cfg_of([stream(rate_per_h=600)]))
    names = [f.callsign for f in plan.flights]
    assert len(names) == 1200 and len(set(names)) == 1200
    assert all(re.fullmatch(r"[A-Z0-9]+", n) for n in names)
    assert any(len(n) > len(names[0]) for n in names)


def test_two_blocks_with_similar_ids_get_distinct_prefixes():
    plan = compose(cfg_of([stream("cross_a"), stream("cross_b", through=[0, 20])]))
    by_block = {}
    for f in plan.flights:
        by_block.setdefault(f.block_id, set()).add(f.callsign.rstrip("0123456789")[:3])
    assert by_block["cross_a"].isdisjoint(by_block["cross_b"])
    assert len({f.callsign for f in plan.flights}) == len(plan.flights)


def test_flights_sorted_by_entry_time():
    plan = compose(cfg_of([stream("a"), stream("b", through=[0, 20], spacing="poisson")]))
    ts = [f.t_entry for f in plan.flights]
    assert ts == sorted(ts)


def test_stream_emits_no_hotspot_by_default_and_density_label_on_request():
    assert compose(cfg_of([stream()])).hotspots == []
    plan = compose(cfg_of([stream(label_density=True)]))
    assert len(plan.hotspots) == 1
    h = plan.hotspots[0]
    assert h.drivers == ["density"] and h.block_id == "s"
    assert (h.fl_min, h.fl_max) == (340, 360)
    assert h.callsigns == [f.callsign for f in plan.flights]
    assert h.polygon.within(plan.airspace.polygon.buffer(1e-9))
    # 5 NM corridor along a 200 NM crossing: about 200 x 10 NM (half-width 5)
    nm2 = h.polygon.area * 60 * 60 * 0.6428
    assert nm2 == pytest.approx(2000, rel=0.1)
    assert 0 <= h.t_start < h.t_end <= plan.duration_s
    assert (h.t_start, h.t_end) == (0.0, 6900.0)


def test_zero_rate_gives_empty_plan():
    plan = compose(cfg_of([stream(rate_per_h=0, label_density=True)]))
    assert plan.flights == [] and plan.hotspots == []


def test_stream_fl_outside_band_raises():
    with pytest.raises(ConfigError, match=r"^s\.fl: "):
        compose(cfg_of([stream(fl=200)]))


def test_stream_through_outside_airspace_raises():
    with pytest.raises(ConfigError, match=r"^s\.through: "):
        compose(cfg_of([stream(through=[500, 0])]))


def test_plan_carries_options_and_metadata():
    plan = compose(cfg_of([stream()], seed=3, duration_min=60))
    assert plan.seed == 3 and plan.duration_s == 3600 and plan.name == "t"
    assert plan.options.resolution is False

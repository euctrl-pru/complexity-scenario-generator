import json

import numpy as np
from shapely.geometry import Polygon

from csgen.labels import from_geojson, to_geojson
from csgen.model import Airspace, Hotspot, Options, Plan

AS = Airspace.rectangle((50.0, 5.0), 200, 200, 245, 410)


def make_plan(hotspots):
    return Plan("t", 0, AS, 7200, [], hotspots, [], Options())


def hotspot(i=1):
    poly = Polygon([(5.0, 50.0), (5.1, 50.0), (5.1, 50.1), (5.0, 50.1 + i * 0.01)])
    return Hotspot(f"h{i}", "blk", ["crossing"], poly, 340, 360, 100.5, 900.25, 0.5,
                   {"at": [0, 0], "spacing": "even"}, ["CRS001", "CRS002"])


def test_geojson_roundtrip():
    plan = make_plan([hotspot(1), hotspot(2)])
    back = from_geojson(json.loads(json.dumps(to_geojson(plan))))
    assert len(back) == 2
    for a, b in zip(plan.hotspots, back):
        assert a.polygon.equals_exact(b.polygon, 1e-9)
        assert (a.id, a.block_id, a.drivers, a.fl_min, a.fl_max) == (b.id, b.block_id, b.drivers, b.fl_min, b.fl_max)
        assert (a.t_start, a.t_end, a.intensity, a.params, a.callsigns) == (b.t_start, b.t_end, b.intensity, b.params, b.callsigns)


def test_geojson_is_valid_and_lonlat():
    gj = to_geojson(make_plan([hotspot()]))
    assert gj["type"] == "FeatureCollection"
    f = gj["features"][0]
    assert f["type"] == "Feature" and f["id"] == "h1" and f["geometry"]["type"] == "Polygon"
    assert f["geometry"]["coordinates"][0][0] == [5.0, 50.0]  # [lon, lat]
    assert set(f["properties"]) == {
        "block_id", "drivers", "fl_min", "fl_max", "t_start", "t_end", "intensity", "params", "callsigns"
    }


def test_empty_plan_gives_empty_collection():
    assert to_geojson(make_plan([])) == {"type": "FeatureCollection", "features": []}

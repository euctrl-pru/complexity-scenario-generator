"""Hotspot labels as GeoJSON (coordinates are [lon, lat])."""

from __future__ import annotations

from shapely.geometry import Polygon, mapping

from csgen.model import Hotspot, Plan


def to_geojson(plan: Plan) -> dict:
    features = []
    for h in plan.hotspots:
        features.append({
            "type": "Feature",
            "id": h.id,
            "geometry": {"type": "Polygon", "coordinates": [[list(c) for c in ring] for ring in mapping(h.polygon)["coordinates"]]},
            "properties": {
                "block_id": h.block_id, "drivers": list(h.drivers),
                "fl_min": h.fl_min, "fl_max": h.fl_max, "t_start": h.t_start, "t_end": h.t_end,
                "intensity": h.intensity, "params": h.params, "callsigns": list(h.callsigns),
            },
        })
    return {"type": "FeatureCollection", "features": features}


def from_geojson(obj: dict) -> list[Hotspot]:
    hotspots = []
    for f in obj["features"]:
        p = f["properties"]
        rings = f["geometry"]["coordinates"]
        polygon = Polygon(rings[0], rings[1:])
        hotspots.append(Hotspot(
            id=f["id"], block_id=p["block_id"], drivers=list(p["drivers"]), polygon=polygon,
            fl_min=p["fl_min"], fl_max=p["fl_max"], t_start=p["t_start"], t_end=p["t_end"],
            intensity=p["intensity"], params=p["params"], callsigns=list(p["callsigns"]),
        ))
    return hotspots

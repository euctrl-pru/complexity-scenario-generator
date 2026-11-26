"""Blocked areas: reroute flights planned through an active area around it, and label where that happens.

All geometry is worked in local NM around the airspace centre (`geo.to_local`), the frame routes are
built in, and converted back with `geo.to_latlon`, so a route point that is kept comes back unchanged.

A detour is the taut string around the convex hull of the area buffered by its margin: from the last
route point before the area, tangent to the hull, along it, and tangent to the first route point after
it. Flights already en route when a closure starts divert from their planned position at that time.

Parallel streams that pass an area on the same side keep their lateral spacing: within a group of flights
on similar tracks passing the same side, the innermost hugs the area at its margin and each other flight
at the margin plus its original lateral distance from the innermost, so detours never merge two streams
onto one path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.prepared import prep

from csgen import geo
from csgen.model import Airspace, BlockedArea, Flight, Hotspot, RoutePoint, Wind
from csgen.timing import CLIMB_FT_PER_NM, leg_times, levels_at, positions_at, t_end

SAMPLE_S = 5.0  # planned positions are checked against areas and hotspots this often
RING_NM = 20.0  # an area's label is the area grown by this much, minus the area
MIN_MARGIN_NM = 0.5  # a route point this close to the area cannot be detoured from
SAME_TRACK_DEG = 30.0  # flights whose tracks at the area differ by less than this share lanes
_EPS_NM = 1e-4
_TOUCH_NM = 1e-3  # a leg this close to the obstacle's edge only touches it
_MAX_PASSES = 4
_SIMPLIFY_NM = 0.2  # obstacle outline tolerance: fewer, evenly spaced detour points


class RerouteError(ValueError):
    """A route that cannot be rerouted without changing what the flight was planned to do."""


# --- geometry ------------------------------------------------------------------------------------------

def local_polygon(poly: Polygon, center: tuple[float, float]) -> Polygon:
    """(lon, lat) polygon to local NM (the inverse of `latlon_polygon`, as `geo.to_local`)."""
    lat0, lon0 = center
    k = geo.NM_PER_DEG_LAT * math.cos(math.radians(lat0))
    return shapely.transform(poly, lambda c: np.column_stack([(c[:, 0] - lon0) * k,
                                                              (c[:, 1] - lat0) * geo.NM_PER_DEG_LAT]))


def latlon_polygon(poly, center: tuple[float, float]):
    """Local NM geometry to (lon, lat), as `geo.to_latlon`."""
    lat0, lon0 = center
    k = geo.NM_PER_DEG_LAT * math.cos(math.radians(lat0))
    return shapely.transform(poly, lambda c: np.column_stack([lon0 + c[:, 0] / k,
                                                              lat0 + c[:, 1] / geo.NM_PER_DEG_LAT]))


def _obstacle(area_local: Polygon, margin_nm: float) -> Polygon:
    """Convex hull of the area grown by the margin (plus the simplify tolerance, so every point of the
    simplified outline stays at least the margin away)."""
    hull = area_local.buffer(margin_nm + _SIMPLIFY_NM, quad_segs=8).convex_hull
    return orient(hull.simplify(_SIMPLIFY_NM).convex_hull)


def _first_run(xy: list[tuple[float, float]], obstacle: Polygon) -> tuple[int, int] | None:
    """(first, last) index of the first run of consecutive legs through the obstacle's interior (a leg
    along its edge, as a detour's, does not count)."""
    inner = prep(obstacle.buffer(-_TOUCH_NM))
    hits = [inner.intersects(LineString([a, b])) for a, b in zip(xy, xy[1:])]
    if not any(hits):
        return None
    i = hits.index(True)
    j = i
    while j + 1 < len(hits) and hits[j + 1]:
        j += 1
    return i, j


def _taut(path: list[tuple[float, float]], inner) -> list[tuple[float, float]]:
    """Greedy string-pull of `path` (wrapping one side of a convex obstacle): from each kept point, jump to
    the last point it sees before the first one it does not."""
    out, cur = [path[0]], 0
    while cur < len(path) - 1:
        nxt = cur + 1
        for k in range(cur + 1, len(path)):
            if inner.intersects(LineString([path[cur], path[k]])):
                break
            nxt = k
        out.append(path[nxt])
        cur = nxt
    return out


def _around(xy, i: int, j: int, obstacle: Polygon, side: str | None) -> tuple[list[tuple[float, float]], str]:
    """Detour points strictly between xy[i] and xy[j + 1] around `obstacle`, and the side passed."""
    ring = obstacle.exterior
    first = LineString([xy[i], xy[i + 1]]).intersection(obstacle)
    last = LineString([xy[j], xy[j + 1]]).intersection(obstacle)
    e = min(_points(first), key=lambda p: math.dist(p, xy[i]))
    x = max(_points(last), key=lambda p: math.dist(p, xy[j]))
    verts = list(ring.coords)[:-1]
    pos = [ring.project(Point(v)) for v in verts]
    s_e, s_x, total = ring.project(Point(e)), ring.project(Point(x)), ring.length

    def chain(forward: bool) -> list[tuple[float, float]]:
        def ahead(s):  # distance along the ring from e in the walking direction
            return ((s - s_e) if forward else (s_e - s)) % total
        span = ahead(s_x)
        picked = sorted((ahead(s), v) for s, v in zip(pos, verts) if 0 < ahead(s) < span)
        return [v for _, v in picked]

    inner = prep(obstacle.buffer(-_EPS_NM))
    options = {}
    # The ring is counter-clockwise: walking it forward keeps the obstacle on the left (pass right).
    for name, forward in (("right", True), ("left", False)):
        path = _taut([xy[i], e, *chain(forward), x, xy[j + 1]], inner)
        options[name] = (path[1:-1], LineString(path).length)
    if side is None:
        side = "left" if options["left"][1] <= options["right"][1] * (1 + 1e-9) else "right"
    return options[side][0], side


def _points(geom) -> list[tuple[float, float]]:
    return [c for g in getattr(geom, "geoms", [geom]) for c in g.coords]


# --- routes --------------------------------------------------------------------------------------------

def _carried(route: list[RoutePoint], upto: int) -> int:
    """Level in force at route[upto]."""
    fl = route[0].fl
    for p in route[1:upto + 1]:
        if p.fl is not None:
            fl = p.fl
    return fl


def _detour_points(route, xy, i: int, j: int, pts_xy, center) -> list[RoutePoint]:
    """Route points for the detour replacing legs i..j: the level of the legs replaced, or for a level
    change on them the planning model's level along the detour (3 FL per NM from route[i])."""
    dropped, q = route[i + 1:j + 1], route[j + 1]
    for p in route[i:j + 2]:
        if p.turn_radius_nm is not None:
            raise RerouteError("a fly-turn (hold) point lies on the legs through the area")
    fl_p = _carried(route, i)
    for p in dropped:
        if p.vs_fpm is not None or p.mach is not None or p.cas_kt is not None or (p.fl is not None and p.fl != fl_p):
            raise RerouteError("the legs through the area change level or speed at an intermediate point")
    fl_q = fl_p if q.fl is None else q.fl
    if fl_q != fl_p and q.vs_fpm is not None:
        raise RerouteError("a commanded level change is flown on the legs through the area")
    out, along, prev = [], 0.0, xy[i]
    per_nm = CLIMB_FT_PER_NM / 100.0
    for x, y in pts_xy:
        along += math.dist(prev, (x, y))
        prev = (x, y)
        fl = fl_p + math.copysign(min(along * per_nm, abs(fl_q - fl_p)), fl_q - fl_p) if fl_q != fl_p else fl_p
        lat, lon = geo.to_latlon(center, x, y)
        out.append(RoutePoint(lat, lon, int(round(fl))))
    return out


def avoid(
    route: list[RoutePoint], area: Polygon, margin_nm: float, center: tuple[float, float], *,
    side: str | None = None,
) -> list[RoutePoint]:
    """`route` with every run of legs through `area` ((lon, lat) polygon) grown by `margin_nm` replaced by
    the shortest detour around it, passing on the nearer side (or `side`: 'left' / 'right' of the area as
    flown). Unchanged if it does not intersect. The margin shrinks where a kept route point lies within it;
    raises RerouteError where a detour would change a planned level change, speed change or turn."""
    area_local = local_polygon(area, center)
    route = list(route)
    for _ in range(_MAX_PASSES):
        xy = [geo.to_local(center, p.lat, p.lon) for p in route]
        margin = margin_nm
        run = _first_run(xy, _obstacle(area_local, margin))
        if run is None:
            return route
        for _ in range(_MAX_PASSES):  # a kept end point inside the margin: shrink it
            i, j = run
            near = min(area_local.distance(Point(xy[i])), area_local.distance(Point(xy[j + 1])))
            if near >= margin:
                break
            margin = near - MIN_MARGIN_NM
            if margin < 0:
                raise RerouteError("the route starts or ends inside the area")
            run = _first_run(xy, _obstacle(area_local, margin))
            if run is None:
                return route
        else:
            raise RerouteError("the route runs along the edge of the area")
        i, j = run
        pts, side_taken = _around(xy, i, j, _obstacle(area_local, margin), side)
        side = side_taken  # later runs through the same area pass it the same way
        route = route[:i + 1] + _detour_points(route, xy, i, j, pts, center) + route[j + 1:]
    raise RerouteError("the route still crosses the area after rerouting")


# --- flights -------------------------------------------------------------------------------------------

@dataclass
class _Candidate:
    index: int
    route: list[RoutePoint]  # with the diversion point at the closure time, if en route
    start: int  # route[start:] is rerouted
    side: str = "left"
    offset_nm: float = 0.0  # lateral distance from the area centre on the passing side
    track_deg: float = 0.0
    extra_nm: float = 0.0


def _samples(f: Flight, wind: Wind | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t0, t1 = f.t_entry, t_end(f, wind)
    ts = np.append(np.arange(t0, t1, SAMPLE_S), t1)
    lat, lon = positions_at(f, ts, wind)
    return ts, lat, lon, levels_at(f, ts, wind)


def planned_inside(f: Flight, polygon: Polygon, fl_min: float, fl_max: float, t0: float, t1: float,
                   wind: Wind | None) -> bool:
    """Whether the planned flight is inside the polygon and level band at some time in [t0, t1]."""
    ts, lat, lon, fl = _samples(f, wind)
    sel = (ts >= t0) & (ts <= t1) & (fl >= fl_min) & (fl <= fl_max)
    return bool(sel.any() and shapely.contains_xy(polygon, lon[sel], lat[sel]).any())


def _inside_times(f: Flight, area: BlockedArea, polygon: Polygon, wind: Wind | None) -> np.ndarray:
    """Planned times at which the flight is inside `polygon` within the area's level band."""
    ts, lat, lon, fl = _samples(f, wind)
    band = (fl >= area.fl_min) & (fl <= area.fl_max)
    inside = np.zeros(len(ts), dtype=bool)
    inside[band] = shapely.contains_xy(polygon, lon[band], lat[band])
    return ts[inside]


def _inside_at(f: Flight, area: BlockedArea, polygon: Polygon, t: float, wind: Wind | None) -> bool:
    ts = np.array([t])
    fl = float(levels_at(f, ts, wind)[0])
    if not area.fl_min <= fl <= area.fl_max:
        return False
    lat, lon = positions_at(f, ts, wind)
    return bool(shapely.contains_xy(polygon, lon, lat)[0])


def _split_at(f: Flight, t: float, wind: Wind | None) -> tuple[list[RoutePoint], int]:
    """The route with a point at its planned position at time t, and that point's index."""
    route, times = f.route, leg_times(f, wind)
    k = next(i for i in range(len(times) - 1) if times[i] <= t < times[i + 1])
    if t - times[k] < 1e-6:
        return list(route), k
    b = route[k + 1]
    if b.vs_fpm is not None and b.fl is not None and b.fl != _carried(route, k):
        raise RerouteError("it is on a commanded level change at the closure time")
    lat, lon = (float(v[0]) for v in positions_at(f, np.array([t]), wind))
    fl = int(round(float(levels_at(f, np.array([t]), wind)[0])))
    return list(route[:k + 1]) + [RoutePoint(lat, lon, fl)] + list(route[k + 1:]), k + 1


def _describe(c: _Candidate, area_local: Polygon, margin: float, center) -> None:
    """Fill the candidate's passing side, track and lateral offset at its first leg through the area."""
    xy = [geo.to_local(center, p.lat, p.lon) for p in c.route[c.start:]]
    run = _first_run(xy, _obstacle(area_local, margin))
    if run is None:
        return
    i, j = run
    (ax, ay), (bx, by) = xy[i], xy[i + 1]
    length = math.hypot(bx - ax, by - ay) or 1.0
    ux, uy = (bx - ax) / length, (by - ay) / length
    cx, cy = area_local.centroid.x, area_local.centroid.y
    left_of_centre = (ax - cx) * -uy + (ay - cy) * ux  # > 0: the leg passes left of the centre
    _, c.side = _around(xy, i, j, _obstacle(area_local, margin), None)
    c.offset_nm = left_of_centre if c.side == "left" else -left_of_centre
    c.track_deg = math.degrees(math.atan2(ux, uy)) % 360.0


def _assign_lanes(cands: list[_Candidate]) -> None:
    """extra_nm: within flights on similar tracks passing the same side, the offset beyond the innermost."""
    order = sorted(cands, key=lambda c: c.track_deg)
    groups: list[list[_Candidate]] = []
    for c in order:
        if groups and c.track_deg - groups[-1][-1].track_deg < SAME_TRACK_DEG:
            groups[-1].append(c)
        else:
            groups.append([c])
    if len(groups) > 1 and groups[0][0].track_deg + 360.0 - groups[-1][-1].track_deg < SAME_TRACK_DEG:
        groups[0] += groups.pop()  # tracks either side of north
    for group in groups:
        for side in ("left", "right"):
            mine = [c for c in group if c.side == side]
            if mine:
                inner = min(c.offset_nm for c in mine)
                for c in mine:
                    c.extra_nm = max(0.0, c.offset_nm - inner)


def apply_blocked_areas(
    flights: list[Flight], areas: list[BlockedArea], airspace: Airspace, wind: Wind | None,
    warnings: list[str] | None = None,
) -> tuple[list[Flight], dict[str, list[str]]]:
    """Reroute the flights planned through each area, or within its margin, while it is active (areas in
    order, each on the routes left by the previous ones). Returns the flights and, per area id, the callsigns rerouted.

    A flight planned inside an area when it becomes active is left alone; one that cannot be rerouted
    safely (a hold or a commanded level change through the area) is too. Both are appended to `warnings`.
    A rerouted flight's `planned_route` is its route before any rerouting.
    """
    warnings = [] if warnings is None else warnings
    center = airspace.center
    out = list(flights)
    rerouted: dict[str, list[str]] = {a.id: [] for a in areas}
    for area in areas:
        area_local = local_polygon(area.polygon, center)
        # Flights planned within the margin are rerouted too: a detour hugging the area at its margin would
        # otherwise run into them.
        guarded = latlon_polygon(area_local.buffer(area.margin_nm, quad_segs=12), center)
        # A flight this close to the area when it becomes active is as good as inside: it cannot turn away.
        at_edge = latlon_polygon(area_local.buffer(MIN_MARGIN_NM, quad_segs=12), center)
        cands: list[_Candidate] = []
        inside_at_start: list[str] = []
        for idx, f in enumerate(out):
            times = _inside_times(f, area, guarded, wind)
            if len(times) == 0 or times.max() < area.t_start or times.min() > area.t_end:
                continue
            if f.t_entry <= area.t_start and _inside_at(f, area, at_edge, area.t_start, wind):
                inside_at_start.append(f.callsign)
                continue
            try:
                if f.t_entry < area.t_start:
                    route, start = _split_at(f, area.t_start, wind)
                else:
                    route, start = list(f.route), 0
            except RerouteError as exc:
                warnings.append(f"{f.callsign}: not rerouted around blocked area {area.id}: {exc}")
                continue
            cands.append(_Candidate(idx, route, start))
        if inside_at_start:
            warnings.append(
                f"{area.id}: {len(inside_at_start)} flight(s) planned inside the area (or at its edge) when it "
                "becomes active "
                f"keep their route: {', '.join(inside_at_start)}"
            )
        for c in cands:
            _describe(c, area_local, area.margin_nm, center)
        _assign_lanes(cands)
        for c in cands:
            f = out[c.index]
            try:
                head = c.route[:c.start]
                new = head + avoid(c.route[c.start:], area.polygon, area.margin_nm + c.extra_nm, center,
                                   side=c.side)
            except RerouteError as exc:
                warnings.append(f"{f.callsign}: not rerouted around blocked area {area.id}: {exc}")
                continue
            moved = replace(f, route=new, planned_route=f.planned_route or f.route)
            late = _inside_times(moved, area, area.polygon, wind)
            if len(late) and late.max() >= area.t_start and late.min() <= area.t_end:
                warnings.append(f"{f.callsign}: not rerouted around blocked area {area.id}: the detour still "
                                "enters the area")
                continue
            out[c.index] = moved
            rerouted[area.id].append(f.callsign)
    return out, rerouted


# --- labels --------------------------------------------------------------------------------------------

def area_hotspot(area: BlockedArea, airspace: Airspace, settle_s: float, intensity: float,
                 callsigns: list[str], params: dict) -> Hotspot:
    """The ring around the area (grown by RING_NM, minus the area) clipped to the airspace, over the area's
    levels; from a mid-run closure until the flow has settled, otherwise the whole active window."""
    area_local = local_polygon(area.polygon, airspace.center)
    ring = latlon_polygon(area_local.buffer(RING_NM, quad_segs=12).difference(area_local), airspace.center)
    ring = ring.intersection(airspace.polygon)
    if not isinstance(ring, Polygon):  # the area splits the clipped ring: label the area with it
        ring = latlon_polygon(area_local.buffer(RING_NM, quad_segs=12), airspace.center).intersection(airspace.polygon)
    t1 = min(area.t_end, area.t_start + settle_s) if area.t_start > 0 else area.t_end
    return Hotspot(
        id=area.id, block_id=area.id, drivers=["blocked_area"], polygon=ring,
        fl_min=area.fl_min, fl_max=area.fl_max, t_start=area.t_start, t_end=t1,
        intensity=intensity, params=params, callsigns=list(callsigns),
    )


def prune_hotspots(hotspots: list[Hotspot], flights: list[Flight], moved: set[str], wind: Wind | None,
                   warnings: list[str]) -> list[Hotspot]:
    """Take rerouted flights out of the hotspots their planned route no longer passes through (polygon, level
    band and window); drop a hotspot left with no flights, with a warning."""
    by_cs = {f.callsign: f for f in flights}
    kept = []
    for h in hotspots:
        gone = [cs for cs in h.callsigns if cs in moved
                and not planned_inside(by_cs[cs], h.polygon, h.fl_min, h.fl_max, h.t_start, h.t_end, wind)]
        if gone:
            h.callsigns = [cs for cs in h.callsigns if cs not in gone]
            h.params["n_rerouted_out"] = h.params.get("n_rerouted_out", 0) + len(gone)
            if not h.callsigns:
                warnings.append(f"{h.id}: hotspot dropped: every flight in it was rerouted around a blocked area")
                continue
        kept.append(h)
    return kept

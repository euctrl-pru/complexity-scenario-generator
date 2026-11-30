"""Blocked areas: reroute flights planned through an active area around it, and label where that happens.

All geometry is worked in local NM around the airspace centre (`geo.to_local`), the frame routes are
built in, and converted back with `geo.to_latlon`, so a route point that is kept comes back unchanged.

A detour is the taut string around the convex hull of the area buffered by its margin: from a point on
the route at most LEAD_NM before the hull, tangent to the hull, along it, and tangent to a point at most
LEAD_NM after it. Flights already en route when a closure starts divert from their planned position at that time.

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
LANE_LEVEL_FL = 10  # flights less than this apart vertically (1000 ft) share lanes
LANE_SEP_NM = 10.0  # opposite-direction lanes on one side are at least this far apart
NEIGHBOUR_NM = 6.0  # a flight not rerouted this close to a detour's lane is moved out into its own lane
RING_BEYOND_LANE_NM = 5.0  # an area's label reaches this far beyond its outermost detour lane
GROUP_TOL_NM = 0.1  # areas leaving exactly two margins between their grown shapes stay separate
_EPS_NM = 1e-4
_TOUCH_NM = 1e-3  # a leg this close to the obstacle's edge only touches it
_MAX_PASSES = 4
LEAD_NM = 30.0  # a detour leaves its route at most this far before the area (and rejoins this far after)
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
    """String-pull of `path` (wrapping one side of a convex obstacle): from each kept point, jump to the
    furthest later point it sees."""
    out, cur = [path[0]], 0
    while cur < len(path) - 1:
        nxt = next((k for k in range(len(path) - 1, cur + 1, -1)
                    if not inner.intersects(LineString([path[cur], path[k]]))), cur + 1)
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


def _point_on_leg(route: list[RoutePoint], xy, k: int, along_nm: float, center) -> RoutePoint:
    """A plain route point `along_nm` from route[k] on leg k, at the planning model's level there."""
    (ax, ay), (bx, by) = xy[k], xy[k + 1]
    frac = along_nm / max(math.dist(xy[k], xy[k + 1]), 1e-9)
    lat, lon = geo.to_latlon(center, ax + (bx - ax) * frac, ay + (by - ay) * frac)
    fl_a = _carried(route, k)
    fl_b = fl_a if route[k + 1].fl is None else route[k + 1].fl
    step = min(along_nm * CLIMB_FT_PER_NM / 100.0, abs(fl_b - fl_a))
    return RoutePoint(lat, lon, int(round(fl_a + math.copysign(step, fl_b - fl_a))) if fl_b != fl_a else fl_a)


def _lead_points(route, xy, i: int, j: int, obstacle: Polygon, center) -> list[RoutePoint] | None:
    """The route with a point LEAD_NM before the detour's obstacle on leg i and LEAD_NM after it on leg j
    where the kept points are further away (so detours start and end near the area, and lanes on one side
    stay apart), or None when there is nothing to add. Legs flown at a commanded rate are not split."""
    e = min(_points(LineString([xy[i], xy[i + 1]]).intersection(obstacle)), key=lambda p: math.dist(p, xy[i]))
    x = max(_points(LineString([xy[j], xy[j + 1]]).intersection(obstacle)), key=lambda p: math.dist(p, xy[j]))
    out = list(route)
    added = False
    if math.dist(x, xy[j + 1]) > LEAD_NM + 1 and route[j + 1].vs_fpm is None:
        out.insert(j + 1, _point_on_leg(route, xy, j, math.dist(xy[j], x) + LEAD_NM, center))
        added = True
    if math.dist(xy[i], e) > LEAD_NM + 1 and route[i + 1].vs_fpm is None:
        out.insert(i + 1, _point_on_leg(route, xy, i, math.dist(xy[i], e) - LEAD_NM, center))
        added = True
    return out if added else None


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
    for _ in range(3 * _MAX_PASSES):
        xy = [geo.to_local(center, p.lat, p.lon) for p in route]
        margin = margin_nm
        run = _first_run(xy, _obstacle(area_local, margin))
        if run is None:
            return route
        for _ in range(_MAX_PASSES):  # a kept end point inside the margin: shrink it
            i, j = run
            near = min(area_local.distance(Point(xy[i])), area_local.distance(Point(xy[j + 1])))
            # The obstacle is slightly larger than the margin (its outline is simplified): an end point in
            # that sliver is inside it too, and a detour cannot start there.
            inner = _obstacle(area_local, margin).buffer(-_TOUCH_NM)
            if near >= margin and not (inner.contains(Point(xy[i])) or inner.contains(Point(xy[j + 1]))):
                break
            margin = min(near, margin) - MIN_MARGIN_NM
            if margin < 0:
                raise RerouteError("the route starts or ends inside the area")
            run = _first_run(xy, _obstacle(area_local, margin))
            if run is None:
                return route
        else:
            raise RerouteError("the route runs along the edge of the area")
        i, j = run
        lead = _lead_points(route, xy, i, j, _obstacle(area_local, margin), center)
        if lead is not None:
            route = lead
            continue
        pts, side_taken = _around(xy, i, j, _obstacle(area_local, margin), side)
        side = side_taken  # later runs through the same area pass it the same way
        route = route[:i + 1] + _detour_points(route, xy, i, j, pts, center) + route[j + 1:]
    raise RerouteError("the route still crosses the area after rerouting")


# --- flights -------------------------------------------------------------------------------------------

@dataclass
class _Group:
    """Areas avoided together: their margin-grown shapes overlap or leave less than two margins between them,
    and their level bands and windows overlap."""

    areas: list[BlockedArea]
    local: object  # union of the areas in local NM
    margin_nm: float

    @property
    def polygon(self):
        return self.areas[0].polygon if len(self.areas) == 1 else shapely.union_all([a.polygon for a in self.areas])


@dataclass
class _Candidate:
    index: int
    route: list[RoutePoint]  # with the diversion point at the closure time, if en route
    start: int  # route[start:] is rerouted
    met: list[str]  # ids of the group's areas the flight is planned through (or within the margin of)
    side: str = "left"  # side of the area passed, as flown
    track_deg: float = 0.0  # canonical track (0..180) of the leg nearest the area
    reverse: bool = False  # flown against the canonical track
    offset_nm: float = 0.0  # lateral distance from the area centre on the passing side (canonical frame)
    level: float = 0.0
    clear_nm: float = 0.0  # distance of the leg nearest the areas from them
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


def _meets(times: np.ndarray, area: BlockedArea) -> bool:
    return bool(len(times)) and times.max() >= area.t_start and times.min() <= area.t_end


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
    if not times[0] <= t < times[-1]:
        raise RerouteError("it is not on its route at the closure time")
    k = next(i for i in range(len(times) - 1) if times[i] <= t < times[i + 1])
    if t - times[k] < 1e-6:
        return list(route), k
    b = route[k + 1]
    if b.vs_fpm is not None and b.fl is not None and b.fl != _carried(route, k):
        raise RerouteError("it is on a commanded level change at the closure time")
    lat, lon = (float(v[0]) for v in positions_at(f, np.array([t]), wind))
    fl = int(round(float(levels_at(f, np.array([t]), wind)[0])))
    return list(route[:k + 1]) + [RoutePoint(lat, lon, fl)] + list(route[k + 1:]), k + 1


def _describe(c: _Candidate, group: _Group, center, choose_side: bool) -> None:
    """Fill track, level, side and lateral offset from the leg nearest the group's areas. The side passed is
    the shorter detour's for a flight through the margin, else the side the flight already passes on."""
    xy = [geo.to_local(center, p.lat, p.lon) for p in c.route[c.start:]]
    legs = [LineString([a, b]) for a, b in zip(xy, xy[1:])]
    i = min(range(len(legs)), key=lambda k: legs[k].distance(group.local))
    (ax, ay), (bx, by) = xy[i], xy[i + 1]
    length = math.hypot(bx - ax, by - ay) or 1.0
    ux, uy = (bx - ax) / length, (by - ay) / length
    track = math.degrees(math.atan2(ux, uy)) % 360.0
    c.reverse = track >= 180.0
    c.track_deg = track % 180.0
    c.level = _carried(c.route[c.start:], i)
    c.clear_nm = legs[i].distance(group.local)
    cx, cy = group.local.centroid.x, group.local.centroid.y
    left_of_centre = (ax - cx) * -uy + (ay - cy) * ux  # > 0: the leg passes left of the centre, as flown
    side = "left" if left_of_centre >= 0 else "right"
    if choose_side:
        run = _first_run(xy, _obstacle(group.local, group.margin_nm))
        if run is not None:
            _, side = _around(xy, *run, _obstacle(group.local, group.margin_nm), None)
    c.side = side
    own = left_of_centre if side == "left" else -left_of_centre
    c.offset_nm = own  # distance on the passing side, the same in either frame


def _canonical_side(c: _Candidate) -> str:
    if not c.reverse:
        return c.side
    return "right" if c.side == "left" else "left"


def _clusters(values: list[float], gap: float, period: float | None = None) -> list[int]:
    """Cluster label per value: sorted values join a cluster while within `gap` of its last member (with
    wrap-around when `period` is given)."""
    order = sorted(range(len(values)), key=lambda k: values[k])
    labels = [0] * len(values)
    label = 0
    for n, k in enumerate(order):
        if n and values[k] - values[order[n - 1]] > gap:
            label += 1
        labels[k] = label
    if period is not None and len(order) > 1 and values[order[0]] + period - values[order[-1]] <= gap:
        labels = [0 if lab == label else lab for lab in labels]
    return labels


def _lane_groups(cands: list[_Candidate]) -> dict[tuple, list[_Candidate]]:
    """Flights sharing lanes: similar canonical track, same canonical side, levels chained less than
    LANE_LEVEL_FL apart (vertically separated flights never push each other out)."""
    tracks = _clusters([c.track_deg for c in cands], SAME_TRACK_DEG, 180.0)
    levels = _clusters([c.level for c in cands], LANE_LEVEL_FL - 1e-6)
    groups: dict[tuple, list[_Candidate]] = {}
    for c, t, lv in zip(cands, tracks, levels):
        groups.setdefault((t, _canonical_side(c), lv), []).append(c)
    return groups


def _assign_lanes(cands: list[_Candidate]) -> None:
    """extra_nm per flight. Within a lane group, flights in one direction keep their lateral distances from
    the innermost; the other direction's flights are shifted out until they are LANE_SEP_NM beyond."""
    for group in _lane_groups(cands).values():
        by_dir = [[c for c in group if c.reverse == d] for d in (False, True)]
        by_dir = sorted((d for d in by_dir if d), key=lambda d: min(c.offset_nm for c in d))
        base = min(c.offset_nm for c in group)
        outer = None
        for flights in by_dir:
            low = min(c.offset_nm for c in flights)
            shift = 0.0 if outer is None else max(0.0, outer + LANE_SEP_NM - (low - base))
            for c in flights:
                c.extra_nm = max(0.0, c.offset_nm - base + shift)
            outer = max(c.extra_nm for c in flights)


def _form_groups(areas: list[BlockedArea], center) -> list[_Group]:
    local = [local_polygon(a.polygon, center) for a in areas]
    parent = list(range(len(areas)))

    def find(k):
        while parent[k] != k:
            k = parent[k]
        return k

    for i in range(len(areas)):
        for j in range(i + 1, len(areas)):
            a, b = areas[i], areas[j]
            margin = max(a.margin_nm, b.margin_nm)
            gap = local[i].distance(local[j]) - a.margin_nm - b.margin_nm
            together = (gap < 2 * margin - GROUP_TOL_NM and a.fl_min <= b.fl_max and b.fl_min <= a.fl_max
                        and a.t_start <= b.t_end and b.t_start <= a.t_end)
            if together:
                parent[find(j)] = find(i)
    members: dict[int, list[int]] = {}
    for k in range(len(areas)):
        members.setdefault(find(k), []).append(k)
    return [_Group([areas[k] for k in ks], shapely.union_all([local[k] for k in ks]),
                   max(areas[k].margin_nm for k in ks)) for ks in sorted(members.values())]


def _same_route(a: list[RoutePoint], b: list[RoutePoint]) -> bool:
    return [(p.lat, p.lon, p.fl) for p in a] == [(p.lat, p.lon, p.fl) for p in b]


def apply_blocked_areas(
    flights: list[Flight], areas: list[BlockedArea], airspace: Airspace, wind: Wind | None,
    warnings: list[str] | None = None, ring_nm: dict[str, float] | None = None,
) -> tuple[list[Flight], dict[str, list[str]]]:
    """Reroute the flights planned through each area, or within its margin, while it is active. Returns the
    flights and, per area id, the callsigns whose route changed because of it.

    Areas close together (see `_Group`) are avoided as one obstacle, the hull of the group. A flight planned
    inside an area when it becomes active is left alone; one that cannot be rerouted safely (a hold or a
    commanded level change through the area) is too. Flights near a detour's lane on the same side and level
    are moved out into their own lanes. After all areas, a flight whose new route still crosses any active
    area is put back on its original route. Every case is appended to `warnings`. A rerouted flight's
    `planned_route` is its route before any rerouting. `ring_nm`, when given, receives per area the distance
    its label must reach from it to cover every detour.
    """
    warnings = [] if warnings is None else warnings
    ring_nm = {} if ring_nm is None else ring_nm
    center = airspace.center
    original = list(flights)
    out = list(flights)
    rerouted: dict[str, list[str]] = {a.id: [] for a in areas}
    airspace_local = local_polygon(airspace.polygon, center)
    for group in _form_groups(areas, center):
        _reroute_group(group, out, wind, center, warnings, rerouted)
    # A detour can run into another area: put such flights back on their planned route.
    for k, f in enumerate(out):
        if f is original[k]:
            continue
        hit = next((a for a in areas if _meets(_inside_times(f, a, a.polygon, wind), a)), None)
        if hit is not None:
            out[k] = original[k]
            for ids in rerouted.values():
                if f.callsign in ids:
                    ids.remove(f.callsign)
            warnings.append(f"{f.callsign}: could not be rerouted around blocked area {hit.id}; it keeps its "
                            "planned route")
    ring_nm.update(_ring_sizes(out, areas, rerouted, airspace_local, center))
    return out, rerouted


def _reroute_group(group: _Group, out: list[Flight], wind, center, warnings, rerouted) -> None:
    margin = group.margin_nm
    t0, t1 = min(a.t_start for a in group.areas), max(a.t_end for a in group.areas)
    cands: list[_Candidate] = []
    inside_at_start: dict[str, list[str]] = {}
    handled: set[int] = set()  # flights planned through the areas, rerouted or not: never moved as neighbours
    for idx, f in enumerate(out):
        met = []
        for a in group.areas:
            a_local = local_polygon(a.polygon, center)
            guarded = latlon_polygon(a_local.buffer(margin, quad_segs=12), center)
            if _meets(_inside_times(f, a, guarded, wind), a):
                met.append(a)
        if not met:
            continue
        handled.add(idx)
        inside = [a for a in met if f.t_entry <= a.t_start and _inside_at(
            f, a, latlon_polygon(local_polygon(a.polygon, center).buffer(MIN_MARGIN_NM, quad_segs=12), center),
            a.t_start, wind)]
        if inside:
            for a in inside:
                inside_at_start.setdefault(a.id, []).append(f.callsign)
            continue
        cand = _split(f, idx, min(a.t_start for a in met), [a.id for a in met], wind, warnings, group)
        if cand is not None:
            cands.append(cand)
    for area_id, callsigns in inside_at_start.items():
        warnings.append(
            f"{area_id}: {len(callsigns)} flight(s) planned inside the area (or at its edge) when it becomes "
            f"active keep their route: {', '.join(callsigns)}"
        )
    if not cands:
        return
    for c in cands:
        _describe(c, group, center, choose_side=True)
    _assign_lanes(cands)
    _add_neighbours(cands, handled, group, out, wind, center, t0, t1, warnings)
    for c in cands:
        f = out[c.index]
        try:
            tail = avoid(c.route[c.start:], group.polygon, margin + c.extra_nm, center, side=c.side)
        except RerouteError as exc:
            warnings.append(f"{f.callsign}: not rerouted around blocked area {c.met[0]}: {exc}")
            continue
        if _same_route(tail, c.route[c.start:]):
            continue  # clear of the detour obstacle: its route does not change
        new = c.route[:c.start] + tail
        moved = replace(f, route=new, planned_route=f.planned_route or f.route)
        late = next((a for a in group.areas if _meets(_inside_times(moved, a, a.polygon, wind), a)), None)
        if late is not None:
            warnings.append(f"{f.callsign}: not rerouted around blocked area {late.id}: the detour still "
                            "enters the area")
            continue
        out[c.index] = moved
        # labelled by every area of the group it was planned through, or whose band holds its level and
        # whose surroundings its detour passes
        detour = LineString([geo.to_local(center, p.lat, p.lon) for p in new[c.start:]])
        reach = margin + c.extra_nm + RING_BEYOND_LANE_NM
        for a in group.areas:
            if a.id in c.met or (len(group.areas) > 1 and a.fl_min <= c.level <= a.fl_max
                                 and detour.distance(local_polygon(a.polygon, center)) <= reach):
                rerouted[a.id].append(f.callsign)


OFF_ROUTE_NM = 3.0  # a rerouted flight further than this from its planned route is on its detour
DETOUR_STEP_NM = 0.5


def off_route_points(f: Flight, center) -> np.ndarray:
    """Local (x, y) points every DETOUR_STEP_NM along the rerouted route that lie more than OFF_ROUTE_NM off
    its planned route (the planned route's points are joined by straight local legs, as the route's are)."""
    planned = LineString([geo.to_local(center, p.lat, p.lon) for p in f.planned_route])
    line = LineString([geo.to_local(center, p.lat, p.lon) for p in f.route])
    n = max(2, int(line.length / DETOUR_STEP_NM) + 1)
    pts = shapely.line_interpolate_point(line, np.linspace(0.0, line.length, n))
    far = shapely.distance(pts, planned) > OFF_ROUTE_NM
    return shapely.get_coordinates(pts[far])


def _ring_sizes(flights: list[Flight], areas: list[BlockedArea], rerouted: dict[str, list[str]],
                airspace_local, center) -> dict[str, float]:
    """Per area, the distance its label must reach: RING_BEYOND_LANE_NM beyond the farthest off-route point
    (inside the airspace) of the flights it lists, each point counted for the nearest of the flight's areas;
    at least RING_NM."""
    local = {a.id: local_polygon(a.polygon, center) for a in areas}
    owners: dict[str, list[str]] = {}
    for area_id, callsigns in rerouted.items():
        for cs in callsigns:
            owners.setdefault(cs, []).append(area_id)
    far = {a.id: 0.0 for a in areas}
    for f in flights:
        if f.callsign not in owners:
            continue
        xy = off_route_points(f, center)
        if not len(xy):
            continue
        pts = shapely.points(xy)
        pts = pts[shapely.contains(airspace_local, pts)]
        if not len(pts):
            continue
        ids = owners[f.callsign]
        dist = np.column_stack([shapely.distance(pts, local[i]) for i in ids])
        nearest = dist.argmin(axis=1)
        for k, area_id in enumerate(ids):
            mine = dist[nearest == k, k]
            if len(mine):
                far[area_id] = max(far[area_id], float(mine.max()))
    return {area_id: max(RING_NM, d + RING_BEYOND_LANE_NM) for area_id, d in far.items()}


def _split(f: Flight, idx: int, t_start: float, met: list[str], wind, warnings, group) -> _Candidate | None:
    try:
        if f.t_entry < t_start:
            route, start = _split_at(f, t_start, wind)
        else:
            route, start = list(f.route), 0
    except RerouteError as exc:
        warnings.append(f"{f.callsign}: not rerouted around blocked area {met[0] if met else group.areas[0].id}: "
                        f"{exc}")
        return None
    return _Candidate(idx, route, start, met)


def _add_neighbours(cands: list[_Candidate], handled: set[int], group: _Group, out: list[Flight], wind, center,
                    t0: float, t1: float, warnings) -> None:
    """Move flights out of the way of the detours: a flight not rerouted that passes the group on the side
    and at the level of a lane group, within LANE_SEP_NM of its outermost lane, while the areas are active,
    joins that lane group (outward, keeping its distance), until no more flights join. Only flights inside
    the nearest area's level band and less than 1000 ft from a flight of that lane group are moved."""
    taken = {c.index for c in cands}
    skip = set(handled)
    fl_min = min(a.fl_min for a in group.areas)
    fl_max = max(a.fl_max for a in group.areas)
    for _ in range(_MAX_PASSES * 2):
        reach = group.margin_nm + max(c.extra_nm for c in cands) + NEIGHBOUR_NM
        region = latlon_polygon(group.local.buffer(reach, quad_segs=12), center)
        near = []
        for idx, f in enumerate(out):
            if idx in skip:
                continue
            ts, lat, lon, fl = _samples(f, wind)
            sel = (ts >= t0) & (ts <= t1) & (fl >= fl_min) & (fl <= fl_max)
            if not (sel.any() and shapely.contains_xy(region, lon[sel], lat[sel]).any()):
                continue
            c = _split(f, idx, max(t0, f.t_entry), [], wind, warnings, group)
            if c is None:
                continue
            _describe(c, group, center, choose_side=False)
            near.append(c)
        joining = []
        for members in _lane_groups(cands + near).values():
            lanes = [c for c in members if c.index in taken]
            if not lanes:
                continue
            outer = group.margin_nm + max(c.extra_nm for c in lanes)
            for c in members:
                if c.index in taken or c.clear_nm >= outer + NEIGHBOUR_NM:
                    continue
                area = _nearest_area(c, group, center)
                if not area.fl_min <= c.level <= area.fl_max:
                    continue  # outside the band: the detours cannot reach it
                if min(abs(c.level - lane.level) for lane in lanes) >= LANE_LEVEL_FL:
                    continue  # vertically separated from every lane
                c.met = [area.id]
                joining.append(c)
        if not joining:
            return
        for c in joining:
            cands.append(c)
            taken.add(c.index)
            skip.add(c.index)
        _assign_lanes(cands)


def _nearest_area(c: _Candidate, group: _Group, center) -> BlockedArea:
    line = LineString([geo.to_local(center, p.lat, p.lon) for p in c.route[c.start:]])
    return min(group.areas, key=lambda a: line.distance(local_polygon(a.polygon, center)))


# --- labels --------------------------------------------------------------------------------------------

def rejoin_time(f: Flight, wind: Wind | None) -> float:
    """Planned time a rerouted flight is back on its planned route: at its last route point that is not one
    of the planned route's points (the point where its last detour rejoins)."""
    planned = {(p.lat, p.lon) for p in f.planned_route}
    new = [k for k, p in enumerate(f.route) if (p.lat, p.lon) not in planned]
    return leg_times(f, wind)[new[-1]] if new else f.t_entry


def area_hotspot(area: BlockedArea, airspace: Airspace, settle_s: float, intensity: float,
                 callsigns: list[str], params: dict, ring_nm: float = RING_NM,
                 others: list[BlockedArea] = (), t_end: float | None = None) -> Hotspot:
    """The ring around the area (grown by `ring_nm`, minus the area and any `others`) clipped to the
    airspace, over the area's levels, for the area's whole active window or until `t_end` when later (the
    last rerouted flight back on its route). The transient after a mid-run closure is recorded as
    `params["settle_until"]` (None for an area closed from the start)."""
    area_local = local_polygon(area.polygon, airspace.center)
    holes = shapely.union_all([area_local] + [local_polygon(b.polygon, airspace.center) for b in others])
    grown = area_local.buffer(ring_nm, quad_segs=12)
    ring = latlon_polygon(grown.difference(holes), airspace.center).intersection(airspace.polygon)
    if not isinstance(ring, Polygon):  # the areas split the clipped ring: label the areas with it
        ring = latlon_polygon(grown, airspace.center).intersection(airspace.polygon)
    return Hotspot(
        id=area.id, block_id=area.id, drivers=["blocked_area"], polygon=ring,
        fl_min=area.fl_min, fl_max=area.fl_max, t_start=area.t_start,
        t_end=area.t_end if t_end is None else max(area.t_end, t_end),
        intensity=intensity,
        params={**params, "ring_nm": ring_nm, "no_drift_check": True,
                "settle_until": min(area.t_end, area.t_start + settle_s) if area.t_start > 0 else None},
        callsigns=list(callsigns),
    )


# Working keys in a hotspot's params while a plan is composed: the callsigns behind the counts
# `n_rerouted_out` and `n_moved_out`, so that the counts can follow the flights the creation rule drops later
# (see `compose.label_sanity`, which removes the keys).
REROUTED_OUT = "_rerouted_out"
MOVED_OUT = "_moved_out"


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
            h.params.setdefault(REROUTED_OUT, []).extend(gone)
            if not h.callsigns:
                warnings.append(f"{h.id}: hotspot dropped: every flight in it was rerouted around a blocked area")
                continue
        kept.append(h)
    return kept

"""Constant-speed planning estimate. Used for scheduling only, never exported as traffic."""

from __future__ import annotations

import math

import numpy as np
from openap import aero

from csgen.geo import EARTH_RADIUS_NM, bearing_deg, destination, distance_nm
from csgen.model import Flight, RoutePoint, Wind

# minisky's VNAV climbs and descends along a fixed path of 3000 ft per 10 NM, so the vertical speed is
# proportional to groundspeed (about 2250 ft/min at 450 kt). Calibrated against minisky 0.0.2 for the
# A320, B738, B38M and A333 between FL290 and FL390: level changes end within 1 NM of this estimate.
CLIMB_FT_PER_NM = 300.0
DESCENT_FT_PER_NM = 300.0


def groundspeed_kt(
    fl: int, mach: float | None, cas_kt: float | None, wind: Wind | None = None, track_deg: float = 0
) -> float:
    """Groundspeed in knots; CAS wins over Mach when both are given. Wind blows *from* its direction."""
    h_m = fl * 100 * aero.ft
    if cas_kt is not None:
        tas_kt = aero.cas2tas(cas_kt * aero.kts, h_m) / aero.kts
    elif mach is not None:
        tas_kt = aero.mach2tas(mach, h_m) / aero.kts
    else:
        raise ValueError("a speed (mach or cas_kt) is required")
    tas_kt = float(tas_kt)
    if wind is None:
        return tas_kt
    blowing_to = wind.direction_deg + 180.0
    return tas_kt + wind.speed_kt * math.cos(math.radians(track_deg - blowing_to))


def _legs(route: list[RoutePoint], wind: Wind | None) -> list[tuple[int, float]]:
    """(level at the start, groundspeed) of each leg; level and speed carry over from earlier points."""
    if route[0].fl is None or (route[0].mach is None and route[0].cas_kt is None):
        raise ValueError("route[0] needs a level and a speed")
    legs = []
    fl, mach, cas = route[0].fl, route[0].mach, route[0].cas_kt
    for a, b in zip(route, route[1:]):
        if a.fl is not None:
            fl = a.fl
        if a.mach is not None or a.cas_kt is not None:
            mach, cas = a.mach, a.cas_kt
        track = bearing_deg(a.lat, a.lon, b.lat, b.lon)
        legs.append((fl, groundspeed_kt(fl, mach, cas, wind, track)))
    return legs


def vertical_rate_fpm(fl_from: int, fl_to: int, gs_kt: float, vs_fpm: float | None = None) -> float:
    """Climb or descent rate (positive) at groundspeed `gs_kt`, or the commanded rate `vs_fpm` if given."""
    if vs_fpm is not None:
        return abs(vs_fpm)
    gradient = CLIMB_FT_PER_NM if fl_to > fl_from else DESCENT_FT_PER_NM
    return gradient * gs_kt / 60.0


def turn_cut_nm(a: RoutePoint, b: RoutePoint, c: RoutePoint) -> float:
    """Path saved at fly-turn point `b` between legs a->b and b->c: the arc of radius b.turn_radius_nm
    replaces the two tangent segments of length r * tan(turn / 2)."""
    if b.turn_radius_nm is None:
        return 0.0
    change = bearing_deg(b.lat, b.lon, c.lat, c.lon) - bearing_deg(a.lat, a.lon, b.lat, b.lon)
    turn = abs((change + 180.0) % 360.0 - 180.0)
    theta = math.radians(min(turn, 179.0))
    return b.turn_radius_nm * (2.0 * math.tan(theta / 2.0) - theta)


def _flown_nm(route: list[RoutePoint], i: int) -> float:
    """Planned path length of leg i (route[i] -> route[i + 1]): a fly-turn point's cut corner is taken off
    the leg into it, so the estimate reaches the point's time where the aircraft rolls out of the turn."""
    a, b = route[i], route[i + 1]
    dist = distance_nm(a.lat, a.lon, b.lat, b.lon)
    if i + 2 < len(route):
        dist = max(0.0, dist - turn_cut_nm(a, b, route[i + 2]))
    return dist


def route_times(route: list[RoutePoint], wind: Wind | None = None, t0: float = 0.0) -> list[float]:
    """Absolute time at each route point for a flight at route[0] at `t0`."""
    times = [t0]
    for i, ((a, b), (fl, gs)) in enumerate(zip(zip(route, route[1:]), _legs(route, wind))):
        horizontal = _flown_nm(route, i) / gs * 3600
        vertical = _vertical_time(fl, b.fl, gs, b.vs_fpm)
        times.append(times[-1] + max(horizontal, vertical))
    return times


def _vertical_time(fl_from: int, fl_to: int | None, gs_kt: float, vs_fpm: float | None = None) -> float:
    if fl_to is None or fl_to == fl_from:
        return 0.0
    return abs(fl_to - fl_from) * 100 / vertical_rate_fpm(fl_from, fl_to, gs_kt, vs_fpm) * 60


def leg_times(flight: Flight, wind: Wind | None = None) -> list[float]:
    return route_times(flight.route, wind, flight.t_entry)


def t_end(flight: Flight, wind: Wind | None = None) -> float:
    return leg_times(flight, wind)[-1]


def positions_at(flight: Flight, ts: np.ndarray, wind: Wind | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(lat, lon) arrays at times `ts` within [t_entry, t_end]: `position_at` for many times at once,
    with the leg times computed once."""
    route = flight.route
    ts = np.asarray(ts, dtype=float)
    if len(route) < 2:
        return np.full(len(ts), route[0].lat), np.full(len(ts), route[0].lon)
    times = np.asarray(leg_times(flight, wind))
    n_legs = len(route) - 1
    leg = np.minimum(np.searchsorted(times[1:], ts, side="left"), n_legs - 1)  # first leg ending at or after t
    start, end = times[leg], times[leg + 1]
    span = end - start
    dt = np.clip(ts - start, 0.0, span)
    frac = np.where(span > 0, dt / np.where(span > 0, span, 1.0), 1.0)
    a_lat = np.array([p.lat for p in route[:-1]])[leg]
    a_lon = np.array([p.lon for p in route[:-1]])[leg]
    brg = np.array([bearing_deg(a.lat, a.lon, b.lat, b.lon) for a, b in zip(route, route[1:])])[leg]
    dist = np.array([_flown_nm(route, i) for i in range(n_legs)])[leg] * frac
    return _destinations(a_lat, a_lon, brg, dist)


def levels_at(flight: Flight, ts: np.ndarray, wind: Wind | None = None) -> np.ndarray:
    """Planned flight level at times `ts` within [t_entry, t_end] (vectorised `position_at` level)."""
    route = flight.route
    ts = np.asarray(ts, dtype=float)
    out = np.full(len(ts), float(route[0].fl))
    if len(route) < 2:
        return out
    times = leg_times(flight, wind)
    for i, (fl_now, gs) in enumerate(_legs(route, wind)):
        b = route[i + 1]
        last = i == len(route) - 2
        sel = (ts >= times[i]) & ((ts <= times[i + 1]) | last)
        if not sel.any():
            continue
        if b.fl is None or b.fl == fl_now:
            out[sel] = fl_now
            continue
        dt = np.clip(ts[sel] - times[i], 0.0, times[i + 1] - times[i])
        step = np.minimum(dt * vertical_rate_fpm(fl_now, b.fl, gs, b.vs_fpm) / 60 / 100, abs(b.fl - fl_now))
        out[sel] = fl_now + math.copysign(1.0, b.fl - fl_now) * step
    return out


def _destinations(lat, lon, bearing, dist_nm) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised `geo.destination`."""
    p1, lam1 = np.radians(lat), np.radians(lon)
    th = np.radians(bearing)
    d = dist_nm / EARTH_RADIUS_NM
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(th))
    lam2 = lam1 + np.arctan2(np.sin(th) * np.sin(d) * np.cos(p1), np.cos(d) - np.sin(p1) * np.sin(p2))
    return np.degrees(p2), (np.degrees(lam2) + 540.0) % 360.0 - 180.0


def position_at(flight: Flight, t: float, wind: Wind | None = None) -> tuple[float, float, float] | None:
    """(lat, lon, fl) at time `t`, or None before entry or after the last route point."""
    times = leg_times(flight, wind)
    if t < times[0] or t > times[-1]:
        return None
    route = flight.route
    for i, (fl_now, gs) in enumerate(_legs(route, wind)):
        a, b = route[i], route[i + 1]
        if t > times[i + 1] and i < len(route) - 2:
            continue
        span = times[i + 1] - times[i]
        dt = min(max(t - times[i], 0.0), span)
        frac = dt / span if span > 0 else 1.0
        lat, lon = destination(a.lat, a.lon, bearing_deg(a.lat, a.lon, b.lat, b.lon), _flown_nm(route, i) * frac)
        fl = fl_now
        if b.fl is not None and b.fl != fl_now:
            step = dt * vertical_rate_fpm(fl_now, b.fl, gs, b.vs_fpm) / 60 / 100
            fl = fl_now + math.copysign(min(step, abs(b.fl - fl_now)), b.fl - fl_now)
        return lat, lon, float(fl)
    return route[0].lat, route[0].lon, float(route[0].fl)  # single-point route

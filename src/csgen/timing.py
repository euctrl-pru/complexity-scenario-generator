"""Constant-speed planning estimate. Used for scheduling only, never exported as traffic."""

from __future__ import annotations

import math

from openap import aero

from csgen.geo import bearing_deg, destination, distance_nm
from csgen.model import Flight, RoutePoint, Wind

CLIMB_FPM = 2000
DESCENT_FPM = 2000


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


def route_times(route: list[RoutePoint], wind: Wind | None = None, t0: float = 0.0) -> list[float]:
    """Absolute time at each route point for a flight at route[0] at `t0`."""
    if route[0].fl is None or (route[0].mach is None and route[0].cas_kt is None):
        raise ValueError("route[0] needs a level and a speed")
    times = [t0]
    fl, mach, cas = route[0].fl, route[0].mach, route[0].cas_kt
    for a, b in zip(route, route[1:]):
        if a.fl is not None:
            fl = a.fl
        if a.mach is not None or a.cas_kt is not None:
            mach, cas = a.mach, a.cas_kt
        track = bearing_deg(a.lat, a.lon, b.lat, b.lon)
        horizontal = distance_nm(a.lat, a.lon, b.lat, b.lon) / groundspeed_kt(fl, mach, cas, wind, track) * 3600
        vertical = _vertical_time(fl, b.fl)
        times.append(times[-1] + max(horizontal, vertical))
    return times


def _vertical_time(fl_from: int, fl_to: int | None) -> float:
    if fl_to is None or fl_to == fl_from:
        return 0.0
    rate = CLIMB_FPM if fl_to > fl_from else DESCENT_FPM
    return abs(fl_to - fl_from) * 100 / rate * 60


def leg_times(flight: Flight, wind: Wind | None = None) -> list[float]:
    return route_times(flight.route, wind, flight.t_entry)


def t_end(flight: Flight, wind: Wind | None = None) -> float:
    return leg_times(flight, wind)[-1]


def position_at(flight: Flight, t: float, wind: Wind | None = None) -> tuple[float, float, float] | None:
    """(lat, lon, fl) at time `t`, or None before entry or after the last route point."""
    times = leg_times(flight, wind)
    if t < times[0] or t > times[-1]:
        return None
    route = flight.route
    fl_now = route[0].fl
    for i in range(len(route) - 1):
        a, b = route[i], route[i + 1]
        if a.fl is not None:
            fl_now = a.fl
        if t > times[i + 1] and i < len(route) - 2:
            continue
        span = times[i + 1] - times[i]
        dt = min(max(t - times[i], 0.0), span)
        frac = dt / span if span > 0 else 1.0
        dist = distance_nm(a.lat, a.lon, b.lat, b.lon)
        lat, lon = destination(a.lat, a.lon, bearing_deg(a.lat, a.lon, b.lat, b.lon), dist * frac)
        fl = fl_now
        if b.fl is not None and b.fl != fl_now:
            rate = CLIMB_FPM if b.fl > fl_now else DESCENT_FPM
            step = dt * rate / 60 / 100
            fl = fl_now + math.copysign(min(step, abs(b.fl - fl_now)), b.fl - fl_now)
        return lat, lon, float(fl)
    return route[0].lat, route[0].lon, float(route[0].fl)  # single-point route

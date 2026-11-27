"""Write a plan as minisky scenario commands (`HH:MM:SS.ss>COMMAND` lines). No minisky import."""

from __future__ import annotations

import math
import re

from csgen.compose import t_delete
from csgen.geo import bearing_deg
from csgen.model import Flight, Plan, RoutePoint, Wind
from csgen.timing import leg_times, t_end


# Defence in depth against command injection: whatever the config validation let through, only these command
# verbs are ever written, no line can carry a second command, and names are plain tokens.
ALLOWED_VERBS = frozenset({"ASAS", "RESO", "ZONEDH", "WIND", "CRE", "ADDWPT", "LNAV", "VNAV", "ALT", "DEL"})
_FORBIDDEN = re.compile(r"[\n\r>;]")
_CALLSIGN = re.compile(r"[A-Z0-9]{2,8}")
_TYPECODE = re.compile(r"[A-Z0-9]{2,4}")


# minisky's protected zone is 5 NM and 1000 ft, and it counts aircraft exactly 1000 ft apart (two adjacent
# flight levels) as inside it: floating point decides. A half-height of 999 ft makes that deterministic:
# aircraft at adjacent levels are separated, anything closer than 999 ft is not.
PROTECTED_ZONE_HEIGHT = "ZONEDH 999FT"


def check_command(command: str) -> str:
    """`command` if it is one csgen writes: an allow-listed verb, and no line break, '>' or ';' (which
    would start another command or scenario line). ValueError otherwise."""
    if _FORBIDDEN.search(command):
        raise ValueError(f"unsafe scenario command (line break, '>' or ';'): {command[:60]!r}")
    verb = command.split(" ", 1)[0]
    if verb not in ALLOWED_VERBS:
        raise ValueError(f"scenario command {verb[:20]!r} is not one csgen writes")
    return command


def _check_names(f: Flight) -> None:
    if not _CALLSIGN.fullmatch(f.callsign):
        raise ValueError(f"callsign {f.callsign[:20]!r} is not 2 to 8 capital letters or digits")
    if not _TYPECODE.fullmatch(f.typecode):
        raise ValueError(f"{f.callsign}: aircraft type {f.typecode[:20]!r} is not 2 to 4 capital letters or digits")


def _pos(p: RoutePoint) -> str:
    if not (math.isfinite(p.lat) and math.isfinite(p.lon)):
        raise ValueError(f"route point with a non-finite position ({p.lat}, {p.lon})")
    return f"{p.lat:.5f} {p.lon:.5f}"


def _fl(fl: int) -> str:
    return f"FL{int(fl):03d}"


def _speed(p: RoutePoint) -> str | None:
    """CAS wins over Mach, as in `timing`."""
    if p.cas_kt is not None:
        return f"{round(p.cas_kt, 1):g}KT[CAS]"
    if p.mach is not None:
        return f"M{round(p.mach, 3):g}"
    return None


def _addwpt(callsign: str, p: RoutePoint, with_level: bool = True) -> str:
    cmd = f"ADDWPT {callsign} {_pos(p)}"
    speed = _speed(p)
    if p.fl is not None and with_level:
        cmd += f" {_fl(p.fl)}"
        if speed:
            cmd += f" {speed}"
    elif speed:
        cmd += f",,{speed}"  # empty altitude field
    return cmd


def _waypoint_mode(callsign: str, radius_nm: float | None) -> list[str]:
    if radius_nm is None:
        return [f"ADDWPT {callsign} FLYBY"]
    return [f"ADDWPT {callsign} FLYTURN", f"ADDWPT {callsign} TURNRAD {round(radius_nm, 3):g}NM"]


def _commanded_level_change(f: Flight) -> tuple[int, RoutePoint, int] | None:
    """(index, point, level before) of the route point whose level change is flown at a commanded rate."""
    found, fl = None, f.route[0].fl
    for i, p in enumerate(f.route[1:], start=1):
        if p.fl is not None and p.fl != fl:
            if found is not None:
                raise ValueError(f"{f.callsign}: no level change allowed after the commanded one at route[{found[0]}]")
            if p.vs_fpm is not None:
                found = (i, p, fl)
            fl = p.fl
    return found


def _flight_commands(f: Flight, wind: Wind | None = None) -> list[tuple[float, str]]:
    """(time, command) for one flight: creation and route at t_entry, a commanded level change when due."""
    _check_names(f)
    if len(f.route) < 2:
        raise ValueError(f"{f.callsign}: route needs at least 2 points, got {len(f.route)}")
    p0 = f.route[0]
    if p0.fl is None or _speed(p0) is None:
        raise ValueError(f"{f.callsign}: route[0] needs a level (fl) and a speed (mach or cas_kt)")
    commanded = _commanded_level_change(f)
    hdg = round(bearing_deg(p0.lat, p0.lon, f.route[1].lat, f.route[1].lon)) % 360
    cmds = [f"CRE {f.callsign} {f.typecode} {_pos(p0)} {hdg} {_fl(p0.fl)} {_speed(p0)}"]
    radius = None
    for i, p in enumerate(f.route[1:], start=1):
        if p.turn_radius_nm != radius:
            radius = p.turn_radius_nm
            cmds += _waypoint_mode(f.callsign, radius)
        # From a commanded level change on, levels are left out: VNAV would otherwise start it early.
        cmds.append(_addwpt(f.callsign, p, with_level=commanded is None or i < commanded[0]))
    cmds += [f"LNAV {f.callsign} ON", f"VNAV {f.callsign} ON"]
    timed = [(f.t_entry, c) for c in cmds]
    if commanded is not None:
        i, p, fl_before = commanded
        sign = "-" if p.fl < fl_before else ""
        # ALT disengages VNAV, so the aircraft keeps that level for the rest of its route.
        timed.append((leg_times(f, wind)[i - 1], f"ALT {f.callsign} {_fl(p.fl)} {sign}{round(abs(p.vs_fpm)):d}FT/MIN"))
    return timed


def to_commands(plan: Plan) -> list[tuple[float, str]]:
    """(time in s, command) for the whole plan, sorted by time; ties keep insertion order."""
    o = plan.options
    cmds: list[tuple[float, str]] = [
        (0.0, "ASAS ON"), (0.0, "RESO MVP" if o.resolution else "RESO OFF"), (0.0, PROTECTED_ZONE_HEIGHT),
    ]
    if o.wind is not None:
        lat, lon = plan.airspace.center
        cmds.append((0.0, f"WIND {lat:.5f} {lon:.5f} {o.wind.direction_deg:g} {o.wind.speed_kt:g}KT"))
    for f in plan.flights:
        cmds += _flight_commands(f, o.wind)
        t_del = t_delete(f, plan.airspace, o.wind)
        if t_del <= plan.duration_s:
            cmds.append((t_del, f"DEL {f.callsign}"))
    cmds = [(round(t, 2), check_command(c)) for t, c in cmds]
    return sorted(cmds, key=lambda tc: tc[0])


def _timestamp(t: float) -> str:
    cs = round(t * 100)
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, frac = divmod(rem, 100)
    return f"{h:02d}:{m:02d}:{s:02d}.{frac:02d}"


def to_scn(plan: Plan) -> str:
    return "".join(f"{_timestamp(t)}>{c}\n" for t, c in to_commands(plan))

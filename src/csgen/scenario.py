"""Write a plan as minisky scenario commands (`HH:MM:SS.ss>COMMAND` lines). No minisky import."""

from __future__ import annotations

from csgen.compose import DEL_MARGIN_S
from csgen.geo import bearing_deg
from csgen.model import Flight, Plan, RoutePoint
from csgen.timing import t_end


def _pos(p: RoutePoint) -> str:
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


def _addwpt(callsign: str, p: RoutePoint) -> str:
    cmd = f"ADDWPT {callsign} {_pos(p)}"
    speed = _speed(p)
    if p.fl is not None:
        cmd += f" {_fl(p.fl)}"
        if speed:
            cmd += f" {speed}"
    elif speed:
        cmd += f",,{speed}"  # empty altitude field
    return cmd


def _flight_commands(f: Flight) -> list[str]:
    if len(f.route) < 2:
        raise ValueError(f"{f.callsign}: route needs at least 2 points, got {len(f.route)}")
    p0 = f.route[0]
    if p0.fl is None or _speed(p0) is None:
        raise ValueError(f"{f.callsign}: route[0] needs a level (fl) and a speed (mach or cas_kt)")
    hdg = round(bearing_deg(p0.lat, p0.lon, f.route[1].lat, f.route[1].lon)) % 360
    cmds = [f"CRE {f.callsign} {f.typecode} {_pos(p0)} {hdg} {_fl(p0.fl)} {_speed(p0)}"]
    cmds += [_addwpt(f.callsign, p) for p in f.route[1:]]
    cmds += [f"LNAV {f.callsign} ON", f"VNAV {f.callsign} ON"]
    return cmds


def to_commands(plan: Plan) -> list[tuple[float, str]]:
    """(time in s, command) for the whole plan, sorted by time; ties keep insertion order."""
    o = plan.options
    cmds: list[tuple[float, str]] = [(0.0, "ASAS ON"), (0.0, "RESO MVP" if o.resolution else "RESO OFF")]
    if o.wind is not None:
        lat, lon = plan.airspace.center
        cmds.append((0.0, f"WIND {lat:.5f} {lon:.5f} {o.wind.direction_deg:g} {o.wind.speed_kt:g}KT"))
    for f in plan.flights:
        cmds += [(f.t_entry, c) for c in _flight_commands(f)]
        t_del = t_end(f, o.wind) + DEL_MARGIN_S
        if t_del <= plan.duration_s:
            cmds.append((t_del, f"DEL {f.callsign}"))
    cmds = [(round(t, 2), c) for t, c in cmds]
    return sorted(cmds, key=lambda tc: tc[0])


def _timestamp(t: float) -> str:
    cs = round(t * 100)
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, frac = divmod(rem, 100)
    return f"{h:02d}:{m:02d}:{s:02d}.{frac:02d}"


def to_scn(plan: Plan) -> str:
    return "".join(f"{_timestamp(t)}>{c}\n" for t, c in to_commands(plan))

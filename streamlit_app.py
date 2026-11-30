"""Streamlit page: a thin layer over the csgen library. The look lives in csgen.app_style.

A matched pair (a config with `variants`) is shown as two scopes side by side under one time slider.

Query parameters (optional, harmless for users): `?autorun=1` generates once on a session's first
load (for demo links and screenshots); `&preset=<name>` picks the preset that load starts from.
"""

from __future__ import annotations

import functools
import math
import os
import threading
import time
from datetime import timedelta
from html import escape

import pandas as pd
import pydeck as pdk
import streamlit as st

from csgen import app_help as hlp
from csgen import app_style as sty
from csgen import app_view
from csgen import run as csrun
from csgen.bundle import zip_bundle
from csgen.compose import compose
from csgen.config import ConfigError, list_presets, load_config, load_preset, variant_config, with_overrides
from csgen.model import Airspace
from csgen.sim import SimError

DEFAULT_PRESET = "crossing_flows"
MAP_HEIGHT = 560
PAIR_MAP_HEIGHT = 420  # two scopes side by side: fitted to a ~450 px column at 1280 px
LEADER_S = 120  # speed vector: where each aircraft will be in two minutes
# TextLayer props: pydeck turns plain strings into JS expressions, hence the quoted font family.
# deck.gl's default glyph atlas is ASCII: map texts stay ASCII.
_TEXT = dict(font_family=f'"{sty.MAP_FONT}"')

st.set_page_config(page_title="CSGEN · complexity scenario generator", layout="wide",
                   initial_sidebar_state="expanded")
st.html(sty.CSS)


@st.cache_resource
def _generation_lock() -> threading.Lock:
    return threading.Lock()


# The run cache: process-wide, bounded (2 entries hosted, ~260 MB for two cap-sized runs), each entry dropped
# 30 minutes after it was stored. The cached unit is one run, so a pair takes two entries. Sessions keep only
# the cache keys of what they show (see `_shown`), never the runs: once an entry is evicted nothing holds its
# run, and a session showing it gets the "no longer in memory" state.
# Before a new run is simulated the cache is emptied down to one entry less (`RunCache.make_room`): hosted, at
# most one finished run is resident while another is generated.
HOSTED = os.environ.get("CSGEN_HOSTED") == "1"
CACHE_MAX_ENTRIES = 2 if HOSTED else 4
CACHE_TTL_S = 30 * 60


def _mode() -> str:
    """'HOSTED · cap 250 / 3 h' or 'LOCAL · no cap', for the readout: the cap is off without CSGEN_HOSTED=1,
    and that must show."""
    try:
        return app_view.mode_text(csrun.hosted_cap())
    except ConfigError:
        return "HOSTED · cap misconfigured"


def _cache() -> app_view.RunCache:
    return app_view.run_cache(max_entries=CACHE_MAX_ENTRIES, ttl_s=CACHE_TTL_S)


def _cap_key(cap: csrun.Cap | None) -> tuple[int, float] | None:
    return (cap.max_simultaneous, cap.max_duration_h) if cap else None


def _key(cfg, cap: csrun.Cap | None) -> tuple:
    return (app_view.config_yaml(cfg), _cap_key(cap))


def _simulate(key: tuple, cfg, plan, progress) -> app_view.Generated:
    """Simulate a composed plan into the run cache (call under the generation lock). Room is made first, so
    the run being generated is never resident next to a full cache. Only a successful generation is stored."""
    _cache().make_room()
    run = csrun.simulate_plan(cfg, plan, progress)
    generated = app_view.Generated(run, app_view.track_points(run.trajectories), app_view.summary(run))
    _cache().put(key, generated)
    return generated


def _generate(cfg, cap: csrun.Cap | None, progress=None, on_wait=None) -> tuple[tuple, app_view.Generated]:
    """(cache key, cached run) of the resolved config and cap, generated on a miss. Composing, the cap check
    and the simulation all happen under the process-wide lock: one at a time bounds peak memory (compose's
    too), and minisky's process-wide stdout/stderr redirect cannot interleave between sessions."""
    key = _key(cfg, cap)
    found = _cache().get(key)
    if found is not None:
        return key, found

    def fill() -> app_view.Generated:
        again = _cache().get(key)  # another session may have generated it while this one waited
        if again is not None:
            return again
        plan = compose(cfg, cap)
        csrun.check_cap(plan, cap)  # before simulating
        return _simulate(key, cfg, plan, progress)

    return key, app_view.exclusive(_generation_lock(), fill, on_wait=on_wait)


def _reset_controls(preset_name: str) -> None:
    cfg = load_preset(preset_name)
    st.session_state.update(
        intensity=cfg.intensity if cfg.intensity is not None else 0.5,
        seed=cfg.seed, duration_min=int(cfg.duration_min), resolution=cfg.options.resolution,
        yaml=app_view.config_yaml(cfg),
    )


def _on_preset_change() -> None:
    st.session_state.pop("shown", None)  # an old map must not sit beside a new preset's controls
    _reset_controls(st.session_state["preset"])


# ---------------------------------------------------------------- map
def _px_per_deg(airspace: Airspace, height: int = MAP_HEIGHT) -> float:
    """Map scale (pixels per degree of longitude) that fits the airspace into the map's height, with a margin."""
    minx, miny, maxx, maxy = airspace.polygon.bounds
    span = max(maxx - minx, (maxy - miny) / math.cos(math.radians((miny + maxy) / 2)))
    return height * 0.9 / span


def _view(airspace: Airspace, height: int) -> pdk.ViewState:
    minx, miny, maxx, maxy = airspace.polygon.bounds
    return pdk.ViewState(latitude=(miny + maxy) / 2, longitude=(minx + maxx) / 2,
                         zoom=math.log2(_px_per_deg(airspace, height) * 360 / 512))


def _scope_layers(airspace: Airspace) -> list[pdk.Layer]:
    """Graticule, range rings and the airspace boundary: the radar scope every state draws on."""
    rings = app_view.range_rings(airspace)
    rings["label"] = [f"{r:g}" for r in rings["radius_nm"]]
    rings.loc[rings.index[-1:], "label"] += " NM"
    outline = pd.DataFrame({"path": [[list(c) for c in airspace.polygon.exterior.coords]]})
    return [
        pdk.Layer("PathLayer", app_view.graticule(airspace), get_path="path", get_color=sty.rgba(sty.GRATICULE),
                  width_min_pixels=1),
        pdk.Layer("PathLayer", rings, get_path="path", get_color=sty.rgba(sty.RING), width_min_pixels=1),
        pdk.Layer("TextLayer", rings, get_position="label_at", get_text="label", get_color=sty.rgba(sty.MUTED, 150),
                  get_size=9, **_TEXT, get_text_anchor='"start"', get_alignment_baseline='"bottom"',
                  get_pixel_offset=[3, -2]),
        pdk.Layer("PathLayer", outline, get_path="path", get_color=sty.rgba(sty.AIRSPACE_LINE),
                  width_min_pixels=1),
    ]


def _message_layer(airspace: Airspace, text: str) -> pdk.Layer:
    lon, lat = airspace.polygon.centroid.x, airspace.polygon.centroid.y
    return pdk.Layer("TextLayer", pd.DataFrame({"pos": [[lon, lat]], "text": [text]}), get_position="pos",
                     get_text="text", get_color=sty.rgba(sty.MUTED), get_size=13, **_TEXT)


def _map(airspace: Airspace, layers: list[pdk.Layer], variant: str | None = None) -> None:
    """The scope: keyed `scope`/`map`, or `scope_<variant>`/`map_<variant>` for one of a pair's two."""
    height = MAP_HEIGHT if variant is None else PAIR_MAP_HEIGHT
    suffix = "" if variant is None else f"_{variant}"
    st.container(key=f"scope{suffix}").pydeck_chart(
        pdk.Deck(layers=_scope_layers(airspace) + layers, initial_view_state=_view(airspace, height),
                 map_provider="carto", map_style=sty.BLANK_MAP_STYLE,  # no basemap tiles: a bare scope
                 tooltip=sty.MAP_TOOLTIP),
        height=height, key=f"map{suffix}",
    )


def _traffic_layers(generated: app_view.Generated, t, t_s: float, fl_range,
                    height: int = MAP_HEIGHT) -> tuple[list[pdk.Layer], int]:
    run, plan = generated.run, generated.run.plan
    hotspots = app_view.hotspot_frame(plan, t_s, fl_range)
    hotspots["line"] = [sty.driver_rgba(d, 255 if a else 120) for d, a in zip(hotspots["driver"], hotspots["active"])]
    hotspots["fill"] = [sty.driver_rgba(d, 46 if a else 0) for d, a in zip(hotspots["driver"], hotspots["active"])]
    hotspots["glow"] = [sty.driver_rgba(d, 60) for d in hotspots["driver"]]
    hotspots["text_colour"] = [sty.driver_rgba(d, 255 if a else 150) for d, a in
                               zip(hotspots["driver"], hotspots["active"])]
    hotspots["tip"] = app_view.hotspot_tips(hotspots)
    active = hotspots[hotspots["active"]]

    paths = app_view.paths_frame(generated.points, t, fl_range)
    positions = app_view.with_leaders(
        app_view.positions_frame(run.trajectories, t, fl_range, sample_s=plan.options.sample_s), seconds=LEADER_S)
    positions["tip"] = app_view.aircraft_tips(positions)
    positions["tag"] = [f"{c} {fl:03d}" for c, fl in zip(positions["callsign"], positions["fl"])]
    positions["pos"] = [[x, y] for x, y in zip(positions["longitude"], positions["latitude"])]
    positions["lead"] = [[x, y] for x, y in zip(positions["lead_lon"], positions["lead_lat"])]

    areas = app_view.blocked_area_frame(plan, t_s, fl_range)
    for part in ("line", "fill", "text"):
        areas[part] = [sty.closed_rgba(a, part) for a in areas["active"]]
    areas["tip"] = app_view.blocked_area_tips(areas)
    areas["tag"] = ["CLOSED" if a else "" for a in areas["active"]]  # the id is on the ring's label and tooltip
    hatch = app_view.hatch_frame(areas)
    hatch["colour"] = [sty.closed_rgba(a, "hatch") for a in hatch["active"]]

    layers = [
        # blocked areas under the hotspots: hatched while closed, a faint outline otherwise
        pdk.Layer("PathLayer", hatch, get_path="path", get_color="colour", width_min_pixels=1),
        pdk.Layer("PolygonLayer", areas, get_polygon="polygon", stroked=True, filled=True,
                  get_fill_color="fill", get_line_color="line", line_width_min_pixels=1.5, pickable=True),
        pdk.Layer("TextLayer", areas, get_position="label_at", get_text="tag", get_color="text", get_size=10,
                  **_TEXT, get_text_anchor='"middle"', get_alignment_baseline='"center"'),
        pdk.Layer("PolygonLayer", active, get_polygon="polygon", stroked=True, filled=False,
                  get_line_color="glow", line_width_min_pixels=7),
        pdk.Layer("PolygonLayer", hotspots, get_polygon="polygon", stroked=True, filled=True,
                  get_fill_color="fill", get_line_color="line", line_width_min_pixels=1.5, pickable=True),
        # map labels carry the id only (neighbouring hotspots would collide); the drivers are in the
        # hotspot's colour, its tooltip, the timeline and the table
        pdk.Layer("TextLayer", hotspots, get_position="label_at", get_text="id", get_color="text_colour",
                  get_size=11, **_TEXT, get_text_anchor='"start"',
                  get_alignment_baseline='"bottom"', get_pixel_offset=[2, -2]),
        pdk.Layer("PathLayer", paths, get_path="path", get_color=sty.rgba(sty.TRACK, 110), width_min_pixels=1),
        pdk.Layer("LineLayer", positions, get_source_position="pos", get_target_position="lead",
                  get_color=sty.rgba(sty.TARGET, 200), get_width=1.2),
        pdk.Layer("ScatterplotLayer", positions, get_position="pos", get_fill_color=sty.rgba(sty.TARGET),
                  get_line_color=sty.rgba(sty.BG), stroked=True, line_width_min_pixels=1,
                  radius_min_pixels=2.6, radius_max_pixels=2.6, pickable=True),
        pdk.Layer("TextLayer", positions[app_view.declutter(positions, _px_per_deg(plan.airspace, height))],
                  get_position="pos", get_text="tag", get_color=sty.rgba(sty.MUTED, 220),
                  get_size=9, **_TEXT, get_text_anchor='"start"', get_alignment_baseline='"bottom"',
                  get_pixel_offset=[5, -4]),
    ]
    return layers, len(positions)


def _clock(plan, minutes: int) -> str:
    return f"T+{minutes:03d} min · {(plan.options.start_time + timedelta(minutes=minutes)):%H:%MZ}"


# ---------------------------------------------------------------- control rail
presets = list_presets()
autorun = False
if "preset" not in st.session_state:  # a session's first load
    asked = st.query_params.get("preset")
    st.session_state["preset"] = asked if asked in presets else (
        DEFAULT_PRESET if DEFAULT_PRESET in presets else presets[0])
    _reset_controls(st.session_state["preset"])
    autorun = st.query_params.get("autorun") == "1"

with st.sidebar:
    st.html(sty.brand())
    with st.popover("Guide: how to read this app", key="guide", width="stretch"):
        for tab, (_, text) in zip(st.tabs([title for title, _ in hlp.guide_sections()]), hlp.guide_sections()):
            tab.markdown(text)
    st.html(sty.section("Scenario", hlp.SECTIONS["Scenario"]))
    st.selectbox("Preset", presets, key="preset", on_change=_on_preset_change, help=hlp.CONTROLS["preset"])
    with st.container(key="preset_line"):
        st.html(f'<div class="cs-muted">{escape(hlp.preset_line(st.session_state["preset"]))}</div>')
    st.slider("Intensity", 0.0, 1.0, step=0.05, key="intensity",
              help=hlp.intensity_help(st.session_state["preset"]))
    c_seed, c_dur = st.columns(2)
    c_seed.number_input("Seed", min_value=0, step=1, key="seed", help=hlp.CONTROLS["seed"])
    c_dur.number_input("Duration", min_value=5, max_value=24 * 60, step=5, key="duration_min",
                       help=hlp.CONTROLS["duration"])
    st.toggle("Conflict resolution", key="resolution", help=hlp.CONTROLS["resolution"])
    preset = load_preset(st.session_state["preset"])
    with st.expander("Block parameters"):
        st.caption(hlp.CONTROLS["blocks"])
        st.dataframe(app_view.block_rows(preset), hide_index=True)
        st.markdown(hlp.blocks_help(*app_view.block_types(preset)))
    with st.expander("Advanced (YAML)"):
        st.text_area("Config", key="yaml", height=360, help=hlp.CONTROLS["yaml"])
    clicked = st.button("Generate", key="generate", type="primary", width="stretch",
                        help=hlp.CONTROLS["generate"]) or autorun

# ---------------------------------------------------------------- generate
def _generate_pair(cfg, cap: csrun.Cap | None, bar) -> dict:
    """Each variant through the run cache, one after another, under the generation lock; every variant is
    composed and checked against the cap before either is simulated (CapExceeded names the variant). Returns
    what the session shows."""
    keys = {key: _key(variant_config(cfg, key), cap) for key in cfg.variants}
    n = len(keys)

    def cached() -> dict:
        return {key: _cache().get(k) for key, k in keys.items()}

    def fill() -> dict:
        runs = cached()  # another session may have generated them while this one waited
        if any(r is None for r in runs.values()):
            configs, plans = csrun.pair_plans(cfg, cap)
            for i, key in enumerate(configs):
                found = _cache().get(keys[key])  # also marks it recently used: making room keeps it
                runs[key] = found if found is not None else _simulate(
                    keys[key], configs[key], plans[key],
                    lambda f, i=i, key=key: bar.progress(
                        min(max((i + f) / n, 0.0), 1.0), text=f"Simulating variant {key}… {(i + f) / n:.0%}"))
        return {key: r.run for key, r in runs.items()}

    found = cached()
    if all(r is not None for r in found.values()):  # nothing to generate: no need to wait for the lock
        runs = {key: r.run for key, r in found.items()}
    else:
        runs = app_view.exclusive(
            _generation_lock(), fill,
            on_wait=lambda: bar.progress(0.0, text="Another scenario is being generated, waiting…"))
    return {"keys": keys, "config": cfg, "match": csrun.match_report(runs, cfg.match)}


# The bar above the map is filled only after the map is drawn (it counts the aircraft in view). Until then it
# keeps the previous run's bar: a blank slot would let the map jump up and back on every frame while playing.
readout_slot = st.empty()
if "readout_html" in st.session_state:
    readout_slot.html(st.session_state["readout_html"])


def _readout(html: str) -> None:
    st.session_state["readout_html"] = html
    readout_slot.html(html)


if clicked:
    st.session_state.pop("shown", None)
    edited = st.session_state["yaml"] != app_view.config_yaml(preset)
    name, seed = preset.name, int(st.session_state["seed"])
    bar = st.progress(0.0, text="Simulating…")
    try:
        base = load_config(st.session_state["yaml"]) if edited else preset
        name = base.name
        cfg = with_overrides(
            base, seed=seed, intensity=float(st.session_state["intensity"]),
            duration_min=float(st.session_state["duration_min"]),
            resolution=bool(st.session_state["resolution"]),
        )
        cap = csrun.hosted_cap()
        if cfg.variants is not None:
            shown = _generate_pair(cfg, cap, bar)
        else:
            key, _ = _generate(
                cfg, cap,
                progress=lambda f: bar.progress(min(max(f, 0.0), 1.0), text=f"Simulating… {f:.0%}"),
                on_wait=lambda: bar.progress(0.0, text="Another scenario is being generated, waiting…"),
            )
            shown = {"keys": {"": key}, "config": None, "match": None}
    except ConfigError as exc:
        st.error(f"Invalid configuration: {exc}")
    except csrun.CapExceeded as exc:
        hint = " (save the edited YAML to a file and pass its path)" if edited else ""
        command = app_view.local_command(
            name, seed=seed, intensity=float(st.session_state["intensity"]),
            duration_min=float(st.session_state["duration_min"]), resolution=bool(st.session_state["resolution"]))
        st.error(f"{exc}\n\nRun it locally with `{command}`{hint}.")
    except SimError as exc:
        st.error(f"The simulation failed: {exc}")
    except Exception as exc:  # last resort: never show a traceback for editor input
        st.error(f"Generation failed ({type(exc).__name__}): {exc}")
    else:
        st.session_state["shown"] = shown
        st.session_state["t_min"] = int(cfg.duration_min // 2)
        st.session_state["playing"] = False
        st.session_state["fl_range"] = (cfg.airspace.fl_min, cfg.airspace.fl_max)
    finally:
        bar.empty()


# ---------------------------------------------------------------- shared result parts
def _scope(generated: app_view.Generated, t_min: int, fl_range, variant: str | None = None) -> int:
    """Draw one run's scope at T+t_min; returns the number of aircraft in view."""
    plan = generated.run.plan
    if plan.flights:
        height = MAP_HEIGHT if variant is None else PAIR_MAP_HEIGHT
        t = plan.options.start_time + timedelta(minutes=t_min)
        layers, in_view = _traffic_layers(generated, t, t_min * 60, fl_range, height)
    else:
        layers, in_view = [_message_layer(plan.airspace, "NO TRAFFIC IN THIS SCENARIO")], 0
    _map(plan.airspace, layers, variant)
    if not plan.flights:
        with st.container(key="no_traffic" if variant is None else f"no_traffic_{variant}"):
            st.html('<div class="cs-muted">This scenario has no flights: add a block in the YAML editor '
                    'or pick a preset.</div>')
    return in_view


PLAY_INTERVAL_S = 1.0  # one frame per second, each one minute of traffic


def _toggle_play(duration_min: int) -> None:
    """Play or pause; playing from the end starts over. (A callback: it runs before the slider exists.)"""
    playing = not st.session_state.get("playing", False)
    st.session_state["playing"] = playing
    if playing and int(st.session_state.get("t_min", 0)) >= duration_min:
        st.session_state["t_min"] = 0
    st.session_state["played_at"] = time.monotonic()


@st.fragment(run_every=PLAY_INTERVAL_S)
def _ticker() -> None:
    """While playing: ask for the next frame once per interval. Draws nothing. The time itself is advanced
    at the top of the next run (`_advance`), before the slider that owns it is created."""
    if time.monotonic() - st.session_state.get("played_at", 0.0) >= 0.8 * PLAY_INTERVAL_S:
        st.session_state["played_at"] = time.monotonic()
        st.session_state["advance"] = True
        st.rerun(scope="app")


def _advance(duration_min: int) -> None:
    """Move the time one frame on when the ticker asked for it; pause at the end of the run."""
    if st.session_state.pop("advance", False) and st.session_state.get("playing"):
        t, playing = app_view.next_frame(int(st.session_state.get("t_min", 0)), duration_min)
        st.session_state["t_min"], st.session_state["playing"] = t, playing


def _timeline_and_sliders(frame: pd.DataFrame, plan, t_min: int) -> None:
    """The hotspot timeline, the time slider aligned under it; the play button and level slider beside them."""
    duration_min = int(plan.duration_s // 60)
    playing = bool(st.session_state.get("playing", False))
    timeline_col, levels_col = st.columns([5, 1], gap="medium", vertical_alignment="bottom")
    with timeline_col:
        with st.container(key="timeline"):
            st.html(sty.section("Timeline", hlp.SECTIONS["Timeline"]))
            if frame.empty:
                st.html('<div class="cs-muted">No hotspots planned.</div>')
            else:
                st.altair_chart(sty.timeline_chart(frame, t_min, duration_min), theme=None, width="stretch")
        st.slider("Time (minutes from start)", 0, duration_min, key="t_min", format="T+%d",
                  label_visibility="collapsed", help=hlp.CONTROLS["time"])
    levels_col.button("❚❚  Pause" if playing else "▶  Play", key="play", width="stretch",
                      on_click=_toggle_play, args=(duration_min,), help=hlp.CONTROLS["play"])
    if playing:
        _ticker()
    levels_col.slider("Levels (FL)", plan.airspace.fl_min, plan.airspace.fl_max, step=5, key="fl_range",
                      help=hlp.CONTROLS["levels"])


def _hotspots_and_checks(run, title_prefix: str = "", stacked: bool = False) -> None:
    """The hotspot table and the post-run checks, side by side (or one above the other when `stacked`)."""
    plan = run.plan
    table_col, warn_col = (st.container(), st.container()) if stacked else st.columns([3, 2], gap="large")
    with table_col:
        st.html(sty.section(f"{title_prefix}Hotspots", hlp.SECTIONS["Hotspots"]))
        table = app_view.hotspot_table(plan)
        first = [h.drivers[0] for h in plan.hotspots]
        st.dataframe(
            table.style.apply(lambda _: [f"color: {sty.driver_colour(d)}" for d in first], subset=["id"])
            .format({"intensity": "{:.2f}"}),
            hide_index=True, width="stretch",
            column_config={c: st.column_config.Column(help=text) for c, text in hlp.HOTSPOT_COLUMNS.items()},
        )
    with warn_col:
        n = len(run.warnings)
        st.html(sty.section(f"{title_prefix}Checks · {n} warning{'s' if n != 1 else ''}", hlp.SECTIONS["Checks"]))
        if run.warnings:
            for w in run.warnings:
                st.warning(w)
        else:
            st.html('<div class="cs-muted">No warnings from the post-run checks.</div>')
        for note in plan.notes:
            st.info(note)


def _run_tiles(s: dict, wide: bool = False) -> str:
    return sty.stat_tiles(
        [("Aircraft", s["aircraft"]), ("Peak", s["peak_in_airspace"]), ("Interacting pairs", s["interactions"]),
         ("Conflicts", s["conflicts"]), ("LoS", s["los"]), ("Warnings", s["warnings"])],
        alert=frozenset({"LoS", "Warnings"}), wide=wide, tips=hlp.FIGURES)


def _download(shown: dict, cfg) -> None:
    # The zip is built only when the user clicks (a callable is run on demand by Streamlit), from the cache:
    # the callable holds the cache keys, not the runs.
    st.sidebar.download_button(
        "Download scenario (.zip)", data=functools.partial(_zip, shown["keys"], shown["config"]),
        file_name=f"{cfg.name}-seed{cfg.seed}.zip",
        mime="application/zip", key="download", on_click="ignore", width="stretch",
        help=hlp.CONTROLS["download"],
    )


def _legend(plans) -> None:
    st.html(sty.section("Drivers", hlp.SECTIONS["Drivers"]))
    with st.container(key="legend"):
        st.html(sty.legend(list(dict.fromkeys(d for plan in plans for h in plan.hotspots for d in h.drivers)),
                           tips=hlp.DRIVERS))


def _airspace_of(cfg) -> Airspace:
    a = cfg.airspace
    return Airspace.rectangle(a.center, a.width_nm, a.height_nm, a.fl_min, a.fl_max)


# ---------------------------------------------------------------- empty and expired states
def _shown_config(shown: dict):
    """The config of what the session shows: the pair's, or the single run's (from its cache key)."""
    return shown["config"] if shown["config"] is not None else load_config(shown["keys"][""][0])


def _placeholder(cfg, message: str, live: bool) -> None:
    """The config's airspace (one scope, or one per variant) with `message` on it, and its readout."""
    a = cfg.airspace
    airspace = _airspace_of(cfg)
    parts = (("Variants", ", ".join(cfg.variants)) if cfg.variants is not None
             else ("Blocks", str(len(cfg.blocks))))
    _readout(sty.readout(cfg.name, [
        ("Airspace", f"{a.width_nm:g}×{a.height_nm:g} NM"), ("Levels", f"FL{a.fl_min}–{a.fl_max}"), parts,
        ("Mode", _mode())], live=live, tips=hlp.READOUT, title_tip=hlp.preset_line(cfg.name) or None))
    if cfg.variants is None:
        _map(airspace, [_message_layer(airspace, message)])
    else:
        captions = app_view.variant_captions(cfg)
        for col, key in zip(st.columns(len(cfg.variants), gap="small"), cfg.variants):
            with col:
                st.html(sty.variant_heading(key, captions[key]))
                _map(airspace, [_message_layer(airspace, message)], key)


def _zip(keys: dict, pair_config) -> bytes:
    """The bundle zip, built on click from the cache (the download button keeps only the keys)."""
    views = {k: _cache().get(key) for k, key in keys.items()}
    if any(v is None for v in views.values()):
        raise RuntimeError("This run is no longer in memory: press Generate to recreate it.")
    if pair_config is None:
        return zip_bundle(views[""].run)
    return zip_bundle(csrun.Pair(pair_config, {k: v.run for k, v in views.items()}))


shown: dict | None = st.session_state.get("shown")
views = None if shown is None else {k: _cache().get(key) for k, key in shown["keys"].items()}
if shown is None:  # the preset's airspace (one scope, or one per variant) and a prompt
    message = "PRESS GENERATE TO SIMULATE" if preset.variants is None else "PRESS GENERATE"
    _placeholder(preset, message, live=False)
    with st.container(key="empty_prompt"):
        what = ("both variants of the pair fly in minisky, side by side under one clock, and the match "
                "report compares them" if preset.variants is not None else
                "minisky flies the traffic; hotspots appear here with their active windows on a timeline")
        st.html('<div class="cs-muted">Pick a preset in the rail, tune intensity, seed and duration, then '
                f'press <b>Generate</b>: {what}.</div>')
    st.stop()
if any(v is None for v in views.values()):  # evicted from the run cache, or expired
    _placeholder(_shown_config(shown), "NO LONGER IN MEMORY", live=False)
    with st.container(key="expired"):
        st.html('<div class="cs-muted">This run is no longer in memory: press <b>Generate</b> to recreate '
                'it.</div>')
    st.stop()

_advance(int(next(iter(views.values())).run.plan.duration_s // 60))
t_min = int(st.session_state.get("t_min", 0))

# ---------------------------------------------------------------- results: a matched pair
if shown["config"] is not None:
    cfg = shown["config"]
    first = next(iter(views.values())).run.plan
    fl_range = tuple(st.session_state.get("fl_range", (first.airspace.fl_min, first.airspace.fl_max)))
    captions = app_view.variant_captions(cfg)
    in_view = {}
    columns = st.columns(len(views), gap="small")
    for col, (key, view) in zip(columns, views.items()):
        with col:
            st.html(sty.variant_heading(key, captions[key]))
            in_view[key] = _scope(view, t_min, fl_range, key)
            with st.container(key=f"stats_{key}"):
                st.html(_run_tiles(view.summary, wide=True))
    wind = app_view.wind_text(first)
    _readout(sty.readout(cfg.name, [
        ("Seed", str(cfg.seed)), ("Levels", f"FL{fl_range[0]}–{fl_range[1]}"),
        ("Match", app_view.MATCH_LABELS[cfg.match]), *([("Wind", wind)] if wind else []),
        ("In view", " · ".join(f"{k.upper()} {n}" for k, n in in_view.items()) + " ac"), ("Mode", _mode())],
        live=True, now=_clock(first, t_min), tips=hlp.READOUT, title_tip=hlp.preset_line(cfg.name) or None))
    _timeline_and_sliders(app_view.pair_timeline_frame({k: v.run.plan for k, v in views.items()}), first, t_min)
    for col, (key, view) in zip(st.columns(len(views), gap="large"), views.items()):
        with col:
            _hotspots_and_checks(view.run, f"{key.upper()} · ", stacked=True)
    with st.sidebar:
        report = shown["match"]
        st.html(sty.section(f"Match · {app_view.MATCH_LABELS[report['quantity']]}", hlp.SECTIONS["Match"]))
        with st.container(key="match"):
            matched = app_view.MATCH_LABELS[report["quantity"]]
            st.html(sty.stat_tiles(app_view.match_tiles(report), wide=True, tips=hlp.FIGURES | {
                key.upper(): f"Variant {key.upper()}: {matched}." for key in report["values"]}))
        _download(shown, cfg)
        _legend([v.run.plan for v in views.values()])
    st.stop()

# ---------------------------------------------------------------- results: one run
generated = views[""]
run = generated.run
plan = run.plan
fl_range = tuple(st.session_state.get("fl_range", (plan.airspace.fl_min, plan.airspace.fl_max)))
in_view = _scope(generated, t_min, fl_range)
wind = app_view.wind_text(plan)
_readout(sty.readout(run.config.name, [
    ("Seed", str(run.config.seed)), ("Levels", f"FL{fl_range[0]}–{fl_range[1]}"),
    *([("Wind", wind)] if wind else []), ("In view", f"{in_view} ac"), ("Mode", _mode())],
    live=True, now=_clock(plan, t_min), tips=hlp.READOUT, title_tip=hlp.preset_line(run.config.name) or None))
_timeline_and_sliders(app_view.timeline_frame(plan), plan, t_min)
_hotspots_and_checks(run)

with st.sidebar:
    st.html(sty.section("Run", hlp.SECTIONS["Run"]))
    with st.container(key="stats"):
        st.html(_run_tiles(generated.summary))
    _download(shown, run.config)
    _legend([plan])

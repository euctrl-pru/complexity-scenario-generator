"""Streamlit page: a thin layer over the csgen library. The look lives in csgen.app_style.

A matched pair (a config with `variants`) is shown as two scopes side by side under one time slider.

Query parameters (optional, harmless for users): `?autorun=1` generates once on a session's first
load (for demo links and screenshots); `&preset=<name>` picks the preset that load starts from.
"""

from __future__ import annotations

import functools
import math
import threading
from datetime import timedelta

import pandas as pd
import pydeck as pdk
import streamlit as st

from csgen import app_style as sty
from csgen import app_view
from csgen import run as csrun
from csgen.bundle import zip_bundle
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


# cache_resource holds the object itself (no pickled copy); sessions keep a reference to the same object.
# The cached unit is one run: a pair is two entries (one per variant), so the hosted limit of two entries
# bounds resident runs at two whether they are two single runs or one pair (~260 MB for two cap-sized runs).
@st.cache_resource(max_entries=2 if csrun.hosted_cap() else 4, ttl=timedelta(minutes=30), show_spinner=False)
def _entry(yaml_text: str, cap: tuple[int, float] | None) -> dict:
    """The cache entry of one resolved YAML and cap: a holder `_generate` fills once with the `Generated`.

    The run is generated outside this cached function on purpose: Streamlit replays the elements a cached
    function drew (here the first session's progress bar) on every later hit, which fails in any other run
    of the page (CacheReplayClosureError).
    """
    return {}


def _generate(yaml_text: str, cap: tuple[int, float] | None, progress=None, on_wait=None) -> app_view.Generated:
    """The cached run of the resolved YAML and cap, generated on the first request.

    Generation happens under the process-wide lock: one at a time bounds peak memory, and minisky's
    process-wide stdout/stderr redirect cannot interleave between sessions. A failed generation leaves the
    entry empty.
    """
    entry = _entry(yaml_text, cap)
    if "generated" in entry:
        return entry["generated"]

    def fill() -> app_view.Generated:
        if "generated" not in entry:  # another session may have filled it while this one waited
            run = csrun.generate(load_config(yaml_text), cap=csrun.Cap(*cap) if cap else None, progress=progress)
            entry["generated"] = app_view.Generated(run, app_view.track_points(run.trajectories),
                                                    app_view.summary(run))
        return entry["generated"]

    return app_view.exclusive(_generation_lock(), fill, on_wait=on_wait)


def _reset_controls(preset_name: str) -> None:
    cfg = load_preset(preset_name)
    st.session_state.update(
        intensity=cfg.intensity if cfg.intensity is not None else 0.5,
        seed=cfg.seed, duration_min=int(cfg.duration_min), resolution=cfg.options.resolution,
        yaml=app_view.config_yaml(cfg),
    )


def _on_preset_change() -> None:
    st.session_state.pop("generated", None)  # an old map must not sit beside a new preset's controls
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
    st.html(sty.section("Scenario"))
    st.selectbox("Preset", presets, key="preset", on_change=_on_preset_change)
    st.slider("Intensity", 0.0, 1.0, step=0.05, key="intensity")
    c_seed, c_dur = st.columns(2)
    c_seed.number_input("Seed", min_value=0, step=1, key="seed")
    c_dur.number_input("Duration (min)", min_value=5, max_value=24 * 60, step=5, key="duration_min")
    st.toggle("Conflict resolution", key="resolution")
    preset = load_preset(st.session_state["preset"])
    with st.expander("Block parameters"):
        st.dataframe(app_view.block_rows(preset), hide_index=True)
    with st.expander("Advanced (YAML)"):
        st.text_area("Config", key="yaml", height=360,
                     help="Edit to combine blocks freely. Seed, intensity, duration and resolution "
                          "from the controls above still apply.")
    clicked = st.button("Generate", key="generate", type="primary", width="stretch") or autorun

# ---------------------------------------------------------------- generate
def _generate_pair(cfg, cap: csrun.Cap | None, bar) -> app_view.GeneratedPair:
    """Each variant through the run cache, one after another; every variant is checked against the cap
    before either is simulated (CapExceeded names the variant)."""
    csrun.pair_plans(cfg, cap)
    keys = list(cfg.variants)
    views = {}
    for i, key in enumerate(keys):
        views[key] = _generate(
            app_view.config_yaml(variant_config(cfg, key)),
            (cap.max_simultaneous, cap.max_duration_h) if cap else None,
            progress=lambda f, i=i, key=key: bar.progress(
                min(max((i + f) / len(keys), 0.0), 1.0), text=f"Simulating variant {key}… {(i + f) / len(keys):.0%}"),
            on_wait=lambda: bar.progress(i / len(keys), text="Another scenario is being generated, waiting…"),
        )
    pair = csrun.Pair(cfg, {key: g.run for key, g in views.items()})
    return app_view.GeneratedPair(pair, views, csrun.match_report(pair, cfg.match))


readout_slot = st.empty()
if clicked:
    st.session_state.pop("generated", None)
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
            result = _generate_pair(cfg, cap, bar)
        else:
            result = _generate(
                app_view.config_yaml(cfg),
                (cap.max_simultaneous, cap.max_duration_h) if cap else None,
                progress=lambda f: bar.progress(min(max(f, 0.0), 1.0), text=f"Simulating… {f:.0%}"),
                on_wait=lambda: bar.progress(0.0, text="Another scenario is being generated, waiting…"),
            )
    except ConfigError as exc:
        st.error(f"Invalid configuration: {exc}")
    except csrun.CapExceeded as exc:
        hint = " (save the edited YAML to a file and pass its path)" if edited else ""
        st.error(f"{exc}\n\nRun it locally with `csgen generate {name} --seed {seed}`{hint}.")
    except SimError as exc:
        st.error(f"The simulator rejected a command: {exc}")
    except Exception as exc:  # last resort: never show a traceback for editor input
        st.error(f"Generation failed ({type(exc).__name__}): {exc}")
    else:
        st.session_state["generated"] = result
        plan = (next(iter(result.views.values())) if isinstance(result, app_view.GeneratedPair) else result).run.plan
        st.session_state["t_min"] = int(plan.duration_s // 120)
        st.session_state["fl_range"] = (plan.airspace.fl_min, plan.airspace.fl_max)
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


def _timeline_and_sliders(frame: pd.DataFrame, plan, t_min: int) -> None:
    """The hotspot timeline, the time slider aligned under it, the level slider beside them."""
    duration_min = int(plan.duration_s // 60)
    timeline_col, levels_col = st.columns([5, 1], gap="medium", vertical_alignment="bottom")
    with timeline_col:
        with st.container(key="timeline"):
            if frame.empty:
                st.html('<div class="cs-muted">No hotspots planned.</div>')
            else:
                st.altair_chart(sty.timeline_chart(frame, t_min, duration_min), theme=None, width="stretch")
        st.slider("Time (minutes from start)", 0, duration_min, key="t_min", format="T+%d",
                  label_visibility="collapsed")
    levels_col.slider("Levels (FL)", plan.airspace.fl_min, plan.airspace.fl_max, step=5, key="fl_range")


def _hotspots_and_checks(run, title_prefix: str = "", stacked: bool = False) -> None:
    """The hotspot table and the post-run checks, side by side (or one above the other when `stacked`)."""
    plan = run.plan
    table_col, warn_col = (st.container(), st.container()) if stacked else st.columns([3, 2], gap="large")
    with table_col:
        st.html(sty.section(f"{title_prefix}Hotspots"))
        table = app_view.hotspot_table(plan)
        first = [h.drivers[0] for h in plan.hotspots]
        st.dataframe(
            table.style.apply(lambda _: [f"color: {sty.driver_colour(d)}" for d in first], subset=["id"])
            .format({"intensity": "{:.2f}"}),
            hide_index=True, width="stretch",
        )
    with warn_col:
        n = len(run.warnings)
        st.html(sty.section(f"{title_prefix}Checks · {n} warning{'s' if n != 1 else ''}"))
        if run.warnings:
            for w in run.warnings:
                st.warning(w)
        else:
            st.html('<div class="cs-muted">No warnings from the post-run checks.</div>')


def _run_tiles(s: dict, wide: bool = False) -> str:
    return sty.stat_tiles(
        [("Aircraft", s["aircraft"]), ("Peak", s["peak_simultaneous"]), ("Interactions", s["interactions"]),
         ("Conflicts", s["conflicts"]), ("LoS", s["los"]), ("Warnings", s["warnings"])],
        alert=frozenset({"LoS", "Warnings"}), wide=wide)


def _download(obj, cfg) -> None:
    # The zip is built only when the user clicks (a callable is run on demand by Streamlit), never kept here.
    st.sidebar.download_button(
        "Download scenario (.zip)", data=functools.partial(zip_bundle, obj),
        file_name=f"{cfg.name}-seed{cfg.seed}.zip",
        mime="application/zip", key="download", on_click="ignore", width="stretch",
    )


def _legend(plans) -> None:
    st.html(sty.section("Drivers"))
    with st.container(key="legend"):
        st.html(sty.legend(list(dict.fromkeys(d for plan in plans for h in plan.hotspots for d in h.drivers))))


def _airspace_of(cfg) -> Airspace:
    a = cfg.airspace
    return Airspace.rectangle(a.center, a.width_nm, a.height_nm, a.fl_min, a.fl_max)


# ---------------------------------------------------------------- empty state
generated: app_view.Generated | app_view.GeneratedPair | None = st.session_state.get("generated")
if generated is None:  # the preset's airspace (one scope, or one per variant) and a prompt
    a = preset.airspace
    airspace = _airspace_of(preset)
    parts = (("Variants", ", ".join(preset.variants)) if preset.variants is not None
             else ("Blocks", str(len(preset.blocks))))
    readout_slot.html(sty.readout(preset.name, [
        ("Airspace", f"{a.width_nm:g}×{a.height_nm:g} NM"), ("Levels", f"FL{a.fl_min}–{a.fl_max}"), parts],
        live=False))
    if preset.variants is None:
        _map(airspace, [_message_layer(airspace, "PRESS GENERATE TO SIMULATE")])
    else:
        captions = app_view.variant_captions(preset)
        for col, key in zip(st.columns(len(preset.variants), gap="small"), preset.variants):
            with col:
                st.html(sty.variant_heading(key, captions[key]))
                _map(airspace, [_message_layer(airspace, "PRESS GENERATE")], key)
    with st.container(key="empty_prompt"):
        what = ("both variants of the pair fly in minisky, side by side under one clock, and the match "
                "report compares them" if preset.variants is not None else
                "minisky flies the traffic; hotspots appear here with their active windows on a timeline")
        st.html('<div class="cs-muted">Pick a preset in the rail, tune intensity, seed and duration, then '
                f'press <b>Generate</b>: {what}.</div>')
    st.stop()

t_min = int(st.session_state.get("t_min", 0))

# ---------------------------------------------------------------- results: a matched pair
if isinstance(generated, app_view.GeneratedPair):
    cfg = generated.pair.config
    first = next(iter(generated.views.values())).run.plan
    fl_range = tuple(st.session_state.get("fl_range", (first.airspace.fl_min, first.airspace.fl_max)))
    captions = app_view.variant_captions(cfg)
    in_view = {}
    columns = st.columns(len(generated.views), gap="small")
    for col, (key, view) in zip(columns, generated.views.items()):
        with col:
            st.html(sty.variant_heading(key, captions[key]))
            in_view[key] = _scope(view, t_min, fl_range, key)
            with st.container(key=f"stats_{key}"):
                st.html(_run_tiles(view.summary, wide=True))
    wind = app_view.wind_text(first)
    readout_slot.html(sty.readout(cfg.name, [
        ("Seed", str(cfg.seed)), ("Levels", f"FL{fl_range[0]}–{fl_range[1]}"),
        ("Match", app_view.MATCH_LABELS[cfg.match]), *([("Wind", wind)] if wind else []),
        ("In view", " · ".join(f"{k.upper()} {n}" for k, n in in_view.items()) + " ac")],
        live=True, now=_clock(first, t_min)))
    _timeline_and_sliders(app_view.pair_timeline_frame({k: v.run.plan for k, v in generated.views.items()}),
                          first, t_min)
    for col, (key, view) in zip(st.columns(len(generated.views), gap="large"), generated.views.items()):
        with col:
            _hotspots_and_checks(view.run, f"{key.upper()} · ", stacked=True)
    with st.sidebar:
        report = generated.match
        st.html(sty.section(f"Match · {app_view.MATCH_LABELS[report['quantity']]}"))
        with st.container(key="match"):
            st.html(sty.stat_tiles(app_view.match_tiles(report), wide=True))
        _download(generated.pair, cfg)
        _legend([v.run.plan for v in generated.views.values()])
    st.stop()

# ---------------------------------------------------------------- results: one run
run = generated.run
plan = run.plan
fl_range = tuple(st.session_state.get("fl_range", (plan.airspace.fl_min, plan.airspace.fl_max)))
in_view = _scope(generated, t_min, fl_range)
wind = app_view.wind_text(plan)
readout_slot.html(sty.readout(run.config.name, [
    ("Seed", str(run.config.seed)), ("Levels", f"FL{fl_range[0]}–{fl_range[1]}"),
    *([("Wind", wind)] if wind else []), ("In view", f"{in_view} ac")], live=True, now=_clock(plan, t_min)))
_timeline_and_sliders(app_view.timeline_frame(plan), plan, t_min)
_hotspots_and_checks(run)

with st.sidebar:
    st.html(sty.section("Run"))
    with st.container(key="stats"):
        st.html(_run_tiles(generated.summary))
    _download(run, run.config)
    _legend([plan])

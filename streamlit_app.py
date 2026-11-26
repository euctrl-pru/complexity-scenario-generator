"""Streamlit page: a thin layer over the csgen library."""

from __future__ import annotations

import functools
import math
import threading
from datetime import timedelta
from typing import NamedTuple

import pandas as pd
import pydeck as pdk
import streamlit as st

from csgen import app_view
from csgen import run as csrun
from csgen.bundle import zip_bundle
from csgen.config import ConfigError, list_presets, load_config, load_preset, with_overrides
from csgen.sim import SimError

DEFAULT_PRESET = "crossing_flows"
PALETTE = [
    [31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40], [148, 103, 189],
    [140, 86, 75], [227, 119, 194], [127, 127, 127], [188, 189, 34], [23, 190, 207],
]

st.set_page_config(page_title="Complexity scenario generator", layout="wide")


@st.cache_resource
def _generation_lock() -> threading.Lock:
    return threading.Lock()


class Generated(NamedTuple):
    """A run plus the light map data the sliders redraw from. Shared between sessions: read-only."""

    run: csrun.Run
    points: pd.DataFrame  # app_view.track_points(run.trajectories)
    summary: dict


# cache_resource holds the object itself (no pickled copy); sessions keep a reference to the same object.
@st.cache_resource(max_entries=2 if csrun.hosted_cap() else 4, ttl=timedelta(minutes=30), show_spinner=False)
def _generate(yaml_text: str, cap: tuple[int, float] | None, _progress=None, _on_wait=None) -> Generated:
    """Cached on the resolved YAML and the cap; the callbacks are not part of the key.

    A cache miss generates under the process-wide lock: one generation at a time bounds peak memory,
    and minisky's process-wide stdout/stderr redirect cannot interleave between sessions.
    """
    run = app_view.exclusive(
        _generation_lock(),
        lambda: csrun.generate(load_config(yaml_text), cap=csrun.Cap(*cap) if cap else None, progress=_progress),
        on_wait=_on_wait,
    )
    return Generated(run, app_view.track_points(run.trajectories), app_view.summary(run))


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


# ---------------------------------------------------------------- sidebar
presets = list_presets()
if "preset" not in st.session_state:
    st.session_state["preset"] = DEFAULT_PRESET if DEFAULT_PRESET in presets else presets[0]
    _reset_controls(st.session_state["preset"])

with st.sidebar:
    st.selectbox("Preset", presets, key="preset", on_change=_on_preset_change)
    st.slider("Intensity", 0.0, 1.0, step=0.05, key="intensity")
    st.number_input("Seed", min_value=0, step=1, key="seed")
    st.number_input("Duration (minutes)", min_value=5, max_value=24 * 60, step=5, key="duration_min")
    st.toggle("Conflict resolution", key="resolution")
    preset = load_preset(st.session_state["preset"])
    with st.expander("Parameters"):
        st.dataframe(
            pd.DataFrame([{k: str(v) for k, v in b.model_dump(mode="json").items()} for b in preset.blocks]),
            hide_index=True,
        )
    with st.expander("Advanced (YAML)"):
        st.text_area("Config", key="yaml", height=360,
                     help="Edit to combine blocks freely. Seed, intensity, duration and resolution "
                          "from the controls above still apply.")

# ---------------------------------------------------------------- generate
st.title("Complexity scenario generator")
left, right = st.columns([1, 1])
clicked = left.button("Generate", key="generate", type="primary")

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
        result = _generate(
            app_view.config_yaml(cfg),
            (cap.max_simultaneous, cap.max_duration_h) if cap else None,
            _progress=lambda f: bar.progress(min(max(f, 0.0), 1.0), text=f"Simulating… {f:.0%}"),
            _on_wait=lambda: bar.progress(0.0, text="Another scenario is being generated, waiting…"),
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
        st.session_state["t_min"] = int(result.run.plan.duration_s // 120)
        st.session_state["fl_range"] = (result.run.plan.airspace.fl_min, result.run.plan.airspace.fl_max)
    finally:
        bar.empty()

generated: Generated | None = st.session_state.get("generated")
if generated is None:
    if not clicked:
        st.info("Pick a preset and press Generate.")
    st.stop()

# ---------------------------------------------------------------- results
run = generated.run
plan = run.plan
# The zip is built only when the user clicks (a callable is run on demand by Streamlit), never kept here.
right.download_button(
    "Download .zip", data=functools.partial(zip_bundle, run), file_name=f"{run.config.name}-seed{run.config.seed}.zip",
    mime="application/zip", key="download", on_click="ignore",
)

c1, c2 = st.columns([3, 1])
t_min = c1.slider("Time (minutes from start)", 0, int(plan.duration_s // 60), key="t_min")
fl_range = c2.slider("Levels (FL)", plan.airspace.fl_min, plan.airspace.fl_max, step=5, key="fl_range")
t = plan.options.start_time + timedelta(minutes=t_min)

colours = {b: PALETTE[i % len(PALETTE)] for i, b in enumerate(sorted({f.block_id for f in plan.flights}))}
paths = app_view.paths_frame(generated.points, t, fl_range)
paths["color"] = paths["block_id"].map(colours)
positions = app_view.positions_frame(run.trajectories, t, fl_range, sample_s=plan.options.sample_s)
positions["color"] = positions["block_id"].map(colours)
hotspots = app_view.hotspot_frame(plan, t_min * 60, fl_range)
hotspots["fill"] = [[230, 80, 30, 90] if a else [0, 0, 0, 0] for a in hotspots["active"]]
airspace = pd.DataFrame({"polygon": [[list(c) for c in plan.airspace.polygon.exterior.coords]]})

minx, miny, maxx, maxy = plan.airspace.polygon.bounds
mid_lat = (miny + maxy) / 2
span = max(maxx - minx, (maxy - miny) / math.cos(math.radians(mid_lat)))
view = pdk.ViewState(latitude=mid_lat, longitude=(minx + maxx) / 2, zoom=math.log2(600 * 360 / (512 * span)))

layers = [
    pdk.Layer("PolygonLayer", airspace, get_polygon="polygon", stroked=True, filled=False,
              get_line_color=[80, 80, 80], line_width_min_pixels=1),
    pdk.Layer("PolygonLayer", hotspots, get_polygon="polygon", stroked=True, filled=True,
              get_fill_color="fill", get_line_color=[230, 80, 30], line_width_min_pixels=2, pickable=True),
    pdk.Layer("PathLayer", paths, get_path="path", get_color="color", width_min_pixels=1, pickable=True),
    pdk.Layer("ScatterplotLayer", positions, get_position=["longitude", "latitude"], get_fill_color="color",
              radius_min_pixels=4, pickable=True),
]
st.pydeck_chart(
    pdk.Deck(layers=layers, initial_view_state=view, map_style=None,
             tooltip={"text": "{callsign}{id} {block_id}{drivers}"}),
    key="map",
)

s = generated.summary
cols = st.columns(6)
for col, (label, key) in zip(cols, [("Aircraft", "aircraft"), ("Peak simultaneous", "peak_simultaneous"),
                                    ("Interactions", "interactions"), ("Conflict pairs", "conflicts"),
                                    ("LoS pairs", "los"), ("Warnings", "warnings")]):
    col.metric(label, s[key])

st.subheader("Hotspots")
st.dataframe(app_view.hotspot_table(plan), hide_index=True)
if run.warnings:
    st.subheader("Warnings")
    for w in run.warnings:
        st.warning(w)

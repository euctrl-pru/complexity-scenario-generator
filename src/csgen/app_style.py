"""The app's look in one place: palette, driver colours, injected CSS, small HTML helpers, timeline chart.

A different look (e.g. light) means editing this module and `.streamlit/config.toml` only; the page
refers to roles (BG, TEXT, ACCENT, ...) and helpers, never to raw colours. No streamlit import here.
"""

from __future__ import annotations

import json
from html import escape
from urllib.parse import quote

import altair as alt
import pandas as pd

from csgen.model import DRIVERS

# ---------------------------------------------------------------- palette (roles)
BG = "#0b0f14"        # app background; keep equal to [theme] backgroundColor
SURFACE = "#10151c"   # sidebar, tiles; keep equal to [theme.sidebar] backgroundColor
RAISED = "#161d26"    # inputs; keep equal to [theme] secondaryBackgroundColor
LINE = "#222b36"      # hairlines, borders; keep equal to [theme] borderColor
TEXT = "#d5dce4"
MUTED = "#8593a3"     # labels, axis text (>= 4.5:1 on BG)
FAINT = "#4b5767"     # gridlines, inactive outlines
ACCENT = "#5fd3ee"    # the one UI accent: primary button, slider, "now" readouts; keep equal to primaryColor
WARN = "#f2c14e"      # non-zero warning / LoS counts; keep equal to [theme] yellowColor

SANS = '"Source Sans", system-ui, -apple-system, "Segoe UI", sans-serif'
MONO = '"Source Code Pro", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'

# An empty basemap style (no tiles, no token, no network): the synthetic airspace sits on a bare scope.
# Passed as a data: URL because Streamlit falls back to its own CARTO basemap when no style string is set.
BLANK_MAP_STYLE = "data:application/json," + quote(json.dumps({"version": 8, "sources": {}, "layers": [
    {"id": "background", "type": "background", "paint": {"background-color": BG}}]}))

# Map layer colours and the label font (a plain family list: deck.gl draws it onto a canvas)
MAP_FONT = "Source Code Pro, Menlo, Consolas, monospace"
AIRSPACE_LINE = "#3c4b5c"
RING = "#1d2732"
GRATICULE = "#121820"
TRACK = "#5b7086"
TARGET = "#e6edf3"

# One colour per complexity driver, in model.DRIVERS order. Stepped for the dark surface (OKLCH L
# 0.48-0.70, chroma >= 0.1); neighbours in this order clear colour-vision-deficiency separation. Sixteen
# hues cannot all be told apart pairwise, so every use also names the driver (labels, legend, table).
DRIVER_COLOURS: dict[str, str] = dict(zip(DRIVERS, [
    "#338ced",  # density         blue
    "#e76624",  # crossing        orange
    "#00a888",  # merge           aqua
    "#d28e05",  # opposite        amber
    "#e24d8b",  # vertical        magenta
    "#0aac23",  # overtake        green
    "#9887ef",  # disorder        violet
    "#eb6263",  # hold            red
    "#22a7b8",  # event           teal
    "#c97a4a",  # fleet_mix       copper
    "#b86fd9",  # wrong_level     orchid
    "#8f9a2a",  # bunching        olive
    "#5c86c7",  # turn            steel
    "#c29035",  # nonconformance  ochre
    "#d06aa8",  # blocked_area    pink
    "#2e9c5a",  # wind            jade
], strict=True))


# Blocked areas: outlined and hatched in the blocked_area driver colour, strong while closed, faint otherwise.
CLOSED = DRIVER_COLOURS["blocked_area"]
_CLOSED_ALPHA = {"line": (235, 70), "hatch": (150, 30), "fill": (22, 0), "text": (255, 120)}


def closed_rgba(active: bool, part: str) -> list[int]:
    """Colour of one part ('line', 'hatch', 'fill', 'text') of a blocked area, closed (`active`) or not."""
    closed, open_ = _CLOSED_ALPHA[part]
    return rgba(CLOSED, closed if active else open_)


def rgba(hex_colour: str, alpha: int = 255) -> list[int]:
    """'#rrggbb' to the [r, g, b, a] list pydeck takes."""
    return [int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)] + [alpha]


def driver_colour(driver: str) -> str:
    return DRIVER_COLOURS.get(driver, MUTED)


def driver_rgba(driver: str, alpha: int = 255) -> list[int]:
    return rgba(driver_colour(driver), alpha)


# deck.gl tooltip: `text`, not `html`, so the `tip` column (which carries user-supplied ids) is set as
# text and can never be parsed as markup. white-space keeps the tips' line breaks.
MAP_TOOLTIP = {"text": "{tip}", "style": {
    "background": SURFACE, "color": TEXT, "border": f"1px solid {LINE}", "fontFamily": MONO,
    "fontSize": "11px", "lineHeight": "1.45", "padding": "6px 8px", "whiteSpace": "pre-line"}}


# ---------------------------------------------------------------- CSS (only what theming cannot do)
# No "<" inside the style text, comments included: Streamlit's HTML sanitiser drops the whole sheet then.
CSS = f"""<style>
/* Streamlit chrome: toolbar actions, deploy button, menu, decoration bar, footer. The toolbar itself
   stays: it holds the button that reopens a collapsed sidebar. */
[data-testid="stToolbarActions"], [data-testid="stDecoration"], [data-testid="stAppDeployButton"],
[data-testid="stMainMenu"], footer {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
[data-testid="stMainBlockContainer"] {{ max-width: 100%; padding: 1.1rem 1.75rem 2rem 1.75rem; }}
[data-testid="stSidebarContent"] {{ padding-top: 0; }}
[data-testid="stSidebarUserContent"] {{ padding: 1.1rem 1.1rem 2rem 1.1rem; }}
[data-testid="stSidebarHeader"] {{ height: 0; padding: 0; min-height: 0; }}
[data-testid="stSidebarCollapseButton"] {{ position: absolute; top: .9rem; right: .6rem; z-index: 2; }}
[data-testid="stExpandSidebarButton"] {{ position: fixed; top: .95rem; left: .8rem; z-index: 999990; }}
/* sidebar collapsed: make room for its reopen button beside the title */
.stApp:has([data-testid="stExpandSidebarButton"]) [data-testid="stMainBlockContainer"] {{ padding-left: 3.4rem; }}

/* figures in monospace: slider values and ticks, number inputs, tables */
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"],
[data-testid="stNumberInputField"] {{ font-family: {MONO}; font-variant-numeric: tabular-nums; font-size: .8rem; }}
[data-testid="stWidgetLabel"] p {{ font-size: .72rem; letter-spacing: .08em; text-transform: uppercase;
  color: {MUTED}; font-weight: 600; }}
[data-testid="stExpander"] summary p {{ font-size: .8rem; color: {MUTED}; }}
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] {{ gap: .7rem; }}

/* primary button: dark text on the accent */
.st-key-generate button {{ color: {BG}; font-weight: 600; letter-spacing: .04em; }}
.st-key-generate button p {{ color: {BG}; }}

/* the map frame (the scopes of a pair are keyed scope_ plus the variant name) */
.st-key-scope, [class*="st-key-scope_"] {{ border: 1px solid {LINE}; border-radius: 4px; overflow: hidden;
  background: {BG}; }}
.st-key-timeline {{ margin-bottom: -.4rem; }}

/* brand + readout bar */
.cs-brand {{ display: flex; flex-direction: column; gap: .1rem; margin: 0 0 .3rem 0; }}
.cs-mark {{ font-family: {MONO}; font-weight: 700; font-size: .95rem; letter-spacing: .16em; color: {ACCENT}; }}
.cs-name {{ font-size: .78rem; color: {MUTED}; letter-spacing: .02em; }}
.cs-readout {{ display: flex; flex-wrap: wrap; align-items: center; gap: .35rem 1.6rem; padding: .1rem 0 .2rem 0;
  font-family: {MONO}; font-size: .78rem; color: {TEXT}; font-variant-numeric: tabular-nums; }}
.cs-readout .k {{ color: {MUTED}; font-size: .66rem; letter-spacing: .12em; text-transform: uppercase;
  margin-right: .45rem; font-family: {SANS}; font-weight: 600; }}
.cs-readout .now {{ color: {ACCENT}; }}
.cs-readout .title {{ font-family: {SANS}; font-size: 1.15rem; font-weight: 600; color: {TEXT};
  letter-spacing: .01em; margin-right: auto; }}
.cs-state {{ display: inline-block; padding: .05rem .45rem; border: 1px solid {LINE}; border-radius: 3px;
  font-size: .66rem; letter-spacing: .14em; color: {MUTED}; }}
.cs-state.live {{ color: {ACCENT}; border-color: {ACCENT}55; }}

/* section labels */
.cs-label {{ font-size: .66rem; letter-spacing: .14em; text-transform: uppercase; color: {MUTED};
  font-weight: 600; margin: .35rem 0 .1rem 0; display: flex; align-items: center; gap: .5rem; }}
.cs-info {{ font-size: .8rem; letter-spacing: 0; opacity: .75; }}
.cs-info:hover {{ opacity: 1; color: {TEXT}; }}
.cs-info, .cs-readout [title], .cs-tile[title], .cs-legend [title] {{ cursor: help; }}
.cs-label::after {{ content: ""; flex: 1; height: 1px; background: {LINE}; }}

/* stat tiles */
.cs-tiles {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1px; background: {LINE};
  border: 1px solid {LINE}; border-radius: 4px; overflow: hidden; }}
.cs-tile {{ background: {BG}; padding: .5rem .6rem .45rem .6rem; }}
.cs-tile .v {{ font-family: {MONO}; font-size: 1.15rem; line-height: 1.2; color: {TEXT};
  font-variant-numeric: tabular-nums; }}
.cs-tiles.wide {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
.cs-tile .v.alert {{ color: {WARN}; }}
.cs-tile .k {{ font-size: .62rem; letter-spacing: .1em; text-transform: uppercase; color: {MUTED};
  line-height: 1.3; overflow-wrap: anywhere; }}  /* a long label ("Interacting pairs") wraps, it is not cut */

/* driver legend */
.cs-legend {{ display: flex; flex-wrap: wrap; gap: .35rem .9rem; font-size: .78rem; color: {TEXT}; }}
.cs-legend span {{ display: inline-flex; align-items: center; gap: .4rem; }}
.cs-legend i {{ width: .7rem; height: .7rem; border-radius: 2px; border: 1.5px solid; display: inline-block; }}
.cs-muted {{ color: {MUTED}; font-size: .78rem; }}

/* the variant heading above each scope of a pair */
.cs-variant {{ display: flex; align-items: baseline; gap: .6rem; margin: .1rem 0 .15rem 0; min-width: 0; }}
.cs-variant .key {{ font-family: {MONO}; font-weight: 700; font-size: .9rem; color: {ACCENT};
  border: 1px solid {ACCENT}55; border-radius: 3px; padding: 0 .4rem; }}
.cs-variant .what {{ font-size: .82rem; color: {TEXT}; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }}
</style>"""


# ---------------------------------------------------------------- HTML helpers
def brand() -> str:
    return ('<div class="cs-brand"><span class="cs-mark">CSGEN</span>'
            '<span class="cs-name">complexity scenario generator</span></div>')


def _tip(text: str | None) -> str:
    """A `title` attribute: the browser's hover tooltip (the CSS gives such elements a help cursor)."""
    return f' title="{escape(text)}"' if text else ""


def section(label: str, tip: str | None = None) -> str:
    """A section heading; with `tip`, an info mark that explains the section on hover."""
    mark = f'<span class="cs-info"{_tip(tip)}>ⓘ</span>' if tip else ""
    return f'<div class="cs-label"><span>{escape(label)}</span>{mark}</div>'


def readout(title: str, cells: list[tuple[str, str]], *, live: bool, now: str | None = None,
            tips: dict[str, str] | None = None, title_tip: str | None = None) -> str:
    """The bar above the map: scenario title, key/value readouts, the 'now' clock, a state badge. `tips`
    explains a readout on hover, by its key; `title_tip` the scenario."""
    tips = tips or {}
    parts = [f'<span class="title"{_tip(title_tip)}>{escape(title)}</span>']
    parts += [f'<span{_tip(tips.get(k))}><span class="k">{escape(k)}</span>{escape(v)}</span>' for k, v in cells]
    if now is not None:
        parts.append(f'<span{_tip(tips.get("Now"))}><span class="k">Now</span>'
                     f'<span class="now">{escape(now)}</span></span>')
    state = ('<span class="cs-state live" title="This traffic was flown by the simulator.">'
             'SIMULATED</span>' if live else
             '<span class="cs-state" title="Nothing simulated yet: press Generate.">STANDBY</span>')
    return f'<div class="cs-readout">{"".join(parts)}{state}</div>'


def stat_tiles(items: list[tuple[str, int | str]], alert: frozenset[str] = frozenset(), *, wide: bool = False,
               tips: dict[str, str] | None = None) -> str:
    """A grid of figure tiles (two per row, three when `wide`); labels in `alert` are highlighted when their
    value is non-zero. `tips` explains a tile on hover, by its label."""
    tips = tips or {}
    tiles = "".join(
        f'<div class="cs-tile"{_tip(tips.get(k, k))}><div class="v{" alert" if k in alert and v else ""}">'
        f'{escape(str(v))}</div><div class="k">{escape(k)}</div></div>'
        for k, v in items
    )
    return f'<div class="cs-tiles{" wide" if wide else ""}">{tiles}</div>'


def variant_heading(key: str, what: str) -> str:
    """The heading above one scope of a pair: the variant's name and what it is made of."""
    return (f'<div class="cs-variant"><span class="key">{escape(key.upper())}</span>'
            f'<span class="what" title="{escape(what)}">{escape(what)}</span></div>')


def legend(drivers: list[str], tips: dict[str, str] | None = None) -> str:
    """The drivers present, as colour chips; `tips` explains a driver on hover."""
    if not drivers:
        return '<div class="cs-muted">No hotspots in this scenario.</div>'
    tips = tips or {}
    chips = "".join(
        f'<span{_tip(tips.get(d))}><i style="border-color:{driver_colour(d)};background:{driver_colour(d)}33"></i>{escape(d)}</span>'
        for d in drivers
    )
    return f'<div class="cs-legend">{chips}</div>'


# ---------------------------------------------------------------- timeline
TIMELINE_ROW_PX = 22
TIMELINE_AXIS_PX = 18  # the chart is fitted to its height, axis included


def timeline_chart(frame: pd.DataFrame, now_min: float, duration_min: float) -> alt.LayerChart:
    """One bar per hotspot over its active window, labelled inside, with a 'now' rule. Rows of `kind`
    'closure' (blocked areas) are drawn as dashed, nearly empty bars: the time an area is closed.

    No y axis (labels sit inside the bars), so the x range spans the container like the time slider
    beneath it; the side padding matches the slider's thumb inset so both scales line up.
    """
    axis = alt.Axis(title=None, orient="top", labelPadding=3, tickSize=3, grid=True,
                    tickCount=max(2, min(12, int(duration_min // 10))), labelExpr="'T+' + datum.value",
                    labelColor=MUTED, labelFont=MONO, labelFontSize=10, tickColor=LINE, gridColor=LINE,
                    domainColor=LINE)
    x = alt.X("t_start_min:Q", scale=alt.Scale(domain=[0, duration_min], nice=False, zero=True), axis=axis)
    y = alt.Y("id:N", sort=None, axis=None)
    colour = alt.Color("driver:N", legend=None,
                       scale=alt.Scale(domain=list(DRIVER_COLOURS), range=list(DRIVER_COLOURS.values())))
    tooltip = [alt.Tooltip("label:N", title="hotspot"),
               alt.Tooltip("t_start_min:Q", title="from (min)", format=".0f"),
               alt.Tooltip("t_end_min:Q", title="to (min)", format=".0f"), alt.Tooltip("intensity:Q", format=".2f")]
    base = alt.Chart(frame)
    bar = dict(height=TIMELINE_ROW_PX - 6, cornerRadius=2, strokeWidth=1)
    bars = base.transform_filter("datum.kind != 'closure'").mark_bar(fillOpacity=.28, **bar).encode(
        x=x, x2="t_end_min:Q", y=y, color=colour, stroke=colour, tooltip=tooltip)
    closures = base.transform_filter("datum.kind == 'closure'").mark_bar(
        fillOpacity=.08, strokeDash=[4, 3], **bar).encode(
        x=x, x2="t_end_min:Q", y=y, color=colour, stroke=colour,
        tooltip=[alt.Tooltip("label:N", title="blocked area"),
                 alt.Tooltip("t_start_min:Q", title="closed from (min)", format=".0f"),
                 alt.Tooltip("t_end_min:Q", title="to (min)", format=".0f")])
    labels = base.mark_text(align="left", baseline="middle", dx=6, font=MONO, fontSize=10.5, color=TEXT).encode(
        x="t_start_min:Q", y=y, text="label:N")
    now = alt.Chart(pd.DataFrame({"t": [now_min]})).mark_rule(color=ACCENT, strokeWidth=1.5).encode(x="t:Q")
    height = TIMELINE_ROW_PX * max(1, len(frame)) + TIMELINE_AXIS_PX
    padding = {"left": 6, "right": 6, "top": 2, "bottom": 2}
    return (alt.layer(bars, closures, labels, now).properties(height=height, padding=padding)
            .configure(background="transparent", font=SANS).configure_view(strokeWidth=0))

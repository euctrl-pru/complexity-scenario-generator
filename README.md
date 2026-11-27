# complexity-scenario-generator (`csgen`)

Synthetic air traffic scenarios with labelled complexity, for benchmarking a complexity measure that turns
trajectories into a value per airspace cell over time. Each run is flown by the
[minisky](https://github.com/open-aviation/minisky) simulator and comes with labels saying where, when, at
which levels and why the traffic was made complex, so the measure's maps can be scored against a known
design. The airspace is synthetic (a 200 × 200 NM box, FL245–FL410, centred on 50°N 5°E by default).

```sh
uv sync --all-extras --dev                                    # Python 3.11+; develops on 3.12
uv run csgen list                                             # the 27 presets
uv run csgen generate crossing_flows --seed 7 --out runs/crossing
uv run streamlit run streamlit_app.py                         # the app, at http://localhost:8501
uv run pytest -q                                              # fast tests; `-m slow` for the long ones
```

## Running

**Command line.** `csgen list` prints the presets. `csgen generate <preset name or config.yaml>` writes a
bundle (below) and prints the aircraft count, the number of interacting pairs, any warnings and compose's
notes:

```sh
uv run csgen generate crossing_flows --seed 7 --intensity 0.8 --duration-min 60 --out runs/crossing-hi
uv run csgen generate my_config.yaml --format csv                  # a config file (see Config reference); CSV tables
uv run csgen generate crossing_flows --resolution --duration-min 30 # conflict resolution on
uv run csgen generate matched_interactions --duration-min 30       # a matched pair: two runs in one bundle
```

Options: `--seed`, `--intensity` (0–1, the preset's knob), `--duration-min`, `--resolution/--no-resolution`,
`--format parquet|csv` (default parquet), `--out` (default `runs/<name>-seed<seed>`), `--debug`. The command
line has no size limit. An invalid config exits with code 2 and a message naming the block and field; a
failure inside the simulator exits with code 2 and a one-line message with the simulation time; any other
error exits with code 1 and one line (`internal error: …`; `--debug` adds the traceback).

**App.** `uv run streamlit run streamlit_app.py [--server.port N]` opens a single page: preset, intensity,
seed, duration and conflict resolution in the sidebar, the preset's block parameters, and a YAML editor to
combine blocks freely; the main area shows a radar-style map with the tracks and hotspot outlines, a
hotspot timeline above a time slider, a level filter, the hotspot table, counts (aircraft, peak, and
distinct pairs that interacted, were in predicted conflict or lost separation) and the post-run warnings,
and the sidebar offers the bundle as a zip download. A matched pair is shown as
two maps side by side under one time slider. The bar above the map says how the app runs: `LOCAL · no cap`
or `HOSTED · cap 250 / 3 h`. The **Play** button beside the timeline animates the traffic, one minute per second.
Every control, figure, table column and legend entry
explains itself on hover (the `?` and `ⓘ` marks), and the **Guide** button at the top of the rail describes
the map, every preset, block and driver. `?autorun=1` generates once on a session's first load and
`&preset=<name>` picks the preset it starts from (for demo links).

If you run Streamlit from another Python environment than the project's `.venv`, install the package there
in editable mode with the pinned app packages (`pip install -r requirements.txt`). Otherwise Streamlit
imports whatever copy of `csgen` is installed in that environment, which may be an old one.

**As a library.**

```python
from csgen.bundle import write_bundle
from csgen.config import load_preset, with_overrides
from csgen.run import generate

cfg = with_overrides(load_preset("crossing_flows"), seed=7, intensity=0.8, duration_min=60)
run = generate(cfg)              # run.trajectories, run.interactions, run.conflicts, run.plan, run.warnings
write_bundle(run, "runs/crossing-lib")
```

A config with `variants` (a matched pair) goes through `csgen.run.generate_pair` instead, which returns the
runs keyed by variant.

## What a run contains

A bundle is a folder (the app offers it as one zip):

| File | Contents |
|---|---|
| `trajectories.parquet` | one row per aircraft per sample (every 5 s by default), as flown by minisky |
| `interactions.parquet` | pairs within 20 NM and less than 3000 ft of each other, every 30 s (see Labels) |
| `conflicts.parquet` | minisky's predicted conflicts and losses of separation: `timestamp`, `callsign_a`, `callsign_b`, `kind` (`conflict` or `los`) |
| `flights.parquet` | the plan: `callsign`, `typecode`, `t_entry` (s), `block_id`, `route` and `planned_route` (JSON lists of points with `lat`, `lon`, `fl`, `mach`, `cas_kt`, `vs_fpm` (the commanded rate of a level change into the point) and `turn_radius_nm` (a fly-turn point, as in a hold); `planned_route` is the route before non-conformance offsets or rerouting around a blocked area) |
| `labels.geojson` | the design labels, one feature per hotspot |
| `scenario.scn` | the minisky scenario that was flown |
| `config.yaml` | the full resolved config, with the csgen and minisky versions, the run's warnings and compose's notes under `meta` |

With `--format csv` the four tables are `.csv` files (timestamps in ISO 8601).

Trajectory columns, chosen to load directly into the `traffic` library: `timestamp` (UTC), `callsign`,
`icao24` (synthetic), `typecode`, `latitude`, `longitude`, `altitude` (ft), `groundspeed` (kt), `track`
(deg), `vertical_rate` (ft/min), `flight_id` (equal to the callsign), `block_id` (the block that created
the flight). Scenarios start at 2026-01-01T00:00Z unless `options.start_time` says otherwise.

Interaction columns: `timestamp`, `callsign_a`, `callsign_b` (a < b), `latitude`, `longitude`, `altitude`
(the pair's midpoint), `h_sep_nm`, `v_sep_ft`, `closure_kt`, `track_diff` (deg), and the classes
`horizontal` (tracks more than 20° apart), `vertical` (different phases, threshold 500 ft/min), `speed`
(groundspeeds more than 35 kt apart), plus `conflict` and `los` from minisky's detection at that sample.
A pair is in the table when it is within 20 NM and less than 3000 ft: aircraft exactly 3000 ft apart (three
flight levels) are not. The `conflict` and `los` flags only cover pairs that are in the table at one of its
30 s samples; to count conflicts or losses of separation, use the conflicts table, which has every sample.

A matched pair's bundle has one normal run per variant in `a/` and `b/` (each with its own `config.yaml`), a
`match.json` with the matched quantity for both runs and their relative difference, and the pair's
`config.yaml` at the top.

`config.yaml` regenerates the run exactly: `csgen generate runs/crossing/config.yaml` gives byte-identical
files. All randomness comes from the config's `seed`.

## Labels

Two layers come with every run.

**Design labels** (`labels.geojson`, `run.plan.hotspots`) are what was intended, fixed at compose time from
the plan. One feature per hotspot: a polygon (GeoJSON `[lon, lat]`), and properties `block_id`, `drivers`
(from a fixed vocabulary: `density crossing merge opposite vertical overtake disorder hold event fleet_mix
wrong_level bunching turn nonconformance blocked_area wind`), `fl_min`, `fl_max`, `t_start`, `t_end`
(seconds from scenario start), `intensity`, `params` (the driver's raw parameters) and `callsigns`. Labels
are polygons, not cells, so they survive any change of grid. `csgen.labels.from_geojson` reads them back.

**Reference metrics** are what actually happened, computed from the trajectories: the interaction table, the
conflicts table, and `csgen.grid.grid_metrics`, which bins both onto a grid of your choice (cell size in NM,
level band in FL, time bin in s). Per cell and time bin it gives `count`, `n_interactions`, `n_horizontal`,
`n_vertical`, `n_speed`, `n_conflict`, `n_los` (distinct pairs), `track_dispersion` (circular variance),
`speed_dispersion`, `share_turning`, `share_vertical` and `route_deviation_nm` (from the planned route).
`csgen.grid.rasterise` turns the design labels into one row per (cell, time bin, hotspot) on the same grid,
so a cell can belong to several hotspots, and `csgen.grid.count_variability` gives the coefficient of
variation of the count over time per cell.

To compare with an algorithm's per-cell output, put both on the algorithm's grid:

```python
import json
from pathlib import Path

import pandas as pd

from csgen.compose import compose
from csgen.config import load_config
from csgen.grid import GRID_KEYS, Grid, grid_metrics, rasterise
from csgen.labels import from_geojson

run = Path("runs/crossing")
plan = compose(load_config(run / "config.yaml"))  # airspace, duration, start time, planned routes
traj = pd.read_parquet(run / "trajectories.parquet")
inter = pd.read_parquet(run / "interactions.parquet")
hotspots = [h for h in from_geojson(json.loads((run / "labels.geojson").read_text()))
            if h.drivers != ["wind"]]

grid = Grid(plan.airspace, plan.duration_s, plan.options.start_time,
            cell_nm=20, fl_band=20, time_bin_s=300)          # use your algorithm's grid
metrics = grid_metrics(traj, inter, grid, planned=plan.flights)  # one row per non-empty (ix, iy, iz, it)
mask = rasterise(hotspots, grid)                                 # one row per (cell, bin, hotspot)

labelled = mask[GRID_KEYS].drop_duplicates().assign(labelled=True)
cells = metrics.merge(labelled, on=GRID_KEYS, how="left").fillna({"labelled": False})
# join your algorithm's output on GRID_KEYS here, e.g. cells.merge(algo, on=GRID_KEYS)
print(grid.shape)
print(cells.groupby("labelled")[["count", "n_interactions", "n_horizontal"]].sum())
```

`ix`, `iy` count cells east and north from the airspace's south-west corner, `iz` level bands up from its
floor, `it` time bins from the start; `grid.cell_polygon(ix, iy)` gives a cell's outline.

### Rules the labels follow

- **Labels cover the airspace only.** Routes start and end 20 NM beyond the boundary, so the trajectories
  include a run-in and run-out outside it where traffic can meet without a label (opposite flows do). Clip
  to the airspace polygon when scoring.
- **Warm start.** Traffic is present from t = 0: aircraft that would already be en route are created at
  their planned position mid-route.
- **No aircraft is created on top of another.** Where blocks share reference times (two streams through
  one point) or traffic is random, the plan can create an aircraft within 5 NM and less than 1000 ft of
  one created at the same instant, or of one created earlier that is still inside the airspace or on its
  way in (an aircraft that has left the airspace, in its run-out, does not count). Compose drops the later
  flight in plan order, takes it out of every hotspot (counted in `params.n_dropped_at_creation`) and says
  so in a note (`Plan.notes`, printed by the CLI, shown under the app's checks, `meta.notes` in
  `config.yaml`), naming at most 10 callsigns. Notes are not warnings, but a block that loses more than 5%
  of its flights this way gets a warning. This happens whether resolution is on or off, so both give the
  same plan. The blocks are built so that it rarely happens: a crossing's or a vertical block's first
  meeting is some 37 s into the run (later at a shallow angle) instead of at t = 0, opposite directions are
  out of phase, and overtaking aircraft are placed clear of every creation. No preset loses more than 1% of
  its flights at its defaults (`disordered`: 2 of 290).
- **Every hotspot has flights and a window inside the run.** After the creation rule, a hotspot left
  without flights, or whose window falls outside the run (an event planned after the end of a short run),
  is dropped with a warning; windows are clipped to the run. When a `wrong_level` modifier moves every
  flight of a block by one offset, the block's hotspot moves its level band with them
  (`params.band_moved_fl`).
- **Conflict resolution is off by default** (`options.resolution`), so designed conflicts actually happen.
  With it on, minisky resolves with its MVP method and the labels still describe the design. It reduces
  losses of separation, without a guarantee of removing them: `crossing_flows` at its defaults has 34
  pairs in loss of separation with resolution off and 1 with it on.
- **Outside the labels there is proximity, not complexity.** Plain interaction rows (none of the three
  classes) occur outside hotspots by design: aircraft in trail on one stream, a merged flow, adjacent
  lanes. Classified interactions (horizontal, vertical or speed) inside the airspace are all inside a
  hotspot, for every preset at its defaults, with two exceptions by design: `wrong_level` (its two base
  streams pass each other 1000 ft apart all run long; only the wrong-level flights are labelled) and
  `sudden_closure` (aircraft inside the area when it closes keep their route, and a pair with one of them
  can sit inside the closed area, the hole of the ring label).
- **Intensity is ordinal within one driver**, not comparable across drivers: 0.5 crossing is not claimed
  equal to 0.5 vertical.
- **Crossing and merge discs** have a radius of clamp(10 / sin(θ/2), 15, 60) NM for a convergence angle θ
  (15 NM at 90°), because two aircraft are within the 20 NM interaction distance of each other further from
  the point when the angle is shallow.
- **Spacing.** A merge keeps its merged flow at least 50 s apart; random (`poisson`) spacing keeps the same
  50 s minimum gap.
- **Disorder traffic stays inside its label**: the region grown by 20 NM. Routes that end inside the
  airspace are deleted at their end.
- **Blocked areas** are labelled with a ring around the area, at least 20 NM wide and reaching 5 NM beyond
  the outermost detour lane (about 45–50 NM in `avoidance` and `sudden_closure`), over the area's levels,
  for its whole active window (until the last rerouted flight is back on its route, when later). After a
  mid-run closure, `params.settle_until` marks the end of the transient (`settle_min`, default 20 min).
- **The wind label covers the whole airspace**, every level, the whole run. Treat hotspots with
  `drivers == ["wind"]` separately when scoring.
- **Each modifier adds its own hotspot** `<block id>.<modifier type>`: a 5 NM corridor along the affected
  routes, split per level band (fleet mix, wrong level, bunching, non-conformance), or a 10 NM disc at the
  turn point (turn). It also adds its driver to the block's own hotspots.
- **Windows.** A crossing, merge or vertical label lasts from its first meeting to its last, with a margin
  either side for crossing its disc (at least 2 min); a hold's from the first holder coming within 20 NM of the fix until the last is 20 NM
  away again; a density label (`label_density`) from its stream's first entry into the airspace to its last
  exit. Every label is clipped to the airspace and to the run.
- **Hotspots are not merged.** Where they overlap, each keeps its own feature and raster rows.
- **Evidence.** Each preset names the statistic that shows its driver (`evidence:`). The acceptance tests
  check it over the hotspot's footprint (polygon, levels, window), against low and high intensity, not per
  default grid cell.

After simulating, `csgen.check` compares plan and reality and reports warnings (in the CLI output, the app
and `config.yaml`): a planned aircraft that never appears, a hotspot no aircraft visited, aircraft reaching a
hotspot more than 2 min off the planned time, flights not holding their planned level, and — at compose
time — a planned loss of separation inside the airspace but outside every hotspot. That last check samples
the plan every 30 s: it is a guard against unlabelled conflicts, not a guarantee that there are none.

## Presets

Every preset has one intensity knob (0–1) mapped to its main driver. Pass `--intensity` to change it.

| Preset | What it isolates | Hotspot drivers | Intensity drives | Evidence |
|---|---|---|---|---|
| `arrival_funnel` | three descending arrival streams and a departure stream climbing through the funnel at its fix | vertical | mover rate 2–24/h | `n_vertical` |
| `avoidance` | three streams rerouted around an area closed for the whole run | blocked_area | area radius 10–40 NM | `route_deviation_nm` |
| `boundary_interactions` | a crossing 15 NM inside the east boundary | crossing | crossing rate 4–30/h | `n_horizontal` |
| `bunching` | one stream arriving in bursts at the same hourly rate | bunching | burst size 1–8 | `count_variability` |
| `calm_baseline` | two sparse, separated streams; no hotspot (false-alarm control) | — | nothing (fixed 4/h per stream) | `none` |
| `climb_through_crossing` | climbers through a crossing | crossing, vertical | crossing rate 4–30/h; mover rate 2–24/h | `n_horizontal` |
| `composite` | crossing, merge and vertical hotspots that appear and dissolve over a disorder region | crossing, merge, vertical, disorder | crossing rate 4–30/h; merge rate 4–20/h per inbound stream; mover rate 2–24/h; disorder rate 10–60/h | `n_interactions` |
| `crossing_flows` | two streams crossing at 90° | crossing | crossing rate 4–30/h | `n_horizontal` |
| `dense_ordered` | five parallel lanes 1000 ft apart: density with no classified interactions | density | stream rate 10–40/h | `count` |
| `disordered` | free-route traffic over the whole airspace | disorder | disorder rate 40–250/h | `track_dispersion` |
| `holding_stack` | a holding stack with a stream passing below it | hold | stack size 1–6 | `share_turning` |
| `matched_density` | pair: same peak count, ordered lanes (a) vs free route (b) | density, disorder | stream rate 10–40/h; disorder rate 44–198/h | `track_dispersion` |
| `matched_interactions` | pair: same interaction pairs, crossing at 90° (a) vs 30° (b) | crossing | crossing rate 4–15/h | `interaction_pairs` |
| `merge_point` | three streams merging at one fix | merge | merge rate 4–20/h per inbound stream | `n_horizontal` |
| `narrow_corridor` | a crossing squeezed between two closed areas | crossing, blocked_area | crossing rate 4–30/h | `n_interactions` |
| `neighbouring_hotspots` | two crossings 30 NM apart on one east–west line, at FL350 and FL360 | crossing | crossing rate 4–30/h | `n_horizontal` |
| `non_conformance` | a stream flying lateral and timing offsets from its plan | nonconformance | lateral σ 0–5 NM, timing σ 0–120 s | `route_deviation_nm` |
| `non_nominal_event` | one rapid descent through dense_ordered's lanes | density, event | stream rate 10–40/h | `n_vertical` |
| `opposite_flows` | head-on streams on one route and level | opposite | opposite rate 4–30/h per direction | `n_los` |
| `performance_mix` | turboprops and heavies mixed into a jet stream | fleet_mix | mixed share 0–0.6 | `speed_dispersion` |
| `shallow_convergence` | two streams converging at 20° | crossing | crossing rate 4–20/h | `n_interactions` |
| `speed_mix` | fast and slow aircraft in trail on one route | overtake | fast-aircraft rate 2–20/h | `n_speed` |
| `sudden_closure` | an area closing at minute 20 under three streams | blocked_area | stream rate 4–30/h | `share_turning` |
| `turning_traffic` | a stream turning near a straight one | turn | turn angle 0–90° | `share_turning` |
| `vertical_mix` | climbers through a level stream | vertical | mover rate 2–24/h | `n_vertical` |
| `wind` | the crossing under a westerly wind | crossing, wind | wind 0–120 kt | `groundspeed_difference` |
| `wrong_level` | a share of eastbounds at the westbounds' level, head-on | wrong_level | wrong-level share 0–0.5 | `n_los` |

Most evidence names are `grid_metrics` columns. The others: `count_variability` is
`grid.count_variability`; `interaction_pairs` is the number of distinct pairs with a horizontal
interaction (`metrics.horizontal_pairs`); `groundspeed_difference` is the mean groundspeed of the crossing's
first stream minus its second; `none` means no driver (the baseline should light up nothing). All presets
run for 120 min at intensity 0.5 by default; each preset file explains its geometry in comments
(`src/csgen/presets/`).

## Config reference

A config is YAML; `csgen generate` accepts a file path and the app's editor accepts the text. Positions are
local `[x_nm, y_nm]` (east, north) from the airspace centre, levels are flight levels, times are minutes from
the start, tracks are degrees. Unknown fields are errors, and so are values that cannot be flown: numbers
must be finite, durations, time steps and dimensions positive, Mach within 0.2–0.95 and CAS within
100–400 kt, a route must cross the airspace, and a hold's disc must lie inside it. `name` and every `id` are
1–40 letters, digits, `_`, `.` or `-`. A `typecode` is an ICAO type the performance model knows (OpenAP's
list, 58 types such as A320, B738, B38M, B788, A333); anything else is refused, because minisky would
silently fly it as a B744.

```yaml
name: my_scenario
seed: 0
duration_min: 120
intensity: 0.5          # optional preset knob: sets the intensity of every element with main: true
airspace: {}            # required, may be empty
options: {}             # required, may be empty
blocks:
  - {type: crossing, id: x1, at: [0, 0], angle: 60, main: true}
  - type: stream
    id: s1
    through: [0, 50]
    track: 90
    fl: 370
    typecode: B738      # the default A320 does not hold FL370 in minisky
    modifiers: [{type: turn, at: [20, 50], angle: 45}]
blocked_areas:
  - {id: closed, center: [60, 0], radius_nm: 15}
```

Top level: `name` (required), `seed` 0, `duration_min` 120, `intensity` none, `airspace`, `options`,
`blocks` (required), `blocked_areas` [], `variants` and `match` (a matched pair: exactly two named block
lists, `blocks: []`, and `match: peak_count` or `interaction_pairs`), `evidence` (documentation for the
tests), `meta` (written by bundles, ignored).

`airspace`: `center` [50.0, 5.0] (lat, lon), `width_nm` 200, `height_nm` 200 (at most 3000), `fl_min` 245,
`fl_max` 410.

`options`: `resolution` false, `sim_dt_s` 5, `sample_s` 5 (a multiple of `sim_dt_s`), `start_time`
"2026-01-01T00:00:00Z" (ISO 8601), `wind` none. `wind`: `direction_deg` 270 (blowing from), `speed_kt` none → 0–120 kt by intensity, `intensity`
0.5, `main` false. The wind is constant over the whole run and is planned for in the timing.

Every block has `type`, `id` (unique), `intensity` 0.5, `main` false (driven by the top-level `intensity`)
and `modifiers` []. `null` (none) means the knob decides; rates are per hour (a stream holds at most 100,000
aircraft). Defaults:

| Block | Fields (default) |
|---|---|
| `stream` | `through` (required), `track` (required), `fl` (required), `rate_per_h` none → `rate_min` 4 … `rate_max` 30, `mach` 0.78, `cas_kt` none, `typecode` A320, `spacing` even (`even`, `poisson`, `bunched`), `burst` 4, `label_density` false |
| `crossing` | `at` (required), `track` 90, `angle` 90 (second track = track + angle), `fl` 350, `fl_b` none (= fl), `rate_per_h` none → `rate_min` 4 … `rate_max` 30 per stream, `mach` 0.78, `typecode` A320, `spacing` even, `radius_nm` none (from the angle), `t_start_min` 0, `t_end_min` none |
| `merge` | `at`, `out_track`, `in_tracks` (2–4) (required), `fl` 350, `rate_per_h` none → 4 … min(20, 72 / n) per inbound stream, `mach` 0.78, `typecode` A320, `spacing` even, `jitter_s` 20, `radius_nm` none (from the closest inbound angle), `t_start_min` 0, `t_end_min` none |
| `opposite` | `through`, `track` (required), `fl` 350, `rate_per_h` none → 4 … 30 per direction, `mach` 0.78, `typecode` A320, `spacing` even, `half_width_nm` 5, `t_start_min` 0, `t_end_min` none |
| `vertical` | `at`, `cruise_track`, `mover_track`, `from_fl`, `to_fl` (required), `cruise_fl` 350, `cruise_rate_per_h` 12, `mover_rate_per_h` none → 2 … 24, `mach` 0.78, `typecode` B38M, `spacing` even, `radius_nm` 20, `phase_s` 0, `t_start_min` 0, `t_end_min` none |
| `overtake` | `through`, `track` (required), `fl` 350, `slow_mach` 0.70, `fast_mach` 0.84, `slow_rate_per_h` 12, `fast_rate_per_h` none → 2 … 20, `typecode` B788, `spacing` even, `half_width_nm` 5, `t_start_min` 0, `t_end_min` none |
| `disorder` | `center` [0, 0], `width_nm`/`height_nm` none (the airspace's), `fls` [330, 340, 350, 360, 370], `per_h` none → `per_h_min` 10 … `per_h_max` 120, `mach` 0.78, `typecode` B738, `times` random (`random`, `even`) |
| `hold` | `at` (required), `inbound_track` 90, `bottom_fl` 310, `n` none → 1 … 6 aircraft, `leg_nm` 8, `laps` 6, `cas_kt` 230, `typecode` A320, `radius_nm` none (from the leg), `t_start_min` 5, `passing_track` none, `passing_fl` none, `passing_rate_per_h` 12 |
| `event` | `at`, `track`, `t_min` (required), `from_fl` 390, `to_fl` 250, `typecode` A333, `mach` 0.78, `radius_nm` 15 |

Modifiers go in a block's `modifiers` list; each has `type`, `intensity` 0.5 and `main` false:

| Modifier | Fields (default) |
|---|---|
| `fleet_mix` | `types` {AT76: 0.5, B77W: 0.5} (type → weight), `share` none → 0 … 0.6 |
| `wrong_level` | `share` none → 0 … 0.5, `offset_fl` 10 |
| `bunching` | `burst` none → 1 … 8 |
| `turn` | `at` (required), `angle` none → 0 … 90° (positive right, at most ±90) |
| `nonconformance` | `lateral_sigma_nm` none → 0 … 5, `time_sigma_s` none → 0 … 120 |

Blocked areas (`blocked_areas`): `id` (required), `center` [0, 0], `radius_nm` none → 10 … 40 NM,
`polygon` none (local points; replaces centre and radius), `fl_min`/`fl_max` none (the airspace band),
`t_start_min` 0, `t_end_min` none (end of run), `intensity` 0.5, `main` false, `margin_nm` 5 (detours keep
this far away), `settle_min` 20. Flights planned through an active area are rerouted around it at compose
time; flights already en route when it closes divert from their position at that moment.

## Hosted use (Streamlit Community Cloud)

Deploy the repository with main file `streamlit_app.py` and Python 3.12 (under "Advanced settings").
`requirements.txt` installs the package from the checkout in editable mode (`-e .`, so a push that only
changes `src/` is picked up) plus Streamlit, pydeck and altair, pinned to the versions in `uv.lock` (the
app's look depends on Streamlit internals; the same pins are in the `app` extra). In the app's secrets set

```toml
CSGEN_HOSTED = "1"
# optional: CSGEN_MAX_SIMULTANEOUS = "250", CSGEN_MAX_DURATION_H = "3"
```

Root-level secrets reach the app as environment variables. **Without `CSGEN_HOSTED = "1"` there is no size
cap.** The bar above the map shows which it is (`HOSTED · cap 250 / 3 h` or `LOCAL · no cap`): check it
after deploying. A cap value that is not a positive number shows as `HOSTED · cap misconfigured` and
refuses every generation with an error box. When hosted:

- a scenario whose plan puts more than 250 aircraft in the air at once, or lasts more than 3 h, is refused
  before simulating, with the `csgen generate` command that runs it locally with the same settings (where
  there is no cap). A plan far beyond the cap (more than 10% over it, or more than 250 × hours × 20
  flights) is refused while it is being composed, before the passes whose cost grows with its size;
- a simulation step (`options.sim_dt_s`, and so `sample_s`) finer than 5 s is refused: a finer step
  multiplies the rows and the run time of a cap-sized run;
- one generation runs at a time across all sessions (others wait), composing included;
- runs are kept in memory for 30 minutes, at most 2 runs (4 locally); a pair takes two. Before a new run
  is simulated the cache is emptied down to one run, so at most one finished run (about 130 MB at cap
  size) is resident while another is generated.

Every preset runs under the cap at its defaults. Measured on a laptop (slow tests): a cap-sized run of
parallel streams with the app's map data peaks at 595–610 MB and simulates in 9–10 s; a cap-sized
free-route run (244 simultaneous, 3 h) generates in about 26 s, peaks at about 570 MB and zips to 13 MB.
Streamlit Community Cloud gives an app about 1 GB. Locally, a very large plan composes in bounded memory:
one stream at 8000 aircraft/h for 2 h takes about 22 s and 550–580 MB (and drops nearly all of it, with a
warning: the aircraft would be created nose to tail).

The app has not been deployed to Streamlit Community Cloud yet: the first real deploy, and the check of
the mode readout and of a cap-sized run's memory there, are still to be done.

## minisky

minisky is pinned to exactly 0.0.2 (it is young and its API changes); only `src/csgen/sim.py` imports it,
and no navigation data is installed. Facts about 0.0.2 that shape the scenarios:

- Climbs and descents fly a fixed path of 3000 ft per 10 NM (about 2250 ft/min at 450 kt); compose plans
  level changes on that path.
- Type limits: the A320 does not hold FL370 or above at M0.78 (it tops out near FL363); the B738 holds
  FL370, the B38M FL390; the B788 is used for M0.84 (the A320 and B738 are capped near M0.80).
- Commanded descents are capped at about 2700–3300 ft/min depending on the type; the non-nominal event
  descends at 3171 ft/min (A333), not the 6000 ft/min of the design.
- There is no holding command: holds are racetrack routes of fly-turn waypoints.
- minisky's protected zone is 5 NM and 1000 ft, and it reports aircraft exactly 1000 ft apart (adjacent
  flight levels) as in conflict or in loss of separation, depending on floating point. Every scenario
  therefore starts with `ZONEDH 999FT`: aircraft at adjacent levels are separated, anything closer than
  999 ft is not. `scenario.scn` contains the command.
- An aircraft type minisky does not know flies as a B744 without a word, so csgen refuses unknown types.

## Known limitations

- minisky 0.0.2's MVP resolution fails (NaN positions) when two aircraft in conflict are exactly above one
  another. csgen does not create that: aircraft on one spot less than 1000 ft apart are not created (the
  creation rule), and with the 999 ft protected zone streams stacked exactly 1000 ft apart are not in
  conflict and fly with resolution on. If minisky fails all the same, the run stops with a `SimError` (CLI
  exit code 2, an error box in the app).
- With resolution on, a crossing's first pair is created 6.5 NM apart, 37 s before it meets: too late to
  resolve (the one loss of separation left in `crossing_flows`).
- `neighbouring_hotspots` is two crossings on one east–west line at adjacent levels, each with its own
  eastbound stream, not one shared stream through both.
- `matched_interactions` is matched only up to 15 aircraft/h per stream (its `rate_max`): above that,
  aircraft one headway apart start to interact at 30°.
- `matched_density` is matched from about an hour on (peaks within 4% for runs of 60 to 240 min at the
  default intensity, within 8% over the intensity range at 120 min); a shorter run leaves b below a (18% at
  40 min).
- `merge_point` has no converging interactions at intensity 0 (4 aircraft/h per inbound stream).
- Rerouting skips flights it cannot safely reroute (holds, commanded level changes through the area) and
  flights already inside an area when it becomes active; both keep their route, with a warning.
  `sudden_closure` gives that warning by design.
- Labels describe the plan; what minisky actually flew is in the reference metrics and the warnings.

## Credit

Traffic is flown by [minisky](https://github.com/open-aviation/minisky), by open-aviation (Xavier Olive,
Junzi Sun and contributors), the headless successor to BlueSky. Aircraft performance comes from
[OpenAP](https://github.com/junzis/openap).

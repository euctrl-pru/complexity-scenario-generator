# Complexity scenario generator — design

Date: 2026-11-26

## Intent

We are developing a measure of air traffic complexity. The algorithm under test
takes trajectories and outputs spatial maps: a complexity value per airspace
cell over time. To benchmark it we need traffic whose complexity we designed
ourselves, so we know where and when the map should light up, and why.

This project is a generator of synthetic traffic with known, labelled
complexity. Traffic is flown by [minisky](https://github.com/open-aviation/minisky)
(open-aviation; Xavier Olive, Junzi Sun et al.), the headless successor to
BlueSky.

## Goals

- Generate traffic on demand in a synthetic airspace, from a web app
  (Streamlit) and from the command line.
- Cover every complexity driver in the catalogue below, each isolated and
  with an intensity knob, and allow them to be mixed.
- Output, for each run: trajectories, labels marking the complex regions in
  space and time, and the minisky scenario file.
- Reproducible: the same config and seed give the same output.
- Light enough to run on Streamlit Community Cloud (about 1 GB memory).
- Local runs are not size-limited.

## Non-goals

- Real airspace (real sectors, FIRs, published fixes or routes).
- Computing or evaluating the complexity measure itself. The algorithm under
  test lives elsewhere; this project only feeds it.
- Interactive simulation or controller-in-the-loop.
- Storing generated runs server-side. The user downloads them.

## Anti-goals

- Two sources of truth for traffic. Every aircraft position the app shows or
  exports was flown by minisky. The app never computes trajectories with its
  own simplified model, because the same scenario would then exist in two
  slightly different versions and a benchmark mismatch could not be traced.
  (The constant-speed estimate used to time entries is a planning aid only
  and is never shown or exported; see "Timing in compose".)
- Labels tied to one cell grid. The algorithm's grid may change; labels must
  survive that.
- A hosted app that falls over on a large request. Oversized requests are
  refused with a clear message pointing to the local run.

## Constraints

- minisky is 0.0.x (0.0.2 at time of writing) and will change. Pin the exact
  version. Keep all minisky calls in one module.
- Python 3.11+ (minisky's requirement).
- minisky's core dependencies are numpy, scipy, shapely, openap, pydantic.
  Do not install `minisky-xplane-navdata` (not needed for a synthetic
  airspace, and GPL).
- minisky's command syntax is stricter than BlueSky's. Verified on 0.0.2:
  speeds must be written like `M0.78` or `250KT`; the aircraft-first shorthand
  (`AC001 ADDWPT ...`) is rejected, the command must come first
  (`ADDWPT AC001 ...`); a command that refers to an aircraft only works once
  the `CRE` has been processed by a simulation step. The simulation must be
  put in operate mode (`runtime.simulation.op()`) before `step()` advances
  time.

### What the spike showed (throwaway, not kept)

200 aircraft, two simulated hours, 5 s step, conflict detection on, resolution
off, no navigation data: 2.3 s wall time, about 200 MB peak memory, on a
laptop. Aircraft state is readable each step as arrays on `runtime.traffic`
(`lat`, `lon`, `alt` in metres, `gs` in m/s, `trk`, `vs`). Conflict pairs are
on `runtime.traffic.cd` (`confpairs`, `lospairs`, and related arrays).

Not yet verified, and the first thing the builder must check: scheduled
(timed) aircraft creation, multi-waypoint routes and altitude/speed changes
along a route, deleting aircraft when they leave the airspace, holding, wind,
and the set of aircraft types OpenAP accepts.

## Approaches considered

**A. Simulate inside the app (chosen).** The app steps minisky in-process,
records states, shows a map with the hotspots overlaid, and offers downloads.
Needs a size cap when hosted.

**B. App writes scenario files only.** Lightest, but no trajectories on
demand and no reference metrics in the app. The user would run minisky
themselves.

**C. Own simple flight model in the app, minisky only offline.** Fast and
free of a young dependency in the cloud, but the app's traffic would differ
from minisky's. Rejected: two sources of truth.

Quinten chose A. It is structured as a plain library with a command line and
a thin Streamlit layer, so B's output (the `.scn`) comes for free and large
runs go through the same code locally.

## Decided with Quinten

- The simulator is minisky.
- The airspace is synthetic.
- Conflict resolution is off by default, so designed complexity actually
  occurs. It can be switched on.
- All drivers in the catalogue are in scope, plus mixes.
- The tool is a Streamlit app, light enough for streamlit.io.
- The hosted size cap can be overrun when running locally.
- The algorithm under test consumes trajectories and produces a complexity
  value per cell over time; labels must be comparable to that.

## Design

### Pipeline

```
config (YAML) ──► compose ──► scenario ──► simulate (minisky) ──► trajectories
                     │                                                 │
                     └──► design labels            reference metrics ◄─┘
```

1. **Config**: airspace, duration, seed, a list of building blocks with
   parameters, global options (resolution on/off, wind, time step).
2. **Compose**: turns blocks into a flight list (callsign, type, entry time,
   route as coordinates with levels and speeds) and a list of design labels.
   Pure Python, no minisky. All randomness comes from the one seed.
3. **Scenario**: writes the flight list as a minisky `.scn` and can drive
   minisky directly.
4. **Simulate**: steps minisky, samples every aircraft's state at a fixed
   interval, records conflicts.
5. **Reference metrics**: computed from the recorded trajectories.

### Airspace

A polygon in latitude/longitude with a lower and upper flight level. Default:
a rectangle of about 200 × 200 NM, FL245–FL410, centred on a neutral location
(my call: 50°N 5°E — only matters for magnetic declination and map
background). Entry and exit points and internal fixes are named points
generated by the blocks. Aircraft are created shortly before the boundary and
deleted after leaving it, so that cells at the edge see normal traffic.

### Building blocks

A scenario is a list of blocks. Each block places traffic and, if it is meant
to create complexity, emits one or more design labels.

Traffic blocks:

- **stream**: aircraft along a route (entry → fixes → exit) at a rate, level
  and speed, with a spacing model (even, random, bunched).
- **crossing**: two or more streams through one point, with a set angle.
- **merge**: several streams converging on one fix and continuing as one.
- **opposite**: two streams head-on on the same route and level.
- **vertical**: climbers and/or descenders through the level of another
  stream.
- **overtake**: fast and slow traffic in trail on one route.
- **disorder**: aircraft with random entry points and headings inside a
  region (free-route style).
- **hold**: aircraft circling at stacked levels at a fix.
- **event**: one aircraft doing something abnormal (rapid descent through
  occupied levels).

Modifiers, applied to a block or the whole scenario:

- **fleet mix**: aircraft types drawn from a weighted list (jet, turboprop,
  heavy).
- **wrong level**: a share of aircraft at a non-standard level for their
  direction.
- **bunching**: same hourly rate, bursty arrivals.
- **turn**: a route with a heading change at an internal fix.
- **non-conformance**: random lateral or timing offsets from the route.
- **blocked area**: a polygon with a level band and an active time window;
  routes that cross it are rerouted around it at compose time. A window that
  starts mid-run gives the sudden-closure case.
- **wind**: constant or layered wind for the whole run.

### Presets

Named configs shipped with the project. Each is one YAML file using the
blocks above:

1. calm baseline
2. dense but ordered
3. crossing flows (angle as a parameter)
4. merge point
5. opposite flows
6. vertical mix
7. speed mix
8. disordered
9. avoidance (blocked area)
10. composite, with hotspots that appear and dissolve
11. climb through a crossing
12. arrival funnel against departures
13. neighbouring hotspots
14. shallow-angle convergence
15. performance mix
16. wrong-level traffic
17. turning traffic near a stream
18. holding stack
19. bunching
20. sudden closure
21. non-nominal event
22. narrow corridor
23. boundary interactions
24. wind
25. non-conformance
26. matched pairs: same density, different structure; same interaction
    count, different geometry

Every preset exposes one **intensity** knob (0–1) mapped to its main driver
(rate, angle, mix share, …) besides its detailed parameters. Matched pairs
are a preset that generates two runs.

### Labels

Two layers, both written with every run.

**Design labels** — what was intended. One record per hotspot:

- id, the block that produced it
- driver type(s), from a fixed vocabulary matching the blocks and modifiers
- footprint: polygon (lat/lon), lower and upper flight level
- time window (start, end, in seconds from scenario start)
- intensity (0–1) and the driver's raw parameters
- callsigns of the aircraft involved

The footprint is derived from geometry, not hand-drawn: for example a
crossing's footprint is a disc around the crossing point (my call for the
default radius: 15 NM), over the levels of the streams, for the time the
streams overlap there. Baselines and "dense but ordered" emit no hotspot, or
a label of type `density` with the others absent, so false alarms can be
scored.

Stored as GeoJSON (one feature per hotspot, properties as above) so it opens
directly in GIS tools and maps.

**Reference metrics** — what actually happened, from the trajectories:

- a table of interaction events: time, the two callsigns, position, level,
  horizontal and vertical separation, closure rate, relative heading, and
  whether it was a predicted conflict or a loss of separation (from minisky's
  detection)
- a helper that bins these and the trajectories onto a caller-supplied grid
  (cell size in degrees or NM, level band height, time bin) giving per cell
  and time bin: aircraft count, number of interactions split into
  horizontal / vertical / speed, conflict count, loss-of-separation count

**Rasteriser** — the same grid helper turns design labels into a mask per
cell and time bin (hotspot id, type, intensity), so labels can be compared
cell by cell with the algorithm's output on whatever grid it uses.

### Trajectory output

One row per aircraft per sample. My call on columns, chosen to load directly
into Xavier Olive's `traffic` library: `timestamp` (UTC), `callsign`,
`icao24` (synthetic), `typecode`, `latitude`, `longitude`, `altitude` (ft),
`groundspeed` (kt), `track` (deg), `vertical_rate` (ft/min), plus `flight_id`
and `block_id`. Formats: Parquet (default) and CSV. Default sample interval
5 s, configurable. The scenario start time is a fixed date unless set, for
reproducibility.

### Run bundle

A run produces a folder, and the app offers it as one zip:

- `trajectories.parquet` (or `.csv`)
- `labels.geojson`
- `interactions.parquet`
- `scenario.scn`
- `config.yaml` — the full resolved config including seed and versions
  (this project, minisky), enough to regenerate the run exactly

### Command line

`generate` with a preset name or config file, overrides for seed, intensity,
duration and output folder; `list` to show presets. No size limit.

### Streamlit app

Single page.

- Sidebar: preset picker, intensity, seed, duration, resolution on/off;
  an expander with the preset's detailed parameters; an "advanced" editor
  showing the YAML so blocks can be combined freely.
- Main: generate button; a map of the airspace with trajectories and the
  hotspot footprints overlaid, a time slider, and a filter by level band; a
  summary table of the hotspots; counts of aircraft, interactions, conflicts;
  download button for the zip.
- Size cap: before simulating, the app estimates aircraft × duration from the
  composed flight list. Above the cap it does not run and explains how to run
  the same config locally. The cap is a setting that is on only when hosted
  (my call: an environment variable / Streamlit secret, default cap
  300 aircraft and 3 hours; off locally).
- Results are cached on (config, seed) so redrawing the map does not
  re-simulate.

```
┌ sidebar ───────────┐┌ main ─────────────────────────────────────┐
│ Preset  [crossing▾]││ [Generate]              [Download .zip]   │
│ Intensity ──●───   ││ ┌───────────────────────────────────────┐ │
│ Seed      [42]     ││ │   map: tracks + hotspot outlines      │ │
│ Duration  [2 h]    ││ │                                       │ │
│ Resolution [off]   ││ └───────────────────────────────────────┘ │
│ ▸ Parameters       ││ time ──────●──────────  level [FL330–370] │
│ ▸ Advanced (YAML)  ││ hotspots table · aircraft / conflicts     │
└────────────────────┘└───────────────────────────────────────────┘
```

### Error handling

- Config is validated before anything runs; errors name the block and field.
- Every command sent to minisky is checked; a rejected command stops the run
  and reports the command and minisky's message. Silent partial scenarios are
  not acceptable, since labels would then be wrong.
- After simulation, a check compares what was intended with what happened
  (every planned aircraft appeared; each hotspot's aircraft actually passed
  through its footprint in its time window). Mismatches are reported as
  warnings in the app and in `config.yaml`.

### Testing

- Compose is pure and gets unit tests per block: geometry, counts, timing,
  label footprints, same seed → same output.
- One integration test per block through minisky on a tiny scenario.
- A check per preset that the designed driver shows up in the reference
  metrics (a crossing produces interactions inside its footprint; the
  baseline produces none), and that raising intensity raises them.
- A timing test guarding the hosted cap (cap-sized run within a time and
  memory budget).

## Clarifications (my calls, not yet confirmed by Quinten)

These settle points the sections above leave open. Where they differ from
the text above, these win.

### What an interaction is, and evidence for drivers without pair events

An **interaction** is a pair of aircraft that are, at a sample time, within
a proximity box wider than separation minima (default 20 NM horizontally and
3 000 ft vertically, configurable). This is
our own computation on the trajectories, separate from minisky's predicted
conflicts and losses of separation, which are recorded alongside.

Each interaction is classified, following the EUROCONTROL complexity-score
conventions:

- horizontal: track difference above 20°
- vertical: the two aircraft are in different phases (climb / level /
  descent, threshold 500 ft/min)
- speed: groundspeed difference above 35 kt

An interaction can carry several classes.

Some drivers produce few or no pair events. The grid helper therefore also
gives per cell and time bin, from single-aircraft data:

- track dispersion (circular variance) and speed dispersion
- share of aircraft turning, and share climbing or descending
- count variability over time bins (for bunching)
- deviation from planned route (for non-conformance and wind), using the
  planned route kept in the flight list

Each preset's acceptance test checks the statistic that matches its driver,
named in the preset file, not a single universal one.

### Intensity

Intensity (0–1) is **ordinal within one driver**. It is not calibrated across
drivers: 0.5 crossing is not claimed equal to 0.5 vertical. Finding the
common scale is the research question, not something the generator knows.

- Each block defines which parameter intensity drives and guarantees its
  matching statistic rises with it. For crossings, intensity drives traffic
  rate; the angle is a separate parameter, not the knob.
- Intensity is a block-level field. A preset's single knob sets the
  intensity of its main block(s). In hand-written YAML each block states its
  own (default 0.5).
- Where hotspots overlap, nothing is combined. The rasterised mask is
  multi-label: one layer per hotspot, so a cell can belong to several.

### Timing in compose

Compose plans timing with a simple estimate: constant ground speed along the
great-circle route (with a fixed climb/descent rate for level changes). This
is a scheduling aid so that aircraft meet where intended. It is never
exported as traffic, so the anti-goal stands.

Design labels are fixed at compose time from that plan and are not altered
after simulation. What actually happened lives in the reference metrics. The
post-simulation check reports how far reality drifted from the plan (for
example time offset at the hotspot), as warnings.

### Matched pairs

Matched in expectation by construction (same rate, same number of aircraft,
same planned encounters), with no simulate-and-adjust loop. The bundle
reports the achieved values of the matched quantity for both runs and their
difference. One bundle with two sub-folders (`a/`, `b/`), each a normal run;
the app shows them side by side.

### Hosted cap

The cap is on **simultaneous aircraft** (default 250) and **duration**
(default 3 h). All presets must run hosted at their default settings. The
figures are provisional: the builder confirms them with the timing test,
since the spike covered 200 simultaneous for 2 h, and lowers them or the
preset defaults if needed.

### Sudden closure

Aircraft already en route do deviate. Because the closure time is known at
compose time, no in-flight route editing is needed: for each affected flight,
compose estimates its position at closure time and plans the route with a
diversion starting from that point. Flights entering later are routed around
from the start. The hotspot label covers the area around the blocked region
from closure time until the rerouted flow has settled (default: 20 minutes).

### As built (2026-11-27)

Rulings made while building that change the text above. Where they differ, these win; the README
describes the tool as built.

- **Hosted cap** confirmed at 250 simultaneous aircraft and 3 h (the Streamlit section's 300 is
  superseded). Measured: a cap-sized free-route run generates in about 26 s, peaks at about 570 MB and
  zips to 13 MB; a cap-sized run of streams plus the app's map data peaks at 595–610 MB. The cap is on
  only with `CSGEN_HOSTED=1`, and the app's readout says which mode it runs in. Hosted, one generation
  runs at a time across sessions (composing included), runs are kept in memory for 30 minutes (at most 2
  runs), and the cache is emptied down to one run before another is simulated.
- **Labels cover the airspace only.** Routes start and end 20 NM beyond the boundary; encounters in that
  run-in and run-out are not labelled and must be clipped when scoring.
- **Warm start**: traffic is present from t = 0, created mid-route.
- **Crossing and merge footprints** have radius clamp(10 / sin(θ/2), 15, 60) NM for convergence angle θ,
  not a fixed 15 NM, so interactions at shallow angles stay inside.
- **Spacing**: a merge keeps the merged flow at least 50 s apart; random spacing has the same minimum gap.
- **Disorder** traffic is confined to its region grown by 20 NM, which is its label.
- **Blocked areas** are labelled with a ring around the area sized from the planned detours (at least
  20 NM; about 45–50 NM in the avoidance presets) for the whole active window; the 20-minute transient
  after a mid-run closure is `params.settle_until`, not the label's end. Flights inside the area when it
  closes, holds and commanded level changes are not rerouted, with a warning.
- **Wind** is constant (no layers); its label is the whole airspace for the whole run, scored separately.
- **Modifiers** each add their own hotspot (a 5 NM corridor per level band, or a 10 NM disc for a turn).
- **Evidence** statistics are checked over the hotspot footprint, not per grid cell. Interactions are
  computed every 30 s; a pair interacts when within 20 NM and less than 3000 ft (aircraft exactly 3000 ft
  apart do not).
- **minisky 0.0.2**: no holding command (holds are racetrack routes of fly-turn waypoints); climbs and
  descends on a fixed 3000 ft per 10 NM path, which compose plans on; the event descends at the steepest
  rate minisky flies for the type (about 3170 ft/min for the A333), not 6000 ft/min.
- **Checks** also run at compose time: a planned loss of separation inside the airspace but outside every
  hotspot is a warning. After simulation, flights not holding their planned level are warned too.
- **Bundle** adds `conflicts` and `flights` (planned and flown routes) tables. Bundles are byte-identical
  for the same config and seed, across processes.
- **Matched pairs**: `matched_density` is matched for runs of an hour or more (within 4% at 60 to 240 min;
  18% apart at 40 min); `matched_interactions` up to 15 aircraft/h per stream.
- **No aircraft is created on top of another**: a flight whose creation puts it within 5 NM and less than
  1000 ft of one created at the same instant, or created earlier and not yet out of the airspace, is
  dropped at compose time, the later in plan order, and reported as a note (`Plan.notes`, not a warning),
  whatever the resolution setting. These were artefacts of the warm start and shared reference times: an
  instant loss of separation with resolution off, NaN positions in minisky's MVP resolution with it on.
- **Conflict resolution** (MVP) works for every preset; it reduces losses of separation but does not
  guarantee none. Any exception inside minisky is reported as a `SimError` with the simulation time.

### Fix wave after the final review (2026-11-27)

The whole-branch review found two critical and eight important defects; all were fixed in one wave. What
changed in the design, beyond the corrections folded into the list above:

- **Input is validated before it reaches the simulator.** An aircraft type must be 2–4 capitals or digits
  and known to the performance model (OpenAP's list); names and ids are 1–40 letters, digits, `_`, `.`,
  `-`; `scenario.py` only writes an allow-list of commands and refuses a line with a line break, `>` or
  `;`. A type field could previously carry scenario lines of its own into minisky. Numbers must be finite
  and physical; a value that used to raise a raw exception is now a `ConfigError` naming its field.
- **The creation rule no longer thins designed traffic.** It ignores aircraft that have left the airspace;
  opposite directions are out of phase; overtaking aircraft are placed clear of every creation; a
  crossing's or vertical block's first meeting is shifted off t = 0 (37 s at a right angle). Before,
  `opposite_flows` lost 32 of 68 flights at its default intensity. A block losing more than 5% of its
  flights to the rule is warned about. Measured over intensity 0 to 1 at 120 min: no preset loses more than
  1.3% (`composite`, 3 of 250, at intensity 1), and `opposite_flows` loses none.
- **minisky's protected zone is set to 999 ft** (`ZONEDH 999FT` in every scenario): aircraft exactly
  1000 ft apart are no longer reported as conflicts or losses of separation. Streams stacked 1000 ft apart
  now fly with resolution on, so `wrong_level` no longer needs its 3 NM workaround (its westbound stream is
  10 NM along the line instead, so the first two aircraft are not created on one spot).
- **Interactions**: the vertical bound of the interaction box is exclusive (less than 3000 ft).
- **Labels are checked at the end of compose**: a hotspot without flights or with a window outside the run
  is dropped with a warning, windows are clipped to the run, and a block's hotspot follows its flights when
  a modifier moves all of them by one offset. Every preset has no classified interaction outside its
  labels at its defaults, except `wrong_level` and `sudden_closure`, by design (README). `arrival_funnel`
  was redesigned for this: its departures cross the funnel at the fix, climbing FL290 to FL350 below the
  inbound arrivals, instead of flying 10 NM abeam an arrival line at shared levels. The event of
  `non_nominal_event` now starts at FL400, and a hold's label lasts until its holders are 20 NM away.
- **The hosted cap is applied inside compose**: a plan far beyond it is refused before the passes whose
  cost grows with its size, and those passes hold bounded memory (one stream at 8000/h for 2 h: 550–580 MB
  and about 22 s, was 8.6 GB).
- **Deployment**: `requirements.txt` installs the checkout in editable mode and pins streamlit, pydeck and
  altair to the locked versions. The first deploy to Streamlit Community Cloud is still to be done.

Measured after the wave, at each preset's defaults: `crossing_flows` 34 pairs in loss of separation with
resolution off and 1 with it on; `holding_stack` none (238 artefact rows before); `disordered` 118 pairs;
`wrong_level` 179 pairs (40, 179 and 328 at intensity 0.1, 0.5 and 0.9; 13, 39 and 76 over 40 min).

## Left to the builder

- Verifying the unverified minisky features listed above, and for any that
  minisky 0.0.2 lacks (holding and timed blocked areas are the likely ones),
  achieving the behaviour through routes computed at compose time or
  reporting that the block must be deferred.
- Exact YAML schema and parameter names.
- Module layout, map library for Streamlit, packaging and deployment files.
- Footprint geometry per block beyond the crossing example.
- Order of delivery. Suggested: one block end to end first (stream +
  crossing, labels, bundle, CLI), then the app, then the remaining blocks and
  presets.

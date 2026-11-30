# Complexity Scenario Generator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A library, command line and Streamlit app that generate synthetic air traffic with designed, labelled complexity, flown by minisky.

**Architecture:** A pure-Python `compose` step turns a YAML config of building blocks into a flight list and design labels (hotspots). `scenario` renders the flight list as a minisky `.scn`; `sim` (the only module that imports minisky) loads that text, steps the simulator and records states. `metrics` and `grid` derive reference metrics and rasterise labels onto any cell grid. `run` orchestrates, `bundle` writes outputs, and the CLI and Streamlit app are thin layers over `run`.

**Tech Stack:** Python 3.12, minisky 0.0.2, numpy, pandas, pyarrow, shapely, scipy, openap (ISA speed conversions), pydantic v2, PyYAML, Streamlit + pydeck, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-11-26-complexity-scenario-generator-design.md` — read it first, including "Clarifications", which override the earlier sections.

## Global Constraints

- `minisky==0.0.2`, pinned exactly. Only `src/csgen/sim.py` may import minisky.
- Do not install `minisky-xplane-navdata`.
- Python `>=3.11`; develop on 3.12 (`.python-version`).
- Everything shown or exported as traffic comes from minisky. The constant-speed estimate in `timing.py` is for planning only.
- Same config + seed ⇒ byte-identical flight list and labels. All randomness comes from one `numpy.random.default_rng(seed)`, passed down; no module-level RNG, no wall-clock time.
- Internal units: nautical miles, flight levels (hundreds of ft), knots, seconds from scenario start, degrees. Shapely geometries are `(lon, lat)`.
- Config positions are local `[x_nm, y_nm]` (east, north) from the airspace centre.
- minisky command syntax (verified on 0.0.2): command first (`ADDWPT AC001 …`), speeds as `M0.78` or `250KT[CAS]`, levels as `FL350`, scenario lines as `HH:MM:SS.ss>COMMAND`. `runtime.simulation.op()` must be called before `step()` advances time. Callsigns are on `traffic.callsign`, types on `traffic.typecode`; `alt` is metres, `gs`/`vs` m/s.
- minisky has no aircraft holding command (`HOLD` pauses the simulation). Holds are racetrack routes built at compose time.
- Conflict resolution off by default.
- Hosted cap defaults: 250 simultaneous aircraft, 3 h. Local runs: no cap.
- Commits: brief subject, short body only if needed, **no** `Co-Authored-By` or "Generated with" lines.

### Verified minisky behaviour (from throwaway probes)

- `MiniSky()` context manager; `rt.commands.load_scenario_text(text, name=...)` resets and loads; timed lines fire at their time.
- `CRE <cs> <type> <lat> <lon> <hdg> FL<nnn> M0.78`; `ADDWPT <cs> <lat> <lon> [FL<nnn>] [speed]`; `LNAV <cs> ON`; `VNAV <cs> ON`; `DEL <cs>`; `WIND <lat> <lon> <dir> <spd>KT`; `ASAS ON`; `RESO OFF`.
- Types `A320`, `AT76`, `B77W` are accepted. After its last waypoint an aircraft continues on heading.
- `rt.traffic.cd.confpairs` / `lospairs` hold current pairs of callsigns.
- 200 aircraft × 2 h at 5 s step ≈ 2.3 s, ≈ 200 MB.

## File Structure

```
pyproject.toml  .python-version  requirements.txt  README.md
streamlit_app.py                 # Streamlit page (thin)
src/csgen/
  geo.py          # local NM ⇄ lat/lon, bearings, discs, corridors
  model.py        # Airspace, RoutePoint, Flight, Hotspot, BlockedArea, Plan
  config.py       # pydantic config models, YAML loading, preset lookup, intensity
  timing.py       # planning estimate: ground speed, ETAs, position at time
  compose.py      # config → Plan; block registry; callsign allocation
  blocks/         # one module per traffic block: stream, crossing, merge,
                  #   opposite, vertical, overtake, disorder, hold, event
  modifiers.py    # fleet_mix, wrong_level, bunching, turn, nonconformance
  reroute.py      # blocked areas: route around polygons, timed closure
  scenario.py     # Plan → timed commands → .scn text
  sim.py          # minisky adapter: run .scn, record trajectories + conflicts
  metrics.py      # pairwise interactions from trajectories
  grid.py         # Grid, per-cell metrics, label rasteriser
  labels.py       # hotspots ⇄ GeoJSON
  check.py        # post-simulation plan-vs-reality warnings
  run.py          # generate(), generate_pair(), Cap, CapExceeded, Run
  bundle.py       # write folder / zip
  cli.py          # `csgen list`, `csgen generate`
  app_view.py     # pure helpers for the app: map layers, summary tables
  presets/*.yaml  # 26 presets
tests/            # mirrors src; tests/presets/ for the acceptance suite
```

## Review Focus

1. **A block placed outside the airspace** (`at`/`through` outside the polygon, or a level outside `fl_min..fl_max`): expect a config error naming the block id and field, before anything runs. → Task 2.
2. **A run that yields zero flights** (very low rate or very short duration): expect a successful run with empty tables, valid GeoJSON and a valid bundle, not a crash in pandas/metrics. → Tasks 6, 8.
3. **Many aircraft / many blocks**: callsigns must stay unique past 999 per block and across blocks with similar ids. → Task 3.
4. **Malformed or unknown YAML in the app's advanced editor** (syntax error, unknown block type, wrong field type): expect a readable error in the page, no traceback, no simulation. → Task 10.
5. **A grid that doesn't align with the airspace or the run** (cell larger than the airspace, time bin longer than the run, hotspot partly outside the grid): expect clipped, non-empty, in-range indices, not an exception or negative indices. → Task 7.

---

### Task 1: Scaffold, geometry and data model

**Files:**
- Create: `pyproject.toml`, `.python-version` (`3.12`), `.gitignore`, `src/csgen/__init__.py`, `src/csgen/geo.py`, `src/csgen/model.py`
- Test: `tests/test_geo.py`, `tests/test_model.py`

**Interfaces — Produces:**

```python
# geo.py
NM_PER_DEG_LAT = 60.0
def to_latlon(center: tuple[float, float], x_nm: float, y_nm: float) -> tuple[float, float]
def to_local(center: tuple[float, float], lat: float, lon: float) -> tuple[float, float]
def distance_nm(lat1, lon1, lat2, lon2) -> float            # great circle
def bearing_deg(lat1, lon1, lat2, lon2) -> float            # 0..360
def destination(lat, lon, bearing_deg, dist_nm) -> tuple[float, float]
def disc(lat, lon, radius_nm, n: int = 48) -> shapely.Polygon
def corridor(points: list[tuple[float, float]], half_width_nm: float) -> shapely.Polygon  # points are (lat, lon)

# model.py  (all dataclasses)
Airspace(center: tuple[float, float], polygon: Polygon, fl_min: int, fl_max: int)
    @classmethod rectangle(center, width_nm, height_nm, fl_min, fl_max) -> Airspace
RoutePoint(lat: float, lon: float, fl: int | None = None, mach: float | None = None, cas_kt: float | None = None)
Flight(callsign: str, typecode: str, t_entry: float, route: list[RoutePoint], block_id: str)
    # route[0] is the creation point and must have fl and a speed
Hotspot(id: str, block_id: str, drivers: list[str], polygon: Polygon, fl_min: int, fl_max: int,
        t_start: float, t_end: float, intensity: float, params: dict, callsigns: list[str])
BlockedArea(id: str, polygon: Polygon, fl_min: int, fl_max: int, t_start: float, t_end: float)
Wind(direction_deg: float, speed_kt: float)
Options(resolution: bool = False, sim_dt_s: float = 5, sample_s: float = 5,
        start_time: datetime = 2026-01-01T00:00:00Z, wind: Wind | None = None)
Plan(name: str, seed: int, airspace: Airspace, duration_s: float, flights: list[Flight],
     hotspots: list[Hotspot], blocked_areas: list[BlockedArea], options: Options)
DRIVERS = ("density","crossing","merge","opposite","vertical","overtake","disorder","hold","event",
           "fleet_mix","wrong_level","bunching","turn","nonconformance","blocked_area","wind")
```

- [ ] **Step 1: Scaffold.** `pyproject.toml` with hatchling, package `csgen` under `src/`, dependencies `minisky==0.0.2`, `numpy`, `pandas`, `pyarrow`, `shapely>=2`, `scipy`, `openap>=2.4`, `pydantic>=2`, `pyyaml`; optional group `app` = `streamlit`, `pydeck`; dev group = `pytest`; script `csgen = "csgen.cli:main"`; package-data includes `presets/*.yaml`. Run `uv sync --all-extras --dev`. Expected: resolves, `uv run python -c "import minisky, csgen"` exits 0.
- [ ] **Step 2: Write failing tests** in `tests/test_geo.py`:

```python
C = (50.0, 5.0)
def test_local_roundtrip():
    lat, lon = to_latlon(C, 30, -40)
    x, y = to_local(C, lat, lon)
    assert abs(x - 30) < 0.05 and abs(y + 40) < 0.05
def test_north_offset_is_60nm_per_degree():
    assert to_latlon(C, 0, 60)[0] == pytest.approx(51.0, abs=1e-3)
def test_destination_matches_distance_and_bearing():
    lat, lon = destination(50, 5, 90, 100)
    assert distance_nm(50, 5, lat, lon) == pytest.approx(100, rel=1e-3)
    assert bearing_deg(50, 5, lat, lon) == pytest.approx(90, abs=1.0)
def test_disc_contains_centre_and_has_radius():
    d = disc(50, 5, 15)
    assert d.contains(Point(5, 50))
    lon0, lat0 = d.exterior.coords[0]
    assert distance_nm(50, 5, lat0, lon0) == pytest.approx(15, rel=0.01)
def test_corridor_contains_route_points():
    c = corridor([(50, 4), (50, 6)], 5)
    assert c.contains(Point(5, 50)) and not c.contains(Point(5, 50.2))
```

and `tests/test_model.py`: `Airspace.rectangle((50,5), 200, 200, 245, 410)` has a polygon whose bounds span `100/60` degrees of latitude either side of 50 (±1e-3), and contains `Point(5, 50)`.

- [ ] **Step 3: Run** `uv run pytest tests/test_geo.py tests/test_model.py -v`. Expected: FAIL (import errors).
- [ ] **Step 4: Implement** `geo.py` and `model.py`. `to_latlon`/`to_local` use an equirectangular projection about the centre (`lon` scaled by `cos(lat_centre)`); `destination`/`distance_nm`/`bearing_deg` are spherical with Earth radius 3440.065 NM. `disc` and `corridor` build vertices with `destination` (do not use shapely `buffer` in degrees).
- [ ] **Step 5: Run** the tests. Expected: PASS.
- [ ] **Step 6: Commit** `Scaffold project with geometry helpers and data model`.

---

### Task 2: Config schema, loading and intensity

**Files:**
- Create: `src/csgen/config.py`, `src/csgen/presets/` (empty dir with `.gitkeep`)
- Test: `tests/test_config.py`

**Interfaces — Consumes:** `model.Airspace`, `geo.to_latlon`.

**Interfaces — Produces:**

```python
class ConfigError(ValueError): ...           # message always starts with "<block id>.<field>: " for block errors
class AirspaceConfig(BaseModel): center=(50.0, 5.0); width_nm=200.0; height_nm=200.0; fl_min=245; fl_max=410
class OptionsConfig(BaseModel): resolution=False; sim_dt_s=5.0; sample_s=5.0; start_time="2026-01-01T00:00:00Z"; wind: WindConfig | None = None
class BlockBase(BaseModel):                  # extra="forbid"
    type: str; id: str; intensity: float = 0.5 (0..1); main: bool = False
    modifiers: list[ModifierConfig] = []     # filled in Task 13
class ScenarioConfig(BaseModel):
    name: str; seed: int = 0; duration_min: float = 120
    intensity: float | None = None           # preset knob
    airspace: AirspaceConfig; options: OptionsConfig
    blocks: list[BlockConfig]                # discriminated union on "type"; block models registered by later tasks
    blocked_areas: list[BlockedAreaConfig] = []   # Task 14
    variants: dict[str, list[BlockConfig]] | None = None   # Task 15
def register_block(model: type[BlockBase]) -> type[BlockBase]     # decorator; rebuilds the union
def load_config(source: str | Path | dict) -> ScenarioConfig       # YAML text, path, or dict
def load_preset(name: str) -> ScenarioConfig
def list_presets() -> list[str]                                    # sorted file stems
def with_overrides(cfg, *, seed=None, intensity=None, duration_min=None, resolution=None) -> ScenarioConfig
def lerp(lo: float, hi: float, intensity: float) -> float
def effective_intensity(cfg: ScenarioConfig, block: BlockBase) -> float
    # cfg.intensity if cfg.intensity is not None and block.main else block.intensity
def check_point(cfg: ScenarioConfig, block_id: str, field: str, xy: tuple[float, float]) -> None   # raises ConfigError if outside polygon
def check_fl(cfg: ScenarioConfig, block_id: str, field: str, fl: int) -> None                       # raises ConfigError if outside fl_min..fl_max
```

- [ ] **Step 1: Write failing tests** (register a dummy block type `dummy` with fields `at: tuple[float, float]`, `fl: int` inside the test module):

```python
def test_defaults():
    cfg = load_config({"name": "t", "airspace": {}, "options": {}, "blocks": []})
    assert (cfg.airspace.width_nm, cfg.airspace.fl_min, cfg.airspace.fl_max) == (200, 245, 410)
    assert cfg.options.resolution is False and cfg.duration_min == 120
def test_yaml_text_and_path_equivalent(tmp_path): ...   # same model from text and from file
def test_unknown_block_type_is_config_error():
    with pytest.raises(ConfigError, match="nope"): load_config({... "blocks": [{"type": "nope", "id": "b"}]})
def test_unknown_field_is_config_error(): ...            # extra key on a block → ConfigError naming the block id
def test_duplicate_block_ids_rejected(): ...             # ConfigError mentioning the id
def test_point_outside_airspace_names_block_and_field():
    with pytest.raises(ConfigError, match=r"^b1\.at: "): check_point(cfg, "b1", "at", (150, 0))
def test_fl_outside_band_names_block_and_field():
    with pytest.raises(ConfigError, match=r"^b1\.fl: "): check_fl(cfg, "b1", "fl", 200)
def test_preset_knob_only_drives_main_blocks():
    # cfg.intensity=0.9; block a main=True intensity 0.2; block b main=False intensity 0.2
    assert effective_intensity(cfg, a) == 0.9 and effective_intensity(cfg, b) == 0.2
def test_with_overrides_does_not_mutate(): ...
def test_malformed_yaml_is_config_error():
    with pytest.raises(ConfigError): load_config("blocks: [unclosed")
```

- [ ] **Step 2: Run** `uv run pytest tests/test_config.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `config.py`. Wrap `yaml.YAMLError` and `pydantic.ValidationError` in `ConfigError` (include the offending block id when the error path goes through `blocks[i]`). `load_config(str)` treats a string containing a newline or `:` as YAML text, otherwise as a path.
- [ ] **Step 4: Run** tests. Expected: PASS.
- [ ] **Step 5: Commit** `Add scenario config schema and loader`.

---

### Task 3: Planning estimate, stream block and compose

**Files:**
- Create: `src/csgen/timing.py`, `src/csgen/compose.py`, `src/csgen/blocks/__init__.py`, `src/csgen/blocks/stream.py`
- Test: `tests/test_timing.py`, `tests/test_stream.py`, `tests/test_compose.py`

**Interfaces — Consumes:** Task 1 model and geo; Task 2 config.

**Interfaces — Produces:**

```python
# timing.py — planning only, never exported as traffic
CLIMB_FPM = 2000; DESCENT_FPM = 2000
def groundspeed_kt(fl: int, mach: float | None, cas_kt: float | None, wind: Wind | None = None, track_deg: float = 0) -> float
def leg_times(flight: Flight, wind: Wind | None = None) -> list[float]   # absolute time at each route point; [0] == t_entry
def position_at(flight: Flight, t: float, wind: Wind | None = None) -> tuple[float, float, float] | None  # lat, lon, fl; None outside flight
def t_end(flight: Flight, wind: Wind | None = None) -> float             # time at last route point

# compose.py
EXTEND_NM = 20          # routes start and end this far outside the boundary
DEL_MARGIN_S = 300
@dataclass
class Ctx: cfg: ScenarioConfig; airspace: Airspace; duration_s: float; rng: np.random.Generator; wind: Wind | None
    def callsign(self, block_id: str) -> str      # unique across the whole plan
@dataclass
class BlockOutput: flights: list[Flight]; hotspots: list[Hotspot]
def register(type_name: str) -> Callable          # decorator for build(cfg_block, ctx) -> BlockOutput
def compose(cfg: ScenarioConfig) -> Plan

# blocks/stream.py
@register_block
class StreamConfig(BlockBase):
    type: Literal["stream"]
    through: tuple[float, float]; track: float; fl: int
    rate_per_h: float | None = None           # None → lerp(4, 30, intensity)
    mach: float = 0.78; cas_kt: float | None = None; typecode: str = "A320"
    spacing: Literal["even", "poisson", "bunched"] = "even"; burst: int = 4   # burst used only when bunched
    label_density: bool = False
def straight_route(airspace, through_xy, track, fl, mach, cas_kt) -> list[RoutePoint]
    # entry point (EXTEND_NM outside), the through point, exit point (EXTEND_NM outside)
def ref_times(rate_per_h, duration_s, spacing, burst, rng, offset_s=0.0) -> np.ndarray
    # times at which aircraft pass the through point; sorted, within [0, duration_s)
def make_stream(cfg: StreamConfig, ctx: Ctx, t_ref: np.ndarray | None = None) -> list[Flight]
    # t_entry = t_ref - (estimated time from entry point to through point); flights with t_entry < 0 are dropped
```

Callsign rule: a prefix of up to 3 uppercase letters derived from the block id, made unique per block within the plan (append a digit if two blocks collide), followed by a zero-padded counter of at least 3 digits that grows beyond 999 (`CRS001` … `CRS1000`).

- [ ] **Step 1: Write failing tests.**

```python
# test_timing.py
def test_mach_078_at_fl350_is_about_450kt():
    assert groundspeed_kt(350, 0.78, None) == pytest.approx(450, abs=8)
def test_tailwind_adds_to_groundspeed():
    assert groundspeed_kt(350, 0.78, None, Wind(270, 40), track_deg=90) == pytest.approx(groundspeed_kt(350, 0.78, None) + 40, abs=1)
def test_position_at_midpoint_of_single_leg():       # 90 NM leg due east; at half the leg time, x ≈ 45 NM
def test_position_none_before_entry_and_after_end():
def test_level_change_uses_2000_fpm():               # FL350→FL310 between two points: fl at t_entry+60s == 330

# test_stream.py
def test_route_passes_through_point_and_extends_20nm_outside():
    r = straight_route(AS, (0, 0), 90, 350, 0.78, None)   # AS = 200x200 NM rectangle
    assert geo.to_local(AS.center, r[0].lat, r[0].lon)[0] == pytest.approx(-120, abs=1)
    assert geo.to_local(AS.center, r[-1].lat, r[-1].lon)[0] == pytest.approx(120, abs=1)
def test_even_spacing_count_and_gaps():
    t = ref_times(12, 7200, "even", 4, rng)
    assert len(t) == 24 and np.allclose(np.diff(t), 300)
def test_bunched_has_same_count_as_even_and_bursts():
    t = ref_times(12, 7200, "bunched", 4, rng)
    assert len(t) == 24 and (np.diff(t) < 120).sum() >= 12
def test_poisson_count_near_expectation():           # 0.6*24 <= len <= 1.4*24 for seed 0
def test_aircraft_pass_through_point_at_ref_time():
    f = make_stream(cfg, ctx)[3]
    lat, lon, _ = timing.position_at(f, expected_t_ref)
    assert geo.distance_nm(lat, lon, *geo.to_latlon(AS.center, 0, 0)) < 1.0

# test_compose.py
def test_same_seed_same_plan():        # compose(cfg) twice → equal flights (callsign, t_entry, route)
def test_different_seed_differs_for_poisson():
def test_callsigns_unique_past_999():  # stream at 600/h for 2 h → 1200 flights, all callsigns unique, all match r"^[A-Z0-9]+$"
def test_two_blocks_with_similar_ids_get_distinct_prefixes():   # ids "cross_a", "cross_b"
def test_stream_emits_no_hotspot_by_default_and_density_label_on_request():
    # label_density=True → one Hotspot, drivers == ["density"], polygon == 5 NM corridor clipped to airspace,
    # fl band fl-10..fl+10, t_start/t_end = first/last ref time
def test_zero_rate_gives_empty_plan():  # rate_per_h=0 → Plan with no flights, no exception
```

- [ ] **Step 2: Run** `uv run pytest tests/test_timing.py tests/test_stream.py tests/test_compose.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `groundspeed_kt` uses `openap.aero.mach2tas` / `cas2tas` (metres, m/s) plus the wind component along track. `straight_route` intersects the infinite line through `through` along `track` with the airspace polygon and extends both ends by `EXTEND_NM`. `bunched` places `rate*duration/burst` burst centres evenly and puts `burst` aircraft 60 s apart at each. `compose` validates every block's points and levels with `check_point`/`check_fl`, builds blocks in config order with one shared rng, and sorts flights by `t_entry`.
- [ ] **Step 4: Run** tests. Expected: PASS.
- [ ] **Step 5: Commit** `Add planning estimate, stream block and compose`.

---

### Task 4: Scenario writer and minisky adapter

**Files:**
- Create: `src/csgen/scenario.py`, `src/csgen/sim.py`
- Test: `tests/test_scenario.py`, `tests/test_sim.py`

**Interfaces — Consumes:** `Plan`, `Flight`, `timing.t_end`, `compose.DEL_MARGIN_S`.

**Interfaces — Produces:**

```python
# scenario.py
def to_commands(plan: Plan) -> list[tuple[float, str]]     # sorted by time, stable
def to_scn(plan: Plan) -> str

# sim.py
class SimError(RuntimeError): ...       # carries .command and .message
@dataclass
class SimResult: trajectories: pd.DataFrame; conflicts: pd.DataFrame
TRAJ_COLUMNS = ["timestamp","callsign","icao24","typecode","latitude","longitude","altitude",
                "groundspeed","track","vertical_rate","flight_id","block_id"]
CONFLICT_COLUMNS = ["timestamp","callsign_a","callsign_b","kind"]      # kind in {"conflict","los"}; callsign_a < callsign_b
def run_scn(scn: str, *, duration_s: float, sim_dt_s: float = 5, sample_s: float = 5,
            start_time: datetime, seed: int = 0, block_of: dict[str, str] | None = None,
            progress: Callable[[float], None] | None = None) -> SimResult
def simulate(plan: Plan, progress=None) -> SimResult        # run_scn(to_scn(plan), ...)
```

Command order per flight at `t_entry`: `CRE`, one `ADDWPT` per remaining route point, `LNAV <cs> ON`, `VNAV <cs> ON`; `DEL <cs>` at `timing.t_end(flight) + DEL_MARGIN_S` (omitted if beyond `duration_s`). Scenario header at t=0: `ASAS ON`, `RESO OFF` (or `RESO MVP` when `options.resolution`), `WIND <centre lat> <centre lon> <dir> <spd>KT` when wind is set. `CRE` heading is the bearing from route point 0 to 1. Coordinates with 5 decimals. Units in output: altitude ft, groundspeed kt, vertical_rate ft/min, timestamp tz-aware UTC = `start_time + simt`. `icao24` = `f"{0xC50000 + n:06x}"` with `n` the order of first appearance; `flight_id` = callsign.

- [ ] **Step 1: Write failing tests.**

```python
# test_scenario.py
def test_flight_renders_expected_lines():
    scn = to_scn(plan_one_flight)   # A320, t_entry=65 s, FL350, M0.78, 3 route points
    assert "00:00:00.00>ASAS ON" in scn and "00:00:00.00>RESO OFF" in scn
    assert re.search(r"00:01:05\.00>CRE STR001 A320 \d+\.\d{5} -?\d+\.\d{5} \d+ FL350 M0\.78", scn)
    assert scn.count("ADDWPT STR001") == 2 and "LNAV STR001 ON" in scn and "VNAV STR001 ON" in scn
def test_cas_speed_format():        assert "220KT[CAS]" in to_scn(plan_turboprop)
def test_del_scheduled_after_planned_end():   # DEL line time == t_end + 300 s
def test_resolution_on_and_wind_header():     # "RESO MVP" and "WIND 50.00000 5.00000 270 40KT"
def test_commands_sorted_by_time():

# test_sim.py  (these run minisky; keep scenarios tiny)
def test_trajectory_columns_units_and_sampling():
    res = simulate(plan_one_flight_600s)
    assert list(res.trajectories.columns) == TRAJ_COLUMNS
    df = res.trajectories
    assert df.altitude.iloc[0] == pytest.approx(35000, abs=50)
    assert 400 < df.groundspeed.iloc[0] < 500
    assert df.timestamp.diff().dropna().dt.total_seconds().eq(5).all()
    assert str(df.timestamp.dt.tz) == "UTC"
def test_timed_creation_and_deletion():       # aircraft with t_entry=60 absent before 60 s; absent after its DEL time
def test_aircraft_follows_route():            # passes within 2 NM of its second route point
def test_head_on_pair_reports_conflict_then_los():
    # two aircraft, same level, opposite tracks → kinds {"conflict","los"} both present, callsign_a < callsign_b
def test_rejected_command_raises_simerror():
    with pytest.raises(SimError) as e:
        run_scn("00:00:00.00>CRE A1 A320 50 4 90 FL350 280\n", duration_s=10, start_time=T0)
    assert "airspeed" in e.value.message and "CRE A1" in e.value.command
def test_same_seed_identical_trajectories():
def test_empty_scenario_returns_empty_frames_with_columns():
```

- [ ] **Step 2: Run** `uv run pytest tests/test_scenario.py tests/test_sim.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `scenario.py`.** `RESO MVP` is not yet verified on minisky 0.0.2: run `HELP RESO` through the adapter first and use the method name minisky lists for its default resolver; add a `test_sim.py` test that a head-on pair with `options.resolution=True` produces no `los` rows.
- [ ] **Step 4: Implement `sim.py`.** Open `MiniSky()`, `load_scenario_text`, seed the runtime (`simulation.setseed`), `op()`, set `simdt`, loop `step()` until `simt >= duration_s`, appending per-step numpy arrays to lists and concatenating once at the end. Record conflict pairs from `traffic.cd.confpairs` / `lospairs` at each sample. To detect rejected commands, capture minisky's console output for the run (inspect `runtime.console` for a subscription or sink; if there is none, redirect the `MINISKY:` log stream) and raise `SimError` on the first `error:` diagnostic, with the echoed command line and message. Call `progress(simt / duration_s)` about once per simulated minute.
- [ ] **Step 5: Run** tests. Expected: PASS.
- [ ] **Step 6: Commit** `Add scenario writer and minisky adapter`.

---

### Task 5: Crossing block and GeoJSON labels

**Files:**
- Create: `src/csgen/blocks/crossing.py`, `src/csgen/labels.py`
- Test: `tests/test_crossing.py`, `tests/test_labels.py`

**Interfaces — Consumes:** `StreamConfig`, `make_stream`, `ref_times`, `Ctx`, `BlockOutput`, `register`, `effective_intensity`, `lerp`, `geo.disc`.

**Interfaces — Produces:**

```python
@register_block
class CrossingConfig(BlockBase):
    type: Literal["crossing"]
    at: tuple[float, float]; track: float = 90; angle: float = 90      # second stream track = track + angle
    fl: int = 350; fl_b: int | None = None                             # second stream level; None → fl
    rate_per_h: float | None = None                                    # per stream; None → lerp(4, 30, intensity)
    mach: float = 0.78; typecode: str = "A320"; spacing: ... = "even"
    radius_nm: float = 15
    t_start_min: float = 0; t_end_min: float | None = None             # active window; None → duration
def hotspot_for_point(block, ctx, drivers, at_xy, radius_nm, fls, t_ref, callsigns, params) -> Hotspot
    # shared by merge/vertical/hold/event/turn: disc around point, fl band min(fls)-10..max(fls)+10,
    # t_start/t_end = min/max(t_ref) -/+ 120 s clipped to [0, duration], intensity = effective intensity

# labels.py
def to_geojson(plan: Plan) -> dict        # FeatureCollection; feature id = hotspot id; properties: block_id, drivers,
                                          # fl_min, fl_max, t_start, t_end, intensity, params, callsigns
def from_geojson(obj: dict) -> list[Hotspot]
```

Both streams of a crossing share one `t_ref` array (same times at the crossing point), so aircraft meet there. The hotspot id is the block id.

- [ ] **Step 1: Write failing tests.**

```python
def test_two_streams_with_given_angle():        # tracks of the two flight groups differ by 90 ± 1 deg
def test_aircraft_from_both_streams_meet_at_point():
    # for each pair (i-th of stream A, i-th of stream B): planned positions at t_ref[i] are both < 1 NM from `at`
def test_hotspot_geometry_and_window():
    h = out.hotspots[0]
    assert h.drivers == ["crossing"] and (h.fl_min, h.fl_max) == (340, 360)
    assert h.polygon.contains(Point(lon_at, lat_at))
    assert h.t_start == pytest.approx(max(0, t_ref.min() - 120)) and h.t_end == pytest.approx(t_ref.max() + 120)
    assert set(h.callsigns) == {f.callsign for f in out.flights}
def test_intensity_drives_rate():               # intensity 0 → 4/h per stream, 1 → 30/h per stream (count over 2 h: 8 vs 60 per stream)
def test_active_window_limits_traffic():        # t_start_min=30, t_end_min=60 → all t_ref within [1800, 3600)
def test_crossing_in_minisky_produces_conflicts_inside_footprint():
    # simulate a 30-min crossing at intensity 1: at least one "los" row; every los position (midpoint from trajectories) within 20 NM of `at`
# test_labels.py
def test_geojson_roundtrip():                   # from_geojson(to_geojson(plan)) equals plan.hotspots (polygons equal within 1e-9)
def test_geojson_is_valid_and_lonlat():         # type FeatureCollection; first coordinate is [lon, lat]
def test_empty_plan_gives_empty_collection():   # {"type":"FeatureCollection","features":[]}
```

- [ ] **Step 2: Run** `uv run pytest tests/test_crossing.py tests/test_labels.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** both modules.
- [ ] **Step 4: Run** tests. Expected: PASS. If the minisky test shows aircraft missing each other by more than a few NM, the planning estimate is off: fix `timing.groundspeed_kt` (compare with recorded `groundspeed`), do not loosen the test.
- [ ] **Step 5: Commit** `Add crossing block and GeoJSON labels`.

---

### Task 6: Interaction metrics

**Files:**
- Create: `src/csgen/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces — Produces:**

```python
INTERACTION_COLUMNS = ["timestamp","callsign_a","callsign_b","latitude","longitude","altitude",
                       "h_sep_nm","v_sep_ft","closure_kt","track_diff",
                       "horizontal","vertical","speed","conflict","los"]
def interactions(traj: pd.DataFrame, conflicts: pd.DataFrame | None = None, *,
                 h_nm: float = 20, v_ft: float = 3000, step_s: float = 30) -> pd.DataFrame
def phase(vertical_rate_fpm: pd.Series) -> pd.Series      # "climb" / "level" / "descent", threshold 500 ft/min
```

Rules (spec, "What an interaction is"): a pair is an interaction at a sample time when horizontal separation ≤ `h_nm` and vertical ≤ `v_ft`. `horizontal` = track difference (0..180) > 20°; `vertical` = different phases; `speed` = groundspeed difference > 35 kt. Position/altitude are the pair's midpoint. `closure_kt` is positive when closing. `conflict`/`los` are true when the same pair appears in `conflicts` with that kind at that timestamp. Evaluate every `step_s` seconds (subsample timestamps).

- [ ] **Step 1: Write failing tests** on hand-built trajectory frames (no minisky):

```python
def test_pair_within_box_is_reported_once_per_step():     # 2 aircraft 10 NM apart, same level, 3 samples at 0/30/60 s → 3 rows
def test_pair_outside_horizontal_or_vertical_box_ignored():  # 25 NM apart; or 10 NM apart but 4000 ft apart → 0 rows
def test_classification():
    # tracks 90 vs 180, both level, same speed → horizontal only
    # same track, one at +1500 fpm → vertical only
    # same track, level, 440 vs 480 kt → speed only
    # same track, level, 440 vs 460 kt → none of the three, still a row
def test_track_difference_wraps():                        # 350 vs 10 → 20 → not horizontal; 350 vs 15 → horizontal
def test_closure_sign():                                  # head-on closing → closure_kt > 0; diverging → < 0
def test_conflict_flags_joined():                         # conflicts frame marks the pair as "los" at t=30 → los True only on that row
def test_pair_order_is_canonical():                       # callsign_a < callsign_b
def test_empty_and_single_aircraft_input():               # returns empty frame with INTERACTION_COLUMNS, no exception
```

- [ ] **Step 2: Run** `uv run pytest tests/test_metrics.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** with `scipy.spatial.cKDTree.query_pairs` per timestamp on local NM coordinates (use the mean position as projection centre), then filter on vertical separation.
- [ ] **Step 4: Run** tests. Expected: PASS.
- [ ] **Step 5: Commit** `Add pairwise interaction metrics`.

---

### Task 7: Grid metrics and label rasteriser

**Files:**
- Create: `src/csgen/grid.py`
- Test: `tests/test_grid.py`

**Interfaces — Produces:**

```python
@dataclass(frozen=True)
class Grid:
    airspace: Airspace; duration_s: float; start_time: datetime
    cell_nm: float = 20; fl_band: int = 20; time_bin_s: float = 300
    shape: tuple[int, int, int, int]                      # property: (nx, ny, nz, nt), each >= 1
    def index(self, lat, lon, alt_ft, timestamp) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        # ix, iy, iz, it, inside(bool); arrays; points outside the grid have inside False
    def cell_polygon(self, ix: int, iy: int) -> Polygon
GRID_KEYS = ["ix","iy","iz","it"]
def grid_metrics(traj, inter, grid: Grid, planned: list[Flight] | None = None) -> pd.DataFrame
    # one row per non-empty cell/time bin: GRID_KEYS + count, n_interactions, n_horizontal, n_vertical, n_speed,
    # n_conflict, n_los, track_dispersion, speed_dispersion, share_turning, share_vertical, route_deviation_nm
def rasterise(hotspots: list[Hotspot], grid: Grid) -> pd.DataFrame
    # one row per (cell, time bin, hotspot): GRID_KEYS + hotspot_id, drivers, intensity
def count_variability(gm: pd.DataFrame) -> pd.DataFrame   # per (ix,iy,iz): coefficient of variation of count over time bins (zeros included)
```

Definitions: `count` = distinct callsigns in the cell/bin. Interaction counts = distinct pairs, located by the interaction midpoint. `track_dispersion` = circular variance of track (0..1). `speed_dispersion` = standard deviation of groundspeed (kt) across aircraft means. `share_turning` = share of aircraft whose track changes by more than 10° (absolute, wrapped) between their first and last sample in the cell/bin. `share_vertical` = share with |vertical_rate| > 500 ft/min at any sample. `route_deviation_nm` = mean distance from each sample to the aircraft's planned route polyline (NaN when `planned` is None). The grid origin is the south-west corner of the airspace bounds; the last row/column/band/bin may be partial. A hotspot covers a cell when its polygon intersects the cell polygon, its level band overlaps the cell's band, and its time window overlaps the bin.

- [ ] **Step 1: Write failing tests.**

```python
def test_shape_for_default_airspace():        # 200x200 NM, FL245-410, 2 h → (10, 10, 9, 24)
def test_index_of_centre_and_out_of_range():  # centre at FL350, t=0 → (5, 5, 5, 0, True); a point 150 NM east → inside False
def test_count_is_distinct_aircraft():
def test_interactions_binned_by_midpoint_and_class():
def test_track_dispersion_parallel_vs_random():   # parallel tracks → < 0.05; tracks 0/90/180/270 → > 0.9
def test_share_turning_and_share_vertical():
def test_route_deviation_zero_on_route_and_positive_off_route():
def test_rasterise_disc_hotspot():
    # disc radius 15 NM at centre, FL340-360, t 600-1500 s on the default grid:
    # cells form a contiguous block containing (5,5); iz values == {4, 5}; it values == {2, 3, 4}
def test_rasterise_overlapping_hotspots_gives_one_row_each():   # same cell/bin appears twice with different hotspot_id
def test_count_variability_higher_for_bursty_counts():
# Review Focus 5
def test_cell_larger_than_airspace_gives_single_cell():        # cell_nm=500 → shape[:2] == (1, 1); rasterise returns ix==iy==0
def test_time_bin_longer_than_run_gives_single_bin():          # time_bin_s=1e6 → nt == 1
def test_hotspot_partly_outside_grid_is_clipped():             # all indices within shape, none negative, result non-empty
def test_empty_inputs_return_empty_frames_with_columns():
```

- [ ] **Step 2: Run** `uv run pytest tests/test_grid.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** tests. Expected: PASS.
- [ ] **Step 5: Commit** `Add grid metrics and label rasteriser`.

---

### Task 8: Run orchestration, checks, cap and bundle

**Files:**
- Create: `src/csgen/run.py`, `src/csgen/check.py`, `src/csgen/bundle.py`
- Test: `tests/test_run.py`, `tests/test_check.py`, `tests/test_bundle.py`

**Interfaces — Produces:**

```python
# run.py
@dataclass(frozen=True)
class Cap: max_simultaneous: int = 250; max_duration_h: float = 3
class CapExceeded(RuntimeError): ...       # .peak, .duration_h, .cap; message tells the user to run `csgen generate` locally
@dataclass
class Run: config: ScenarioConfig; plan: Plan; scn: str; trajectories: pd.DataFrame; conflicts: pd.DataFrame
           interactions: pd.DataFrame; warnings: list[str]
def planned_peak(plan: Plan) -> int        # max simultaneous aircraft from t_entry .. t_end + DEL_MARGIN_S
def generate(cfg: ScenarioConfig, *, cap: Cap | None = None, progress=None) -> Run
def hosted_cap() -> Cap | None             # Cap from env when CSGEN_HOSTED=1 (CSGEN_MAX_SIMULTANEOUS, CSGEN_MAX_DURATION_H override defaults), else None

# check.py
def check_run(plan: Plan, traj: pd.DataFrame) -> list[str]

# bundle.py
def write_bundle(run: Run, outdir: Path, fmt: Literal["parquet", "csv"] = "parquet") -> Path
def zip_bundle(run: Run, fmt="parquet") -> bytes
def resolved_config(run: Run) -> dict      # full config + versions {"csgen", "minisky"} + "warnings"
```

Bundle files: `trajectories.<fmt>`, `interactions.<fmt>`, `conflicts.<fmt>`, `flights.<fmt>` (callsign, typecode, t_entry, block_id, route as JSON string), `labels.geojson`, `scenario.scn`, `config.yaml`.

`check_run` warnings (one string each): a planned flight whose callsign never appears (unless its `t_entry` ≥ duration); a hotspot none of whose callsigns has a sample inside its polygon, level band and time window; a hotspot whose aircraft reach it more than 120 s off the planned time (report the median offset).

- [ ] **Step 1: Write failing tests.**

```python
def test_generate_crossing_end_to_end():      # 20-min crossing: trajectories non-empty, interactions non-empty, warnings == [], scn == to_scn(plan)
def test_generate_is_deterministic():         # two runs → trajectories frames equal
def test_cap_blocks_before_simulating(monkeypatch):
    # monkeypatch sim.simulate to raise AssertionError; cfg with planned_peak > 5 and Cap(max_simultaneous=5)
    with pytest.raises(CapExceeded) as e: generate(cfg, cap=Cap(5, 3))
    assert "csgen generate" in str(e.value)
def test_cap_on_duration():                   # duration_min=240 with Cap(250, 3) → CapExceeded
def test_no_cap_by_default_and_hosted_cap_env(monkeypatch):   # hosted_cap() is None; with CSGEN_HOSTED=1 → Cap(250, 3)
def test_planned_peak_counts_overlap():
# Review Focus 2
def test_zero_flight_run_succeeds_and_bundles(tmp_path):
    run = generate(cfg_rate_zero)             # stream with rate_per_h=0
    assert run.trajectories.empty and list(run.trajectories.columns) == TRAJ_COLUMNS
    p = write_bundle(run, tmp_path); assert json.loads((p / "labels.geojson").read_text())["features"] == []
    assert pd.read_parquet(p / "trajectories.parquet").empty
# test_check.py
def test_missing_aircraft_warned(): ...       # drop one callsign from traj → warning naming it
def test_hotspot_never_visited_warned(): ...  # move hotspot polygon away → warning naming the hotspot id
def test_timing_drift_warned(): ...           # shift timestamps by 300 s → warning containing the hotspot id and "s"
# test_bundle.py
def test_bundle_contents_and_roundtrip(tmp_path):
    # exactly the 7 files; parquet trajectories equal run.trajectories; config.yaml reloads with load_config and
    # contains versions.minisky == "0.0.2"; regenerate from it → identical trajectories
def test_csv_format(tmp_path): ...
def test_zip_contains_same_names(): ...
```

- [ ] **Step 2: Run** `uv run pytest tests/test_run.py tests/test_check.py tests/test_bundle.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `generate`: `compose` → cap check on `planned_peak` and `duration` → `simulate` → `interactions` → `check_run`.
- [ ] **Step 4: Run** tests. Expected: PASS.
- [ ] **Step 5: Commit** `Add run orchestration, checks, hosted cap and bundle`.

---

### Task 9: Command line and first presets

**Files:**
- Create: `src/csgen/cli.py`, `src/csgen/presets/calm_baseline.yaml`, `dense_ordered.yaml`, `crossing_flows.yaml`
- Test: `tests/test_cli.py`, `tests/presets/test_presets_core.py`, `tests/presets/conftest.py`

**Interfaces — Produces:**

```
csgen list
csgen generate <preset-name | path.yaml> [--seed N] [--intensity X] [--duration-min M]
               [--resolution/--no-resolution] [--format parquet|csv] [--out DIR]
```

`main(argv: list[str] | None = None) -> int` using `argparse`. Default `--out` is `runs/<name>-seed<seed>`. No cap. Prints the bundle path, aircraft count, interaction count and any warnings. `ConfigError`/`SimError` → message on stderr, exit code 2.

Every preset YAML has a top-level `intensity`, exactly one or more blocks/modifiers with `main: true`, and a top-level `evidence:` key naming the statistic its acceptance test checks (add `evidence: str | None` to `ScenarioConfig`). `tests/presets/conftest.py` provides:

```python
def run_preset(name, intensity=None, duration_min=40, seed=1) -> Run      # cached per arguments
def inside(run, hotspot_id) -> pd.DataFrame      # interactions whose midpoint/time fall inside that hotspot
def outside(run) -> pd.DataFrame                 # interactions inside no hotspot
```

Preset contents:
- `calm_baseline`: two parallel eastbound streams 60 NM apart, FL350 and FL370, 4/h, even. No hotspot. `evidence: none`.
- `dense_ordered`: five parallel eastbound streams 12 NM apart on FL330–370 (one level each), `rate_per_h` from intensity `lerp(10, 40)`, `label_density: true`, `main: true`. `evidence: count`.
- `crossing_flows`: one crossing at the centre, FL350, angle 90, `main: true`. `evidence: n_horizontal`.

- [ ] **Step 1: Write failing tests.**

```python
# test_cli.py
def test_list_prints_presets(capsys):            # main(["list"]) == 0; output contains "crossing_flows"
def test_generate_writes_bundle(tmp_path):       # main(["generate","crossing_flows","--duration-min","15","--out",str(tmp_path/"r")]) == 0; scenario.scn exists
def test_overrides_reach_config(tmp_path):       # --seed 7 --intensity 0.9 → config.yaml has seed 7, intensity 0.9
def test_bad_preset_exit_code_2(capsys):         # main(["generate","nope"]) == 2; stderr mentions "nope"
# test_presets_core.py
def test_baseline_has_no_hotspots_and_no_horizontal_interactions():
def test_dense_ordered_is_dense_but_not_interacting():
    # peak simultaneous aircraft at intensity 1 > 3x baseline; zero rows with horizontal or vertical True; zero los
def test_crossing_interactions_concentrate_in_hotspot():
    # horizontal interactions inside the hotspot >= 5; outside == 0
def test_crossing_intensity_is_monotonic():
    # distinct horizontal pairs inside hotspot: intensity 0.1 < 0.5 < 0.9
```

- [ ] **Step 2: Run** `uv run pytest tests/test_cli.py tests/presets -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the CLI and write the three presets.
- [ ] **Step 4: Run** tests. Expected: PASS.
- [ ] **Step 5: Commit** `Add command line and first three presets`.

---

### Task 10: Streamlit app and deployment files

**Files:**
- Create: `streamlit_app.py`, `src/csgen/app_view.py`, `requirements.txt`, `.streamlit/config.toml`
- Test: `tests/test_app_view.py`, `tests/test_app.py`

**Interfaces — Consumes:** `list_presets`, `load_preset`, `load_config`, `with_overrides`, `generate`, `hosted_cap`, `CapExceeded`, `ConfigError`, `SimError`, `zip_bundle`, `to_geojson`.

**Interfaces — Produces:**

```python
# app_view.py — pure, no streamlit import
def paths_frame(traj, t_max: datetime, fl_range: tuple[int, int]) -> pd.DataFrame
    # one row per callsign: "path" = [[lon, lat], ...] for samples up to t_max within the level range, plus block_id
def positions_frame(traj, t: datetime, fl_range) -> pd.DataFrame        # latest sample per callsign at or before t (within 2 samples)
def hotspot_frame(plan, t_s: float, fl_range) -> pd.DataFrame           # polygon coords + id, drivers, intensity, active(bool at t_s)
def hotspot_table(plan) -> pd.DataFrame     # id, drivers, FL band, start, end (HH:MM), intensity, aircraft count
def summary(run) -> dict                    # aircraft, peak_simultaneous, interactions, conflicts, los, warnings
def config_yaml(cfg) -> str                 # for the advanced editor
```

Page behaviour (spec, "Streamlit app"): sidebar with preset select, intensity slider, seed, duration (minutes), resolution toggle, a "Parameters" expander listing the preset's blocks read-only, and an "Advanced (YAML)" expander with a text area pre-filled by `config_yaml`; when the text differs from the preset it is used instead and the simple controls still override seed/intensity/duration/resolution. Main area: Generate button; pydeck map (`PathLayer` for tracks coloured by block, `ScatterplotLayer` for current positions, `PolygonLayer` for hotspot outlines — active ones filled, plus the airspace outline); time slider (minutes) and level-range slider; metric tiles from `summary`; hotspot table; warnings list; `st.download_button` with `zip_bundle`. `generate` is wrapped in `st.cache_data` keyed on the resolved YAML text; the `Run` is kept in `st.session_state` so slider changes do not re-run it. `cap=hosted_cap()`. `ConfigError`, `SimError` and `CapExceeded` are shown with `st.error` and stop the run; `CapExceeded` text includes the local command `csgen generate <name> --seed <seed>`.

`requirements.txt` (for Streamlit Community Cloud): `.` on one line, then `streamlit` and `pydeck`. `.streamlit/config.toml`: `[server] headless = true`.

- [ ] **Step 1: Write failing tests.**

```python
# test_app_view.py (on a hand-built Run or a 10-min crossing run)
def test_paths_respect_time_and_level_filter():
def test_positions_one_row_per_airborne_aircraft():
def test_hotspot_active_flag_follows_time():
def test_summary_counts_match_frames():
def test_views_handle_empty_run():               # zero-flight run → empty frames, summary all zeros, no exception
# test_app.py (streamlit.testing.v1.AppTest, default_timeout=120)
def test_app_generates_default_preset():
    at = AppTest.from_file("streamlit_app.py").run()
    at.sidebar.number_input[<duration>].set_value(15); at.button[0].click().run()
    assert not at.exception and len(at.metric) >= 4
def test_cap_message_when_hosted(monkeypatch):   # CSGEN_HOSTED=1, CSGEN_MAX_SIMULTANEOUS=2 → an st.error containing "csgen generate"; no exception
# Review Focus 4
@pytest.mark.parametrize("text", ["blocks: [unclosed", "name: x\nairspace: {}\noptions: {}\nblocks:\n  - {type: nope, id: a}",
                                  "name: x\nairspace: {}\noptions: {}\nblocks:\n  - {type: crossing, id: a, at: [0, 0], fl: high}"])
def test_bad_yaml_in_editor_shows_error_not_traceback(text):
    # set the text area, click Generate → len(at.error) == 1, not at.exception, no metric tiles
```

- [ ] **Step 2: Run** `uv run pytest tests/test_app_view.py tests/test_app.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `app_view.py`, then `streamlit_app.py`.
- [ ] **Step 4: Run** tests. Expected: PASS.
- [ ] **Step 5: Run the app** with `uv run streamlit run streamlit_app.py`, generate `crossing_flows`, and confirm by eye: two streams cross inside the outlined disc, the outline fills while active, the download unzips to the seven bundle files.
- [ ] **Step 6: Commit** `Add Streamlit app`.

---

### Task 11: Merge, opposite, overtake and vertical blocks

**Files:**
- Create: `src/csgen/blocks/merge.py`, `opposite.py`, `overtake.py`, `vertical.py`; presets `merge_point.yaml`, `opposite_flows.yaml`, `speed_mix.yaml`, `vertical_mix.yaml`, `climb_through_crossing.yaml`, `arrival_funnel.yaml`, `neighbouring_hotspots.yaml`, `shallow_convergence.yaml`
- Test: `tests/test_blocks_flows.py`, `tests/presets/test_presets_flows.py`

**Interfaces — Produces** (all `@register_block`, all share `fl`, `mach`, `typecode`, `spacing`, `t_start_min`, `t_end_min` as in `CrossingConfig`):

```python
MergeConfig:    type "merge";    at; out_track: float; in_tracks: list[float] (2..4 inbound tracks);
                rate_per_h=None → lerp(4, 20, i) per inbound stream; radius_nm=15
OppositeConfig: type "opposite"; through; track; rate_per_h=None → lerp(4, 30, i) per direction; half_width_nm=5
OvertakeConfig: type "overtake"; through; track; slow_mach=0.70; fast_mach=0.84; slow_rate_per_h=12;
                fast_rate_per_h=None → lerp(2, 20, i); half_width_nm=5
VerticalConfig: type "vertical"; at; cruise_track; cruise_fl=350; cruise_rate_per_h=12;
                mover_track: float; from_fl: int; to_fl: int;      # climbers if to_fl > from_fl, else descenders
                mover_rate_per_h=None → lerp(2, 24, i); radius_nm=20
```

Geometry and labels:
- **merge**: each inbound route is entry → `at` → exit along `out_track`. Inbound streams share one `t_ref` at `at`. Hotspot: disc at `at`, driver `merge`.
- **opposite**: two streams on the same line, tracks `track` and `track+180`, same level, independent `t_ref`. Hotspot: 5 NM corridor along the line clipped to the airspace, driver `opposite`, window = whole active window.
- **overtake**: slow and fast streams on one route and level; fast `t_ref` are chosen so each fast aircraft passes a slow one inside the airspace (place each fast aircraft's entry so it catches the slow aircraft ahead at a point drawn uniformly along the middle 60 % of the route). Hotspot: corridor, driver `overtake`.
- **vertical**: a level cruise stream through `at`; movers follow `mover_track` through `at`, created at `from_fl` with a route point at `to_fl` placed so the planned level at `at` equals `cruise_fl` (use `timing` climb/descent rate). Movers and cruisers share `t_ref` at `at`. Hotspot: disc at `at`, levels `min(from_fl,to_fl)..max(...)`, driver `vertical`.

Presets (each with `main: true` on the named block and `evidence` as given):
- `merge_point`: 3 inbound tracks 60/90/120 → out 90; `n_horizontal`.
- `opposite_flows`: one line through centre; `n_los` (closure) — acceptance uses mean `closure_kt` > 700 inside hotspot.
- `speed_mix`: one overtake block; `n_speed`.
- `vertical_mix`: climbers FL290→FL390 through cruise FL350; `n_vertical`.
- `climb_through_crossing`: a crossing and a vertical block at the same point (two hotspots, same cells); `n_horizontal`.
- `arrival_funnel`: merge of three descending inbound streams (model as three vertical blocks' movers descending FL390→FL290 converging on one fix) plus one climbing stream on the reciprocal track; `n_vertical`.
- `neighbouring_hotspots`: two crossings 30 NM apart on one shared stream; `n_horizontal`.
- `shallow_convergence`: crossing with `angle: 20`; `n_interactions` — acceptance uses mean interaction duration per pair greater than for `crossing_flows`.

- [ ] **Step 1: Write failing block tests** — for each block, on the planning estimate: (a) flight counts at intensity 0 and 1 match the `lerp` bounds over 2 h; (b) the meeting condition holds (merge: inbound aircraft of index *i* are within 1 NM of `at` at `t_ref[i]`; overtake: each fast aircraft's planned position coincides (< 2 NM) with a slow one at some time while both are inside the airspace; vertical: mover's planned level at `at` is `cruise_fl` ± 5); (c) hotspot driver, level band and polygon type are as specified above; (d) config with `at` outside the airspace raises `ConfigError` starting with `"<id>.at: "`.
- [ ] **Step 2: Write failing preset tests** — for each of the eight presets: runs for 40 min with no warnings; evidence statistic inside the hotspot(s) at intensity 0.9 > at 0.1; evidence statistic outside hotspots is zero (or, for `speed_mix`, `n_horizontal` inside is zero).
- [ ] **Step 3: Run** `uv run pytest tests/test_blocks_flows.py tests/presets/test_presets_flows.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement** blocks, then presets.
- [ ] **Step 5: Run** tests. Expected: PASS.
- [ ] **Step 6: Commit** `Add merge, opposite, overtake and vertical blocks with presets`.

---

### Task 12: Disorder, hold and event blocks

**Files:**
- Create: `src/csgen/blocks/disorder.py`, `hold.py`, `event.py`; presets `disordered.yaml`, `holding_stack.yaml`, `non_nominal_event.yaml`
- Test: `tests/test_blocks_other.py`, `tests/presets/test_presets_other.py`

**Interfaces — Produces:**

```python
DisorderConfig: type "disorder"; center: tuple=(0,0); width_nm=120; height_nm=120;
                fls: list[int]=[330,340,350,360,370]; per_h=None → lerp(10, 120, i); mach=0.78; typecode="A320"
HoldConfig:     type "hold"; at; inbound_track=90; bottom_fl=310; n=None → round(lerp(1, 6, i));
                leg_nm=8; laps=6; cas_kt=230; typecode="A320"; radius_nm=10;
                passing_track: float | None = None; passing_fl: int | None = None; passing_rate_per_h=12
EventConfig:    type "event"; at; track; from_fl=390; to_fl=250; t_min: float;   # time the descent starts
                typecode="A320"; mach=0.78; radius_nm=15
```

- **disorder**: each aircraft gets a uniformly random point in the region, a uniformly random track and level, and a uniformly random `t_ref` at that point; route is the straight line through the point. Hotspot: the region rectangle, levels `min(fls)-10..max(fls)+10`, whole run, driver `disorder`.
- **hold**: `n` aircraft at `bottom_fl`, `+10`, `+20`, …; each flies in along `inbound_track` to `at`, then `laps` racetrack laps (right turns: `at` → outbound end → back), then exits along `inbound_track`. A racetrack lap is four route points: `at`, a point `leg_nm` along `inbound_track + 180` offset 4 NM right, the far end, back to `at`. Optional passing stream at `passing_fl` through `at`. Hotspot: disc, levels of the stack, from first arrival at `at` to last departure, drivers `["hold"]`.
- **event**: one aircraft cruising along `track` through `at`; route points give `from_fl` until the point reached at `t_min`, then `to_fl` at the point reached after `(from_fl-to_fl)*100/DESCENT_RATE` minutes with `DESCENT_RATE = 6000` ft/min — express this by placing the `to_fl` point that distance ahead; the adapter flies it with VNAV. Intensity is fixed at 1.0. Hotspot: disc centred on the descent midpoint with radius `max(radius_nm, half the descent ground distance)`, levels `to_fl..from_fl`, window = descent ± 120 s, driver `event`. The event is meant to be combined with other blocks; alone it produces no interactions.

Presets: `disordered` (`main` on disorder; `evidence: track_dispersion`; `per_h` chosen so that at intensity 0.5 the peak simultaneous count matches `dense_ordered` at 0.5 ± 20 %), `holding_stack` (hold with passing stream; `evidence: share_turning`), `non_nominal_event` (five-level `dense_ordered`-style streams plus an event descending through them at `t_min: 15`; `evidence: n_vertical`).

- [ ] **Step 1: Write failing tests.** Blocks: disorder count bounds and all sample points inside the region; disorder is deterministic per seed; hold has `n` aircraft on distinct levels 10 FL apart, each route passes `at` `laps + 1` times, hotspot window spans first arrival to last departure; event route has `to_fl` point at the specified distance and hotspot levels `(250, 390)`. Presets: `disordered` mean `track_dispersion` inside hotspot > 0.5 and > `dense_ordered`'s by 0.4, with peak counts within 20 %; `holding_stack` `share_turning` inside hotspot > 0.5 and aircraft stay within 15 NM of `at` during the hold in the simulated trajectories; `non_nominal_event` has ≥ 1 `vertical` interaction inside the event hotspot and none before `t_min`.
- [ ] **Step 2: Run** `uv run pytest tests/test_blocks_other.py tests/presets/test_presets_other.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** If minisky does not achieve the hold racetrack with plain fly-by waypoints (aircraft cut the corners badly or overshoot beyond 15 NM), switch the lap points to fly-over mode (`ADDWPT <cs> FLYOVER` before adding them — add an optional `flyover: bool = False` to `RoutePoint` and render it in `scenario.py`). If the 6000 ft/min descent is not achieved, record the achieved rate in the hotspot `params` and size the footprint from the achieved ground distance.
- [ ] **Step 4: Run** tests. Expected: PASS.
- [ ] **Step 5: Commit** `Add disorder, hold and event blocks with presets`.

---

### Task 13: Block modifiers

**Files:**
- Create: `src/csgen/modifiers.py`; presets `performance_mix.yaml`, `wrong_level.yaml`, `turning_traffic.yaml`, `bunching.yaml`, `non_conformance.yaml`
- Modify: `src/csgen/config.py` (the `ModifierConfig` union), `src/csgen/compose.py` (apply modifiers after a block is built)
- Test: `tests/test_modifiers.py`, `tests/presets/test_presets_modifiers.py`

**Interfaces — Produces:**

```python
# each has: type, intensity: float = 0.5, main: bool = False
FleetMix:        type "fleet_mix";  types: dict[str, float] = {"AT76": 0.5, "B77W": 0.5}; share=None → lerp(0, 0.6, i)
                 # replaced aircraft take TYPE_SPEED[type]: {"A320": mach 0.78, "B77W": mach 0.84, "AT76": cas 220 (and FL capped at 250)}
WrongLevel:      type "wrong_level"; share=None → lerp(0, 0.5, i); offset_fl: int = 10
Bunching:        type "bunching";   burst=None → round(lerp(1, 8, i))          # sets spacing="bunched" on the block's streams
Turn:            type "turn";       at: tuple; angle=None → lerp(0, 90, i)     # route turns by `angle` at `at`
NonConformance:  type "nonconformance"; lateral_sigma_nm=None → lerp(0, 5, i); time_sigma_s=None → lerp(0, 120, i)
def apply_modifiers(block_cfg, out: BlockOutput, ctx: Ctx) -> BlockOutput
```

Rules:
- Modifiers act on the flights of the block they are attached to, in the order listed, using `ctx.rng`.
- Each modifier appends its driver name to every hotspot of the block. If the block has no hotspot (a bare stream), it creates one: 5 NM corridor along the stream clipped to the airspace, levels of the affected flights ±10, the stream's active window, id `<block id>.<modifier type>`. `turn` instead creates a disc of radius 10 NM at `at`.
- `fleet_mix` with `AT76` only applies to flights whose level is ≤ FL250 **or** moves them to FL250 if that is inside the airspace band; otherwise that flight keeps its type. (The default airspace starts at FL245.)
- `wrong_level` shifts the chosen flights by `offset_fl` (clamped inside the airspace band).
- `nonconformance` offsets every interior route point laterally by a normal draw and shifts `t_entry` by a normal draw. The flight's planned route stored in `flights.<fmt>` stays the *unperturbed* route, so `route_deviation_nm` measures the deviation: add `planned_route: list[RoutePoint] | None = None` to `Flight` (None means equal to `route`), and have `grid_metrics` and the bundle use it.
- `bunching` and `turn` change how the block builds its streams; implement by letting `make_stream`/`straight_route` accept `spacing`, `burst` and an optional `turn=(at_xy, angle)` from the block's modifiers before building.

Presets (single eastbound stream at FL350 through the centre unless stated, a second parallel calm stream 60 NM north as contrast): `performance_mix` (two streams at FL250 so turboprops fit; `evidence: speed_dispersion`), `wrong_level` (opposite-direction stream pair on FL350/FL360, wrong-level share puts some at the other's level; `evidence: n_interactions`), `turning_traffic` (stream with a turn at (20, 0), parallel straight stream 10 NM north; `evidence: share_turning`), `bunching` (`evidence: count_variability`), `non_conformance` (`evidence: route_deviation_nm`).

- [ ] **Step 1: Write failing tests.** For each modifier: the affected share/size matches `lerp` bounds at intensity 0 and 1 (intensity 0 leaves flights unchanged); the driver is appended to an existing hotspot and a corridor/disc hotspot is created on a bare stream with the id rule above; determinism per seed. Specific: `wrong_level` never leaves the airspace band; `nonconformance` keeps `planned_route` unperturbed and `route[0]`/`route[-1]` unmoved; `turn` produces a route whose bearing changes by `angle` ± 1° at `at`; `fleet_mix` assigns `cas_kt=220` and no mach to `AT76`. Presets: evidence statistic inside hotspot at intensity 0.9 > at 0.1, and > the contrast stream's cells.
- [ ] **Step 2: Run** `uv run pytest tests/test_modifiers.py tests/presets/test_presets_modifiers.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the full suite `uv run pytest -q`. Expected: PASS (earlier tasks unaffected).
- [ ] **Step 5: Commit** `Add block modifiers with presets`.

---

### Task 14: Blocked areas, wind and boundary presets

**Files:**
- Create: `src/csgen/reroute.py`; presets `avoidance.yaml`, `sudden_closure.yaml`, `narrow_corridor.yaml`, `wind.yaml`, `boundary_interactions.yaml`
- Modify: `src/csgen/config.py` (`BlockedAreaConfig`, `WindConfig`), `src/csgen/compose.py` (reroute after all blocks; wind hotspot)
- Test: `tests/test_reroute.py`, `tests/presets/test_presets_areas.py`

**Interfaces — Produces:**

```python
class BlockedAreaConfig(BaseModel):
    id: str; center: tuple[float, float]; radius_nm: float | None = None   # None → lerp(10, 40, intensity)
    polygon: list[tuple[float, float]] | None = None                       # local NM; overrides center/radius
    fl_min: int | None = None; fl_max: int | None = None                   # None → airspace band
    t_start_min: float = 0; t_end_min: float | None = None
    intensity: float = 0.5; main: bool = False; margin_nm: float = 5; settle_min: float = 20
class WindConfig(BaseModel): direction_deg: float = 270; speed_kt: float | None = None   # None → lerp(0, 120, intensity)
                             intensity: float = 0.5; main: bool = False
def avoid(route: list[RoutePoint], area: Polygon, margin_nm: float, center) -> list[RoutePoint]
    # shortest detour around the polygon buffered by margin (pass on the nearer side); unchanged if it doesn't intersect
def apply_blocked_areas(flights: list[Flight], areas: list[BlockedArea], airspace, wind) -> tuple[list[Flight], dict[str, list[str]]]
    # returns rerouted flights and, per area id, the callsigns that were rerouted
```

Rules (spec, "Sudden closure"): for each flight and each area whose level band contains the flight's level — if the flight's planned time inside the area overlaps the area's window: when the flight is planned to be already past its entry at `t_start` (en route), insert a route point at its planned position at `t_start` and reroute from there with `avoid`; when it enters later, reroute the whole route. A flight planned to be *inside* the area at `t_start` is left alone and listed in a compose warning (add `warnings: list[str]` to `Plan`; `generate` copies them into `Run.warnings`). Flights whose pass through the area ends before `t_start` or starts after `t_end` are untouched. Hotspot per area: ring = (area buffered by 20 NM) minus area, clipped to the airspace; levels = area band; window = `t_start .. min(t_end, t_start + settle)` for a closure that starts after 0, otherwise the whole area window; drivers `["blocked_area"]`; callsigns = rerouted flights. A blocked area with a polygon wholly outside the airspace is a `ConfigError` starting `"<id>.center: "` or `"<id>.polygon: "`.

Wind: when set, `compose` passes it to `timing` (so meeting points still hold), `scenario` writes the `WIND` line, and one hotspot `wind` covers the whole airspace polygon, all levels, whole run, driver `wind`.

Presets: `avoidance` (three parallel streams 15 NM apart, a blocked disc on the middle one for the whole run; `evidence: route_deviation_nm` — set `planned_route` to the pre-reroute route for rerouted flights), `sudden_closure` (same, area active from minute 20; `evidence: share_turning`), `narrow_corridor` (two blocked areas leaving a 20 NM gap, a crossing's four arms all rerouted through the gap; `evidence: n_interactions`), `wind` (the `crossing_flows` geometry with wind as `main`; `evidence: route_deviation_nm` is not applicable — use `closure_kt` change: acceptance compares mean groundspeed difference between the two streams at intensity 0.9 vs 0.1), `boundary_interactions` (crossing at local (85, 0), i.e. 15 NM inside the east boundary, radius 15; `evidence: n_horizontal`; the hotspot polygon is clipped to the airspace).

- [ ] **Step 1: Write failing tests.**

```python
def test_avoid_leaves_clear_route_unchanged():
def test_avoid_detours_around_disc_with_margin():      # every point of the new polyline ≥ radius + margin - 0.5 NM from the centre; endpoints unchanged
def test_avoid_takes_nearer_side():                    # disc centre 3 NM north of the route → detour passes south
def test_enroute_flight_diverts_from_position_at_closure():
    # flight planned 30 NM before the area at t_start: new route contains the planned position at t_start (±0.5 NM) and avoids the area
def test_flight_past_the_area_before_closure_untouched():
def test_flight_inside_at_closure_untouched_and_warned():
def test_level_band_respected():                       # flight at FL390, area FL300-360 → untouched
def test_hotspot_ring_window_and_callsigns():          # ring excludes the area centre; window == (t_start, t_start + 1200); callsigns == rerouted
def test_area_outside_airspace_is_config_error():
def test_wind_keeps_crossing_meeting_point():          # with 270/80 wind, both streams' aircraft still within 1 NM of `at` at t_ref (planning estimate)
```

Presets: `avoidance` — no simulated sample inside the blocked disc at its levels, `route_deviation_nm` in ring cells > 3; `sudden_closure` — samples inside the disc exist before minute 20, none after minute 25, `share_turning` in the ring during the window > before it; `narrow_corridor` — interactions inside the hotspot > the same crossing without areas; `wind` — crossing still produces horizontal interactions inside its hotspot at intensity 0.9 (plan-vs-reality warnings empty); `boundary_interactions` — hotspot polygon within the airspace polygon, horizontal interactions present in the easternmost grid column.

- [ ] **Step 2: Run** `uv run pytest tests/test_reroute.py tests/presets/test_presets_areas.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `avoid`: work in local NM; if the segment chain intersects the buffered polygon, replace the intersecting part with the shorter of the two paths along the buffered polygon's convex hull between the entry and exit tangent points.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: PASS.
- [ ] **Step 5: Commit** `Add blocked areas, wind and boundary presets`.

---

### Task 15: Composite preset and matched pairs

**Files:**
- Create: presets `composite.yaml`, `matched_density.yaml`, `matched_interactions.yaml`
- Modify: `src/csgen/run.py`, `src/csgen/bundle.py`, `src/csgen/cli.py`, `streamlit_app.py`, `src/csgen/app_view.py`
- Test: `tests/test_pairs.py`, `tests/presets/test_presets_composite.py`

**Interfaces — Produces:**

```python
# config: ScenarioConfig.variants: dict[str, list[BlockConfig]] | None; match: Literal["peak_count", "interaction_pairs"] | None
def generate_pair(cfg: ScenarioConfig, *, cap=None, progress=None) -> dict[str, Run]
    # one Run per variant; each uses cfg with blocks = variants[key]; same seed
def match_report(runs: dict[str, Run], match: str) -> dict     # {"quantity": match, "values": {key: number}, "relative_difference": float}
# bundle: write_bundle/zip_bundle accept Run | dict[str, Run]; a pair is written as <out>/a/…, <out>/b/… plus <out>/match.json
```

A config with `variants` must have empty `blocks` (else `ConfigError`). `csgen generate` and the app call `generate_pair` when `variants` is set; the app shows the two maps side by side with a shared time slider and the match report as metric tiles. The cap applies to each variant.

Presets:
- `composite`: `main: true` on all four — a crossing active minutes 10–50 at (-50, 40); a merge active 40–90 at (40, -40); a vertical block active 70–110 at (0, 50); a disorder region 60×60 NM at (-50, -50) for the whole run; plus two calm background streams. `duration_min: 120`. Hotspots appear and dissolve. `evidence: n_interactions`.
- `matched_density`: `match: peak_count`; variant `a` = five ordered parallel streams, variant `b` = a disorder block, parameters chosen so planned aircraft counts are equal.
- `matched_interactions`: `match: interaction_pairs`; variant `a` = crossing at 90°, variant `b` = crossing at 30°, identical rates and `t_ref` (same seed), so the number of planned encounters is equal.

- [ ] **Step 1: Write failing tests.**

```python
def test_variants_with_blocks_is_config_error():
def test_generate_pair_returns_run_per_variant_with_same_seed():
def test_pair_bundle_layout(tmp_path):          # a/ and b/ each hold the 7 files; match.json has quantity, values, relative_difference
def test_matched_density_within_tolerance():    # relative_difference < 0.15; mean track_dispersion of b > a + 0.4
def test_matched_interactions_report_present(): # values for a and b both > 0; report states the achieved difference (no tolerance asserted beyond < 0.5)
def test_composite_hotspots_follow_their_windows():
    # for each of the three timed hotspots: interactions inside it during its window ≥ 3; in the 10 minutes ending 5 min before its start: 0
def test_composite_rasterised_mask_has_overlapping_layers_only_where_designed():
def test_cli_and_app_handle_pair():             # cli writes a/ b/; AppTest renders two maps (2 pydeck charts) without exception
```

- [ ] **Step 2: Run** `uv run pytest tests/test_pairs.py tests/presets/test_presets_composite.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: PASS.
- [ ] **Step 5: Commit** `Add composite preset and matched pairs`.

---

### Task 16: Preset-wide acceptance, hosted budget and README

**Files:**
- Create: `tests/presets/test_all_presets.py`, `tests/test_budget.py`
- Modify: `README.md`, `pyproject.toml` (pytest marker `slow`)

- [ ] **Step 1: Write the preset-wide tests.**

```python
EXPECTED = {"calm_baseline","dense_ordered","crossing_flows","merge_point","opposite_flows","vertical_mix","speed_mix",
            "disordered","avoidance","composite","climb_through_crossing","arrival_funnel","neighbouring_hotspots",
            "shallow_convergence","performance_mix","wrong_level","turning_traffic","holding_stack","bunching",
            "sudden_closure","non_nominal_event","narrow_corridor","boundary_interactions","wind","non_conformance",
            "matched_density","matched_interactions"}
def test_all_spec_presets_exist():              assert set(list_presets()) == EXPECTED
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_preset_contract(name):
    cfg = load_preset(name)
    assert cfg.intensity is not None and cfg.evidence
    # at least one block/modifier/area/wind (or variant block) has main=True
    # every hotspot driver is in model.DRIVERS
@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_preset_runs_under_hosted_cap_at_defaults(name):
    # generate (or generate_pair) with cap=Cap() at the preset's own duration and intensity: no CapExceeded, no warnings
@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_preset_is_reproducible(name):          # two runs at duration 20 min → identical trajectories and labels
```

- [ ] **Step 2: Write the budget test** in `tests/test_budget.py` (`slow`): a `disorder` config tuned to a planned peak of 250 simultaneous aircraft for 3 h runs through `generate` in under 60 s wall time with peak RSS under 700 MB (measure with `resource.getrusage` in a subprocess), and the zipped Parquet bundle is under 100 MB. If it fails, lower `Cap` defaults (and the spec's figures) to the largest size that passes, and re-run `test_preset_runs_under_hosted_cap_at_defaults`.
- [ ] **Step 3: Run** `uv run pytest -q -m "slow or not slow"`. Expected: PASS. Fix presets whose defaults exceed the cap or produce warnings by lowering their default rates, not by weakening tests.
- [ ] **Step 4: Write `README.md`**: what the tool is for; install (`uv sync --all-extras`); `csgen list` / `csgen generate` examples; running the app locally; deploying to Streamlit Community Cloud (main file `streamlit_app.py`, Python 3.12, set `CSGEN_HOSTED=1` in the app's secrets/environment); the bundle files and trajectory columns; how labels work (design labels vs reference metrics) with a short example of `Grid` + `rasterise` + `grid_metrics` for comparing against an algorithm's per-cell output; the preset table with driver, intensity knob and evidence statistic; the YAML block reference; the hosted cap and how local runs avoid it; credit to minisky (open-aviation) and its 0.0.2 pin.
- [ ] **Step 5: Verify the README examples** by running each command in it once. Expected: all exit 0.
- [ ] **Step 6: Commit** `Add preset acceptance suite, hosted budget test and README`.

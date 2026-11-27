"""The app's explanatory text in one place: hover help for controls, figures and tables, and the guide.

Plain text only (the texts are shown as widget help, as `title` tooltips and in the guide). The preset lines
follow the README's preset table.
"""

from __future__ import annotations

# name -> (what the preset isolates, what the intensity slider drives)
PRESETS: dict[str, tuple[str, str]] = {
    "arrival_funnel": ("Three descending arrival streams, with a departure stream climbing through the funnel "
                       "at its fix.", "rate of the climbing departures, 2–24/h"),
    "avoidance": ("Three streams rerouted around an area that is closed for the whole run.",
                  "radius of the closed area, 10–40 NM"),
    "boundary_interactions": ("A crossing 15 NM inside the east boundary: does the measure cope with a hotspot "
                              "at the edge of the airspace?", "rate of each crossing stream, 4–30/h"),
    "bunching": ("One stream whose aircraft arrive in bursts, at the same hourly rate as an even stream.",
                 "burst size, 1–8 aircraft"),
    "calm_baseline": ("Two sparse, well-separated streams and no hotspot: a control for false alarms.",
                      "nothing (fixed 4/h per stream)"),
    "climb_through_crossing": ("Climbing aircraft passing through a crossing of two streams.",
                               "crossing rate 4–30/h and climber rate 2–24/h"),
    "composite": ("Crossing, merge and vertical hotspots that appear and dissolve over a region of free-route "
                  "traffic.", "all rates together: crossing, merge, climbers and free-route traffic"),
    "crossing_flows": ("Two streams crossing at 90° on one level.", "rate of each stream, 4–30/h"),
    "dense_ordered": ("Five parallel lanes 1000 ft apart: many aircraft, but no pair that needs attention.",
                      "rate of each lane, 10–40/h"),
    "disordered": ("Free-route traffic over the whole airspace, in every direction.",
                   "traffic rate, 40–250/h"),
    "holding_stack": ("A holding stack (aircraft flying racetracks, 1000 ft apart) with a stream passing below.",
                      "aircraft in the stack, 1–6"),
    "matched_density": ("A pair: the same peak number of aircraft, as ordered lanes (A) and as free-route "
                        "traffic (B). A count-based measure cannot tell them apart.",
                        "traffic rate of both variants"),
    "matched_interactions": ("A pair: the same number of interacting pairs, crossing at 90° (A) and at 30° (B).",
                             "rate of each crossing stream, 4–15/h"),
    "merge_point": ("Three streams merging at one fix into a single stream.",
                    "rate of each inbound stream, 4–20/h"),
    "narrow_corridor": ("A crossing squeezed between two closed areas.", "rate of each crossing stream, 4–30/h"),
    "neighbouring_hotspots": ("Two crossings 30 NM apart on one east–west line, at FL350 and FL360: can the "
                              "measure keep neighbouring hotspots apart?", "rate of each crossing stream, 4–30/h"),
    "non_conformance": ("A stream whose aircraft fly sideways and timing offsets from their plan.",
                        "size of the offsets: lateral 0–5 NM, timing 0–120 s"),
    "non_nominal_event": ("One aircraft making a rapid descent through five dense parallel lanes.",
                          "rate of each lane, 10–40/h"),
    "opposite_flows": ("Head-on streams on one route and one level.", "rate per direction, 4–30/h"),
    "performance_mix": ("Turboprops and heavy jets mixed into a jet stream, so speeds differ.",
                        "share of mixed-in aircraft, 0–0.6"),
    "shallow_convergence": ("Two streams converging at a shallow 20° angle, so pairs stay close for long.",
                            "rate of each stream, 4–20/h"),
    "speed_mix": ("Fast and slow aircraft in trail on one route: overtakes.", "rate of fast aircraft, 2–20/h"),
    "sudden_closure": ("An area that closes at minute 20 under three streams, which then reroute.",
                       "rate of each stream, 4–30/h"),
    "turning_traffic": ("A stream making a turn next to a straight stream.", "turn angle, 0–90°"),
    "vertical_mix": ("Climbing aircraft passing through a level stream.", "climber rate, 2–24/h"),
    "wind": ("The 90° crossing under a westerly wind, so the two streams fly different groundspeeds.",
             "wind speed, 0–120 kt"),
    "wrong_level": ("A share of the eastbound aircraft fly at the westbound stream's level, head-on.",
                    "share at the wrong level, 0–0.5"),
}

BLOCKS: dict[str, str] = {
    "stream": "aircraft following each other along one straight route at one level",
    "crossing": "two streams whose routes cross at one point",
    "merge": "two to four streams joining at a fix and leaving as one stream",
    "opposite": "two streams on the same route and level, flying towards each other",
    "vertical": "a level stream with climbing or descending aircraft passing through its level",
    "overtake": "slow and fast aircraft on one route, the fast ones catching up",
    "disorder": "free-route traffic: random entry and exit points, all directions",
    "hold": "aircraft flying racetrack patterns over a fix, stacked 1000 ft apart",
    "event": "a single aircraft making a rapid descent at a set time",
}

MODIFIERS: dict[str, str] = {
    "fleet_mix": "replaces a share of the block's aircraft by slower or faster types",
    "wrong_level": "moves a share of the block's aircraft to another flight level",
    "bunching": "groups the block's aircraft into bursts, keeping the hourly rate",
    "turn": "adds a turn to the block's route at a point",
    "nonconformance": "makes aircraft fly sideways and timing offsets from their plan",
}

DRIVERS: dict[str, str] = {
    "density": "Many aircraft in the same volume, without classified interactions between them.",
    "crossing": "Routes crossing at a point, at the same level.",
    "merge": "Streams joining into one at a fix.",
    "opposite": "Head-on traffic on one route and level.",
    "vertical": "Climbing or descending aircraft passing through the level of other traffic.",
    "overtake": "Faster aircraft catching up slower ones on the same route.",
    "disorder": "Free-route traffic with no common direction.",
    "hold": "Aircraft circling in a holding stack.",
    "event": "A non-nominal event: one aircraft in a rapid descent.",
    "fleet_mix": "Aircraft types with different speeds on one route.",
    "wrong_level": "Aircraft at a level that belongs to the opposite direction.",
    "bunching": "Aircraft arriving in bursts instead of evenly.",
    "turn": "Traffic changing direction.",
    "nonconformance": "Aircraft deviating from their planned route or timing.",
    "blocked_area": "A closed area and the traffic rerouted around it.",
    "wind": "Wind changing groundspeeds; the label covers the whole airspace.",
}

CONTROLS: dict[str, str] = {
    "preset": "A ready-made scenario that isolates one source of complexity, or a named mix. The line below "
              "says what the selected one contains; the guide lists them all.",
    "intensity": "How strong the preset's complexity is, from 0 (weakest) to 1 (strongest). What it changes "
                 "depends on the preset.",
    "seed": "Starting number for the random choices (entry times, routes). The same seed and settings always "
            "give exactly the same traffic.",
    "duration": "Length of the simulated traffic, in minutes. Longer runs take longer to generate; the hosted "
                "app accepts up to 3 hours.",
    "resolution": "Off: aircraft fly their plan, so designed conflicts really happen (best for testing a "
                  "complexity measure). On: the simulator steers aircraft away from predicted conflicts, as "
                  "controllers would.",
    "blocks": "The building blocks of this preset and their settings. Read-only: edit them in Advanced (YAML).",
    "yaml": "Edit to combine blocks freely. Seed, intensity, duration and resolution from the controls above "
            "still apply.",
    "generate": "Simulate the scenario with these settings. A typical run takes 10–30 seconds.",
    "download": "A zip with the trajectories, interactions, conflicts and flight plans (Parquet), the hotspot "
                "labels (GeoJSON), the simulator scenario and the config that reproduces the run.",
    "time": "Move through the run. The map shows the traffic at this moment; the vertical line on the "
            "timeline is the same moment.",
    "play": "Play the traffic as an animation: one minute of traffic per second, from the selected time to "
            "the end of the run. Press again to pause.",
    "levels": "Show only aircraft, hotspots and closed areas between these flight levels.",
}

FIGURES: dict[str, str] = {
    "Aircraft": "Number of aircraft flown in this run.",
    "Peak": "The most aircraft inside the airspace at the same time.",
    "Interacting pairs": "Distinct aircraft pairs that came within 20 NM and less than 3000 ft of each other.",
    "Conflicts": "Distinct aircraft pairs for which the simulator predicted a loss of separation.",
    "LoS": "Losses of separation: distinct aircraft pairs that came closer than 5 NM and 1000 ft at the same "
           "time.",
    "Warnings": "Messages from the checks run after the simulation, listed under Checks.",
    "Rel. diff": "Difference between the two variants' matched quantity, relative to the larger one. Small "
                 "means the pair is well matched.",
}

READOUT: dict[str, str] = {
    "Seed": CONTROLS["seed"],
    "Levels": "Flight levels shown on the map (FL350 = 35,000 ft). Change them with the Levels slider.",
    "Airspace": "Size of the rectangular airspace, in nautical miles.",
    "Blocks": "Number of building blocks in this scenario.",
    "Variants": "The two scenarios of this pair, shown side by side.",
    "Match": "The quantity that is the same in both variants of this pair.",
    "Wind": "Wind applied to the whole airspace: the direction it blows from, and its speed.",
    "In view": "Aircraft on the map at the selected time and within the selected levels.",
    "Mode": "LOCAL: no size limit. HOSTED: scenarios above the cap (simultaneous aircraft / hours) are refused.",
    "Now": "Clock time of the moment shown on the map.",
}

SECTIONS: dict[str, str] = {
    "Scenario": "Choose what traffic to generate.",
    "Run": "Figures for the whole run.",
    "Match": "The quantity that both variants share, per variant, and how far apart they ended up.",
    "Hotspots": "Where and when the scenario was designed to be complex. These are the labels to compare "
                "your complexity measure against.",
    "Checks": "Checks made after the simulation: whether the traffic behaved as designed (for example, no "
              "loss of separation outside a hotspot).",
    "Drivers": "The sources of complexity present in this scenario, with their colours on the map and the "
               "timeline. Hover a driver for its meaning.",
    "Timeline": "When each hotspot is active. Bars are coloured by driver; the vertical line is the moment "
                "shown on the map. Hover a bar for details.",
}

HOTSPOT_COLUMNS: dict[str, str] = {
    "id": "Name of the hotspot, as on the map. Coloured by its first driver.",
    "drivers": "The sources of complexity this hotspot was designed around.",
    "FL band": "Flight levels the hotspot covers.",
    "start": "Clock time the hotspot becomes active.",
    "end": "Clock time the hotspot stops being active.",
    "intensity": "Design strength of the hotspot, from 0 to 1.",
    "aircraft": "Number of aircraft planned through the hotspot.",
}

MAP = (
    "**Dots** are aircraft; the tag is the callsign and flight level. The short line ahead of a dot shows "
    "where the aircraft will be in one minute; the faint line behind it is the path flown so far.\n\n"
    "**Coloured outlines** are hotspots: where the scenario was designed to be complex. A hotspot is filled "
    "while it is active and a thin outline otherwise. The colour tells the driver.\n\n"
    "**Hatched areas** are closed to traffic while hatched.\n\n"
    "**Rings** mark the distance from the centre every 25 NM; the rectangle is the airspace boundary.\n\n"
    "Hover an aircraft, hotspot or closed area for its details."
)


def preset_line(name: str) -> str:
    """'What it is. Intensity: what it drives.' for the selected preset ('' for an unknown one)."""
    if name not in PRESETS:
        return ""
    what, drives = PRESETS[name]
    return f"{what} Intensity sets: {drives}."


def intensity_help(name: str) -> str:
    extra = f" In this preset it sets: {PRESETS[name][1]}." if name in PRESETS else ""
    return CONTROLS["intensity"] + extra


def blocks_help(block_types: list[str], modifier_types: list[str]) -> str:
    """Markdown list explaining the block and modifier types a scenario uses."""
    lines = [f"- **{t}**: {BLOCKS[t]}" for t in block_types if t in BLOCKS]
    lines += [f"- **{t}** (modifier): {MODIFIERS[t]}" for t in modifier_types if t in MODIFIERS]
    return "\n".join(lines)


def guide_sections() -> list[tuple[str, str]]:
    """(title, markdown) per tab of the guide."""
    def items(d: dict[str, str]) -> str:
        return "\n".join(f"- **{k}**: {v}" for k, v in d.items())

    presets = "\n".join(f"- **{k}**: {what} *Intensity sets: {drives}.*" for k, (what, drives) in PRESETS.items())
    blocks = ("Presets are built from blocks; a modifier changes a block's traffic. Combine them in "
              "Advanced (YAML).\n\n**Blocks**\n\n" + items(BLOCKS) + "\n\n**Modifiers**\n\n" + items(MODIFIERS))
    return [
        ("Map", MAP),
        ("Presets", presets),
        ("Blocks", blocks),
        ("Drivers", "A driver is a source of complexity. Every hotspot names its drivers.\n\n" + items(DRIVERS)),
        ("Figures", items(FIGURES)),
    ]

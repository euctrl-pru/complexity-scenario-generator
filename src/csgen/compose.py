"""Compose a scenario config into a plan: build every block, then merge flights and labels."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np

from csgen.config import BlockBase, ConfigError, ScenarioConfig
from csgen.model import Airspace, Flight, Hotspot, Options, Plan, Wind

EXTEND_NM = 20  # routes start and end this far outside the boundary
DEL_MARGIN_S = 300

_VOWELS = set("AEIOU")


def _base_prefix(block_id: str) -> str:
    """Up to 3 uppercase letters: first letter, then consonants ('crossing' -> 'CRS')."""
    letters = [c for c in block_id.upper() if "A" <= c <= "Z"]
    if not letters:
        return "AC"
    picked = [letters[0]] + [c for c in letters[1:] if c not in _VOWELS]
    if len(picked) < 3:
        picked += [c for c in letters[1:] if c in _VOWELS]
    return "".join(picked[:3])


@dataclass
class Ctx:
    cfg: ScenarioConfig
    airspace: Airspace
    duration_s: float
    rng: np.random.Generator
    wind: Wind | None
    # Burst size each block's bunched streams actually got (the smallest over its streams).
    effective_burst: dict[str, int] = field(default_factory=dict)
    _prefixes: dict[str, str] = field(default_factory=dict, repr=False)
    _counters: dict[str, int] = field(default_factory=dict, repr=False)
    _issued: set[str] = field(default_factory=set, repr=False)

    def _prefix(self, block_id: str) -> str:
        if block_id not in self._prefixes:
            base = _base_prefix(block_id)
            taken = set(self._prefixes.values())
            prefix, n = base, 0
            while prefix in taken:
                n += 1
                prefix = base[: 3 - len(str(n))] + str(n)
            self._prefixes[block_id] = prefix
        return self._prefixes[block_id]

    def callsign(self, block_id: str) -> str:
        """Unique across the plan: block prefix plus a counter of at least 3 digits."""
        prefix = self._prefix(block_id)
        while True:
            n = self._counters.get(block_id, 0) + 1
            self._counters[block_id] = n
            name = f"{prefix}{n:03d}"
            if name not in self._issued:
                self._issued.add(name)
                return name


@dataclass
class BlockOutput:
    flights: list[Flight] = field(default_factory=list)
    hotspots: list[Hotspot] = field(default_factory=list)


_BUILDERS: dict[str, Callable[[BlockBase, Ctx], BlockOutput]] = {}
_VALIDATORS: dict[str, Callable[[ScenarioConfig, BlockBase], None]] = {}


def register(type_name: str, validate: Callable[[ScenarioConfig, BlockBase], None] | None = None) -> Callable:
    """Decorator for `build(cfg_block, ctx) -> BlockOutput`; `validate(cfg, block)` raises ConfigError."""

    def deco(build: Callable[[BlockBase, Ctx], BlockOutput]):
        _BUILDERS[type_name] = build
        if validate is not None:
            _VALIDATORS[type_name] = validate
        return build

    return deco


def wind_of(cfg: ScenarioConfig) -> Wind | None:
    w = cfg.options.wind
    return Wind(**w) if w else None


def compose(cfg: ScenarioConfig) -> Plan:
    import csgen.blocks  # noqa: F401  (registers the block builders)
    from csgen.modifiers import apply_modifiers, validate_modifiers

    a = cfg.airspace
    airspace = Airspace.rectangle(a.center, a.width_nm, a.height_nm, a.fl_min, a.fl_max)
    for block in cfg.blocks:
        if block.type not in _BUILDERS:
            raise ConfigError(f"{block.id}.type: no builder registered for block type {block.type!r}")
        if block.type in _VALIDATORS:
            _VALIDATORS[block.type](cfg, block)
        validate_modifiers(cfg, block)

    wind = wind_of(cfg)
    o = cfg.options
    options = Options(
        resolution=o.resolution, sim_dt_s=o.sim_dt_s, sample_s=o.sample_s,
        start_time=datetime.fromisoformat(o.start_time), wind=wind,
    )
    ctx = Ctx(cfg, airspace, cfg.duration_min * 60.0, np.random.default_rng(cfg.seed), wind)
    flights: list[Flight] = []
    hotspots: list[Hotspot] = []
    for block in cfg.blocks:
        out = apply_modifiers(block, _BUILDERS[block.type](block, ctx), ctx)
        flights += out.flights
        hotspots += out.hotspots
    flights.sort(key=lambda f: (f.t_entry, f.callsign))
    return Plan(cfg.name, cfg.seed, airspace, ctx.duration_s, flights, hotspots, [], options)

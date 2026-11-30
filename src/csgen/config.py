"""Scenario configuration schema, loading and intensity helpers."""

from __future__ import annotations

import functools
from datetime import datetime
from importlib import resources
import re
import warnings
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AfterValidator, BaseModel, ConfigDict, Field, SerializeAsAny, ValidationError, ValidationInfo, field_validator,
    model_validator,
)
from shapely.geometry import Point

from csgen.geo import to_latlon
from csgen.model import Airspace

_BOUNDARY_TOL_DEG = 1e-9


class ConfigError(ValueError):
    """Invalid configuration. Block errors start with '<block id>.<field>: '."""


_TYPECODE = re.compile(r"[A-Z0-9]{2,4}")
_SAFE_ID = re.compile(r"[A-Za-z0-9_.-]{1,40}")
_TYPE_EXAMPLES = ("A320", "B738", "B38M", "B788", "A333")


@functools.lru_cache(maxsize=1)
def known_types() -> frozenset[str]:
    """ICAO type codes the performance model knows: the list minisky builds its OpenAP coefficients from
    (any other type would silently fly as a B744)."""
    from openap import prop

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return frozenset(m.upper() for m in prop.available_aircraft(use_synonym=True))


def _shown(value: object) -> str:
    """A value quoted for an error message, cut short: it may be arbitrary editor input."""
    text = repr(value)
    return text if len(text) <= 24 else text[:21] + "...'"


def check_typecode(value: str) -> str:
    """An aircraft type: 2-4 capitals or digits (it is written into a simulator command) and one the
    performance model knows."""
    examples = ", ".join(_TYPE_EXAMPLES)
    if not _TYPECODE.fullmatch(value):
        raise ValueError(f"an aircraft type is 2 to 4 capital letters or digits (e.g. {examples}), got {_shown(value)}")
    if value not in known_types():
        raise ValueError(f"unknown aircraft type {value!r}: the performance model knows {len(known_types())} types "
                         f"(e.g. {examples})")
    return value


def check_safe_id(value: str) -> str:
    """Names and ids go into file names, callsign prefixes and labels: letters, digits, '_', '.', '-'."""
    if not _SAFE_ID.fullmatch(value):
        raise ValueError(f"must be 1 to 40 letters, digits, '_', '.' or '-', got {_shown(value)}")
    return value


Typecode = Annotated[str, AfterValidator(check_typecode)]
SafeId = Annotated[str, AfterValidator(check_safe_id)]
# Speeds a jet or turboprop can be planned at: outside these the planning estimate and the simulator part ways
# (and a speed of 0 divides by zero).
Mach = Annotated[float, Field(ge=0.2, le=0.95)]
CasKt = Annotated[float, Field(ge=100.0, le=400.0)]
Rate = Annotated[float, Field(ge=0.0)]  # aircraft per hour


class AirspaceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    center: tuple[float, float] = (50.0, 5.0)  # (lat, lon)
    width_nm: float = Field(200.0, gt=0.0, le=3000.0)  # positions are planned on a local flat grid
    height_nm: float = Field(200.0, gt=0.0, le=3000.0)
    fl_min: int = Field(245, ge=0)
    fl_max: int = Field(410, le=600)

    @field_validator("center")
    @classmethod
    def _on_the_globe(cls, v: tuple[float, float]) -> tuple[float, float]:
        if not (-80.0 <= v[0] <= 80.0 and -180.0 <= v[1] <= 180.0):
            raise ValueError(f"(lat, lon) must be within +-80 and +-180 degrees, got {list(v)}")
        return v

    @model_validator(mode="after")
    def _band(self) -> AirspaceConfig:
        if not self.fl_min < self.fl_max:
            raise ValueError(f"fl_max: must be above fl_min ({self.fl_min}), got {self.fl_max}")
        return self


class WindConfig(BaseModel):
    """Constant wind for the whole run, blowing *from* `direction_deg`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    direction_deg: float = 270
    speed_kt: float | None = Field(None, ge=0.0)  # None -> lerp(0, 120, intensity)
    intensity: float = Field(0.5, ge=0.0, le=1.0)
    main: bool = False

    def speed_at(self, intensity: float) -> float:
        return lerp(0.0, 120.0, intensity) if self.speed_kt is None else self.speed_kt


class OptionsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    resolution: bool = False
    sim_dt_s: float = Field(5.0, gt=0.0)
    sample_s: float = Field(5.0, gt=0.0)
    start_time: str = "2026-01-01T00:00:00Z"
    wind: WindConfig | None = None

    @field_validator("start_time")
    @classmethod
    def _iso_time(cls, v: str) -> str:
        try:
            datetime.fromisoformat(v)
        except ValueError:
            raise ValueError(f"must be an ISO 8601 date and time such as 2026-01-01T00:00:00Z, got {_shown(v)}") from None
        return v

    @model_validator(mode="after")
    def _sampling(self) -> OptionsConfig:
        every = round(self.sample_s / self.sim_dt_s)
        if every < 1 or abs(every * self.sim_dt_s - self.sample_s) > 1e-9 * max(1.0, self.sample_s):
            raise ValueError(f"sample_s: must be a positive multiple of sim_dt_s ({self.sim_dt_s:g}), "
                             f"got {self.sample_s:g}")
        return self


class BlockedAreaConfig(BaseModel):
    """A closed region: flights planned through it while it is active are rerouted around it."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: SafeId
    center: tuple[float, float] = (0.0, 0.0)  # local NM
    radius_nm: float | None = Field(None, gt=0.0)  # None -> lerp(10, 40, intensity)
    polygon: list[tuple[float, float]] | None = None  # local NM; overrides center/radius
    fl_min: int | None = None  # None -> airspace band
    fl_max: int | None = None
    t_start_min: float = Field(0, ge=0.0)
    t_end_min: float | None = None  # None -> end of the run
    intensity: float = Field(0.5, ge=0.0, le=1.0)
    main: bool = False
    margin_nm: float = Field(5, ge=0.0)  # detours keep this far from the area
    settle_min: float = Field(20, ge=0.0)  # a mid-run closure is labelled until the flow has settled

    @field_validator("polygon")
    @classmethod
    def _enough_points(cls, v: list[tuple[float, float]] | None) -> list[tuple[float, float]] | None:
        if v is not None and len(v) < 3:
            raise ValueError(f"needs at least 3 points, got {len(v)}")
        return v

    @model_validator(mode="after")
    def _ordered(self) -> BlockedAreaConfig:
        if self.t_end_min is not None and self.t_end_min <= self.t_start_min:
            raise ValueError(f"t_end_min: must be after t_start_min ({self.t_start_min:g}), got {self.t_end_min:g}")
        if self.fl_min is not None and self.fl_max is not None and self.fl_max < self.fl_min:
            raise ValueError(f"fl_max: must be >= fl_min ({self.fl_min}), got {self.fl_max}")
        return self

    def radius_at(self, intensity: float) -> float:
        return lerp(10.0, 40.0, intensity) if self.radius_nm is None else self.radius_nm


def _build_blocked_area(raw: Any) -> BlockedAreaConfig:
    if isinstance(raw, BlockedAreaConfig):
        return raw
    if not isinstance(raw, dict):
        raise ConfigError(f"blocked area must be a mapping, got {type(raw).__name__}")
    area_id = raw.get("id", "<unnamed>")
    try:
        return BlockedAreaConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(_format_errors(exc, prefix=f"{area_id}.")) from exc


class ModifierConfig(BaseModel):
    """Base of the modifier models (registered by `csgen.modifiers`); dispatched on `type`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    type: str
    intensity: float = Field(0.5, ge=0.0, le=1.0)
    main: bool = False


_MODIFIER_REGISTRY: dict[str, type[ModifierConfig]] = {}


def register_modifier(model: type[ModifierConfig]) -> type[ModifierConfig]:
    """Class decorator: register a modifier model under its `type` default."""
    type_name = model.model_fields["type"].default
    if not isinstance(type_name, str):
        raise TypeError(f"{model.__name__} must declare a string default for 'type'")
    _MODIFIER_REGISTRY[type_name] = model
    return model


def _build_modifier(raw: Any, where: str) -> ModifierConfig:
    """A modifier model from a mapping; errors start with `where` ('<block id>.modifiers[<i>]')."""
    if isinstance(raw, ModifierConfig):
        return raw
    import csgen.modifiers  # noqa: F401  (registers the modifier types; lazy to avoid an import cycle)

    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: modifier must be a mapping, got {type(raw).__name__}")
    type_name = raw.get("type")
    model = _MODIFIER_REGISTRY.get(type_name) if isinstance(type_name, str) else None
    if model is None:
        known = ", ".join(sorted(_MODIFIER_REGISTRY)) or "none registered"
        raise ConfigError(f"{where}.type: unknown modifier type {type_name!r} (known: {known})")
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(_format_errors(exc, prefix=f"{where}.")) from exc


class BlockBase(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    type: str
    id: SafeId
    intensity: float = Field(0.5, ge=0.0, le=1.0)
    main: bool = False
    modifiers: list[SerializeAsAny[ModifierConfig]] = []

    @field_validator("modifiers", mode="before")
    @classmethod
    def _dispatch_modifiers(cls, v: Any, info: ValidationInfo) -> Any:
        if not isinstance(v, list):
            return v
        block_id = info.data.get("id", "<unnamed>")
        return [_build_modifier(m, f"{block_id}.modifiers[{i}]") for i, m in enumerate(v)]


_REGISTRY: dict[str, type[BlockBase]] = {}


def register_block(model: type[BlockBase]) -> type[BlockBase]:
    """Class decorator: register a block model under its `type` default."""
    type_name = model.model_fields["type"].default
    if not isinstance(type_name, str):
        raise TypeError(f"{model.__name__} must declare a string default for 'type'")
    _REGISTRY[type_name] = model
    return model


_FIELD_MESSAGE = re.compile(r"[a-z][a-z0-9_]*: ")


def _format_errors(exc: ValidationError, prefix: str = "") -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        msg = err["msg"].removeprefix("Value error, ")
        if loc and _FIELD_MESSAGE.match(msg):  # a model-level check that names its field: 'options' + 'sample_s: ...'
            parts.append(f"{prefix}{loc}.{msg}")
        else:
            parts.append(f"{prefix}{loc}: {msg}" if loc else f"{prefix}{msg}")
    return "; ".join(parts)


def _build_block(raw: Any) -> BlockBase:
    if isinstance(raw, BlockBase):
        return raw
    if not isinstance(raw, dict):
        raise ConfigError(f"block must be a mapping, got {type(raw).__name__}")
    import csgen.blocks  # noqa: F401  (registers the built-in block types; lazy to avoid an import cycle)

    block_id = raw.get("id", "<unnamed>")
    type_name = raw.get("type")
    model = _REGISTRY.get(type_name) if isinstance(type_name, str) else None
    if model is None:
        known = ", ".join(sorted(_REGISTRY)) or "none registered"
        raise ConfigError(f"{block_id}.type: unknown block type {type_name!r} (known: {known})")
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        inner = _inner_config_error(exc)
        if inner is not None:  # a modifier's error already names its block and position
            raise inner from exc
        raise ConfigError(_format_errors(exc, prefix=f"{block_id}.")) from exc


def _inner_config_error(exc: ValidationError) -> ConfigError | None:
    for err in exc.errors():
        inner = err.get("ctx", {}).get("error")
        if isinstance(inner, ConfigError):
            return inner
    return None


def _build_blocks(raw_blocks: Any) -> Any:
    if not isinstance(raw_blocks, list):
        return raw_blocks
    return [_build_block(b) for b in raw_blocks]


class ScenarioConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    name: SafeId
    seed: int = Field(0, ge=0, le=2**32 - 1)
    duration_min: float = Field(120, gt=0.0)
    intensity: float | None = Field(None, ge=0.0, le=1.0)  # preset knob
    airspace: AirspaceConfig
    options: OptionsConfig
    blocks: list[SerializeAsAny[BlockBase]]
    blocked_areas: list[BlockedAreaConfig] = []
    # A matched pair: one run per variant, each with these blocks (then `blocks` must be empty), compared on
    # `match` (the quantity the two are matched in).
    variants: dict[str, list[SerializeAsAny[BlockBase]]] | None = None
    match: Literal["peak_count", "interaction_pairs"] | None = None
    evidence: str | None = None  # statistic a preset's acceptance test checks
    meta: dict | None = None  # written into bundles (versions, warnings); ignored by the generator

    @field_validator("blocks", mode="before")
    @classmethod
    def _dispatch_blocks(cls, v: Any) -> Any:
        return _build_blocks(v)

    @field_validator("blocked_areas", mode="before")
    @classmethod
    def _dispatch_blocked_areas(cls, v: Any) -> Any:
        if not isinstance(v, list):
            return v
        return [_build_blocked_area(a) for a in v]

    @field_validator("variants", mode="before")
    @classmethod
    def _dispatch_variants(cls, v: Any) -> Any:
        if isinstance(v, dict):
            return {k: _build_blocks(blocks) for k, blocks in v.items()}
        return v

    @model_validator(mode="after")
    def _unique_ids(self) -> ScenarioConfig:
        _check_unique(self.blocks, self.blocked_areas, where="")
        return self

    @model_validator(mode="after")
    def _pair(self) -> ScenarioConfig:
        if self.variants is None:
            if self.match is not None:
                raise ValueError("match: only a config with variants is matched")
            return self
        if self.blocks:
            raise ValueError("blocks: must be empty when variants is set (each variant lists its own blocks)")
        if len(self.variants) != 2:
            raise ValueError(f"variants: a matched pair has exactly two variants, got {len(self.variants)}")
        if self.match is None:
            raise ValueError("match: a config with variants must name the matched quantity "
                             "(peak_count or interaction_pairs)")
        for key, blocks in self.variants.items():
            if not _VARIANT_KEY.fullmatch(key):
                raise ValueError(f"variants.{key}: a variant name is letters, digits, '_' or '-' "
                                 "(it names the variant's folder)")
            _check_unique(blocks, self.blocked_areas, where=f"variants.{key}: ")
        return self


_VARIANT_KEY = re.compile(r"[A-Za-z0-9_-]+")


def _check_unique(blocks: list[BlockBase], areas: list[BlockedAreaConfig], where: str) -> None:
    """Block ids are unique, and no blocked area reuses a block's or another area's id."""
    seen: set[str] = set()
    for b in blocks:
        if b.id in seen:
            raise ValueError(f"{where}duplicate block id {b.id!r}")
        seen.add(b.id)
    for a in areas:
        if a.id in seen:
            raise ValueError(f"{a.id}.id: blocked area id {a.id!r} is already used by a block or another area")
        seen.add(a.id)


def variant_config(cfg: ScenarioConfig, key: str) -> ScenarioConfig:
    """The single-run config of one variant of a pair: the pair's settings with that variant's blocks."""
    if cfg.variants is None or key not in cfg.variants:
        raise ConfigError(f"variants: no variant {key!r}")
    return cfg.model_copy(deep=True, update={
        "name": f"{cfg.name}-{key}", "blocks": [b.model_copy(deep=True) for b in cfg.variants[key]],
        "variants": None, "match": None,
    })


def load_config(source: str | Path | dict) -> ScenarioConfig:
    """Load a config from YAML text, a file path, or a dict."""
    if isinstance(source, dict):
        data = source
    else:
        if isinstance(source, str) and ("\n" in source or ":" in source):
            text = source
        else:
            try:
                text = Path(source).read_text()
            except OSError as exc:
                raise ConfigError(f"cannot read config {source!s}: {exc}") from exc
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError("config must be a mapping at the top level")
    try:
        return ScenarioConfig.model_validate(data)
    except ValidationError as exc:
        # ConfigError raised while dispatching blocks is wrapped by pydantic; unwrap it.
        inner = _inner_config_error(exc)
        if inner is not None:
            raise inner from exc
        raise ConfigError(_format_errors(exc)) from exc


def _preset_dir():
    return resources.files("csgen") / "presets"


def load_preset(name: str) -> ScenarioConfig:
    path = _preset_dir() / f"{name}.yaml"
    if not path.is_file():
        raise ConfigError(f"unknown preset {name!r} (available: {', '.join(list_presets())})")
    return load_config(path.read_text(encoding="utf-8"))


def list_presets() -> list[str]:
    return sorted(p.name.removesuffix(".yaml") for p in _preset_dir().iterdir() if p.name.endswith(".yaml"))


def with_overrides(
    cfg: ScenarioConfig,
    *,
    seed: int | None = None,
    intensity: float | None = None,
    duration_min: float | None = None,
    resolution: bool | None = None,
) -> ScenarioConfig:
    """Return a copy of `cfg` with the given fields replaced; `cfg` is not modified. The result is validated
    like a loaded config (ConfigError naming the field)."""
    data = cfg.model_dump(mode="json")
    if seed is not None:
        data["seed"] = seed
    if intensity is not None:
        data["intensity"] = intensity
    if duration_min is not None:
        data["duration_min"] = duration_min
    if resolution is not None:
        data["options"]["resolution"] = resolution
    return load_config(data)


def lerp(lo: float, hi: float, intensity: float) -> float:
    return lo + (hi - lo) * intensity


def effective_intensity(cfg: ScenarioConfig, block: BlockBase | ModifierConfig) -> float:
    """The preset knob drives main blocks and modifiers only; the others keep their own intensity."""
    if cfg.intensity is not None and block.main:
        return cfg.intensity
    return block.intensity


def check_point(cfg: ScenarioConfig, block_id: str, field: str, xy: tuple[float, float]) -> None:
    a = cfg.airspace
    poly = Airspace.rectangle(a.center, a.width_nm, a.height_nm, a.fl_min, a.fl_max).polygon
    lat, lon = to_latlon(a.center, xy[0], xy[1])
    if not poly.buffer(_BOUNDARY_TOL_DEG).covers(Point(lon, lat)):
        raise ConfigError(
            f"{block_id}.{field}: point {list(xy)} is outside the airspace "
            f"({a.width_nm:g} x {a.height_nm:g} NM)"
        )


def check_fl(cfg: ScenarioConfig, block_id: str, field: str, fl: int) -> None:
    a = cfg.airspace
    if not a.fl_min <= fl <= a.fl_max:
        raise ConfigError(f"{block_id}.{field}: FL{fl} is outside the airspace band FL{a.fl_min}-FL{a.fl_max}")

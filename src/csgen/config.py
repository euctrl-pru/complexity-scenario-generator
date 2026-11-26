"""Scenario configuration schema, loading and intensity helpers."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, SerializeAsAny, ValidationError, field_validator, model_validator
from shapely.geometry import Point

from csgen.geo import to_latlon
from csgen.model import Airspace

_BOUNDARY_TOL_DEG = 1e-9


class ConfigError(ValueError):
    """Invalid configuration. Block errors start with '<block id>.<field>: '."""


class AirspaceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    center: tuple[float, float] = (50.0, 5.0)  # (lat, lon)
    width_nm: float = 200.0
    height_nm: float = 200.0
    fl_min: int = 245
    fl_max: int = 410


class OptionsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resolution: bool = False
    sim_dt_s: float = 5.0
    sample_s: float = 5.0
    start_time: str = "2026-01-01T00:00:00Z"
    wind: dict | None = None  # WindConfig arrives in a later task


class BlockBase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str
    id: str
    intensity: float = Field(0.5, ge=0.0, le=1.0)
    main: bool = False
    modifiers: list[dict] = []  # ModifierConfig arrives in a later task


_REGISTRY: dict[str, type[BlockBase]] = {}


def register_block(model: type[BlockBase]) -> type[BlockBase]:
    """Class decorator: register a block model under its `type` default."""
    type_name = model.model_fields["type"].default
    if not isinstance(type_name, str):
        raise TypeError(f"{model.__name__} must declare a string default for 'type'")
    _REGISTRY[type_name] = model
    return model


def _format_errors(exc: ValidationError, prefix: str = "") -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        msg = err["msg"].removeprefix("Value error, ")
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
        raise ConfigError(_format_errors(exc, prefix=f"{block_id}.")) from exc


def _build_blocks(raw_blocks: Any) -> Any:
    if not isinstance(raw_blocks, list):
        return raw_blocks
    return [_build_block(b) for b in raw_blocks]


class ScenarioConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    seed: int = 0
    duration_min: float = 120
    intensity: float | None = Field(None, ge=0.0, le=1.0)  # preset knob
    airspace: AirspaceConfig
    options: OptionsConfig
    blocks: list[SerializeAsAny[BlockBase]]
    blocked_areas: list[dict] = []  # BlockedAreaConfig arrives in a later task
    variants: dict[str, list[SerializeAsAny[BlockBase]]] | None = None
    evidence: str | None = None  # statistic a preset's acceptance test checks
    meta: dict | None = None  # written into bundles (versions, warnings); ignored by the generator

    @field_validator("blocks", mode="before")
    @classmethod
    def _dispatch_blocks(cls, v: Any) -> Any:
        return _build_blocks(v)

    @field_validator("variants", mode="before")
    @classmethod
    def _dispatch_variants(cls, v: Any) -> Any:
        if isinstance(v, dict):
            return {k: _build_blocks(blocks) for k, blocks in v.items()}
        return v

    @model_validator(mode="after")
    def _unique_ids(self) -> ScenarioConfig:
        seen: set[str] = set()
        for b in self.blocks:
            if b.id in seen:
                raise ValueError(f"duplicate block id {b.id!r}")
            seen.add(b.id)
        return self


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
        for err in exc.errors():
            ctx = err.get("ctx", {})
            inner = ctx.get("error")
            if isinstance(inner, ConfigError):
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
    """Return a copy of `cfg` with the given fields replaced; `cfg` is not modified."""
    new = cfg.model_copy(deep=True)
    if seed is not None:
        new.seed = seed
    if intensity is not None:
        if not 0.0 <= intensity <= 1.0:
            raise ConfigError(f"intensity: must be within 0..1, got {intensity}")
        new.intensity = intensity
    if duration_min is not None:
        new.duration_min = duration_min
    if resolution is not None:
        new.options.resolution = resolution
    return new


def lerp(lo: float, hi: float, intensity: float) -> float:
    return lo + (hi - lo) * intensity


def effective_intensity(cfg: ScenarioConfig, block: BlockBase) -> float:
    """The preset knob drives main blocks only; other blocks keep their own intensity."""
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

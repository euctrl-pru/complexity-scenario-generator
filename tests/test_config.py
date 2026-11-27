import pytest

from csgen.config import (
    BlockBase, ConfigError, check_fl, check_point, effective_intensity, lerp, list_presets,
    load_config, load_preset, register_block, variant_config, with_overrides,
)


@register_block
class DummyBlock(BlockBase):
    type: str = "dummy"
    at: tuple[float, float] = (0.0, 0.0)
    fl: int = 300


def base(blocks=()):
    return {"name": "t", "airspace": {}, "options": {}, "blocks": list(blocks)}


def test_defaults():
    cfg = load_config(base())
    assert (cfg.airspace.width_nm, cfg.airspace.fl_min, cfg.airspace.fl_max) == (200, 245, 410)
    assert cfg.options.resolution is False and cfg.duration_min == 120
    assert cfg.options.wind is None and cfg.blocked_areas == [] and cfg.variants is None


def test_blocks_dispatch_on_type():
    cfg = load_config(base([{"type": "dummy", "id": "a", "at": [1, 2]}]))
    assert isinstance(cfg.blocks[0], DummyBlock) and cfg.blocks[0].at == (1, 2)
    assert cfg.model_dump()["blocks"][0]["at"] == (1, 2)


def test_yaml_text_and_path_equivalent(tmp_path):
    text = "name: t\nairspace: {}\noptions: {}\nblocks:\n  - {type: dummy, id: a}\n"
    p = tmp_path / "c.yaml"
    p.write_text(text)
    assert load_config(text) == load_config(p) == load_config(str(p))


def test_unknown_block_type_is_config_error():
    with pytest.raises(ConfigError, match="nope"):
        load_config(base([{"type": "nope", "id": "b"}]))


@pytest.mark.parametrize("type_value", [["crossing"], {"a": 1}, None, 3])
def test_non_string_block_type_is_config_error(type_value):
    with pytest.raises(ConfigError, match=r"^b\.type: "):
        load_config(base([{"type": type_value, "id": "b"}]))


def test_unknown_field_is_config_error():
    with pytest.raises(ConfigError, match=r"^b1\.bogus: "):
        load_config(base([{"type": "dummy", "id": "b1", "bogus": 1}]))


def test_duplicate_block_ids_rejected():
    with pytest.raises(ConfigError, match="'a'"):
        load_config(base([{"type": "dummy", "id": "a"}, {"type": "dummy", "id": "a"}]))


def test_intensity_range_names_block():
    with pytest.raises(ConfigError, match=r"^a\.intensity: "):
        load_config(base([{"type": "dummy", "id": "a", "intensity": 1.5}]))


def pair(variants, **kw):
    return {**base(), "match": "peak_count", "variants": variants, **kw}


def test_variants_use_block_registry():
    cfg = load_config(pair({"v": [{"type": "dummy", "id": "x"}], "w": [{"type": "dummy", "id": "x"}]}))
    assert isinstance(cfg.variants["v"][0], DummyBlock)
    assert cfg.match == "peak_count"


def test_block_ids_unique_within_each_variant():
    with pytest.raises(ConfigError, match=r"variants\.w: duplicate block id 'y'"):
        load_config(pair({"v": [{"type": "dummy", "id": "y"}],
                          "w": [{"type": "dummy", "id": "y"}, {"type": "dummy", "id": "y"}]}))


@pytest.mark.parametrize("raw, field", [
    (pair({"v": [{"type": "dummy", "id": "x"}]}), "variants"),  # one variant is not a pair
    (pair({"v": [], "w": []}, match=None), "match"),  # a pair must name its matched quantity
    ({**base(), "match": "peak_count"}, "match"),  # match without variants
    (pair({"v": [], "w": []}, match="aircraft"), "match"),
    (pair({"v": [], "bad name": []}), "variants"),
])
def test_pair_validation(raw, field):
    with pytest.raises(ConfigError, match=rf"^{field}"):
        load_config(raw)


def test_variant_config_is_a_single_run_config():
    cfg = load_config(pair({"a": [{"type": "dummy", "id": "x", "fl": 310}], "b": [{"type": "dummy", "id": "x"}]},
                           seed=4))
    a = variant_config(cfg, "a")
    assert (a.name, a.seed, a.variants, a.match) == ("t-a", 4, None, None)
    assert [b.fl for b in a.blocks] == [310]
    a.blocks[0].fl = 320
    assert cfg.variants["a"][0].fl == 310  # a copy
    assert load_config(a.model_dump(mode="json")) == a


def test_point_outside_airspace_names_block_and_field():
    cfg = load_config(base())
    with pytest.raises(ConfigError, match=r"^b1\.at: "):
        check_point(cfg, "b1", "at", (150, 0))
    check_point(cfg, "b1", "at", (0, 0))


def test_point_on_boundary_is_inside():
    cfg = load_config(base())
    for xy in [(100, 0), (-100, 0), (0, 100), (100, 100), (-100, -100)]:
        check_point(cfg, "b1", "at", xy)


def test_fl_outside_band_names_block_and_field():
    cfg = load_config(base())
    with pytest.raises(ConfigError, match=r"^b1\.fl: "):
        check_fl(cfg, "b1", "fl", 200)
    check_fl(cfg, "b1", "fl", 245)
    check_fl(cfg, "b1", "fl", 410)


def test_preset_knob_only_drives_main_blocks():
    cfg = load_config({**base([
        {"type": "dummy", "id": "a", "main": True, "intensity": 0.2},
        {"type": "dummy", "id": "b", "intensity": 0.2},
    ]), "intensity": 0.9})
    a, b = cfg.blocks
    assert effective_intensity(cfg, a) == 0.9 and effective_intensity(cfg, b) == 0.2
    assert effective_intensity(with_overrides(cfg, intensity=0.1), a) == 0.1


def test_no_knob_uses_block_intensity():
    cfg = load_config(base([{"type": "dummy", "id": "a", "main": True, "intensity": 0.3}]))
    assert effective_intensity(cfg, cfg.blocks[0]) == 0.3


def test_with_overrides_does_not_mutate():
    cfg = load_config(base([{"type": "dummy", "id": "a"}]))
    new = with_overrides(cfg, seed=7, intensity=0.4, duration_min=30, resolution=True)
    assert (new.seed, new.intensity, new.duration_min, new.options.resolution) == (7, 0.4, 30, True)
    assert (cfg.seed, cfg.intensity, cfg.duration_min, cfg.options.resolution) == (0, None, 120, False)
    assert new.blocks[0] is not cfg.blocks[0]


def test_malformed_yaml_is_config_error():
    with pytest.raises(ConfigError):
        load_config("blocks: [unclosed")


def test_missing_file_is_config_error():
    with pytest.raises(ConfigError):
        load_config("no_such_file.yaml")


def test_lerp():
    assert lerp(10, 20, 0.0) == 10 and lerp(10, 20, 1.0) == 20 and lerp(10, 20, 0.25) == 12.5


def test_presets_listing_and_unknown():
    assert list_presets() == sorted(list_presets())
    with pytest.raises(ConfigError, match="nope"):
        load_preset("nope")

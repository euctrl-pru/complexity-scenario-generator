"""The app's help texts cover everything they are meant to explain."""

from csgen import app_help, app_style
from csgen.app_view import HOTSPOT_TABLE_COLUMNS, block_types
from csgen.config import list_presets, load_preset
from csgen.model import DRIVERS


def test_every_preset_block_modifier_and_driver_is_explained():
    assert set(app_help.PRESETS) == set(list_presets())
    assert set(app_help.DRIVERS) == set(DRIVERS)
    assert set(app_help.HOTSPOT_COLUMNS) == set(HOTSPOT_TABLE_COLUMNS)
    for name in list_presets():
        blocks, modifiers = block_types(load_preset(name))
        assert set(blocks) <= set(app_help.BLOCKS), name
        assert set(modifiers) <= set(app_help.MODIFIERS), name
        assert app_help.preset_line(name) and app_help.PRESETS[name][1] in app_help.intensity_help(name)


def test_block_types_cover_both_variants_of_a_pair():
    blocks, _ = block_types(load_preset("matched_density"))
    assert blocks == ["stream", "disorder"]
    assert block_types(load_preset("wrong_level"))[1] == ["wrong_level"]
    text = app_help.blocks_help(["stream"], ["wrong_level"])
    assert "**stream**" in text and "**wrong_level** (modifier)" in text


def test_the_guide_has_a_tab_per_topic_and_lists_every_preset():
    sections = dict(app_help.guide_sections())
    assert list(sections) == ["Map", "Presets", "Blocks", "Drivers", "Figures"]
    assert all(f"**{name}**" in sections["Presets"] for name in list_presets())
    assert app_help.preset_line("not_a_preset") == "" and app_help.intensity_help("x") == app_help.CONTROLS["intensity"]


def test_tips_are_escaped_title_attributes():
    tiles = app_style.stat_tiles([("LoS", 3), ("Other", 1)], tips={"LoS": 'closer than 5 NM & "1000 ft"'})
    assert 'title="closer than 5 NM &amp; &quot;1000 ft&quot;"' in tiles and 'title="Other"' in tiles
    assert 'title="why"' in app_style.section("Run", "why") and "title=" not in app_style.section("Run")
    bar = app_style.readout("x", [("Seed", "1")], live=True, now="12:00", tips=app_help.READOUT)
    assert bar.count("title=") == 3  # Seed, Now, the state badge
    assert 'title="Head-on' in app_style.legend(["opposite"], tips=app_help.DRIVERS)

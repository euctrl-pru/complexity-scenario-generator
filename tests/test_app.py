from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from csgen import app_view
from csgen import run as run_module
from csgen.config import load_preset

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


@pytest.fixture(autouse=True)
def local_mode(monkeypatch):
    monkeypatch.delenv("CSGEN_HOSTED", raising=False)


def _app(duration_min=15):
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    at.number_input(key="duration_min").set_value(duration_min)
    return at


def test_app_generates_default_preset():
    at = _app()
    at.button(key="generate").click().run()
    assert not at.exception
    assert not at.error
    assert len(at.metric) >= 4
    assert at.slider(key="t_min").max == 15
    # moving the time slider redraws without re-simulating and without errors
    at.slider(key="t_min").set_value(3).run()
    assert not at.exception and len(at.metric) >= 4


def test_cap_message_when_hosted(monkeypatch):
    monkeypatch.setenv("CSGEN_HOSTED", "1")
    monkeypatch.setenv("CSGEN_MAX_SIMULTANEOUS", "2")
    at = _app()
    at.button(key="generate").click().run()
    assert not at.exception
    assert len(at.error) == 1 and "csgen generate" in at.error[0].value
    assert "--seed" in at.error[0].value
    assert len(at.metric) == 0


# Review Focus 4
@pytest.mark.parametrize("text", [
    "blocks: [unclosed",
    "name: x\nairspace: {}\noptions: {}\nblocks:\n  - {type: nope, id: a}",
    "name: x\nairspace: {}\noptions: {}\nblocks:\n  - {type: crossing, id: a, at: [0, 0], fl: high}",
    "name: x\nairspace: {}\noptions: {}\nblocks:\n  - {type: [crossing], id: a}",
])
def test_bad_yaml_in_editor_shows_error_not_traceback(text):
    at = _app()
    at.text_area(key="yaml").set_value(text)
    at.button(key="generate").click().run()
    assert not at.exception
    assert len(at.error) == 1
    assert len(at.metric) == 0


def test_unexpected_error_is_shown_not_raised(monkeypatch):
    def boom(*a, **k):
        raise KeyError("surprise")

    monkeypatch.setattr(run_module, "generate", boom)
    at = _app(duration_min=7)  # a duration no other test uses, so the cache cannot answer
    at.button(key="generate").click().run()
    assert not at.exception
    assert len(at.error) == 1 and "KeyError" in at.error[0].value
    assert len(at.metric) == 0


def test_edited_yaml_is_used_and_controls_still_override():
    at = _app()
    at.number_input(key="seed").set_value(7)
    cfg = load_preset("calm_baseline").model_copy(update={"name": "mine"})
    at.text_area(key="yaml").set_value(app_view.config_yaml(cfg))
    at.button(key="generate").click().run()
    assert not at.exception and not at.error
    run = at.session_state["run"]
    assert (run.config.name, run.config.seed, run.config.duration_min) == ("mine", 7, 15)
    assert {b.id for b in run.config.blocks} == {"south", "north"}


def test_changing_preset_resets_editor_and_controls():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.text_area(key="yaml").set_value("name: scratch")
    at.number_input(key="seed").set_value(9)
    at.selectbox(key="preset").set_value("dense_ordered").run()
    assert not at.exception
    assert at.text_area(key="yaml").value == app_view.config_yaml(load_preset("dense_ordered"))
    assert at.number_input(key="seed").value == load_preset("dense_ordered").seed

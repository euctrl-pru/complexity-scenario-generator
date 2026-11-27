import io
import zipfile
from pathlib import Path

import pytest
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from csgen import app_view, bundle
from csgen import run as run_module
from csgen.config import load_preset

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


@pytest.fixture(autouse=True)
def local_mode(monkeypatch):
    monkeypatch.delenv("CSGEN_HOSTED", raising=False)


def _shown(at, key):
    try:
        at.get_by_key(key)
    except KeyError:
        return False
    return True


def _results_shown(at):
    return all(_shown(at, k) for k in ("stats", "timeline", "legend", "scope"))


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
    assert _results_shown(at)
    assert at.slider(key="t_min").max == 15
    # moving the time slider redraws without re-simulating and without errors
    at.slider(key="t_min").set_value(3).run()
    assert not at.exception and _results_shown(at)


def test_cap_message_when_hosted(monkeypatch):
    monkeypatch.setenv("CSGEN_HOSTED", "1")
    monkeypatch.setenv("CSGEN_MAX_SIMULTANEOUS", "2")
    at = _app()
    at.button(key="generate").click().run()
    assert not at.exception
    assert len(at.error) == 1 and "csgen generate" in at.error[0].value
    assert "--seed" in at.error[0].value
    assert not _shown(at, "stats")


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
    assert not _shown(at, "stats")


def test_unexpected_error_is_shown_not_raised(monkeypatch):
    def boom(*a, **k):
        raise KeyError("surprise")

    monkeypatch.setattr(run_module, "generate", boom)
    at = _app(duration_min=7)  # a duration no other test uses, so the cache cannot answer
    at.button(key="generate").click().run()
    assert not at.exception
    assert len(at.error) == 1 and "KeyError" in at.error[0].value
    assert not _shown(at, "stats")


def test_edited_yaml_is_used_and_controls_still_override():
    at = _app()
    at.number_input(key="seed").set_value(7)
    cfg = load_preset("calm_baseline").model_copy(update={"name": "mine"})
    at.text_area(key="yaml").set_value(app_view.config_yaml(cfg))
    at.button(key="generate").click().run()
    assert not at.exception and not at.error
    run = at.session_state["generated"].run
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


def _record(monkeypatch, method):
    """Record the keyword/positional args of every DeltaGenerator.<method> call, then call through."""
    calls = []
    original = getattr(DeltaGenerator, method)

    def spy(self, *args, **kwargs):
        calls.append((args, kwargs))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DeltaGenerator, method, spy)
    return calls


def test_download_is_named_after_config_and_zipped_only_on_demand(monkeypatch):
    built = []
    real_zip = bundle.zip_bundle
    monkeypatch.setattr(bundle, "zip_bundle", lambda run, *a, **k: built.append(run) or real_zip(run, *a, **k))
    downloads = _record(monkeypatch, "download_button")
    at = _app()
    at.number_input(key="seed").set_value(3)
    at.button(key="generate").click().run()
    assert not at.exception and not at.error
    (args, kwargs), = downloads
    assert kwargs["file_name"] == "crossing_flows-seed3.zip"
    assert callable(kwargs["data"]) and built == []  # nothing zipped until the user clicks
    with zipfile.ZipFile(io.BytesIO(kwargs["data"]())) as z:
        assert len(z.namelist()) == 7 and "labels.geojson" in z.namelist()
    assert len(built) == 1


def test_a_second_session_gets_the_cached_run():
    first = _app(duration_min=6)  # a duration no other test uses
    first.button(key="generate").click().run()
    second = _app(duration_min=6)
    second.button(key="generate").click().run()  # a cache hit in another session (and so another page run)
    assert not second.exception and not second.error and _results_shown(second)
    assert second.session_state["generated"] is first.session_state["generated"]


def test_progress_bar_is_driven_by_the_simulation(monkeypatch):
    updates = _record(monkeypatch, "progress")
    at = _app(duration_min=11)  # a duration no other test uses, so the simulation really runs
    at.button(key="generate").click().run()
    assert not at.exception and not at.error
    values = [args[0] for args, _ in updates]
    assert any(0 < v < 1 for v in values) and max(values) == 1.0
    assert values == sorted(values)


def test_changing_preset_clears_the_shown_run():
    at = _app()
    at.button(key="generate").click().run()
    assert _results_shown(at)
    at.selectbox(key="preset").set_value("calm_baseline").run()
    assert not at.exception
    assert "generated" not in at.session_state and not _shown(at, "stats")


def test_generation_lock_is_released_after_a_failed_generation(monkeypatch):
    monkeypatch.setenv("CSGEN_HOSTED", "1")
    monkeypatch.setenv("CSGEN_MAX_SIMULTANEOUS", "2")
    at = _app(duration_min=9)  # a duration no other test uses: the cap error is raised inside the lock
    at.button(key="generate").click().run()
    assert len(at.error) == 1 and "csgen generate" in at.error[0].value
    monkeypatch.delenv("CSGEN_HOSTED")
    at.button(key="generate").click().run(timeout=60)  # would hang if the lock were still held
    assert not at.exception and not at.error and _results_shown(at)


def test_empty_state_shows_the_airspace_and_a_prompt():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception and not at.error
    assert _shown(at, "scope") and _shown(at, "empty_prompt")
    assert not _shown(at, "stats") and not _shown(at, "timeline")


def test_autorun_query_parameter_generates_on_first_load_only():
    at = AppTest.from_file(APP, default_timeout=120)
    at.query_params["autorun"] = "1"
    at.query_params["preset"] = "calm_baseline"
    at.run()
    assert not at.exception and not at.error
    assert at.selectbox(key="preset").value == "calm_baseline"
    assert _results_shown(at)
    assert at.session_state["generated"].run.config.name == "calm_baseline"
    # a later preset change clears the run and does not trigger another generation
    at.selectbox(key="preset").set_value("dense_ordered").run()
    assert "generated" not in at.session_state


def test_zero_flight_run_shows_no_traffic_state():
    at = _app()
    at.text_area(key="yaml").set_value("name: empty\nairspace: {}\noptions: {}\nblocks: []")
    at.button(key="generate").click().run()
    assert not at.exception and not at.error
    assert _shown(at, "no_traffic") and _shown(at, "stats")


def test_autorun_respects_the_hosted_cap(monkeypatch):
    monkeypatch.setenv("CSGEN_HOSTED", "1")
    monkeypatch.setenv("CSGEN_MAX_SIMULTANEOUS", "2")
    at = AppTest.from_file(APP, default_timeout=120)
    at.query_params["autorun"] = "1"
    at.query_params["preset"] = "dense_ordered"
    at.run()
    assert not at.exception
    assert len(at.error) == 1 and "csgen generate dense_ordered" in at.error[0].value
    assert "generated" not in at.session_state and not _shown(at, "stats")


def test_app_draws_blocked_areas_and_shows_the_wind(monkeypatch):
    decks = _record(monkeypatch, "pydeck_chart")
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox(key="preset").set_value("sudden_closure").run()
    at.number_input(key="duration_min").set_value(30)
    text = app_view.config_yaml(load_preset("sudden_closure")).replace(
        "options:\n  resolution: false",
        "options:\n  wind:\n    direction_deg: 250\n    speed_kt: 30\n  resolution: false")
    at.text_area(key="yaml").set_value(text)
    at.button(key="generate").click().run()
    assert not at.exception and not at.error and _results_shown(at)
    at.slider(key="t_min").set_value(25).run()
    assert not at.exception
    (deck, *_), _ = decks[-1]
    layers = {layer.id: layer for layer in deck.layers}
    tags = [d for layer in deck.layers if layer.type == "TextLayer" for d in _records(layer) if "tag" in d]
    assert any(d["tag"] == "CLOSED" for d in tags)
    hatch = [layer for layer in layers.values() if layer.type == "PathLayer" and _records(layer)
             and "active" in _records(layer)[0]]
    assert hatch and all(d["active"] for d in _records(hatch[0]))
    html = " ".join(str(h.proto) for h in at.get("html"))
    assert "Wind" in html and "250°/30 kt" in html


def _records(layer):
    data = layer.data
    return data.to_dict("records") if hasattr(data, "to_dict") else list(data or [])


# --- matched pairs --------------------------------------------------------------------------------------

def _pair_app(duration_min=15, preset="matched_interactions"):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox(key="preset").set_value(preset).run()
    at.number_input(key="duration_min").set_value(duration_min)
    return at


def _pair_shown(at, keys=("a", "b")):
    return all(_shown(at, k) for k in ("match", "timeline", "legend", "t_min")) and all(
        _shown(at, f"{part}_{k}") for k in keys for part in ("scope", "stats"))


def test_pair_preset_empty_state_shows_both_scopes():
    at = _pair_app()
    assert not at.exception and not at.error
    assert _shown(at, "scope_a") and _shown(at, "scope_b") and _shown(at, "empty_prompt")
    assert not _shown(at, "scope") and not _shown(at, "match")


def test_pair_shows_two_scopes_one_clock_and_the_match(monkeypatch):
    generated = _record(monkeypatch, "pydeck_chart")
    at = _pair_app()
    at.button(key="generate").click().run()
    assert not at.exception and not at.error and _pair_shown(at)
    assert not _shown(at, "scope") and not _shown(at, "stats")
    result = at.session_state["generated"]
    assert set(result.views) == {"a", "b"} and result.match["quantity"] == "interaction_pairs"
    assert [v.run.config.seed for v in result.views.values()] == [result.pair.config.seed] * 2
    html = " ".join(str(h.proto) for h in at.get("html"))
    assert "Rel. diff" in html and "horizontal interaction pairs" in html
    # one time slider drives both scopes, without re-simulating
    generated.clear()
    at.slider(key="t_min").set_value(5).run()
    assert not at.exception and _pair_shown(at) and len(generated) == 2
    assert at.session_state["generated"] is result


def test_pair_runs_are_cached_one_entry_per_variant(monkeypatch):
    calls = []
    real = run_module.generate
    monkeypatch.setattr(run_module, "generate", lambda cfg, **k: calls.append(cfg.name) or real(cfg, **k))
    at = _pair_app(duration_min=13)  # a duration no other test uses, so both variants really run
    at.button(key="generate").click().run()
    assert not at.exception and not at.error
    assert calls == ["matched_interactions-a", "matched_interactions-b"]
    at.button(key="generate").click().run()  # both variants come from the cache
    assert calls == ["matched_interactions-a", "matched_interactions-b"]


def test_pair_cap_message_names_the_variant(monkeypatch):
    monkeypatch.setenv("CSGEN_HOSTED", "1")
    monkeypatch.setenv("CSGEN_MAX_SIMULTANEOUS", "15")
    simulated = []
    monkeypatch.setattr(run_module, "generate", lambda *a, **k: simulated.append(a))
    at = _pair_app(preset="matched_density")
    at.button(key="generate").click().run()
    assert not at.exception
    assert len(at.error) == 1 and at.error[0].value.startswith("Variant a of this pair plans")
    assert "csgen generate matched_density" in at.error[0].value
    assert simulated == [] and "generated" not in at.session_state  # nothing simulated before the check


def test_pair_download_zips_both_variants_on_demand(monkeypatch):
    downloads = _record(monkeypatch, "download_button")
    at = _pair_app()
    at.button(key="generate").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    (args, kwargs), = downloads
    assert kwargs["file_name"] == "matched_interactions-seed0.zip" and callable(kwargs["data"])
    with zipfile.ZipFile(io.BytesIO(kwargs["data"]())) as z:
        names = set(z.namelist())
    assert {"match.json", "config.yaml", "a/labels.geojson", "b/labels.geojson"} <= names and len(names) == 16


def test_autorun_generates_a_pair():
    at = AppTest.from_file(APP, default_timeout=120)
    at.query_params["autorun"] = "1"
    at.query_params["preset"] = "matched_interactions"
    at.run()
    assert not at.exception and not at.error and _pair_shown(at)

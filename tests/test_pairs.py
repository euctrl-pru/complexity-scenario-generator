"""Matched pairs: config, generation, match report, bundle layout, the two pair presets, CLI and app."""

import io
import json
import zipfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from csgen.bundle import write_bundle, zip_bundle
from csgen.cli import main
from csgen.config import ConfigError, load_config, load_preset, variant_config, with_overrides
from csgen.run import Cap, CapExceeded, generate, generate_pair, match_report
from csgen.timing import leg_times

from presets.test_presets_flows import _outside_in_airspace
from presets.test_presets_other import _mean_dispersion
from test_bundle import NAMES_PARQUET

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def crossing(id_="crossing", angle=90, **kw):
    return {"type": "crossing", "id": id_, "at": [0, 0], "angle": angle, "rate_per_h": 10, **kw}


def pair_cfg(duration_min=10, **variants):
    variants = variants or {"a": [crossing()], "b": [crossing(angle=30)]}
    return load_config({"name": "p", "seed": 3, "duration_min": duration_min, "airspace": {}, "options": {},
                        "blocks": [], "match": "interaction_pairs", "variants": variants})


def _time_at_crossing(flight) -> float:
    """Planned time the flight passes the crossing point (the local origin, a point on its route)."""
    lat0, lon0 = load_config({"name": "x", "airspace": {}, "options": {}, "blocks": []}).airspace.center
    i = next(i for i, p in enumerate(flight.route) if abs(p.lat - lat0) < 1e-6 and abs(p.lon - lon0) < 1e-6)
    return float(leg_times(flight)[i])


@lru_cache(maxsize=None)
def small_pair():
    return generate_pair(pair_cfg())


@lru_cache(maxsize=None)
def run_pair(name: str, duration_min: float = 120, seed: int = 1, intensity: float | None = None):
    """A pair preset at its default duration: the match is built for it (a disorder run's peak count grows
    with the duration, a stream's does not)."""
    return generate_pair(with_overrides(load_preset(name), seed=seed, duration_min=duration_min,
                                        intensity=intensity))


# --- config and generation -------------------------------------------------------------------------

def test_variants_with_blocks_is_config_error():
    with pytest.raises(ConfigError, match="^blocks: must be empty when variants is set"):
        load_config({"name": "p", "airspace": {}, "options": {}, "blocks": [crossing()],
                     "match": "peak_count", "variants": {"a": [crossing()], "b": [crossing()]}})


def test_generate_pair_returns_run_per_variant_with_same_seed():
    progress = []
    cfg = pair_cfg()
    pair = generate_pair(cfg, progress=progress.append)
    assert list(pair) == ["a", "b"]
    assert pair.config is cfg
    for key, run in pair.items():
        assert run.config.seed == cfg.seed == 3
        assert run.config.name == f"p-{key}" and run.config.variants is None
        assert [b.angle for b in run.config.blocks] == [b.angle for b in cfg.variants[key]]
        # each variant is exactly the single run of its variant config
        alone = generate(variant_config(cfg, key))
        pd.testing.assert_frame_equal(alone.trajectories, run.trajectories)
    # identical rates and seed: the same reference times at the crossing point, counted from each variant's
    # first meeting (which is later at the shallower angle, where a pair is 6.5 NM apart longer before it)
    t_ref = {k: sorted(_time_at_crossing(f) for f in r.plan.flights) for k, r in pair.items()}
    assert len(t_ref["a"]) > 0
    since_first = {k: [t - v[0] for t in v] for k, v in t_ref.items()}
    assert since_first["a"] == pytest.approx(since_first["b"], abs=1.0)
    assert 0 < t_ref["a"][0] < t_ref["b"][0] < 120
    # progress covers both runs once, in order
    assert progress == sorted(progress) and progress[-1] == 1.0
    assert any(0.4 < p < 0.6 for p in progress)


def test_generate_refuses_a_pair_and_generate_pair_a_single_run():
    with pytest.raises(ConfigError, match="generate_pair"):
        generate(pair_cfg())
    with pytest.raises(ConfigError, match="not a matched pair"):
        generate_pair(variant_config(pair_cfg(), "a"))


def test_cap_applies_to_each_variant_and_names_it():
    cfg = pair_cfg(a=[crossing(rate_per_h=4)], b=[crossing(rate_per_h=30)])
    with pytest.raises(CapExceeded, match="^Variant b of this pair plans") as exc:
        generate_pair(cfg, cap=Cap(max_simultaneous=4))
    assert exc.value.variant == "b"
    with pytest.raises(CapExceeded, match="^Variant a"):
        generate_pair(cfg, cap=Cap(max_duration_h=0.1))  # the pair's duration: the first variant already fails


def test_match_report_relative_difference():
    def fake(n_pairs):
        rows = [{"callsign_a": f"A{i}", "callsign_b": f"B{i}", "horizontal": True} for i in range(n_pairs)]
        rows += [{"callsign_a": "A0", "callsign_b": "B0", "horizontal": True},  # the same pair again
                 {"callsign_a": "X", "callsign_b": "Y", "horizontal": False}]  # not horizontal
        return SimpleNamespace(interactions=pd.DataFrame(rows))

    assert match_report({"a": fake(4), "b": fake(3)}, "interaction_pairs") == {
        "quantity": "interaction_pairs", "values": {"a": 4, "b": 3}, "relative_difference": 0.25}
    empty = SimpleNamespace(interactions=pd.DataFrame(columns=["callsign_a", "callsign_b", "horizontal"],
                                                      dtype=bool))
    assert match_report({"a": empty, "b": empty}, "interaction_pairs")["relative_difference"] == 0.0
    with pytest.raises(ValueError, match="unknown matched quantity"):
        match_report({"a": empty}, "nope")


def test_pair_bundle_layout(tmp_path):
    pair = small_pair()
    out = write_bundle(pair, tmp_path / "pair")
    assert {p.name for p in out.iterdir()} == {"a", "b", "match.json", "config.yaml"}
    for key in ("a", "b"):
        assert {p.name for p in (out / key).iterdir()} == NAMES_PARQUET
        sub = load_config(out / key / "config.yaml")  # a normal single-run config...
        assert sub.variants is None and sub.blocks
        again = generate(sub)  # ...that regenerates its variant exactly
        pd.testing.assert_frame_equal(again.trajectories, pair[key].trajectories)
    report = json.loads((out / "match.json").read_text())
    assert set(report) == {"quantity", "values", "relative_difference"}
    assert report == match_report(pair, "interaction_pairs")
    top = load_config(out / "config.yaml")
    assert top.match == "interaction_pairs" and set(top.variants) == {"a", "b"} and top.blocks == []
    assert yaml.safe_load((out / "config.yaml").read_text())["meta"]["versions"]["minisky"] == "0.0.2"
    again = generate_pair(top)
    for key in ("a", "b"):
        pd.testing.assert_frame_equal(again[key].trajectories, pair[key].trajectories)
    with zipfile.ZipFile(io.BytesIO(zip_bundle(pair))) as z:
        names = set(z.namelist())
    assert names == {f"{k}/{n}" for k in ("a", "b") for n in NAMES_PARQUET} | {"match.json", "config.yaml"}


# --- pair presets ------------------------------------------------------------------------------------

PAIRS = {"matched_density": "peak_count", "matched_interactions": "interaction_pairs"}


@pytest.mark.parametrize("name", PAIRS)
def test_pair_preset_declares_its_match_and_main_blocks(name):
    cfg = load_preset(name)
    assert cfg.match == PAIRS[name] and cfg.blocks == [] and set(cfg.variants) == {"a", "b"}
    assert cfg.intensity is not None
    assert all(any(b.main for b in blocks) for blocks in cfg.variants.values())


@pytest.mark.parametrize("name", PAIRS)
def test_pair_preset_runs_clean(name):
    for key, run in run_pair(name).items():
        assert run.plan.hotspots, key
        assert run.warnings == [], key
        out = _outside_in_airspace(run)
        assert out["los"].sum() == 0, (key, out[out["los"]].head(10).to_string())


def test_matched_density_within_tolerance():
    pair = run_pair("matched_density")
    report = match_report(pair, "peak_count")
    print(f"\nmatched_density: {report}")
    assert min(report["values"].values()) > 30
    assert report["relative_difference"] < 0.15
    # same density, different structure
    assert _mean_dispersion(pair["b"]) > _mean_dispersion(pair["a"]) + 0.4


def test_matched_interactions_report_present():
    pair = run_pair("matched_interactions")
    report = match_report(pair, "interaction_pairs")
    print(f"\nmatched_interactions: {report}")
    assert report["values"]["a"] > 0 and report["values"]["b"] > 0
    assert report["relative_difference"] < 0.5
    angles = {k: run.config.blocks[0].angle for k, run in pair.items()}
    assert angles == {"a": 90, "b": 30}


# --- CLI and app -------------------------------------------------------------------------------------

def test_cli_and_app_handle_pair(tmp_path, capsys, monkeypatch):
    out = tmp_path / "pair"
    assert main(["generate", "matched_interactions", "--duration-min", "15", "--intensity", "0.9",
                 "--out", str(out)]) == 0
    assert (out / "a" / "scenario.scn").exists() and (out / "b" / "scenario.scn").exists()
    assert (out / "match.json").exists() and (out / "config.yaml").exists()
    text = capsys.readouterr().out
    assert "match: interaction_pairs" in text and "a: aircraft" in text and "b: aircraft" in text
    for key in ("a", "b"):  # --intensity reaches the main blocks of every variant
        assert yaml.safe_load((out / key / "config.yaml").read_text())["intensity"] == 0.9

    monkeypatch.delenv("CSGEN_HOSTED", raising=False)
    decks = []
    original = DeltaGenerator.pydeck_chart
    monkeypatch.setattr(DeltaGenerator, "pydeck_chart",
                        lambda self, *a, **k: decks.append(a) or original(self, *a, **k))
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.selectbox(key="preset").set_value("matched_interactions").run()
    at.number_input(key="duration_min").set_value(15)
    decks.clear()
    at.button(key="generate").click().run()
    assert not at.exception and not at.error
    assert len(decks) == 2  # one scope per variant

"""Invalid input is a ConfigError naming the field, never a raw exception (final review I4)."""

import math
import re

import pytest
import yaml

from csgen import cli
from csgen.cli import main
from csgen.compose import compose
from csgen.config import ConfigError, load_config, load_preset, with_overrides


def _stream(**kw):
    return {"type": "stream", "id": "s", "through": [0, 0], "track": 90, "fl": 350, **kw}


def _cfg(blocks=None, **top):
    return {"name": "t", "airspace": {}, "options": {}, "blocks": [_stream()] if blocks is None else blocks, **top}


def _block(type_, **kw):
    base = {
        "stream": _stream(),
        "crossing": {"type": "crossing", "id": "s", "at": [0, 0]},
        "merge": {"type": "merge", "id": "s", "at": [0, 0], "out_track": 90, "in_tracks": [60, 120]},
        "opposite": {"type": "opposite", "id": "s", "through": [0, 0], "track": 90},
        "overtake": {"type": "overtake", "id": "s", "through": [0, 0], "track": 90},
        "vertical": {"type": "vertical", "id": "s", "at": [0, 0], "cruise_track": 90, "mover_track": 0,
                     "from_fl": 290, "to_fl": 390},
        "disorder": {"type": "disorder", "id": "s"},
        "hold": {"type": "hold", "id": "s", "at": [0, 0]},
        "event": {"type": "event", "id": "s", "at": [0, 40], "track": 180, "t_min": 5},
    }[type_]
    return {**base, **kw}


NAN, INF = float("nan"), float("inf")

# (config, the field the error must name): each used to raise a raw exception or be accepted silently
CASES = {
    "sim_dt_s 0 (ZeroDivisionError)": (_cfg(options={"sim_dt_s": 0}), "options.sim_dt_s"),
    "sim_dt_s negative": (_cfg(options={"sim_dt_s": -5}), "options.sim_dt_s"),
    "sample_s not a multiple (ValueError after compose)": (_cfg(options={"sample_s": 1}), "options.sample_s"),
    "sample_s 7.5 for step 5": (_cfg(options={"sample_s": 7.5}), "options.sample_s"),
    "sample_s 0": (_cfg(options={"sample_s": 0}), "options.sample_s"),
    "start_time not a time (ValueError)": (_cfg(options={"start_time": "abc"}), "options.start_time"),
    "mach 0 (ZeroDivisionError)": (_cfg([_stream(mach=0)]), "s.mach"),
    "mach -1 (accepted)": (_cfg([_stream(mach=-1)]), "s.mach"),
    "mach 2": (_cfg([_stream(mach=2)]), "s.mach"),
    "cas 50": (_cfg([_stream(cas_kt=50)]), "s.cas_kt"),
    "cas 900": (_cfg([_stream(cas_kt=900)]), "s.cas_kt"),
    "track nan (GEOSException)": (_cfg([_stream(track=NAN)]), "s.track"),
    "track inf": (_cfg([_stream(track=INF)]), "s.track"),
    "through nan": (_cfg([_stream(through=[NAN, 0])]), "s.through"),
    "rate inf": (_cfg([_stream(rate_per_h=INF)]), "s.rate_per_h"),
    "rate negative (accepted, no flights)": (_cfg([_stream(rate_per_h=-5)]), "s.rate_per_h"),
    "burst 0": (_cfg([_stream(spacing="bunched", burst=0)]), "s.burst"),
    "airspace width 0 (IndexError)": (_cfg(airspace={"width_nm": 0}), "airspace.width_nm"),
    "airspace height negative": (_cfg(airspace={"height_nm": -10}), "airspace.height_nm"),
    "airspace width nan": (_cfg(airspace={"width_nm": NAN}), "airspace.width_nm"),
    "airspace fl_min above fl_max (accepted)": (_cfg(airspace={"fl_min": 400, "fl_max": 300}), "airspace.fl_max"),
    "airspace fl_min equal to fl_max": (_cfg(airspace={"fl_min": 350, "fl_max": 350}), "airspace.fl_max"),
    "airspace centre off the globe": (_cfg(airspace={"center": [95, 5]}), "airspace.center"),
    "airspace wider than a flat grid allows": (_cfg(airspace={"width_nm": 1e9}), "airspace.width_nm"),
    "hold with a billion laps": (_cfg([_block("hold", laps=10**9)]), "s.laps"),
    "duration negative (accepted)": (_cfg(duration_min=-5), "duration_min"),
    "duration 0": (_cfg(duration_min=0), "duration_min"),
    "duration inf": (_cfg(duration_min=INF), "duration_min"),
    "duration nan": (_cfg(duration_min=NAN), "duration_min"),
    "intensity nan": (_cfg(intensity=NAN), "intensity"),
    "seed negative": (_cfg(seed=-1), "seed"),
    "wind direction nan": (_cfg(options={"wind": {"direction_deg": NAN}}), "options.wind.direction_deg"),
    "wind speed inf": (_cfg(options={"wind": {"speed_kt": INF}}), "options.wind.speed_kt"),
    "crossing mach 0": (_cfg([_block("crossing", mach=0)]), "s.mach"),
    "crossing angle nan": (_cfg([_block("crossing", angle=NAN)]), "s.angle"),
    "merge mach 0": (_cfg([_block("merge", mach=0)]), "s.mach"),
    "merge in_track nan": (_cfg([_block("merge", in_tracks=[60, NAN])]), "s.in_tracks"),
    "opposite mach 0": (_cfg([_block("opposite", mach=0)]), "s.mach"),
    "overtake slow_mach 0": (_cfg([_block("overtake", slow_mach=0)]), "s.slow_mach"),
    "overtake fast_mach 1.5": (_cfg([_block("overtake", fast_mach=1.5)]), "s.fast_mach"),
    "vertical mach 0": (_cfg([_block("vertical", mach=0)]), "s.mach"),
    "disorder mach 0": (_cfg([_block("disorder", mach=0)]), "s.mach"),
    "hold cas 0": (_cfg([_block("hold", cas_kt=0)]), "s.cas_kt"),
    "event mach 0": (_cfg([_block("event", mach=0)]), "s.mach"),
    "blocked area centre nan": (_cfg(blocked_areas=[{"id": "a", "center": [NAN, 0]}]), "a.center"),
}

# valid as a document, refused when composed (the check needs the airspace)
COMPOSE_CASES = {
    "stream on the boundary with a tangent track (IndexError)":
        (_cfg([_stream(through=[100, 100], track=135)]), "s.through"),
    "stream on the boundary flying along it": (_cfg([_stream(through=[100, 0], track=0)]), "s.through"),
    "crossing arm tangent at a corner": (_cfg([_block("crossing", at=[-100, 100], track=45, angle=30)]), "s.at"),
    "opposite on a corner": (_cfg([_block("opposite", through=[100, -100], track=45)]), "s.through"),
    "hold near the edge (accepted, label partly outside)": (_cfg([_block("hold", at=[98, 0])]), "s.at"),
    "hold 10 NM from the edge": (_cfg([_block("hold", at=[0, -90])]), "s.at"),
    "overtake fast not above slow": (_cfg([_block("overtake", slow_mach=0.8, fast_mach=0.8)]), "s.fast_mach"),
    "hold passing stream of absurd size": (
        _cfg([_block("hold", passing_track=0, passing_fl=290, passing_rate_per_h=1e9)]), "s.passing_rate_per_h"),
    "vertical cruise stream of absurd size": (_cfg([_block("vertical", cruise_rate_per_h=1e9)]),
                                              "s.cruise_rate_per_h"),
}


def _names(field: str) -> str:
    """Regex of an error that starts with the field (or one item of it: 'through.0')."""
    return "^" + re.escape(field) + r"(\.\d+)?: "


@pytest.mark.parametrize("case", CASES)
def test_invalid_config_is_a_config_error_naming_the_field(case):
    data, field = CASES[case]
    with pytest.raises(ConfigError, match=_names(field)) as exc:
        load_config(data)
    assert "\n" not in str(exc.value)


@pytest.mark.parametrize("case", COMPOSE_CASES)
def test_invalid_geometry_is_a_config_error_naming_the_field(case):
    data, field = COMPOSE_CASES[case]
    with pytest.raises(ConfigError, match=_names(field)):
        compose(load_config(data))


@pytest.mark.parametrize("case", [*CASES, *COMPOSE_CASES])
def test_cli_reports_an_invalid_config_in_one_line(case, tmp_path, capsys):
    data, field = {**CASES, **COMPOSE_CASES}[case]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data))  # YAML writes .nan and .inf, as a user would
    assert main(["generate", str(path), "--out", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert re.match("error: " + _names(field)[1:], err) and err.count("\n") == 1 and "Traceback" not in err
    assert not (tmp_path / "out").exists()


def test_valid_edge_values_are_accepted():
    cfg = load_config(_cfg([_stream(mach=0.2), _stream(id="b", mach=0.95, cas_kt=400, rate_per_h=0)],
                           options={"sim_dt_s": 2.5, "sample_s": 10, "start_time": "2030-06-01T12:00:00+02:00"},
                           airspace={"fl_min": 300, "fl_max": 301}, duration_min=0.5))
    assert cfg.options.sample_s == 10 and cfg.duration_min == 0.5
    assert compose(load_config(_cfg([_block("hold", at=[86, 0])]))).hotspots  # 13.9 NM disc, 14 NM from the edge
    assert compose(load_config(_cfg([_stream(through=[100, 0], track=90)]))).flights  # on the boundary, crossing


# --- with_overrides ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs, field", [
    ({"duration_min": -5}, "duration_min"), ({"duration_min": 0}, "duration_min"),
    ({"duration_min": INF}, "duration_min"), ({"duration_min": NAN}, "duration_min"),
    ({"intensity": 1.5}, "intensity"), ({"intensity": -0.1}, "intensity"), ({"intensity": NAN}, "intensity"),
    ({"seed": -1}, "seed"),
])
def test_with_overrides_validates_like_a_loaded_config(kwargs, field):
    with pytest.raises(ConfigError, match=f"^{field}: "):
        with_overrides(load_preset("crossing_flows"), **kwargs)


def test_with_overrides_returns_an_equal_validated_copy():
    cfg = load_preset("composite")
    same = with_overrides(cfg)
    assert same == cfg and same is not cfg and same.blocks[0] is not cfg.blocks[0]
    assert [type(b) for b in same.blocks] == [type(b) for b in cfg.blocks]
    pair = with_overrides(load_preset("matched_density"), duration_min=30, resolution=True)
    assert pair.duration_min == 30 and pair.options.resolution and set(pair.variants) == {"a", "b"}


# --- command line -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("args, field", [
    (["--duration-min", "inf"], "duration-min"), (["--duration-min", "nan"], "duration-min"),
    (["--duration-min=-inf"], "duration-min"), (["--duration-min", "0"], "duration-min"),
    (["--intensity", "nan"], "intensity"), (["--intensity", "inf"], "intensity"), (["--seed", "-4"], "seed"),
])
def test_cli_rejects_non_finite_and_out_of_range_numbers(args, field, tmp_path, capsys):
    assert main(["generate", "crossing_flows", *args, "--out", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"error: {field}: ") and err.count("\n") == 1
    assert not (tmp_path / "out").exists()


def _boom(*a, **k):
    raise KeyError("something\nunexpected")


def test_cli_reports_an_unexpected_error_in_one_line(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "generate", _boom)
    assert main(["generate", "crossing_flows", "--out", str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert err == "internal error: KeyError: 'something\\nunexpected'\n"


def test_cli_debug_flag_shows_the_traceback(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "generate", _boom)
    assert main(["generate", "crossing_flows", "--debug", "--out", str(tmp_path / "out")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("Traceback (most recent call last)") and "_boom" in err
    assert err.rstrip().splitlines()[-1].startswith("internal error: KeyError: ")


def test_sampling_check_accepts_float_multiples():
    for dt, sample in ((0.1, 0.3), (0.5, 30), (2, 30), (5, 5)):
        assert load_config(_cfg(options={"sim_dt_s": dt, "sample_s": sample})).options.sample_s == sample
    assert math.isclose(load_config(_cfg(options={"sim_dt_s": 0.1, "sample_s": 0.3})).options.sim_dt_s, 0.1)

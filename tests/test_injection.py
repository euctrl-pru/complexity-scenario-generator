"""No config value can put a command of its own into the simulator (final review C1)."""

from pathlib import Path

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from csgen import run as run_module
from csgen import sim
from csgen.cli import main
from csgen.config import ConfigError, known_types, list_presets, load_config, load_preset
from csgen.model import Airspace, Flight, Options, Plan, RoutePoint
from csgen.modifiers import TYPE_SPEED
from csgen.blocks.event import ACHIEVED_DESCENT_FPM
from csgen.scenario import ALLOWED_VERBS, check_command, to_commands, to_scn

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")

# The reviewer's payload: a typecode that ends the CRE line and adds scenario lines of its own.
PAYLOAD = "A320 50 5 90 FL350 M0.78\n00:00:00.00>IC /etc/hosts\n00:00:00.00>CRE ZZZ B744"

BLOCKS_WITH_TYPECODE = {
    "stream": dict(through=[0, 0], track=90, fl=350),
    "crossing": dict(at=[0, 0]),
    "merge": dict(at=[0, 0], out_track=90, in_tracks=[60, 120]),
    "opposite": dict(through=[0, 0], track=90),
    "overtake": dict(through=[0, 0], track=90),
    "vertical": dict(at=[0, 0], cruise_track=90, mover_track=0, from_fl=290, to_fl=390),
    "disorder": dict(),
    "hold": dict(at=[0, 0]),
    "event": dict(at=[0, 0], track=90, t_min=5),
}


def _cfg(block: dict, **top) -> dict:
    return {"name": "t", "airspace": {}, "options": {}, "blocks": [block], **top}


@pytest.fixture
def no_simulator(monkeypatch):
    """Fail the test if anything is handed to minisky."""
    def never(*a, **k):
        raise AssertionError("the simulator was reached")

    monkeypatch.setattr(sim, "run_scn", never)
    monkeypatch.setattr(sim, "simulate", never)


@pytest.mark.parametrize("block_type", sorted(BLOCKS_WITH_TYPECODE))
def test_injection_payload_as_typecode_is_a_config_error(block_type, no_simulator):
    block = dict(type=block_type, id="b", typecode=PAYLOAD, **BLOCKS_WITH_TYPECODE[block_type])
    with pytest.raises(ConfigError, match=r"^b\.typecode: ") as exc:
        load_config(_cfg(block))
    assert "\n" not in str(exc.value) and "/etc/hosts" not in str(exc.value)  # the payload is not echoed whole
    with pytest.raises(ConfigError, match=r"^b\.typecode: "):
        load_config(yaml.safe_dump(_cfg(block)))  # the same through YAML text, as the app's editor sends it


@pytest.mark.parametrize("typecode", ["ZZZZ", "a320", "A3", "A320X", "", "A320 B744", "B74;"])
def test_unknown_or_malformed_type_is_a_config_error_with_examples(typecode):
    block = dict(type="stream", id="s1", typecode=typecode, through=[0, 0], track=90, fl=350)
    with pytest.raises(ConfigError, match=r"^s1\.typecode: .*A320, B738"):
        load_config(_cfg(block))


def test_every_type_csgen_uses_is_known_to_the_performance_model():
    assert set(TYPE_SPEED) <= known_types() and set(ACHIEVED_DESCENT_FPM) <= known_types()
    assert {"A320", "B738", "B38M", "B788", "A333", "AT76", "B77W"} <= known_types()
    assert all(len(t) <= 4 and t.isalnum() and t.isupper() for t in known_types())


def test_fleet_mix_types_are_validated():
    block = dict(type="stream", id="s1", through=[0, 0], track=90, fl=350,
                 modifiers=[{"type": "fleet_mix", "types": {PAYLOAD: 1.0}}])
    with pytest.raises(ConfigError, match=r"^s1\.modifiers\[0\]\.types: "):
        load_config(_cfg(block))


@pytest.mark.parametrize("bad", ["a b", "x\ny", "a>b", "a;b", "", "x" * 41, "é", "a/b"])
def test_ids_and_names_are_restricted_to_a_safe_pattern(bad):
    stream = dict(type="stream", through=[0, 0], track=90, fl=350)
    with pytest.raises(ConfigError, match="letters, digits"):
        load_config(_cfg(dict(stream, id=bad)))
    with pytest.raises(ConfigError, match="letters, digits"):
        load_config(_cfg(dict(stream, id="s"), blocked_areas=[{"id": bad}]))
    with pytest.raises(ConfigError, match="name: .*letters, digits"):
        load_config(_cfg(dict(stream, id="s"), name=bad))


def test_safe_ids_are_accepted_and_every_preset_conforms():
    stream = dict(type="stream", id="Lane_1.a-b", through=[0, 0], track=90, fl=350)
    assert load_config(_cfg(stream, name="my-scenario_2.1")).blocks[0].id == "Lane_1.a-b"
    for name in list_presets():
        load_preset(name)


def _plan(flights):
    airspace = Airspace.rectangle((50.0, 5.0), 100, 100, 200, 400)
    return Plan("t", 0, airspace, 3600.0, flights, [], [], Options())


def _flight(callsign="STR001", typecode="A320"):
    route = [RoutePoint(50.0, 4.0, fl=350, mach=0.78), RoutePoint(50.0, 5.0), RoutePoint(50.0, 6.0)]
    return Flight(callsign, typecode, 0.0, route, "s")


@pytest.mark.parametrize("typecode", [PAYLOAD, "A320\n00:00:00.00>QUIT", "A320;QUIT", "A320 X", "a320", "A320>"])
def test_scenario_refuses_an_unsafe_typecode(typecode):
    with pytest.raises(ValueError, match="aircraft type"):
        to_scn(_plan([_flight(typecode=typecode)]))


@pytest.mark.parametrize("callsign", ["AB 1", "ab001", "A", "ABCDEFGHI", "AB\nQUIT", "AB;DEL", "AB>1"])
def test_scenario_refuses_an_unsafe_callsign(callsign):
    with pytest.raises(ValueError, match="callsign"):
        to_scn(_plan([_flight(callsign=callsign)]))


@pytest.mark.parametrize("command", ["IC file.scn", "QUIT", "MCRE 400", "DTMULT 50", "", "cre AB1 A320"])
def test_only_the_verbs_csgen_writes_are_allowed(command):
    with pytest.raises(ValueError, match="not one csgen writes"):
        check_command(command)


@pytest.mark.parametrize("command", ["DEL AB1\nQUIT", "DEL AB1\rQUIT", "DEL AB1;QUIT", "DEL AB1 00:00:01.00>QUIT"])
def test_a_command_cannot_carry_a_second_one(command):
    with pytest.raises(ValueError, match="unsafe scenario command"):
        check_command(command)


def test_scenario_refuses_a_non_finite_position():
    f = _flight()
    f.route[2].lat = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        to_scn(_plan([f]))


@pytest.mark.parametrize("name", ["composite", "holding_stack", "non_nominal_event", "wind", "performance_mix"])
def test_every_command_of_a_preset_uses_an_allowed_verb(name):
    from csgen.compose import compose
    from csgen.config import variant_config

    cfg = load_preset(name)
    cfg = cfg if cfg.variants is None else variant_config(cfg, next(iter(cfg.variants)))
    verbs = {c.split()[0] for _, c in to_commands(compose(cfg))}
    assert verbs <= ALLOWED_VERBS and "CRE" in verbs


def test_cli_rejects_the_injection_without_reaching_the_simulator(tmp_path, capsys, no_simulator):
    block = dict(type="stream", id="s1", typecode=PAYLOAD, through=[0, 0], track=90, fl=350)
    path = tmp_path / "evil.yaml"
    path.write_text(yaml.safe_dump(_cfg(block)))
    assert main(["generate", str(path), "--out", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert "s1.typecode" in err and "/etc/hosts" not in err and not (tmp_path / "out").exists()


def test_app_shows_one_error_box_for_the_injection_and_does_not_simulate(monkeypatch, no_simulator):
    monkeypatch.delenv("CSGEN_HOSTED", raising=False)
    simulated = []
    monkeypatch.setattr(run_module, "simulate_plan", lambda *a, **k: simulated.append(a))
    block = dict(type="stream", id="s1", typecode=PAYLOAD, through=[0, 0], track=90, fl=350)
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.text_area(key="yaml").set_value(yaml.safe_dump(_cfg(block)))
    at.button(key="generate").click().run()
    assert not at.exception
    assert len(at.error) == 1 and "s1.typecode" in at.error[0].value and "/etc/hosts" not in at.error[0].value
    assert simulated == []

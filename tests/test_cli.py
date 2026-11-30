import pandas as pd
import yaml

from csgen.cli import main


def test_list_prints_presets(capsys):
    assert main(["list"]) == 0
    assert "crossing_flows" in capsys.readouterr().out


def test_generate_writes_bundle(tmp_path, capsys):
    out = tmp_path / "r"
    assert main(["generate", "crossing_flows", "--duration-min", "15", "--out", str(out)]) == 0
    assert (out / "scenario.scn").exists()
    text = capsys.readouterr().out
    assert str(out) in text and "aircraft: 8\n" in text
    pairs = int(text.split("interacting pairs: ")[1].split()[0])  # distinct pairs, not pair-samples
    inter = pd.read_parquet(out / "interactions.parquet")
    assert pairs == len(inter[["callsign_a", "callsign_b"]].drop_duplicates()) < len(inter)
    assert "note:" not in text and "warning:" not in text


def test_overrides_reach_config(tmp_path):
    out = tmp_path / "r"
    code = main(["generate", "crossing_flows", "--duration-min", "5", "--seed", "7", "--intensity", "0.9",
                 "--format", "csv", "--out", str(out)])
    assert code == 0
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    assert cfg["seed"] == 7 and cfg["intensity"] == 0.9
    assert (out / "trajectories.csv").exists()


def test_bad_preset_exit_code_2(capsys):
    assert main(["generate", "nope"]) == 2
    assert "nope" in capsys.readouterr().err


def test_invalid_intensity_and_duration_exit_code_2(capsys):
    assert main(["generate", "crossing_flows", "--intensity", "1.5"]) == 2
    assert "intensity" in capsys.readouterr().err
    assert main(["generate", "crossing_flows", "--duration-min", "0"]) == 2
    assert "duration" in capsys.readouterr().err


def test_simulator_failure_exit_code_2_with_one_line(monkeypatch, tmp_path, capsys):
    from csgen import cli
    from csgen.sim import SimError

    def failing(cfg, **kwargs):
        raise SimError("", "ValueError: data must be finite (while stepping at T+5 s)", simt=5.0)

    monkeypatch.setattr(cli, "generate", failing)
    assert main(["generate", "crossing_flows", "--out", str(tmp_path / "r")]) == 2
    err = capsys.readouterr().err
    assert err == "error: minisky failed: ValueError: data must be finite (while stepping at T+5 s)\n"


STACKED = """
name: stacked
duration_min: 15
airspace: {}
options: {}
blocks:
  - {type: stream, id: one, through: [0, 0], track: 90, fl: 350, rate_per_h: 12}
  - {type: stream, id: two, through: [0, 0], track: 90, fl: 350, rate_per_h: 12}
"""


def test_notes_and_creation_loss_warning_are_printed(tmp_path, capsys):
    cfg = tmp_path / "stacked.yaml"
    cfg.write_text(STACKED)
    assert main(["generate", str(cfg), "--out", str(tmp_path / "r")]) == 0
    text = capsys.readouterr().out
    assert "note: 3 flight(s) not created" in text
    assert "warning: two: 3 of its 3 flights were not created" in text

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
    assert str(out) in text and "aircraft" in text and "interactions" in text
    assert "note: 1 flight(s) not created" in text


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

import csv
import json
import subprocess
import sys

import pytest

from blindspot.cli import main


def test_cli_init_discover_validate_recommend_and_report(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def command(*args):
        assert main([*args, "--json"]) == 0
        return json.loads(capsys.readouterr().out)

    assert command("init")["config"].endswith("config.yaml")
    assert command("audit", "--config", "config.yaml", "--stage", "prepared")["stage"] == "prepared"
    assert command("discover", "--run-id", "demo")["stage"] == "discovered"
    info = command("validate", "--run-id", "demo")
    assert info["summary"]["confirmation"] == 800
    assert info["summary"]["confirmed"] >= 1
    assert command("runs")[0]["stage"] == "validated"
    assert (
        command("recommend", "--run-id", "demo", "--budget", "19", "--output", "q.csv")["selected"]
        == 19
    )
    with open("q.csv") as f:
        assert len(list(csv.DictReader(f))) == 19
    report = command("report", "--run-id", "demo", "--output", "summary.html")
    assert "summary.html" in report["report"]
    assert "Blindspot" in (tmp_path / "summary.html").read_text()
    assert main(["init"]) != 0
    assert main(["recommend", "--budget", "9999", "--run-id", "demo"]) != 0
    assert main(["report", "--run-id", "nope"]) != 0
    assert main(["report", "--run-id", "../../escape"]) != 0
    assert not (tmp_path.parent / "escape").exists()


def test_module_entrypoint_and_unknown_command(tmp_path):
    ok = subprocess.run(
        [sys.executable, "-m", "blindspot", "--help"], cwd=tmp_path, capture_output=True, text=True
    )
    assert ok.returncode == 0 and "benchmark" in ok.stdout
    with pytest.raises(SystemExit) as e:
        main(["unknown"])
    assert e.value.code == 2


def test_demo_and_compare_real_artifacts(tmp_path, capsys):
    opts = ["--home", str(tmp_path / "home"), "--json"]
    assert main(["demo", *opts]) == 0
    r = json.loads(capsys.readouterr().out)
    assert len(r["runs"]) == 2
    assert main(["compare", "--reference", r["runs"][0], "--current", r["runs"][1], *opts]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["after"]["accuracy"] > doc["before"]["accuracy"]
    assert doc["n"] == 800

"""On a research checkout, exercise full table generation and figure integrity."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.verify_results import close, selection, verify_hash

ROOT = Path(__file__).resolve().parents[1] / "results"


def test_checker_refuses_duplicates_and_detects_corrupt_raw_files(tmp_path):
    path = tmp_path / "fake-array.npz"
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_hash(path, "0" * 64)
    with pytest.raises(ValueError, match="budget"):
        selection(np.array([1, 1]), np.array([1, 2]), 2)
    with pytest.raises(ValueError, match="differs"):
        close(0.75, 0.65)


@pytest.mark.skipif(
    not (ROOT / "waterbirds/audit/seed-11.npz").is_file(), reason="research checkout only"
)
def test_released_groups_count_test_rows_separately_from_seeds(tmp_path):
    from scripts.tables import summarise

    summarise(ROOT, tmp_path)
    data = json.loads((tmp_path / "summary.json").read_text())
    with (tmp_path / "groups.csv").open() as f:
        rows = list(csv.DictReader(f))
    for name, study in data.items():
        for model, record in study["strategies"].items():
            groups = record["groups"]
            total = sum(v["test_n"] for v in groups.values())
            assert total == study["counts"]["test"]
            assert all(v["n"] == len(study["seeds"]) for v in groups.values())
            assert sum(v["test_n"] * v["mean"] for v in groups.values()) / total == pytest.approx(
                record["overall"]["mean"]
            )
            matching = [
                r for r in rows if r["study"] == name and r["method"] + "_" + r["budget"] == model
            ]
            assert sum(int(r["test_n"]) for r in matching) == total
    for filename in ["groups.csv", "policies.csv", "discovery.csv"]:
        with (ROOT / "tables" / filename).open() as original, (tmp_path / filename).open() as fresh:
            for expected, actual in zip(csv.reader(original), csv.reader(fresh), strict=True):
                for a, b in zip(expected, actual, strict=True):
                    if a != b:
                        assert float(a) == pytest.approx(float(b), rel=1e-10, abs=1e-12)


@pytest.mark.skipif(not (ROOT / "figures/index.json").is_file(), reason="research checkout only")
def test_all_figure_digests_and_backing_files_exist():
    spec = json.loads((ROOT / "figures" / "index.json").read_text())
    for r in spec.values():
        verify_hash(ROOT / "figures" / r["file"], r["sha256"])
        assert all(any(ROOT.glob(source)) for source in r["source"])


@pytest.mark.skipif(
    not (ROOT / "waterbirds/audit/seed-11.npz").is_file(), reason="research checkout only"
)
def test_replay_supplies_profile_needed_by_figures(tmp_path, monkeypatch):
    import sys

    from scripts import reproduce

    steps = []
    monkeypatch.setattr(reproduce, "call", lambda *args, **kwargs: steps.append(args))
    monkeypatch.setattr(
        sys, "argv", ["reproduce", "--data", "cache", "--output", str(tmp_path), "--null"]
    )
    reproduce.main()
    assert ("profile", "--data", Path("cache"), "--output", tmp_path / "profile") in steps
    assert ("semantic", "--root", tmp_path / "clinc150") in steps
    assert ("sensitivity", "--root", tmp_path / "waterbirds") in steps
    assert ("null_study", "--output", tmp_path / "null") in steps


def test_replay_compares_exact_results_and_accounts_for_rounding(tmp_path):
    from copy import deepcopy

    from scripts.check_replay import compare_study

    original, replay = tmp_path / "original", tmp_path / "new"
    original.mkdir()
    replay.mkdir()
    baseline = {
        "train_seconds": 1.5,
        "environment": {"threads": {"MKL_NUM_THREADS": None}},
        "confirmation": [{"errors": 0, "n": 17, "ci": [1.13e-17, 0.184], "adjusted_p": 1.0}],
        "groups": {"a": {"correct": 7, "n": 7, "ci": [0.646, 0.9999999999999999]}},
    }
    (original / "seed.json").write_text(json.dumps(baseline))
    current = deepcopy(baseline)
    current["train_seconds"] = 1.6
    current["environment"]["threads"]["MKL_NUM_THREADS"] = "2"
    current["confirmation"][0]["ci"][0] = 0.0
    current["groups"]["a"]["ci"][1] = 1.0

    def compare(data):
        (replay / "seed.json").write_text(json.dumps(data))
        return compare_study(original, replay)

    record = compare(current)
    assert record["wilson_corrections"] == [
        {
            "field": "seed.json#/confirmation/0/ci/0",
            "errors": 0,
            "n": 17,
            "original": 1.13e-17,
            "corrected": 0.0,
        },
        {
            "field": "seed.json#/groups/a/ci/1",
            "correct": 7,
            "n": 7,
            "original": 0.9999999999999999,
            "corrected": 1.0,
        },
    ]
    assert record["exact_values"] == 7
    assert record["resource_measurements"] == record["thread_settings"] == 1
    with pytest.raises(ValueError, match="boundary"):
        compare(baseline)
    with pytest.raises(ValueError, match="measurement"):
        compare({**current, "train_seconds": -1.0})
    with pytest.raises(ValueError, match="sequence"):
        compare({**current, "confirmation": []})
    changed = deepcopy(current)
    changed["confirmation"][0]["adjusted_p"] = np.nextafter(1.0, 0.0)
    with pytest.raises(ValueError, match="adjusted_p"):
        compare(changed)
    with pytest.raises(ValueError, match="fields"):
        compare({**current, "changed": 0})
    (replay / "untracked.json").write_text("{}")
    with pytest.raises(ValueError, match="documents"):
        compare(current)


@pytest.mark.skipif(
    not (ROOT / "waterbirds/audit/seed-11.npz").is_file(), reason="research checkout only"
)
def test_wilson_correction_record_covers_exactly_the_affected_observations():
    """Find non-inclusive endpoints directly from archived integer counts."""

    def audit(value, path):
        if isinstance(value, list):
            for i, item in enumerate(value):
                yield from audit(item, f"{path}/{i}")
        if not isinstance(value, dict):
            return
        for field, item in value.items():
            yield from audit(item, f"{path}/{field}")
        if not value.get("ci") or not value.get("n"):
            return
        for statistic in ("correct", "errors"):
            if statistic not in value:
                continue
            n, count = value["n"], value[statistic]
            if count in (0, n):
                index = int(count == n)
                old = value["ci"][index]
                if old != index:
                    assert abs(old - index) <= np.spacing(1.0)
                    yield {
                        "field": f"{path}/ci/{index}",
                        "n": n,
                        statistic: count,
                        "original": old,
                        "corrected": float(index),
                    }

    records = json.loads((ROOT / "verification" / "records.json").read_text())
    assert set(records) == {"waterbirds", "cifar10", "clinc150", "null"}
    for name, data in records.items():
        files = list((ROOT / name).rglob("*.json"))
        assert len(files) == data["files"]
        observed = [
            entry
            for path in files
            for entry in audit(
                json.loads(path.read_text()), str(path.relative_to(ROOT / name)) + "#"
            )
        ]
        assert sorted(observed, key=lambda v: v["field"]) == sorted(
            data["wilson_corrections"], key=lambda v: v["field"]
        )

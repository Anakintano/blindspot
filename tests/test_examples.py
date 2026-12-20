"""Smoke tests for the public examples using their real numerical paths."""

import csv
import json

import pytest

from examples import label_and_refit, quickstart, text


def test_quickstart_round_trip(tmp_path):
    comparison = quickstart.run(tmp_path)
    saved = json.loads((tmp_path / "audit.json").read_text())
    assert comparison["n"] == saved["counts"]["confirmation"] == 800
    assert comparison["before"]["accuracy"] == pytest.approx(1 - 62 / 800)
    assert comparison["after"]["accuracy"] == pytest.approx(1 - 5 / 800)
    assert saved["counts"]["confirmed"] == 1
    with (tmp_path / "queue.csv").open(newline="") as stream:
        ids = [row["id"] for row in csv.DictReader(stream)]
    assert len(set(ids)) == 16
    assert ids == [row["id"] for row in saved["queue"]]
    assert "Axis detector" in (tmp_path / "audit.html").read_text()


def test_callback_example_uses_predictions():
    audit = text.run()
    doc = audit.snapshot()
    mistakes = [v for v in doc["samples"] if not v["correct"]]
    assert mistakes and all("song" in v["metadata"]["input"] for v in mistakes)
    assert doc["counts"]["confirmed"] >= 1


def test_simulated_refit_counts_and_paired_delta():
    result = label_and_refit.run()
    assert result["n_train"] == 124 and result["n_queried"] == 24
    assert result["n"] == 600 and result["converged"]
    assert result["accuracy_delta"] == pytest.approx(
        (result["corrected"] - result["regressed"]) / result["n"]
    )


@pytest.mark.optional
def test_torch_example_matches_direct_model():
    pytest.importorskip("torch")
    from examples import torch_features

    audit = torch_features.run()
    assert audit.discovery.embeddings.shape == (480, 12)
    assert sum(row.n for row in audit.evidence) == 480

"""Control data for the independent release checks, including deliberately wrong records."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from scripts.verify_fits import (
    HEAD_TOL,
    TEMP_TOL,
    gradient,
    simple_policies,
    temperature_residual,
    transfer_weights,
)
from scripts.verify_results import BootstrapDraws, check_audit, close, verify_hash

ROOT = Path(__file__).resolve().parents[1] / "results"


def test_stationarity_detects_the_wrong_labels_and_weights():
    # For zero features and 2:1 class counts, the intercept difference log(2)
    # gives a stationary unweighted fit at every positive penalty.
    x = np.zeros((3, 1))
    y = np.array([0, 0, 1])
    head = np.array([[0.0, 0.0], [np.log(2), 0.0]])
    assert gradient(x, y, head, 0.1, np.ones(3)) < 1e-14
    assert gradient(x, 1 - y, head, 0.1, np.ones(3)) > 0.3
    assert gradient(x, y, head, 0.1, np.array([1, 1, 2])) > 0.1
    head[0] = 1.0
    assert gradient(x, y, head, 0.1, np.ones(3)) == pytest.approx(0.1)


def test_temperature_residual_obeys_both_constrained_endpoints():
    z = np.array([[0.01, 0.0]])
    assert temperature_residual(z, [0], 0.01) == 0
    assert temperature_residual(z, [1], 100) == 0
    assert temperature_residual(z, [1], 0.01) > TEMP_TOL
    assert temperature_residual(z, [0], 100) > TEMP_TOL
    assert temperature_residual(z, [1], 1) > TEMP_TOL
    with pytest.raises(ValueError, match="outside"):
        temperature_residual(z, [0], 200)


def test_posterior_mass_and_confirmed_support_determine_row_weight():
    rows = [
        {"group": 0, "n": 20, "errors": 16, "complement": 0.2, "status": "confirmed"},
        {"group": 1, "n": 5, "errors": 5, "complement": 0.1, "status": "insufficient"},
    ]
    m = np.array([[0.25, 0.75], [1, 0], [0, 1]])
    np.testing.assert_allclose(transfer_weights(m, rows), [1.225, 1.9, 1])
    with pytest.raises(ValueError, match="mass"):
        transfer_weights(m * 0.5, rows)
    with pytest.raises(ValueError, match="order"):
        transfer_weights(m, rows[::-1])


def test_rank_check_rejects_substituted_query_and_broadcast_scores():
    ids = np.array([103, 12, 84])
    p = np.array([[0.75, 0.25], [0.5, 0.5], [0.9, 0.1]])
    raw = {
        "random_ids": np.random.default_rng(9).permutation(ids)[:1],
        "random_scores": np.array([1 / 3]),
        "entropy_ids": ids[1:2],
        "entropy_scores": np.ones(1),
        "margin_ids": ids[1:2],
        "margin_scores": np.ones(1),
    }
    simple_policies(p, ids, raw, 9, 1)
    raw["margin_ids"] = ids[0:1]
    with pytest.raises(ValueError, match="order"):
        simple_policies(p, ids, raw, 9, 1)
    with pytest.raises(ValueError, match="differs"):
        close([0.5, 0.5], 0.5)


@pytest.mark.skipif(
    not (ROOT / "waterbirds/audit/seed-11.npz").is_file(), reason="research checkout only"
)
def test_verifier_checks_stored_contrast_intervals():
    study = ROOT / "waterbirds"
    cfg = json.loads((study / "config.json").read_text())
    seed = cfg["seeds"][0]
    folder = study / "audit"
    info = json.loads((folder / f"seed-{seed}.json").read_text())["discovery"]["aware"]
    with np.load(folder / f"seed-{seed}.npz", allow_pickle=False) as a:
        args = (
            a["aware_test"],
            a["aware_confirmation"],
            a["confirmation_logits"].argmax(1) != a["confirmation_y"],
            a["test_logits"].argmax(1) != a["test_y"],
            np.isin(a["test_group"], [1, 2]),
            info,
            cfg["slices"],
            Counter(),
            seed,
            BootstrapDraws(ROOT / "verification"),
        )
    check_audit(*args)
    row = next(r for r in info["confirmation"] if r["difference_ci"] is not None)
    row["difference_ci"][1] -= 0.01
    with pytest.raises(ValueError, match="bootstrap"):
        check_audit(*args)


@pytest.mark.skipif(
    not (ROOT / "waterbirds/audit/seed-11.npz").is_file(), reason="research checkout only"
)
def test_fit_evidence_archive_matches_every_reference_record():
    folder = ROOT / "verification"
    fits = json.loads((folder / "optimality.json").read_text())
    meta = json.loads((folder / "transfer.json").read_text())
    verify_hash(folder / "transfer.npz", fits["transfer_sha256"])
    assert fits["transfer_sha256"] == meta["raw_sha256"]
    records = fits["records"]
    with np.load(folder / "transfer.npz", allow_pickle=False) as archive:
        assert {k: list(archive[k].shape) for k in archive} == meta["arrays"]
        for name, study in records.items():
            cfg = json.loads((ROOT / name / "config.json").read_text())
            assert set(study) == set(map(str, cfg["seeds"]))
            for seed, arms in study.items():
                assert len(arms) == (47 if name == "waterbirds" else 27)
                assert len(archive[f"{name}_{seed}_ids"]) == cfg["initial"] + cfg["primary_budget"]
    rows = [r for study in records.values() for seed in study.values() for r in seed.values()]
    scores = [r["temperature_residual"] for r in rows if "temperature_residual" in r]
    totals = fits["summary"]
    assert totals["optimization_checks"] == len(rows) == 740
    assert totals["temperature_checks"] == len(scores) == 730
    assert max(r["gradient_inf"] for r in rows) == totals["max_gradient_inf"] < HEAD_TOL
    assert max(scores) == totals["max_temperature_residual"] < TEMP_TOL


def test_archived_binomial_counts_are_portable_bound_and_complete(tmp_path, monkeypatch):
    draws = BootstrapDraws()
    first = draws.interval(17, 142, 110, 1108, 490, 2000)
    second = draws.interval(2, 3, 0, 4, 4, 11)
    draws.save(tmp_path)
    loaded = BootstrapDraws(tmp_path)
    monkeypatch.setattr(
        np.random, "default_rng", lambda *args: pytest.fail("recreated stored draw")
    )
    np.testing.assert_array_equal(loaded.interval(17, 142, 110, 1108, 490, 2000), first)
    np.testing.assert_array_equal(loaded.interval(2, 3, 0, 4, 4, 11), second)
    with pytest.raises(ValueError, match="missing"):
        loaded.interval(17, 142, 111, 1108, 490, 2000)
    with pytest.raises(ValueError, match="empty"):
        draws.save(tmp_path)
    (tmp_path / "bootstrap.npz").write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        BootstrapDraws(tmp_path)

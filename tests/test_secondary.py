import numpy as np
import pytest

from benchmarks.prepare_cifar10 import assign_conditions, corrupt
from benchmarks.prepare_clinc150 import canonical
from benchmarks.semantic import conditional_mi, permutation_test


def test_controlled_image_conditions_reproducible_without_labels():
    pytest.importorskip("PIL")
    pixels = np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    assert np.array_equal(np.asarray(corrupt(pixels, 0, 0)), pixels)
    for group in range(1, 5):
        result = np.asarray(corrupt(pixels, group, 0))
        assert np.array_equal(result, np.asarray(corrupt(pixels, group, 0)))
        assert not np.array_equal(result, pixels)
    assert not np.array_equal(
        np.asarray(corrupt(pixels, 2, 71)), np.asarray(corrupt(pixels, 2, 72))
    )
    s = np.repeat([0, 1, 2], 10000)
    g = assign_conditions(s)
    assert np.allclose(np.bincount(g[s == 0]) / 10000, [0.8, 0.05, 0.05, 0.05, 0.05], atol=0.02)
    assert np.allclose(np.bincount(g[s == 1]) / 10000, 0.2, atol=0.02)
    assert np.array_equal(g, assign_conditions(s))


def test_text_canonicalization():
    assert canonical("  Paper　CLIP  ") == canonical("paper    clip")
    assert canonical("a") != canonical("b")


def test_conditional_mi_separates_domain_from_intent():
    fine = np.repeat(np.arange(6), 80)
    coarse = fine // 2
    assert conditional_mi(coarse, fine, coarse) == pytest.approx(0, abs=1e-13)
    assert conditional_mi(fine, fine, coarse) == pytest.approx(np.log(2))
    record, draws = permutation_test(fine % 2, fine, coarse, seed=0, repeats=99)
    assert record["p_value"] == pytest.approx(0.01)
    assert np.all(draws < record["observed"])
    assert record["excess"] > 0.5
    actual, _ = permutation_test(coarse, fine, coarse, seed=0, repeats=99)
    assert actual["p_value"] == 1.0


def test_semantics_reads_stored_confirmation_status_and_writes_nulls(tmp_path):
    import json

    from benchmarks.semantic import run
    from blindspot.discovery import METHODS

    (tmp_path / "audit").mkdir()
    (tmp_path / "config.json").write_text(json.dumps({"dataset": "clinc150", "seeds": [11]}))
    rows = [{"status": "confirmed"}, {"status": "insufficient"}]
    (tmp_path / "audit" / "seed-11.json").write_text(
        json.dumps({"discovery": {m: {"confirmation": rows} for m in METHODS}})
    )
    fine = np.repeat(np.arange(4), 10)
    np.savez(
        tmp_path / "audit" / "seed-11.npz",
        test_y=fine // 2,
        test_group=fine,
        **{m + "_test": fine % 2 for m in METHODS},
    )
    run(tmp_path)
    data = json.loads((tmp_path / "semantics.json").read_text())
    assert data["results"]["11"]["aware"]["flag"]["observed"] == pytest.approx(np.log(2))
    with np.load(tmp_path / "permutations.npz") as raw:
        assert raw["aware_flag_11"].shape == (499,)

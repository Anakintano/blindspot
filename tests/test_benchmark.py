import json
from pathlib import Path

import numpy as np

from benchmarks.common import save_arrays, save_json
from benchmarks.study import Study, audit_run


def tiny_study(tmp_path):
    directory = tmp_path / "cache" / "waterbirds"
    rng = np.random.default_rng(212)
    x = rng.normal(size=(500, 6))
    y = (x[:, 0] > 0).astype(int)
    g = y * 2 + (x[:, 1] > 0).astype(int)
    manifest = save_arrays(
        directory,
        ids=np.arange(500),
        y=y,
        resnet=x,
        groups=g,
        split=np.repeat([0, 1, 2], [200, 180, 120]),
    )
    save_json(directory / "manifest.json", {"arrays": manifest})
    config = json.loads(Path("experiments/waterbirds.json").read_text())
    config.update(
        initial=50,
        tune=20,
        discovery=70,
        calibration=30,
        seeds=[9],
        budgets=[5, 10],
        primary_budget=10,
    )
    config["slices"].update(dimensions=3, min_support=4, k=3, bootstrap=100)
    return Study(config, tmp_path / "cache")


def test_bootstrap_real_pipeline_guard(tmp_path):
    study = tiny_study(tmp_path)
    result = audit_run(study, 9, tmp_path / "audit")
    assert set(result["discovery"]) == {"aware", "errors", "random", "kmeans", "gmm"}
    assert sum(group["n"] for group in result["performance"]["groups"].values()) == 120
    assert sum(s["n"] for s in result["discovery"]["aware"]["confirmation"]) == 80
    with np.load(tmp_path / "audit" / "seed-9.npz", allow_pickle=False) as raw:
        assert np.array_equal(raw["test_ids"], np.arange(380, 500))
        assert not set(raw["pool_ids"]).intersection(raw["initial_ids"])
        assert raw["aware_test"].shape == (120,)
        assert np.isclose(
            (raw["test_logits"].argmax(1) == raw["test_y"]).mean(), result["performance"]["overall"]
        )

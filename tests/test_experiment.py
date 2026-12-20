import numpy as np
from test_benchmark import tiny_study

from benchmarks.intervention import rank_all, run_seed, summarize
from benchmarks.study import fit_base


def test_label_and_group_permutations_cannot_change_selection(tmp_path):
    study = tiny_study(tmp_path)
    base = fit_base(study, 9)
    orig = rank_all(study, base, 9)
    pool = base.roles.pool
    study.labels = study.labels.copy()
    study.labels[pool] = 1 - study.labels[pool]
    study.labels[base.roles.test] = 1 - study.labels[base.roles.test]
    study.groups = np.zeros_like(study.groups)
    changed = rank_all(study, fit_base(study, 9), 9)
    assert len(orig) == 8
    for name in orig:
        np.testing.assert_array_equal(orig[name].indices, changed[name].indices)
        np.testing.assert_array_equal(orig[name].scores, changed[name].scores)


def test_paired_metrics_and_prefix_counts(tmp_path):
    study = tiny_study(tmp_path)
    a = run_seed(study, 9, tmp_path / "run")
    b = run_seed(study, 11, tmp_path / "run")
    summary = summarize([a, b], study.config)
    assert set(summary["primary"]) >= {"overall", "worst", "supportive"}
    assert len(a["models"]) == 1 + 8 * 2 + 2
    with np.load(tmp_path / "run" / "seed-9.npz", allow_pickle=False) as raw:
        for method in study.config["methods"]:
            assert len(np.unique(raw[method + "_ids"])) == 10
            assert raw[method + "_5_pred"].shape == (120,)
        assert np.array_equal(raw["entropy_ids"], raw["margin_ids"])
        assert np.isfinite(raw["failure_10_parameters"]).all()


def test_ablation_protocol_keeps_reference_and_holds_out_test(tmp_path):
    from benchmarks.ablations import run_seed as run_ablation
    from benchmarks.ablations import summarize as summarize_ablation
    from benchmarks.study import audit_run

    study = tiny_study(tmp_path)
    study.arrays["clip"] = study.features[:, :4].copy()
    audit_run(study, 9, tmp_path / "audit")
    run_seed(study, 9, tmp_path / "acquisition")
    result = run_ablation(study, 9, tmp_path / "ablations")
    report = summarize_ablation([result], study.config)
    assert report["variants"]["no_severity"]["mean_overlap"] <= 10
    assert report["variants"]["reference"]["delta"]["worst"]["mean"] == 0
    assert len(report["holm_sensitivity"]["hypotheses"]) == 3
    with np.load(tmp_path / "ablations" / "seed-9.npz") as data:
        assert len(data["cost_train_ids"]) == 50 + 180 + 10
        assert not set(data["cost_train_ids"]).intersection(data["test_ids"])

"""Controlled Waterbirds sensitivity study and separate opportunity-cost diagnostic."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from blindspot.active_learning import Weights
from blindspot.core import SliceConfig
from blindspot.evaluation import group_metrics
from blindspot.statistics import holm
from blindspot.training import LinearHead
from blindspot.uncertainty import apply_temperature

from .common import environment, peak_mib, save_json
from .intervention import describe, fit_selected, measure, rank_all, save_run
from .study import Config, Study, arguments, fit_base, recovery_stats


def variants(config: Config) -> dict[str, Config]:
    """Values are single-factor overrides to the prespecified reference."""
    c = SliceConfig(**config["slices"])
    w = Weights(**config["score"])
    return {
        "reference": {},
        "clip": {"kind": "clip"},
        "logits": {"kind": "logits"},
        "k4": {"cfg": replace(c, k=4)},
        "k16": {"cfg": replace(c, k=16)},
        "d6": {"cfg": replace(c, dimensions=6)},
        "d24": {"cfg": replace(c, dimensions=24)},
        "floor_low": {"cfg": replace(c, variance_floor=0.0001)},
        "floor_high": {"cfg": replace(c, variance_floor=0.01)},
        "no_errors": {"cfg": replace(c, error_weight=0.0)},
        "no_entropy_feature": {"cfg": replace(c, confidence_feature=False)},
        "no_uncertainty": {"weights": replace(w, uncertainty=0.0)},
        "no_diversity": {"weights": replace(w, diversity=0.0)},
        "no_coverage": {"weights": replace(w, coverage=0.0)},
        "no_severity": {"weights": replace(w, failure=0.0)},
        "undiscounted": {"mode": "raw"},
        "lower_bound": {"mode": "lower"},
        "adaptive": {"mode": "adaptive"},
        "long_em": {"cfg": replace(c, max_iter=500)},
    }


def run_seed(study: Study, seed: int, out: Path) -> Config:
    start = perf_counter()
    b = study.config["primary_budget"]
    settings = variants(study.config)
    base = fit_base(study, seed)
    r = base.roles
    rankings = {
        k: rank_all(study, base, seed, methods=["failure"], budget=b, **options)["failure"]
        for k, options in settings.items()
    }
    uniform = np.random.default_rng(seed).permutation(r.pool)[:b]
    with np.load(out.parent / "acquisition" / f"seed-{seed}.npz", allow_pickle=False) as original:
        for k, policy in [("reference", "failure"), ("no_severity", "hybrid")]:
            np.testing.assert_array_equal(
                study.ids[rankings[k].indices], original[policy + "_ids"][:b]
            )
        np.testing.assert_array_equal(study.ids[uniform], original["random_ids"][:b])
        np.testing.assert_array_equal(base.head.parameters_, original["initial_0_parameters"])

    # Every ranking is frozen. Only now reveal pool labels to the individual fits.
    fitted = {k: fit_selected(study, base, ranking, b) for k, ranking in rankings.items()}
    # Separate no-audit counterfactual. There is no calibration or confirmation in this arm.
    train = np.concatenate([r.initial, r.calibration, r.discovery, r.confirmation, uniform])
    if np.intersect1d(train, np.concatenate([r.tune, r.test])).size or len(train) != len(
        np.unique(train)
    ):
        raise ValueError("invalid training data for audit cost comparison")
    t0 = perf_counter()
    direct = LinearHead(study.classes, l2=study.config["l2"]).fit(
        study.features[train], study.labels[train]
    )
    direct_seconds = perf_counter() - t0

    test = r.test
    z = base.head.logits(study.features[test])
    p = apply_temperature(z, base.temperature)
    groups = study.groups[test]
    y = study.labels[test]
    raw = {
        "test_ids": study.ids[test],
        "cost_train_ids": study.ids[train],
        "cost_parameters": direct.parameters_,
    }
    logits = {"cost": direct.logits(study.features[test])}
    raw["cost_pred"] = logits["cost"].argmax(1).astype(np.uint8)
    records = {}
    reference = rankings["reference"]
    for name, ranking in rankings.items():
        opts = settings[name]
        x = study.representation(test, z, opts.get("kind", "model"))
        g = ranking.model.membership(x, p).argmax(1)
        v_logits = base.head.logits(study.features[r.confirmation])
        v_x = study.representation(r.confirmation, v_logits, opts.get("kind", "model"))
        v_g = ranking.model.membership(v_x, apply_temperature(v_logits, base.temperature)).argmax(1)
        raw[name + "_test"] = g.astype(np.int16)
        raw[name + "_confirmation"] = v_g.astype(np.int16)
        raw[name + "_ids"] = study.ids[ranking.indices]
        raw[name + "_scores"] = ranking.scores
        raw[name + "_slices"] = ranking.groups
        head, elapsed = fitted[name]
        records[name] = {
            "model": measure(study, base, head, elapsed, raw, name, logits),
            "diagnostics": ranking.model.diagnostics(),
            "confirmation": [asdict(row) for row in ranking.evidence],
            "groups_queried": np.bincount(study.groups[ranking.indices], minlength=4).tolist(),
            "overlap": len(np.intersect1d(ranking.indices, reference.indices)),
            "selection_seconds": ranking.seconds,
            **recovery_stats(g, ranking.evidence, z.argmax(1) != y, study.target(test)),
        }
    with np.load(out.parent / "acquisition" / f"seed-{seed}.npz", allow_pickle=False) as original:
        for k, policy in [("reference", "failure"), ("no_severity", "hybrid")]:
            np.testing.assert_array_equal(
                raw[k + "_parameters"], original[f"{policy}_{b}_parameters"]
            )
    with np.load(out.parent / "audit" / f"seed-{seed}.npz", allow_pickle=False) as audit:
        for k, policy in [("reference", "aware"), ("no_errors", "gmm")]:
            for part in ("test", "confirmation"):
                np.testing.assert_array_equal(raw[f"{k}_{part}"], audit[f"{policy}_{part}"])
    info = {
        "variants": records,
        "seed": seed,
        "cost": {
            "training_n": len(train),
            "train_seconds": direct_seconds,
            "converged": direct.converged_,
            **group_metrics(y, raw["cost_pred"], groups),
        },
        "elapsed_seconds": perf_counter() - start,
        "peak_rss_mib": peak_mib(),
    }
    save_run(out, seed, raw, logits, info)
    return info


def summarize(all_runs: list[Config], config: Config) -> Config:
    results = {}
    for name in variants(config):
        records = [r["variants"][name] for r in all_runs]
        ref = [r["variants"]["reference"] for r in all_runs]
        results[name] = {
            "performance": {
                k: describe([a["model"][k] for a in records]) for k in ("overall", "worst")
            },
            "delta": {
                k: describe(
                    [a["model"][k] - b["model"][k] for a, b in zip(records, ref, strict=True)]
                )
                for k in ("overall", "worst")
            },
            "mean_overlap": float(np.mean([a["overlap"] for a in records])),
            "mean_confirmed": float(np.mean([a["n_confirmed"] for a in records])),
            "mean_mismatch_count": float(np.mean([sum(a["groups_queried"][1:3]) for a in records])),
            "converged_em": sum(a["diagnostics"]["converged"] for a in records),
            "converged_heads": sum(a["model"]["converged"] for a in records),
        }
    hypotheses = [
        {"seed": r["seed"], "group": e["group"], "p": e["p_value"], "status": e["status"]}
        for r in all_runs
        for e in r["variants"]["reference"]["confirmation"]
    ]
    adjusted = holm([e["p"] for e in hypotheses])
    for h, q in zip(hypotheses, adjusted, strict=True):
        h["global_adjusted_p"] = float(q)
        h["survives"] = bool(h["status"] == "confirmed" and q <= config["slices"]["alpha"])
    changes = {
        str(r["seed"]): sum(
            a["status"] != b["status"]
            for a, b in zip(
                r["variants"]["long_em"]["confirmation"],
                r["variants"]["reference"]["confirmation"],
                strict=True,
            )
        )
        for r in all_runs
    }
    return {
        "variants": results,
        "seeds": config["seeds"],
        "budget": config["primary_budget"],
        "em_status_changes": changes,
        "holm_sensitivity": {
            "hypotheses": hypotheses,
            "surviving": sum(h["survives"] for h in hypotheses),
        },
        "no_audit": {k: describe([r["cost"][k] for r in all_runs]) for k in ("overall", "worst")},
        "no_audit_minus_failure": {
            k: describe([r["cost"][k] - r["variants"]["reference"]["model"][k] for r in all_runs])
            for k in ("overall", "worst")
        },
        "environment": environment(),
    }


def run(config: Config, data: Path, out: Path) -> None:
    if config["dataset"] != "waterbirds":
        raise ValueError("ablations apply only to Waterbirds")
    if config != json.loads((out / "config.json").read_text()):
        raise ValueError("settings differ from original run")
    study = Study(config, data)
    folder = out / "ablations"
    runs = []
    for seed in config["seeds"]:
        runs.append(run_seed(study, seed, folder))
        print(f"Seed {seed} completed in {runs[-1]['elapsed_seconds']:.2f}s", flush=True)
    save_json(folder / "summary.json", summarize(runs, config))


if __name__ == "__main__":
    run(*arguments(__doc__))

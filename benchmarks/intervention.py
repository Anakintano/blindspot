"""Paired one-batch acquisition and model improvement experiment."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import t as student_t

from blindspot.active_learning import Weights, acquire, failure_weights, severity
from blindspot.core import Float, Int, SliceConfig, softmax
from blindspot.discovery import Discoverer
from blindspot.evaluation import group_metrics
from blindspot.statistics import SliceEvidence
from blindspot.training import LinearHead, class_weights
from blindspot.uncertainty import apply_temperature, calibrate, metrics

from .common import environment, file_digest, peak_mib, save_json
from .study import Base, Config, Study, arguments, audit_batch, fit_audit, fit_base


@dataclass
class Ranking:
    indices: Int
    scores: Float
    seconds: float
    model: Discoverer
    evidence: list[SliceEvidence]
    groups: Int


def rank_all(
    study: Study,
    base: Base,
    seed: int,
    *,
    methods: Sequence[str] | None = None,
    cfg: SliceConfig | None = None,
    kind: str = "model",
    weights: Weights | None = None,
    mode: str = "discount",
    budget: int | None = None,
) -> dict[str, Ranking]:
    """Freeze every ranking before any query label or evaluation group is used."""
    config = study.config
    roles = base.roles
    d = audit_batch(study, base, roles.discovery, kind)
    v = audit_batch(study, base, roles.confirmation, kind)
    model, rows, _ = fit_audit(d, v, cfg or SliceConfig(**config["slices"]), seed)
    x = study.features[roles.pool]
    z = base.head.logits(x)
    p = apply_temperature(z, base.temperature)
    m = model.membership(study.representation(roles.pool, z, kind), p)
    anchors = study.features[roles.initial]
    coeff = weights or Weights(**config["score"])
    if mode == "adaptive":
        coeff = replace(coeff, failure=coeff.failure / max(0.1, float(severity(rows).max())))
        mode = "discount"
    result = {}
    for method in methods or config["methods"]:
        start = perf_counter()
        choice = acquire(
            x,
            p,
            budget if budget is not None else max(config["budgets"]),
            strategy=method,
            membership=m,
            evidence=rows,
            anchors=anchors,
            weights=coeff,
            seed=seed,
            severity_mode=mode,
        )
        elapsed = perf_counter() - start
        result[method] = Ranking(
            roles.pool[choice.indices],
            choice.scores,
            elapsed,
            model,
            rows,
            m[choice.indices].argmax(1),
        )
    return result


def fit_selected(
    study: Study, base: Base, ranking: Ranking, budget: int, weighting: str = "erm"
) -> tuple[LinearHead, float]:
    selected = ranking.indices[:budget]
    if (
        len(np.unique(selected)) != budget
        or not np.isin(selected, base.roles.pool).all()
        or np.intersect1d(selected, base.roles.test).size
    ):
        raise ValueError("bad selection, duplicate, wrong budget or outside candidate pool")
    train = np.concatenate((base.roles.initial, selected))
    x = study.features[train]
    y = study.labels[train]  # First label access for the selected prefix.
    weights = None
    if weighting == "class":
        weights = class_weights(y, study.classes)
    elif weighting == "slice":
        p = apply_temperature(base.head.logits(x), base.temperature)
        weights = failure_weights(ranking.model.membership(x, p), ranking.evidence)
    elif weighting != "erm":
        raise ValueError("unrecognized weighting")
    start = perf_counter()
    head = LinearHead(study.classes, l2=study.config["l2"]).fit(x, y, weights=weights)
    return head, perf_counter() - start


def measure(
    study: Study,
    base: Base,
    head: LinearHead,
    seconds: float,
    raw: dict[str, np.ndarray],
    name: str,
    logits: dict[str, np.ndarray],
) -> Config:
    cal = base.roles.calibration
    t0 = perf_counter()
    temp = calibrate(head.logits(study.features[cal]), study.labels[cal])
    cal_seconds = perf_counter() - t0
    test = base.roles.test
    x = study.features[test]
    start = perf_counter()
    z = head.logits(x)
    infer = perf_counter() - start
    y = study.labels[test]
    pred = z.argmax(1)
    raw[name + "_pred"] = pred.astype(np.uint8)
    raw[name + "_parameters"] = head.parameters_
    logits[name] = z
    return {
        **group_metrics(y, pred, study.groups[test]),
        "temperature": temp,
        "before": metrics(softmax(z), y),
        "after": metrics(apply_temperature(z, temp), y),
        "converged": head.converged_,
        "iterations": head.iterations_,
        "train_seconds": seconds,
        "test_inference_seconds": infer,
        "calibration_seconds": cal_seconds,
    }


def save_run(
    out: Path, seed: int, raw: dict[str, np.ndarray], logits: dict[str, np.ndarray], record: Config
) -> None:
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"seed-{seed}.npz"
    np.savez_compressed(path, **raw)
    record["raw_sha256"] = file_digest(path)
    # Full per-example float64 outputs are locally retained. Compact predictions are in Git.
    logit_path = out / f"logits-{seed}.npz"
    np.savez_compressed(logit_path, **logits)
    record["logits_sha256"] = file_digest(logit_path)
    save_json(out / f"seed-{seed}.json", record)


def run_seed(study: Study, seed: int, out: Path) -> Config:
    start = perf_counter()
    config = study.config
    base = fit_base(study, seed)
    rankings = rank_all(study, base, seed)
    audit_raw = out.parent / "audit" / f"seed-{seed}.npz"
    if audit_raw.is_file():
        with np.load(audit_raw, allow_pickle=False) as audit:
            np.testing.assert_array_equal(base.head.parameters_, audit["parameters"])
            for role, idx in vars(base.roles).items():
                np.testing.assert_array_equal(study.ids[idx], audit[role + "_ids"])
    fitted = {"initial_0": (base.head, base.train_seconds)}
    raw = {"test_ids": study.ids[base.roles.test], "initial_ids": study.ids[base.roles.initial]}
    selection = {}
    for method, r in rankings.items():
        raw[method + "_ids"] = study.ids[r.indices]
        raw[method + "_scores"] = r.scores
        raw[method + "_slices"] = r.groups
        selection[method] = {"seconds": r.seconds, "n": len(r.indices)}
        for b in config["budgets"]:
            fitted[f"{method}_{b}"] = fit_selected(study, base, r, b)
    main = config["primary_budget"]
    for weighting in ("class", "slice"):
        fitted[f"{weighting}_{main}"] = fit_selected(
            study, base, rankings["failure"], main, weighting
        )
    # Downstream analysis begins only after the last model has been fitted.
    logits: dict[str, np.ndarray] = {}
    records = {
        name: measure(study, base, head, seconds, raw, name, logits)
        for name, (head, seconds) in fitted.items()
    }
    for method, r in rankings.items():
        selection[method]["evaluated_group_counts"] = {
            str(b): np.bincount(
                study.groups[r.indices[:b]], minlength=int(study.groups.max() + 1)
            ).tolist()
            for b in config["budgets"]
        }
    info = {
        "seed": seed,
        "models": records,
        "selection": selection,
        "elapsed_seconds": perf_counter() - start,
        "process_peak_mib": peak_mib(),
    }
    save_run(out, seed, raw, logits, info)
    return info


def describe(values: Sequence[float]) -> Config:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or not len(arr) or not np.isfinite(arr).all():
        raise ValueError("expected finite nonempty sample")
    mean = float(arr.mean())
    if len(arr) < 2:
        return {"n": len(arr), "mean": mean, "sd": None, "ci": None}
    sd = float(arr.std(ddof=1))
    delta = float(student_t.ppf(0.975, len(arr) - 1) * sd / np.sqrt(len(arr)))
    return {"n": len(arr), "mean": mean, "sd": sd, "ci": [mean - delta, mean + delta]}


def summarize(records: list[Config], cfg: Config) -> Config:
    methods = cfg["methods"]
    budgets = cfg["budgets"]
    b = cfg["primary_budget"]
    keys = ("overall", "worst")
    aggregate = {
        name: {key: describe([r["models"][name][key] for r in records]) for key in keys}
        for name in records[0]["models"]
    }
    main: Config = {}
    for key in keys:
        deltas = [
            r["models"][f"failure_{b}"][key] - r["models"][f"random_{b}"][key] for r in records
        ]
        main[key] = {**describe(deltas), "deltas": deltas}
    main["supportive"] = bool(
        len(records) > 1
        and main["worst"]["ci"][0] > 0
        and main["overall"]["ci"][0] > -cfg["max_overall_drop"]
    )
    area = {}
    for method in methods:
        area[method] = {}
        for key in keys:
            vals = []
            for r in records:
                y = [r["models"]["initial_0"][key]] + [
                    r["models"][f"{method}_{n}"][key] for n in budgets
                ]
                vals.append(
                    float(
                        np.sum(np.diff([0, *budgets]) * (np.array(y[1:]) + y[:-1]) / 2)
                        / budgets[-1]
                    )
                )
            area[method][key] = describe(vals)
    return {
        "seeds": [r["seed"] for r in records],
        "aggregate": aggregate,
        "primary": main,
        "area": area,
        "all_converged": all(m["converged"] for r in records for m in r["models"].values()),
        "environment": environment(),
    }


def run(cfg: Config, data: Path, out: Path) -> None:
    study = Study(cfg, data)
    root = out / "acquisition"
    records = []
    for seed in cfg["seeds"]:
        record = run_seed(study, seed, root)
        print(f"Seed {seed} finished in {record['elapsed_seconds']:.2f}s", flush=True)
        records.append(record)
    summary = summarize(records, cfg)
    save_json(root / "summary.json", summary)
    print(json.dumps(summary["primary"], indent=2))


if __name__ == "__main__":
    run(*arguments(__doc__))

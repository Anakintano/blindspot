"""Frozen base classifier, diagnostic baseline comparisons and held-out evaluation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from blindspot.core import Batch, Int, SliceConfig, softmax
from blindspot.discovery import METHODS, Discoverer
from blindspot.embeddings import PCA, unit_rows
from blindspot.evaluation import Partition, group_metrics, recovery, split_roles
from blindspot.statistics import SliceEvidence, validate
from blindspot.training import LinearHead
from blindspot.uncertainty import apply_temperature, calibrate, metrics, reliability

from .common import environment, file_digest, peak_mib, save_json

Config = dict[str, Any]


class Study:
    """Memory-mapped, integrity-checked benchmark arrays. Never pass this object to a policy."""

    def __init__(self, config: Config, root: Path):
        self.config = config
        self.name = config["dataset"]
        self.directory = root / self.name
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        self.arrays = {}
        for key, spec in self.manifest["arrays"].items():
            path = self.directory / f"{key}.npy"
            if file_digest(path) != spec["sha256"]:
                raise ValueError(f"input cache mismatch for {key}")
            self.arrays[key] = np.load(path, mmap_mode="r", allow_pickle=False)
        self.features = self.arrays[config.get("features", "resnet")]
        self.labels = self.arrays["y"]
        self.groups = self.arrays["groups"]
        self.ids = self.arrays["ids"]
        self.classes = config.get("classes", 2)
        if len(np.unique(self.ids)) != len(self.ids) or any(
            len(v) != len(self.ids) for v in self.arrays.values()
        ):
            raise ValueError("repeated IDs or misaligned arrays in cache")

    def split(self, seed: int) -> Partition:
        sizes = {k: self.config[k] for k in ("initial", "tune", "discovery", "calibration")}
        return split_roles(self.arrays["split"], seed=seed, **sizes)

    def target(self, test: Int) -> np.ndarray | None:
        if self.name == "waterbirds":
            return np.isin(self.groups[test], [1, 2])
        if self.name == "cifar10":
            return self.groups[test] != 0
        return None

    def representation(self, rows: Int, logits: np.ndarray, kind: str = "model") -> np.ndarray:
        if kind == "logits":
            return logits
        if kind == "model":
            return self.features[rows]
        return self.arrays[kind][rows]


@dataclass
class Base:
    roles: Partition
    head: LinearHead
    temperature: float
    train_seconds: float
    calibration_seconds: float


def fit_base(study: Study, seed: int) -> Base:
    roles = study.split(seed)
    train = roles.initial
    start = perf_counter()
    head = LinearHead(study.classes, l2=study.config["l2"]).fit(
        study.features[train], study.labels[train]
    )
    elapsed = perf_counter() - start
    start = perf_counter()
    idx = roles.calibration
    temperature = calibrate(head.logits(study.features[idx]), study.labels[idx])
    return Base(roles, head, temperature, elapsed, perf_counter() - start)


def audit_batch(study: Study, base: Base, rows: Int, kind: str = "model") -> Batch:
    logits = base.head.logits(study.features[rows])
    return Batch(
        [str(i) for i in study.ids[rows]],
        study.representation(rows, logits, kind),
        logits=logits / base.temperature,
        labels=study.labels[rows],
    )


def fit_audit(
    discovery: Batch, confirmation: Batch, cfg: SliceConfig, seed: int, method: str = "aware"
) -> tuple[Discoverer, list[SliceEvidence], Int]:
    from blindspot.core import check_disjoint

    check_disjoint(discovery=discovery, confirmation=confirmation)
    model = Discoverer(cfg, method=method, seed=seed).fit(discovery)
    group = model.membership(confirmation.embeddings, confirmation.probabilities).argmax(1)
    evidence = validate(group, confirmation.errors, cfg, seed=seed)
    return model, evidence, group


def recovery_stats(
    assignments: Int, rows: list[SliceEvidence], errors: np.ndarray, target: np.ndarray | None
) -> Config:
    confirmed = np.array([r.confirmed for r in rows])
    flag = confirmed[assignments]
    return {
        "n_confirmed": int(confirmed.sum()),
        "mistakes": recovery(flag, errors),
        "concept": recovery(flag, target) if target is not None else None,
        "test_n": np.bincount(assignments, minlength=len(rows)).tolist(),
        "test_errors": np.bincount(assignments[errors], minlength=len(rows)).tolist(),
    }


def audit_run(study: Study, seed: int, out: Path) -> Config:
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    base = fit_base(study, seed)
    roles = base.roles
    discovery = audit_batch(study, base, roles.discovery)
    confirmation = audit_batch(study, base, roles.confirmation)
    cfg = SliceConfig(**study.config["slices"])
    frozen = {}
    elapsed = {}
    for method in METHODS:
        t = perf_counter()
        frozen[method] = fit_audit(discovery, confirmation, cfg, seed, method)
        elapsed[method] = perf_counter() - t
    # All partitions, classifiers and confirmation decisions are fixed before reading test labels.
    test = roles.test
    x = study.features[test]
    t = perf_counter()
    z = base.head.logits(x)
    infer = perf_counter() - t
    pred = z.argmax(1)
    p = apply_temperature(z, base.temperature)
    y, groups = study.labels[test], study.groups[test]
    performance = group_metrics(y, pred, groups)
    if study.name == "waterbirds":
        proportions = np.bincount(study.groups[study.arrays["split"] == 0], minlength=4)
        performance["train_prevalence_weighted"] = float(
            np.average(
                [performance["groups"][str(i)]["accuracy"] for i in range(4)], weights=proportions
            )
        )
    raw = {name + "_ids": study.ids[index] for name, index in vars(roles).items()}
    raw.update(
        test_logits=z,
        test_y=y,
        test_group=groups,
        discovery_logits=discovery.logits,
        discovery_y=discovery.labeled(),
        confirmation_logits=confirmation.logits,
        confirmation_y=confirmation.labeled(),
        calibration_logits=base.head.logits(study.features[roles.calibration]),
        calibration_y=study.labels[roles.calibration],
        parameters=base.head.parameters_,
    )
    if seed == study.config["seeds"][0]:
        axes = PCA(2).fit(unit_rows(discovery.embeddings))
        raw["projection"] = axes.transform(unit_rows(x))
    records = {}
    for method, (model, rows, group) in frozen.items():
        t = perf_counter()
        g = model.membership(x, p).argmax(1)
        transfer = perf_counter() - t
        raw[f"{method}_test"] = g.astype(np.int16)
        raw[f"{method}_confirmation"] = group.astype(np.int16)
        records[method] = {
            **model.diagnostics(),
            "confirmation": [asdict(r) for r in rows],
            **recovery_stats(g, rows, pred != y, study.target(test)),
            "fit_validate_seconds": elapsed[method],
            "transfer_seconds": transfer,
        }
    details = {
        "seed": seed,
        "head_iterations": base.head.iterations_,
        "head_converged": base.head.converged_,
        "counts": {key: len(idx) for key, idx in vars(roles).items()},
        "temperature": base.temperature,
        "performance": performance,
        "before": metrics(softmax(z), y),
        "after": metrics(p, y),
        "reliability_before": reliability(softmax(z), y),
        "reliability_after": reliability(p, y),
        "discovery": records,
        "train_seconds": base.train_seconds,
        "test_inference_seconds": infer,
        "calibration_seconds": base.calibration_seconds,
        "elapsed_seconds": perf_counter() - start,
        "process_peak_mib": peak_mib(),
    }
    raw_path = out / f"seed-{seed}.npz"
    np.savez_compressed(raw_path, **raw)
    details["raw_sha256"] = file_digest(raw_path)
    save_json(out / f"seed-{seed}.json", details)
    return details


def run(config: Config, data: Path, out: Path) -> None:
    root = out / "audit"
    study = Study(config, data)
    save_json(out / "preparation.json", study.manifest)
    save_json(out / "config.json", config)
    results = []
    for seed in config["seeds"]:
        r = audit_run(study, seed, root)
        results.append(r)
        print(f"Seed {seed} recorded in {r['elapsed_seconds']:.2f}s", flush=True)
    summary = {
        key: float(np.mean([r["performance"][key] for r in results]))
        for key in ("overall", "worst")
    }
    summary["converged_heads"] = sum(r["head_converged"] for r in results)
    summary["mean_confirmed"] = {
        m: float(np.mean([r["discovery"][m]["n_confirmed"] for r in results])) for m in METHODS
    }
    save_json(root / "summary.json", {"environment": environment(), "summary": summary})
    print(json.dumps(summary, indent=2))


def arguments(description: str | None) -> tuple[Config, Path, Path]:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=Path("experiments/waterbirds.json"))
    parser.add_argument("--data", type=Path, default=Path(".local/data"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    return cfg, args.data, args.output or Path("results") / cfg["dataset"]


if __name__ == "__main__":
    run(*arguments(__doc__))

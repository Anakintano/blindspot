"""Replay an entire 128-label Waterbirds intervention through the public SDK."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.study import Study, fit_base
from blindspot import Auditor, Batch, SliceConfig


def run(study: Study, seed: int, out: Path, ref: Path | None):
    base = fit_base(study, seed)
    roles = base.roles

    def batch(rows, *, labeled=True):
        x = study.features[rows]
        return Batch(
            [str(i) for i in study.ids[rows]],
            x,
            logits=base.head.logits(x),
            labels=study.labels[rows] if labeled else None,
        )

    training = batch(roles.initial)
    audit = Auditor.from_partitions(
        batch(roles.discovery),
        batch(roles.confirmation),
        calibration=batch(roles.calibration),
        model_name="ResNet-18 + linear ERM",
        dataset_name="Waterbirds v1.0",
        class_names=["Landbird", "Waterbird"],
        seed=seed,
        config=SliceConfig(**study.config["slices"]),
    ).run()
    pool = batch(roles.pool, labeled=False)
    queue = audit.recommend_samples(pool, budget=study.config["primary_budget"], anchors=training)
    position = {sid: idx for sid, idx in zip(pool.ids, roles.pool, strict=True)}
    # In an application, give just these IDs to your annotator. In this simulation
    # look up each selected label only once the entire queue has been frozen.
    labels = {row["id"]: int(study.labels[position[row["id"]]]) for row in queue}
    models = {
        mode: audit.refit_head(training, labels, weighting=mode)
        for mode in ("erm", "class", "slice")
    }

    test = batch(roles.test)
    scores = {
        mode: result.evaluate(test, groups=study.groups[roles.test])
        for mode, result in models.items()
    }
    if ref is not None:
        with np.load(ref / "acquisition" / f"seed-{seed}.npz", allow_pickle=False) as raw:
            np.testing.assert_array_equal(
                np.array(list(labels), dtype=int), raw["failure_ids"][: len(queue)]
            )
            for mode, result in models.items():
                key = ("failure" if mode == "erm" else mode) + f"_{len(queue)}"
                np.testing.assert_allclose(
                    result.head.parameters_, raw[key + "_parameters"], atol=1e-10
                )
                np.testing.assert_array_equal(
                    result.head.logits(test.embeddings).argmax(1), raw[key + "_pred"]
                )
    out.mkdir(exist_ok=True, parents=True)
    (out / f"comparison-{seed}.json").write_text(
        json.dumps(scores, allow_nan=False, indent=2) + "\n"
    )
    models["erm"].head.save(out / f"head-{seed}.npz")
    audit.export_report(out / f"audit-{seed}.html")
    print(
        seed,
        len(queue),
        "labels",
        scores["erm"]["after"]["accuracy"],
        "overall",
        scores["erm"]["groups"]["after"]["worst"],
        "worst",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".local/data"))
    parser.add_argument("--out", type=Path, default=Path(".local/sdk"))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(Path("experiments/waterbirds.json").read_text())
    study = Study(cfg, args.data)
    for seed in cfg["seeds"] if args.all else cfg["seeds"][:1]:
        run(study, seed, args.out, Path("results/waterbirds") if args.check else None)

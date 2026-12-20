"""Replay the slice-weighted training rows to expose their soft memberships for review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from blindspot.active_learning import failure_weights
from blindspot.files import atomic_output
from blindspot.training import LinearHead
from blindspot.uncertainty import apply_temperature

from .common import file_digest, save_json
from .intervention import rank_all
from .study import Study, fit_base


def trace(study: Study, directory: Path, seed: int) -> dict[str, np.ndarray]:
    b = study.config["primary_budget"]
    base = fit_base(study, seed)
    order = rank_all(study, base, seed, methods=["failure"], budget=b)["failure"]
    index = np.concatenate((base.roles.initial, order.indices))
    x = study.features[index]
    p = apply_temperature(base.head.logits(x), base.temperature)
    membership = order.model.membership(x, p)
    weights = failure_weights(membership, order.evidence)
    record = directory / "acquisition" / f"seed-{seed}.npz"
    with np.load(record, allow_pickle=False) as raw:
        np.testing.assert_array_equal(study.ids[base.roles.initial], raw["initial_ids"])
        np.testing.assert_array_equal(study.ids[order.indices], raw["failure_ids"][:b])
        np.testing.assert_array_equal(membership[-b:].argmax(1), raw["failure_slices"][:b])
        check = LinearHead(study.classes, l2=study.config["l2"]).fit(
            x, study.labels[index], weights=weights
        )
        np.testing.assert_allclose(
            check.parameters_, raw[f"slice_{b}_parameters"], rtol=1e-10, atol=1e-10
        )
    key = f"{study.name}_{seed}"
    return {
        key + "_ids": study.ids[index],
        key + "_membership": membership,
        key + "_weights": weights,
    }


def run(data: Path, results: Path) -> None:
    arrays = {}
    for name in ("waterbirds", "cifar10", "clinc150"):
        directory = results / name
        cfg = json.loads((directory / "config.json").read_text())
        study = Study(cfg, data)
        for seed in cfg["seeds"]:
            arrays.update(trace(study, directory, seed))
        print(name, "matched", len(cfg["seeds"]), "slice-weighted fits", flush=True)
    path = results / "verification" / "transfer.npz"
    with atomic_output(path) as output:
        np.savez_compressed(output, **arrays)
    save_json(
        path.with_suffix(".json"),
        {
            "raw_sha256": file_digest(path),
            "source": "Post-study replay of frozen audits and selected prefixes",
            "arrays": {k: list(v.shape) for k, v in arrays.items()},
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path(".local/data"))
    cli.add_argument("--results", type=Path, default=Path(".local/replay"))
    args = cli.parse_args()
    run(args.data, args.results)

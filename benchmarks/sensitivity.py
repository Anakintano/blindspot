"""Paired Waterbirds sensitivity across fixed test groups and randomization seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .common import file_digest, save_json


def bootstrap(
    correct: np.ndarray, groups: np.ndarray, repeats: int, seed: int
) -> dict[str, np.ndarray]:
    """From [policy, seed, example] to [draw, contrast, metric] in each resampling scheme."""
    a, g = np.asarray(correct), np.asarray(groups)
    if (
        a.ndim != 3
        or a.shape[0] < 2
        or min(a.shape) < 1
        or g.shape != (a.shape[-1],)
        or not np.isin(a, [0, 1]).all()
        or repeats < 1
    ):
        raise ValueError("provide aligned binary outcomes for two or more policies")
    rng = np.random.default_rng(seed)
    shape = (repeats, *a.shape[:2])
    overall = np.zeros(shape)
    worst = np.ones(shape)
    for i in np.unique(g):
        # Joint correctness vectors treat all policies and seeds on one image as a unit.
        values = a[:, :, g == i].reshape(-1, int((g == i).sum())).T
        profiles, counts = np.unique(values, axis=0, return_counts=True)
        n = len(values)
        for b in range(0, repeats, 256):
            part = slice(b, b + 256)
            weights = rng.multinomial(n, counts / n, size=min(256, repeats - b))
            hits = (weights.astype(float) @ profiles.astype(float)).reshape(-1, *a.shape[:2])
            overall[part] += hits / len(g)
            worst[part] = np.minimum(worst[part], hits / n)
    stats = np.stack((overall, worst), axis=-1)
    delta = stats[:, :1] - stats[:, 1:]
    seed_draws = rng.integers(0, a.shape[1], size=(repeats, 1, a.shape[1], 1))
    crossed = np.take_along_axis(delta, seed_draws, axis=2)
    return {"images": delta.mean(2), "images_and_seeds": crossed.mean(2)}


def run(root: Path, repeats: int, seed: int) -> None:
    cfg = json.loads((root / "config.json").read_text())
    if cfg["dataset"] != "waterbirds":
        raise ValueError("expected the Waterbirds study")
    strategies = ["failure", "random", "entropy"]
    b = cfg["primary_budget"]
    group = ids = labels = None
    outcomes = []
    for s in cfg["seeds"]:
        with (
            np.load(root / "audit" / f"seed-{s}.npz", allow_pickle=False) as audit,
            np.load(root / "acquisition" / f"seed-{s}.npz", allow_pickle=False) as fits,
        ):
            if group is None:
                ids, group, labels = audit["test_ids"], audit["test_group"], audit["test_y"]
            np.testing.assert_array_equal(audit["test_ids"], ids)
            np.testing.assert_array_equal(audit["test_group"], group)
            np.testing.assert_array_equal(audit["test_y"], labels)
            np.testing.assert_array_equal(fits["test_ids"], ids)
            outcomes.append([fits[f"{m}_{b}_pred"] == labels for m in strategies])
    raw = bootstrap(np.array(outcomes).transpose(1, 0, 2), group, repeats, seed)
    path = root / "sensitivity.npz"
    np.savez_compressed(path, **raw)
    report = {
        "seed": seed,
        "repeats": repeats,
        "raw_sha256": file_digest(path),
        "contrasts": ["failure - random", "failure - entropy"],
        "metrics": ["overall", "worst"],
    }
    for label, values in raw.items():
        report[label] = {
            m: {
                metric: np.quantile(values[:, i, j], [0.025, 0.5, 0.975]).tolist()
                for j, metric in enumerate(report["metrics"])
            }
            for i, m in enumerate(report["contrasts"])
        }
    save_json(root / "sensitivity.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/waterbirds"))
    p.add_argument("--repeats", type=int, default=5000)
    p.add_argument("--seed", type=int, default=1942)
    args = p.parse_args()
    run(args.root, args.repeats, args.seed)

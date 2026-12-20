"""Held-out slice and fine-intent association conditional on the classification target."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from blindspot.discovery import METHODS

from .common import file_digest, save_json


def _codes(*columns: np.ndarray) -> tuple[np.ndarray, ...]:
    if not columns or any(
        np.shape(a) != np.shape(columns[0]) or np.ndim(a) != 1 or np.size(a) == 0 for a in columns
    ):
        raise ValueError("need aligned, nonempty columns")
    return tuple(np.unique(a, return_inverse=True)[1].astype(np.int64) for a in columns)


def _entropy(x: np.ndarray) -> float:
    # Sparse tuple codes need not have small consecutive indices.
    if x.max() > max(100000, 8 * len(x)):
        n = np.unique(x, return_counts=True)[1]
    else:
        n = np.bincount(x)
        n = n[n > 0]
    p = n / len(x)
    return -float(p @ np.log(p))


def _terms(a: np.ndarray, b: np.ndarray, d: np.ndarray) -> tuple[float, np.ndarray]:
    ax = d * (a.max() + 1) + a
    cardinality = b.max() + 1
    offset = _entropy(ax) + _entropy(d * cardinality + b) - _entropy(d)
    return offset, ax * cardinality


def conditional_mi(slices: np.ndarray, intents: np.ndarray, domains: np.ndarray) -> float:
    """Plugin I(S;I|D) in nats. No requirement that intents nest under domains."""
    a, b, d = _codes(slices, intents, domains)
    offset, joint = _terms(a, b, d)
    return max(0.0, offset - _entropy(joint + b))


def permutation_test(
    slices: np.ndarray, intents: np.ndarray, domains: np.ndarray, *, seed: int, repeats: int = 499
):
    if repeats < 1:
        raise ValueError("positive permutation count required")
    a, b, d = _codes(slices, intents, domains)
    offset, joint = _terms(a, b, d)
    observed = max(0.0, offset - _entropy(joint + b))
    strata = [np.flatnonzero(d == i) for i in np.unique(d)]
    rng = np.random.default_rng(seed)
    draws = np.empty(repeats)
    shuffled = np.empty_like(b)
    for i in range(repeats):
        for index in strata:
            shuffled[index] = rng.permutation(b[index])
        # Within-domain shuffling preserves H(S,D), H(I,D) and H(D).
        draws[i] = max(0.0, offset - _entropy(joint + shuffled))
    record = {
        "observed": observed,
        "repeats": repeats,
        "seed": seed,
        "null_mean": float(draws.mean()),
        "null_q95": float(np.quantile(draws, 0.95)),
        "excess": float(observed - draws.mean()),
        "p_value": float((1 + np.count_nonzero(draws >= observed - 1e-12)) / (repeats + 1)),
    }
    return record, draws


def run(root: Path) -> None:
    cfg = json.loads((root / "config.json").read_text())
    if cfg["dataset"] != "clinc150":
        raise ValueError("expected CLINC150 audit")
    stats = {}
    permutations = {}
    for seed in cfg["seeds"]:
        info = json.loads((root / "audit" / f"seed-{seed}.json").read_text())
        with np.load(root / "audit" / f"seed-{seed}.npz", allow_pickle=False) as raw:
            groups, domain = raw["test_group"], raw["test_y"]
            by_method = {}
            for method in METHODS:
                labels = raw[method + "_test"]
                status = np.array(
                    [s["status"] == "confirmed" for s in info["discovery"][method]["confirmation"]]
                )
                by_method[method] = {}
                for kind, x in [("partition", labels), ("flag", status[labels])]:
                    row, null = permutation_test(x, groups, domain, seed=10000 + seed)
                    by_method[method][kind] = row
                    permutations[f"{method}_{kind}_{seed}"] = null
            stats[str(seed)] = by_method
            print(f"Seed {seed} aware", by_method["aware"], flush=True)
    path = root / "permutations.npz"
    np.savez_compressed(path, **permutations)
    save_json(
        root / "semantics.json",
        {"raw_sha256": file_digest(path), "units": "nats", "results": stats},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/clinc150"))
    run(parser.parse_args().root)

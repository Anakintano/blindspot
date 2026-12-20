"""Explicit role assignment and evaluation-only metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .core import Int, indices, positive_int
from .statistics import wilson


@dataclass(frozen=True)
class Partition:
    """Disjoint row indices, checked before training or evaluation."""

    initial: Int
    tune: Int
    pool: Int
    calibration: Int
    discovery: Int
    confirmation: Int
    test: Int

    def __post_init__(self) -> None:
        arrays = list(vars(self).values())
        if any(
            a.ndim != 1 or a.dtype.kind not in "iu" or not len(a) or np.any(a < 0) for a in arrays
        ):
            raise ValueError("all partitions must contain valid row indices")
        rows = np.concatenate(arrays)
        if len(np.unique(rows)) != len(rows):
            raise ValueError("partitions overlap")
        for key, a in vars(self).items():
            copy = np.array(a, dtype=np.int64, copy=True)
            copy.flags.writeable = False
            object.__setattr__(self, key, copy)


def split_roles(
    source: ArrayLike, *, seed: int, initial: int, tune: int, calibration: int, discovery: int
) -> Partition:
    """Shuffle within official train/validation partitions. Never permute official test."""
    values = np.asarray(source)
    split = indices(values, values.size, 3, "source splits")
    for count in [initial, tune, calibration, discovery]:
        positive_int(count, "partition size")
    rng = np.random.default_rng(seed)
    train = rng.permutation(np.flatnonzero(split == 0))
    val = rng.permutation(np.flatnonzero(split == 1))
    return Partition(
        train[:initial],
        train[initial : initial + tune],
        train[initial + tune :],
        val[:calibration],
        val[calibration : calibration + discovery],
        val[calibration + discovery :],
        np.flatnonzero(split == 2),
    )


def group_metrics(labels: ArrayLike, predictions: ArrayLike, groups: ArrayLike) -> dict[str, Any]:
    """Accuracy by known evaluation group and unweighted row-level overall accuracy."""
    y, p, g = map(np.asarray, (labels, predictions, groups))
    if y.ndim != 1 or not len(y) or y.shape != p.shape or g.shape != p.shape:
        raise ValueError("expected aligned nonempty label, prediction and group vectors")
    correct = y == p
    result: dict[str, Any] = {}
    rates = []
    for group in np.unique(g):
        mask = g == group
        hits = int(correct[mask].sum())
        count = int(mask.sum())
        rates.append(hits / count)
        result[str(group)] = {
            "correct": hits,
            "n": count,
            "accuracy": hits / count,
            "ci": wilson(hits, count),
        }
    return {"overall": float(correct.mean()), "worst": min(rates), "groups": result}


def recovery(flagged: ArrayLike, target: ArrayLike) -> dict[str, float | int | None]:
    """Recovery of a prespecified evaluation concept by the union of confirmed slices."""
    flag, truth = np.asarray(flagged), np.asarray(target)
    if (
        flag.ndim != 1
        or not len(flag)
        or flag.shape != truth.shape
        or flag.dtype.kind != "b"
        or truth.dtype.kind != "b"
    ):
        raise ValueError("use aligned nonempty boolean flag and target vectors")
    tp = int((flag & truth).sum())
    fp = int((flag & ~truth).sum())
    fn = int((~flag & truth).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "coverage": float(flag.mean()),
    }

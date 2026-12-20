"""Predictive uncertainty, proper scores, reliability and temperature scaling."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .core import (
    Float,
    indices,
    matrix,
    positive_int,
    scale_logits,
    softmax,
    validate_probabilities,
)

Bin = dict[str, int | float | None]


def uncertainty(values: ArrayLike) -> dict[str, Float]:
    """Return entropy in nats, maximum probability and the top-two probability gap."""
    p = validate_probabilities(values)
    top = np.partition(p, -2, axis=1)[:, -2:]
    return {
        "entropy": -(p * np.log(np.maximum(p, np.finfo(float).tiny))).sum(1),
        "max_probability": top[:, 1],
        "margin": top[:, 1] - top[:, 0],
    }


def reliability(values: ArrayLike, labels: ArrayLike, bins: int = 10) -> list[Bin]:
    """Equal-width top-label bins [a,b), including 1 in the last bin."""
    positive_int(bins, "bins")
    p = validate_probabilities(values)
    y = indices(labels, *p.shape)
    prob = p.max(1)
    b = np.minimum((prob * bins).astype(int), bins - 1)
    counts = np.bincount(b, minlength=bins)
    sums = np.bincount(b, weights=prob, minlength=bins)
    hits = np.bincount(b, weights=(p.argmax(1) == y).astype(float), minlength=bins)
    return [
        {
            "low": i / bins,
            "high": (i + 1) / bins,
            "n": int(n),
            "confidence": float(sums[i] / n) if n else None,
            "accuracy": float(hits[i] / n) if n else None,
        }
        for i, n in enumerate(counts)
    ]


def metrics(values: ArrayLike, labels: ArrayLike, bins: int = 10) -> dict[str, float]:
    """Multiclass Brier score sums over classes. NLL uses a float64 probability floor."""
    p = validate_probabilities(values)
    y = indices(labels, *p.shape)
    true_prob = p[np.arange(len(p)), y]
    ece = sum(
        (b["n"] or 0) * abs((b["confidence"] or 0) - (b["accuracy"] or 0))
        for b in reliability(p, y, bins)
    ) / len(p)
    residual = p.copy()
    residual[np.arange(len(p)), y] -= 1
    return {
        "accuracy": float((p.argmax(1) == y).mean()),
        "nll": float(-np.log(np.maximum(true_prob, np.finfo(float).tiny)).mean()),
        "brier": float(np.square(residual).sum() / len(p)),
        "ece": float(ece),
    }


def apply_temperature(logits: ArrayLike, temperature: float) -> Float:
    return softmax(scale_logits(logits, temperature))


def calibrate(logits: ArrayLike, labels: ArrayLike) -> float:
    """Minimize calibration NLL by bisection on inverse temperature in [.01,100]."""
    z = matrix(logits, "logits")
    y = indices(labels, *z.shape)
    if z.shape[1] < 2:
        raise ValueError("calibration requires at least two classes")
    # Only rescale the derivative in extreme cases. Its sign and root are
    # invariant to a common positive scalar, unlike the probabilities.
    original = z
    bound = 4 * max(100, len(z))
    divisor = bound if np.abs(z).max() > np.finfo(float).max / bound else 1
    if divisor > 1:
        z = z / divisor
    z = z - z.max(1, keepdims=True)
    true = z[np.arange(len(z)), y]

    def derivative(beta: float) -> float:
        p = softmax(z * beta) if divisor == 1 else apply_temperature(original, 1 / beta)
        return float(np.mean((p * z).sum(1) - true))

    if abs(derivative(1.0)) < 1e-14 / divisor:
        return 1.0
    lo, hi = 0.01, 100.0
    if derivative(lo) >= 0:
        return 1 / lo
    if derivative(hi) <= 0:
        return 1 / hi
    for _ in range(55):
        mid = (lo + hi) / 2
        if derivative(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 2 / (lo + hi)

"""Independent confirmation for a frozen family of non-overlapping slices."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import hypergeom

from .core import DEFAULT_SLICES, Float, SliceConfig, indices, number, positive_int

Interval = tuple[float, float]


def _counts(hits: int, n: int) -> tuple[int, int]:
    hits, n = positive_int(hits, "hits", 0), positive_int(n, "n")
    if hits > n:
        raise ValueError("hits cannot exceed sample size")
    return hits, n


def wilson(hits: int, n: int, confidence: float = 0.95) -> Interval:
    """Marginal score interval including at zero and full success."""
    hits, n = _counts(hits, n)
    confidence = number(confidence, "confidence")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    # Compute the smaller tail directly. The upper quantile can round to 1.
    z = -NormalDist().inv_cdf((1 - confidence) / 2)
    p = hits / n
    center = p + z * z / (2 * n)
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    factor = 1 + z * z / n
    low = 0.0 if hits == 0 else max(0.0, float((center - radius) / factor))
    high = 1.0 if hits == n else min(1.0, float((center + radius) / factor))
    return low, high


def bootstrap_difference(
    hits: int,
    n: int,
    other_hits: int,
    m: int,
    *,
    seed: int = 0,
    resamples: int = 2000,
    confidence: float = 0.95,
) -> Interval:
    """Stratified empirical percentile interval. Binary bootstrap sums are binomial."""
    hits, n = _counts(hits, n)
    other_hits, m = _counts(other_hits, m)
    resamples = positive_int(resamples, "resamples")
    confidence = number(confidence, "confidence")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    rng = np.random.default_rng(seed)
    draws = (
        rng.binomial(n, hits / n, resamples) / n - rng.binomial(m, other_hits / m, resamples) / m
    )
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(draws, [tail, 1 - tail])
    return float(lower), float(upper)


def holm(p_values: ArrayLike) -> Float:
    """Holm step-down adjusted p-values in original order."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or len(p) == 0 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("supply a nonempty vector of p-values in [0,1]")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


@dataclass(frozen=True)
class SliceEvidence:
    """Uncertainty and counts on confirmation rows, including unsupported slices."""

    group: int
    n: int
    errors: int
    error_rate: float | None
    ci: Interval | None
    baseline: float
    complement: float | None
    difference: float | None
    difference_ci: Interval | None
    p_value: float
    adjusted_p: float
    status: str

    @property
    def confirmed(self) -> bool:
        return self.status == "confirmed"


def validate(
    assignments: ArrayLike,
    errors: ArrayLike,
    config: SliceConfig = DEFAULT_SLICES,
    *,
    seed: int = 0,
) -> list[SliceEvidence]:
    """Test elevated error against the disjoint complement, correcting all k groups."""
    ids = np.asarray(assignments)
    if ids.ndim != 1 or not len(ids):
        raise ValueError("confirmation assignments must be a nonempty vector")
    g = indices(ids, len(ids), config.k, "groups")
    raw = np.asarray(errors)
    e = indices(raw.astype(int) if raw.dtype.kind == "b" else raw, len(g), 2, "errors")
    counts = np.bincount(g, minlength=config.k)
    failed = np.bincount(g[e == 1], minlength=config.k)
    total = int(e.sum())
    size = len(g)
    ok = (counts >= config.min_support) & (size - counts >= config.min_support)
    # The conditional one-sided Fisher p-value is Pr[Hypergeom(N,E,n) >= observed].
    p = np.ones(config.k)
    if ok.any():
        p[ok] = hypergeom.sf(failed[ok] - 1, size, total, counts[ok])
    adjusted = holm(p)
    result = []
    for j in range(config.k):
        n, miss = int(counts[j]), int(failed[j])
        m = size - n
        rate = miss / n if n else None
        complement = (total - miss) / m if m else None
        diff = rate - complement if rate is not None and complement is not None else None
        status = "unconfirmed" if ok[j] else "insufficient"
        if ok[j] and diff is not None and diff > 0 and adjusted[j] <= config.alpha:
            status = "confirmed"
        ci = wilson(miss, n) if n else None
        contrast = (
            bootstrap_difference(
                miss, n, total - miss, m, seed=seed + j, resamples=config.bootstrap
            )
            if n and m
            else None
        )
        result.append(
            SliceEvidence(
                j,
                n,
                miss,
                rate,
                ci,
                total / size,
                complement,
                diff,
                contrast,
                float(p[j]),
                float(adjusted[j]),
                status,
            )
        )
    return result

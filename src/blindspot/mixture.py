"""Seeded k-means and constrained diagonal mixture EM, implemented in NumPy."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .core import Float, Int, indices, matrix, number, positive_int


def logsumexp_rows(values: ArrayLike) -> Float:
    """Stable log partition for each row of finite log scores."""
    a = matrix(values, "log scores")
    high = a.max(axis=1)
    with np.errstate(over="ignore", under="ignore"):
        return high + np.log(np.exp(a - high[:, None]).sum(axis=1))


def _mean_objective(score: Float) -> float:
    """Avoid overflow in the reduction even for a finite per-row log score."""
    scale = float(np.max(np.abs(score)))
    if scale >= np.finfo(float).max / len(score):
        return float((score / scale).mean()) * scale
    return float(score.mean())


def gaussian_log_pdf(values: ArrayLike, means: ArrayLike, variances: ArrayLike) -> Float:
    """n by k diagonal Gaussian log densities without an n × k × d temporary."""
    x, mu, var = matrix(values), matrix(means, "means"), matrix(variances, "variances")
    if mu.shape != var.shape or mu.shape[1] != x.shape[1] or (var <= 0).any():
        raise ValueError("incompatible shapes or nonpositive diagonal variances")
    norm = -0.5 * (x.shape[1] * np.log(2 * np.pi) + np.log(var).sum(1))
    out = np.empty((len(x), len(mu)))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for j in range(len(mu)):
            diff = x - mu[j]
            if var[j].min() < np.finfo(float).tiny:
                # For a subnormal variance its reciprocal may overflow even
                # when the standardized residual is small and well defined.
                diff /= np.sqrt(var[j])
                out[:, j] = norm[j] - 0.5 * np.einsum("ij,ij->i", diff, diff)
            else:
                out[:, j] = norm[j] - 0.5 * np.einsum("ij,j,ij->i", diff, 1 / var[j], diff)
    if not np.isfinite(out).all():
        raise ValueError(
            "Gaussian log density outside float64 range. Rescale inputs or raise the variance floor."
        )
    return out


def squared_distances(x: Float, centers: Float) -> Float:
    """Squared Euclidean distances to centers using centered differences."""
    result = np.empty((len(x), len(centers)))
    for j, c in enumerate(centers):
        delta = x - c
        result[:, j] = np.einsum("ij,ij->i", delta, delta)
    return result


def kmeans(values: ArrayLike, k: int, seed: int = 0, max_iter: int = 50) -> Float:
    """D² seeding and Lloyd updates, reseeding empty centers at farthest rows."""
    x = matrix(values)
    positive_int(k, "k")
    positive_int(max_iter, "max_iter")
    if k > len(x):
        raise ValueError("k cannot exceed the number of discovery rows")
    rng = np.random.default_rng(positive_int(seed, "seed", 0))
    picks = [int(rng.integers(len(x)))]
    best = np.full(len(x), np.inf)
    for _ in range(1, k):
        best = np.minimum(best, np.square(x - x[picks[-1]]).sum(1))
        total = best.sum()
        if total > 0:
            picks.append(int(rng.choice(len(x), p=best / total)))
        else:
            picks.append(next(i for i in range(len(x)) if i not in picks))
    centers = x[picks].copy()
    for _ in range(max_iter):
        distances = squared_distances(x, centers)
        group = distances.argmin(1)
        closest = distances.min(1)
        updated = np.empty_like(centers)
        for j in range(k):
            mask = group == j
            if mask.any():
                updated[j] = x[mask].mean(0)
            else:
                idx = closest.argmax()
                updated[j] = x[idx]
                closest[idx] = -1
        if np.array_equal(updated, centers):
            break
        centers = updated
    return centers


class DiagonalGMM:
    """Constrained EM with an optional powered Bernoulli error channel during fitting.

    Assignment drops the auxiliary observation and uses only the Gaussian and
    prior factors. This is a chosen transfer rule. The powered objective is
    generally unnormalized, so exact marginalization could give a different result.
    """

    def __init__(
        self,
        k: int,
        *,
        variance_floor: float = 1e-3,
        error_weight: float = 0,
        max_iter: int = 100,
        tol: float = 1e-6,
        seed: int = 0,
    ):
        self.k = positive_int(k, "k")
        self.seed = positive_int(seed, "seed", 0)
        self.max_iter = positive_int(max_iter, "max_iter")
        self.tol = number(tol, "tol")
        self.variance_floor = number(variance_floor, "variance_floor")
        self.error_weight = number(error_weight, "error_weight")
        if self.tol <= 0 or self.variance_floor <= 0 or self.error_weight < 0:
            raise ValueError("tol and variance_floor must be positive, error_weight nonnegative")

    means_: Float
    variances_: Float

    def _maximize(self, x: Float, r: Float, e: Int | None) -> None:
        # Center first. E[X²] - E[X]² suffers catastrophic cancellation at large offsets.
        mass = r.sum(0)
        inactive = mass < 1e-12
        denom = np.where(inactive, 1, mass)
        origin = x.mean(0)
        centers = origin + r.T @ (x - origin) / denom[:, None]
        var = np.empty_like(centers)
        for j in range(self.k):
            if inactive[j]:
                centers[j] = self.means_[j]
                var[j] = self.variances_[j]
            else:
                diff = x - centers[j]
                var[j] = np.einsum("i,ij,ij->j", r[:, j], diff, diff) / mass[j]
        self.means_ = centers
        self.variances_ = np.maximum(var, self.variance_floor)
        weights = np.maximum(mass, 1e-12)
        self.weights_ = weights / weights.sum()
        if e is not None:
            self.error_rates_ = np.clip(np.where(inactive, 0.5, (r.T @ e) / denom), 1e-6, 1 - 1e-6)

    def _scores(self, x: Float) -> Float:
        if not hasattr(self, "weights_"):
            raise RuntimeError("fit a mixture before inference")
        return gaussian_log_pdf(x, self.means_, self.variances_) + np.log(self.weights_)

    def _expect(self, x: Float, e: Int | None = None) -> tuple[Float, Float]:
        scores = self._scores(x)
        if e is not None and self.error_weight:
            factor = np.where(
                e[:, None] == 1, np.log(self.error_rates_), np.log1p(-self.error_rates_)
            )
            with np.errstate(over="ignore"):
                scores += self.error_weight * factor
            if not np.isfinite(scores).all():
                raise ValueError("weighted log score outside float64 range. Reduce error_weight.")
        # Normalize shifted scores directly to avoid cancellation when all are very negative.
        with np.errstate(over="ignore", under="ignore"):
            shifted = scores - scores.max(1, keepdims=True)
            r = np.exp(shifted)
        r /= r.sum(1, keepdims=True)
        return r, logsumexp_rows(scores)

    def fit(self, values: ArrayLike, errors: ArrayLike | None = None) -> DiagonalGMM:
        x = matrix(values)
        if self.error_weight and errors is None:
            raise ValueError("the auxiliary objective requires discovery errors")
        e = None
        if errors is not None:
            raw = np.asarray(errors)
            e = indices(raw.astype(int) if raw.dtype.kind == "b" else raw, len(x), 2, "errors")
        self.means_ = kmeans(x, self.k, self.seed)
        self.variances_ = np.tile(np.maximum(x.var(0), self.variance_floor), (self.k, 1))
        self.error_rates_ = np.full(self.k, 0.5)
        group = squared_distances(x, self.means_).argmin(1)
        self._maximize(x, np.eye(self.k)[group], e)
        r, score = self._expect(x, e)
        self.history_ = [_mean_objective(score)]
        self.converged_ = False
        for _ in range(self.max_iter):
            self._maximize(x, r, e)
            r, score = self._expect(x, e)
            self.history_.append(_mean_objective(score))
            if abs(self.history_[-1] - self.history_[-2]) <= self.tol:
                self.converged_ = True
                break
        self.n_iter_ = len(self.history_) - 1
        return self

    def posterior(self, values: ArrayLike) -> Float:
        """Return normalized feature-only responsibilities, without observing errors."""
        return self._expect(matrix(values))[0]

    def score_samples(self, values: ArrayLike) -> Float:
        """Feature-only log density at every observation."""
        return logsumexp_rows(self._scores(matrix(values)))

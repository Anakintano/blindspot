"""Reproducible class-weighted and sample-weighted softmax heads on fixed features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize

from .core import Float, Int, indices, number, positive_int, softmax
from .embeddings import unit_rows
from .files import atomic_output


def objective(
    theta: Float, x: Float, y: Int, weights: Float, l2: float, classes: int
) -> tuple[float, Float]:
    """Average weighted multinomial log loss and exact gradient, intercept unpenalized."""
    w = theta.reshape(-1, classes)
    z = x @ w[:-1] + w[-1]
    z -= z.max(1, keepdims=True)
    ex = np.exp(z)
    partition = ex.sum(1)
    row = np.arange(len(x))
    loss = weights @ (np.log(partition) - z[row, y]) + 0.5 * l2 * np.square(w[:-1]).sum()
    residual = ex / partition[:, None]
    residual[row, y] -= 1
    residual *= weights[:, None]
    grad = np.empty_like(w)
    grad[:-1] = x.T @ residual + l2 * w[:-1]
    grad[-1] = residual.sum(0)
    return float(loss), grad.ravel()


def class_weights(labels: ArrayLike, classes: int) -> Float:
    """Inverse frequency weights with mean one when all classes occur."""
    y = np.asarray(labels)
    y = indices(y, y.size, positive_int(classes, "classes", 2))
    counts = np.bincount(y, minlength=classes)
    if np.any(counts == 0):
        raise ValueError("every class must occur in the training data")
    return len(y) / (classes * counts[y])


class LinearHead:
    """Regularized linear classifier with deterministic zero initialization and L-BFGS."""

    parameters_: Float

    def __init__(self, classes: int, *, l2: float = 0.001, max_iter: int = 300):
        self.classes = positive_int(classes, "classes", 2)
        self.l2 = number(l2, "l2")
        self.max_iter = positive_int(max_iter, "max_iter")
        if self.l2 <= 0:
            raise ValueError("l2 must be positive")

    def fit(
        self,
        embeddings: ArrayLike,
        labels: ArrayLike,
        *,
        weights: ArrayLike | None = None,
        initial: LinearHead | None = None,
        validation: tuple[ArrayLike, ArrayLike] | None = None,
        patience: int = 8,
    ) -> LinearHead:
        """Fit ERM or a reweighted head. Optional validation selects the best iterate."""
        x = unit_rows(embeddings)
        y = indices(labels, len(x), self.classes)
        weights_arr = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
        if (
            weights_arr.shape != (len(x),)
            or not np.isfinite(weights_arr).all()
            or (weights_arr < 0).any()
        ):
            raise ValueError("weights must be a finite nonnegative vector")
        largest = weights_arr.max()
        if not largest:
            raise ValueError("every class needs positive total training weight")
        # Preserve the ordinary arithmetic path, but rescale first when valid
        # individual weights might overflow their sum.
        if largest >= np.finfo(float).max / len(weights_arr):
            weights_arr = weights_arr / largest
        normalized = weights_arr / weights_arr.sum()
        if np.any(np.bincount(y, weights=normalized, minlength=self.classes) <= 0):
            raise ValueError("every class needs positive total training weight after normalization")
        if initial is not None and (
            not isinstance(initial, LinearHead)
            or not hasattr(initial, "parameters_")
            or not np.isfinite(initial.parameters_).all()
        ):
            raise ValueError("initial checkpoint must be a fitted head with finite coefficients")
        start = (
            np.zeros((x.shape[1] + 1, self.classes))
            if initial is None
            else initial.parameters_.copy()
        )
        if start.shape != (x.shape[1] + 1, self.classes):
            raise ValueError("initial checkpoint must match feature and class widths")
        best = None
        best_loss = np.inf
        stale = 0
        positive_int(patience, "patience")
        if validation is not None:
            vx = unit_rows(validation[0])
            vy = indices(validation[1], len(vx), self.classes)
            if vx.shape[1] != x.shape[1]:
                raise ValueError("validation and training dimensions differ")

        def observe(theta: Float) -> None:
            nonlocal best, best_loss, stale
            if validation is None:
                return
            loss, _ = objective(theta, vx, vy, np.full(len(vx), 1 / len(vx)), 0.0, self.classes)
            if loss < best_loss - 1e-10:
                best = theta.copy()
                best_loss = loss
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    raise StopIteration

        if validation is not None:
            observe(start.ravel())
        outcome = minimize(
            objective,
            start.ravel(),
            args=(x, y, normalized, self.l2, self.classes),
            method="L-BFGS-B",
            jac=True,
            callback=observe if validation is not None else None,
            options={"maxiter": self.max_iter, "ftol": 1e-13, "gtol": 1e-9, "maxls": 50},
        )
        if not np.isfinite(outcome.fun) or not np.isfinite(outcome.x).all():
            raise ArithmeticError("head optimization returned non-finite parameters")
        self.parameters_ = (best if best is not None else outcome.x).reshape(start.shape).copy()
        self.iterations_ = int(outcome.nit)
        self.early_stopped_ = bool(stale >= patience)
        self.converged_ = bool(outcome.success)
        self.status_ = str(outcome.message)
        return self

    def logits(self, embeddings: ArrayLike) -> Float:
        if not hasattr(self, "parameters_"):
            raise RuntimeError("fit or load a head before inference")
        x = unit_rows(embeddings)
        if x.shape[1] + 1 != len(self.parameters_):
            raise ValueError("feature width differs from training")
        return x @ self.parameters_[:-1] + self.parameters_[-1]

    def predict_proba(self, embeddings: ArrayLike) -> Float:
        return softmax(self.logits(embeddings))

    def save(self, path: str | Path) -> None:
        """Save numerical coefficients and model settings with no executable objects."""
        if not hasattr(self, "parameters_"):
            raise RuntimeError("fit or load a head before saving")
        with atomic_output(Path(path)) as f:
            np.savez_compressed(
                f,
                parameters=self.parameters_,
                l2=self.l2,
                iterations=self.iterations_,
                converged=self.converged_,
                early_stopped=self.early_stopped_,
                status=self.status_,
            )

    @classmethod
    def load(cls, path: str | Path) -> LinearHead:
        """Load a trusted local numerical checkpoint with pickle disabled."""
        with np.load(path, allow_pickle=False) as a:
            w = np.asarray(a["parameters"], dtype=float)
            if w.ndim != 2 or len(w) < 2 or not np.isfinite(w).all():
                raise ValueError("invalid coefficients")
            head = cls(w.shape[1], l2=float(a["l2"]))
            head.parameters_ = w
            head.iterations_ = int(a["iterations"])
            head.converged_ = bool(a["converged"])
            head.early_stopped_ = bool(a["early_stopped"])
            head.status_ = str(a["status"])
        return head

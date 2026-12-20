"""Discovery-only transforms and transferable slice assignments."""

from __future__ import annotations

import hashlib
from copy import deepcopy

import numpy as np
from numpy.typing import ArrayLike

from .core import (
    DEFAULT_SLICES,
    Batch,
    Float,
    SliceConfig,
    matrix,
    positive_int,
    validate_probabilities,
)
from .embeddings import PCA, unit_rows
from .mixture import DiagonalGMM, kmeans, squared_distances
from .uncertainty import uncertainty

METHODS = ("aware", "gmm", "kmeans", "errors", "random")


class Discoverer:
    """Learn a partition once. Membership requires only predictive and feature inputs."""

    def __init__(self, config: SliceConfig = DEFAULT_SLICES, method: str = "aware", seed: int = 0):
        if method not in METHODS:
            raise ValueError(f"unknown discovery method, choose from {METHODS}")
        self.config = config
        self.method = method
        self.seed = positive_int(seed, "seed", 0)

    def _project(self, x: Float, p: Float) -> Float:
        z = unit_rows(x)
        if self.pca_ is not None:
            z = self.pca_.transform(z)
        if self.config.confidence_feature:
            entropy = uncertainty(p)["entropy"] / np.log(p.shape[1])
            z = np.column_stack((z, entropy))
        return z

    def fit(self, discovery: Batch) -> Discoverer:
        """Only this partition can determine axes, scales and component parameters."""
        return self._cluster(discovery, self._prepare(discovery))

    def _prepare(self, discovery: Batch) -> Float:
        c = self.config
        if len(discovery) < c.k:
            raise ValueError("provide at least k discovery examples")
        x, p = discovery.embeddings, discovery.probabilities
        self.width_ = x.shape[1]
        self.classes_ = p.shape[1]
        self.pca_ = (
            None
            if c.dimensions is None
            else PCA(min(c.dimensions, len(x) - 1, self.width_)).fit(unit_rows(x))
        )
        raw = self._project(x, p)
        self.mean_ = raw.mean(0)
        self.scale_ = raw.std(0)
        self.scale_[self.scale_ < 1e-10] = 1.0
        return (raw - self.mean_) / self.scale_

    def _cluster(self, discovery: Batch, z: Float) -> Discoverer:
        c = self.config
        self.fallback_ = False
        self.mixture_: DiagonalGMM | None = None
        if self.method in ("aware", "gmm"):
            weight = c.error_weight if self.method == "aware" else 0.0
            self.mixture_ = DiagonalGMM(
                c.k,
                seed=self.seed,
                error_weight=weight,
                variance_floor=c.variance_floor,
                max_iter=c.max_iter,
                tol=c.tol,
            ).fit(z, discovery.errors if weight else None)
        elif self.method in ("kmeans", "errors"):
            if self.method == "errors":
                errors = discovery.errors
                self.fallback_ = bool(errors.sum() < c.k)
                if not self.fallback_:
                    z = z[errors]
            self.centers_ = kmeans(z, c.k, self.seed)
        return self

    def membership(self, embeddings: ArrayLike, probabilities: ArrayLike) -> Float:
        """Soft weights for mixtures or one-hot assignments for baseline partitions."""
        if not hasattr(self, "scale_"):
            raise RuntimeError("fit discovery before assigning samples")
        x = matrix(embeddings)
        p = validate_probabilities(probabilities)
        if x.shape[1] != self.width_ or p.shape != (len(x), self.classes_):
            raise ValueError("embedding width, row count or class space differs from discovery")
        if self.method == "random":
            # Raw feature bytes, independent of batch order and labels.
            salt = f"{self.seed}/".encode()
            group = np.fromiter(
                (
                    int.from_bytes(
                        hashlib.blake2b(salt + row.astype("<f8").tobytes(), digest_size=8).digest(),
                        "little",
                    )
                    % self.config.k
                    for row in x
                ),
                dtype=np.int64,
            )
        else:
            z = (self._project(x, p) - self.mean_) / self.scale_
            if self.mixture_ is not None:
                return self.mixture_.posterior(z)
            group = squared_distances(z, self.centers_).argmin(1)
        return np.eye(self.config.k)[group]

    def diagnostics(self) -> dict[str, object]:
        model = self.mixture_
        return {
            "method": self.method,
            "dimensions": len(self.mean_) - int(self.config.confidence_feature),
            "errors_only_fallback": bool(self.fallback_),
            "converged": None if model is None else model.converged_,
            "objective": None if model is None else model.history_.copy(),
        }


def fit_family(
    discovery: Batch, config: SliceConfig = DEFAULT_SLICES, *, seed: int = 0
) -> dict[str, Discoverer]:
    """Fit all five methods with one shared SVD and independent fitted parameters."""
    prepared = Discoverer(config, seed=seed)
    z = prepared._prepare(discovery)
    family = {}
    for method in METHODS:
        model = deepcopy(prepared)
        model.method = method
        family[method] = model._cluster(discovery, z)
    return family

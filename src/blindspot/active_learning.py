"""Label-free selection from a fixed pool. Scores are specific to each strategy."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .core import Float, Int, matrix, number, positive_int, validate_probabilities
from .embeddings import unit_rows
from .statistics import SliceEvidence
from .uncertainty import uncertainty

STRATEGIES = ("random", "entropy", "margin", "diversity", "coreset", "badge", "hybrid", "failure")


@dataclass(frozen=True)
class Weights:
    """Coefficients for entropy, posterior risk, within-batch distance and anchor distance."""

    uncertainty: float = 0.35
    failure: float = 0.4
    diversity: float = 0.15
    coverage: float = 0.1

    def __post_init__(self) -> None:
        for key, value in vars(self).items():
            object.__setattr__(self, key, number(value, key))
        values = list(vars(self).values())
        if not np.isfinite(sum(values)):
            raise ValueError("acquisition coefficients must have a finite total")
        if min(values) < 0 or max(values) <= 0:
            raise ValueError("acquisition coefficients must be nonnegative with positive total")


DEFAULT_WEIGHTS = Weights()


@dataclass(frozen=True)
class Selection:
    """Pool positions in query order, each with its score at selection."""

    indices: Int
    scores: Float


def severity(evidence: Sequence[SliceEvidence], mode: str = "discount") -> Float:
    """Use only excess error in independently confirmed regions."""
    if mode not in {"discount", "raw", "lower"}:
        raise ValueError("unknown severity mode")
    values = np.zeros(len(evidence))
    for j, row in enumerate(evidence):
        if row.group != j:
            raise ValueError("evidence must be in component order")
        if row.confirmed:
            effect = row.difference or 0.0
            if mode == "lower":
                effect = (row.difference_ci or (0.0, 0.0))[0]
            values[j] = max(0.0, effect) * (1 if mode == "raw" else row.n / (row.n + 20))
    return values


def _risk(membership: ArrayLike, evidence: Sequence[SliceEvidence], mode: str) -> Float:
    m = validate_probabilities(membership)
    if m.shape[1] != len(evidence):
        raise ValueError("supply one evidence record per membership column")
    return m @ severity(evidence, mode)


def failure_weights(
    membership: ArrayLike, evidence: Sequence[SliceEvidence], strength: float = 3.0
) -> Float:
    """Positive training weights increasing with independently estimated error excess."""
    if number(strength, "strength") < 0:
        raise ValueError("strength must be nonnegative")
    return 1 + strength * _risk(membership, evidence, "discount")


def _distances(x: Float, norms: Float, center: int) -> Float:
    squared = norms + norms[center] - 2 * (x @ x[center])
    return np.sqrt(np.maximum(0, squared)) * 0.5


def nearest(x: Float, anchors: Float, block: int = 256) -> Float:
    """Distance/2 from each normalized feature to its closest normalized training row."""
    positive_int(block, "block")
    if x.shape[1] != anchors.shape[1] or not len(anchors):
        raise ValueError("anchor features must be nonempty and have the pool width")
    norms = np.einsum("ij,ij->i", x, x)
    closest = np.full(len(x), np.inf)
    for i in range(0, len(anchors), block):
        a = anchors[i : i + block]
        a2 = np.einsum("ij,ij->i", a, a)
        for j in range(0, len(x), 4096):
            part = slice(j, j + 4096)
            squared = (norms[part, None] + a2[None, :]) - 2 * (x[part] @ a.T)
            closest[part] = np.minimum(closest[part], squared.min(1))
    return np.sqrt(np.maximum(0, closest)) * 0.5


def badge_distances(x: Float, residual: Float, center: int, norms: Float | None = None) -> Float:
    """Squared distances between last-layer outer products via factored dot products."""
    if norms is None:
        norms = np.einsum("ij,ij->i", x, x) * np.einsum("ij,ij->i", residual, residual)
    dots = (x @ x[center]) * (residual @ residual[center])
    return np.maximum(0, norms + norms[center] - 2 * dots)


def _badge(x: Float, p: Float, budget: int, rng: np.random.Generator) -> Selection:
    residual = p.copy()
    residual[np.arange(len(p)), p.argmax(1)] -= 1
    norms = np.einsum("ij,ij->i", x, x) * np.einsum("ij,ij->i", residual, residual)
    d2 = np.full(len(p), np.inf)
    available = np.ones(len(p), dtype=bool)
    picks = np.empty(budget, dtype=np.int64)
    scores = np.empty(budget)
    for step in range(budget):
        if step == 0:
            chosen = int(np.argmax(norms))
            scores[step] = norms[chosen]
        else:
            mass = d2.sum()
            chosen = int(
                rng.choice(len(p), p=d2 / mass)
                if mass > 1e-15
                else rng.choice(np.flatnonzero(available))
            )
            scores[step] = d2[chosen]
        picks[step] = chosen
        available[chosen] = False
        d2 = np.minimum(d2, badge_distances(x, residual, chosen, norms))
        d2[~available] = 0
    return Selection(picks, scores)


def _simple(p: Float, budget: int, strategy: str, rng: np.random.Generator) -> Selection:
    if strategy == "random":
        return Selection(rng.permutation(len(p))[:budget], np.full(budget, 1 / len(p)))
    u = uncertainty(p)
    utility = u["entropy"] / np.log(p.shape[1]) if strategy == "entropy" else 1 - u["margin"]
    order = np.argsort(-utility, kind="stable")[:budget]
    return Selection(order, utility[order])


class AcquisitionPool:
    """Reuse label-free geometry across policies with a bounded distance-row cache.

    Owns normalized arrays. The optional cache limit covers distance array payloads
    only. No n-by-n matrix is allocated. Use one instance per immutable pool.
    """

    def __init__(
        self,
        embeddings: ArrayLike,
        probabilities: ArrayLike,
        *,
        anchors: ArrayLike | None = None,
        cache_mib: int = 32,
    ):
        self._x = unit_rows(embeddings)
        self._p = validate_probabilities(probabilities)
        if len(self._x) != len(self._p):
            raise ValueError("pool rows must align")
        self._anchors = None if anchors is None else unit_rows(anchors)
        if self._anchors is not None and self._anchors.shape[1] != self._x.shape[1]:
            raise ValueError("anchor features must have the pool width")
        self._norms = np.einsum("ij,ij->i", self._x, self._x)
        self._fixed: Float | None = None
        self._capacity = positive_int(cache_mib, "cache_mib", 0) * 1024**2 // self._norms.nbytes
        self._rows: OrderedDict[int, Float] = OrderedDict()
        u = uncertainty(self._p)
        self._entropy = u["entropy"] / np.log(self._p.shape[1])

    @property
    def cached_bytes(self) -> int:
        """Current distance-row payload in bytes, excluding the base feature matrix."""
        return len(self._rows) * self._norms.nbytes

    def _distance(self, center: int) -> Float:
        if center in self._rows:
            self._rows.move_to_end(center)
            return self._rows[center]
        row = _distances(self._x, self._norms, center)
        if self._capacity:
            if len(self._rows) >= self._capacity:
                self._rows.popitem(last=False)
            self._rows[center] = row
        return row

    def _coverage(self) -> Float:
        if self._fixed is None:
            self._fixed = (
                np.ones(len(self._x)) if self._anchors is None else nearest(self._x, self._anchors)
            )
        return self._fixed

    def rank(
        self,
        budget: int,
        *,
        strategy: str = "entropy",
        membership: ArrayLike | None = None,
        evidence: Sequence[SliceEvidence] | None = None,
        seed: int = 0,
        weights: Weights = DEFAULT_WEIGHTS,
        severity_mode: str = "discount",
    ) -> Selection:
        """Start an independent selection, reusing only deterministic distances."""
        x, p = self._x, self._p
        positive_int(budget, "budget", 0)
        if len(x) != len(p) or budget > len(x):
            raise ValueError("pool rows must align and budget cannot exceed pool size")
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown acquisition strategy. Choose from {STRATEGIES}")
        rng = np.random.default_rng(positive_int(seed, "seed", 0))
        if strategy in ("random", "entropy", "margin"):
            return _simple(p, budget, strategy, rng)
        entropy = self._entropy
        if strategy == "badge":
            return _badge(x, p, budget, rng)
        distance = np.ones(len(x))
        fixed = np.zeros(len(x))
        diversity_weight = 1.0
        if strategy != "diversity":
            coverage = self._coverage()
            if strategy == "coreset":
                distance = coverage
            else:
                fixed = weights.uncertainty * entropy + weights.coverage * coverage
                diversity_weight = weights.diversity
                if strategy == "failure":
                    if membership is None or evidence is None:
                        raise ValueError(
                            "failure selection needs memberships and independent slice evidence"
                        )
                    risk = _risk(membership, evidence, severity_mode)
                    if len(risk) != len(x):
                        raise ValueError("provide one membership row per candidate")
                    fixed += weights.failure * risk
        picks = np.empty(budget, dtype=np.int64)
        scores = np.empty(budget)
        for step in range(budget):
            utility = fixed + diversity_weight * distance
            chosen = int(utility.argmax())
            picks[step] = chosen
            scores[step] = utility[chosen]
            fixed[chosen] = -np.inf
            if diversity_weight > 0 and step + 1 < budget:
                distance = np.minimum(distance, self._distance(chosen))
        return Selection(picks, scores)


def acquire(
    embeddings: ArrayLike,
    probabilities: ArrayLike,
    budget: int,
    *,
    strategy: str = "entropy",
    anchors: ArrayLike | None = None,
    membership: ArrayLike | None = None,
    evidence: Sequence[SliceEvidence] | None = None,
    seed: int = 0,
    weights: Weights = DEFAULT_WEIGHTS,
    severity_mode: str = "discount",
) -> Selection:
    """Rank unique pool indices without access to their targets, groups or metadata.

    With no training anchors, coverage contributes a constant and core-set reduces
    to within-batch farthest-first. This is recorded in high-level audit output.
    """

    # Skip all geometric work on single-shot non-geometric policies.
    if strategy in ("random", "entropy", "margin"):
        x = matrix(embeddings, "embeddings")
        p = validate_probabilities(probabilities)
        positive_int(budget, "budget", 0)
        if len(x) != len(p) or budget > len(x):
            raise ValueError("pool rows must align and budget cannot exceed pool size")
        rng = np.random.default_rng(positive_int(seed, "seed", 0))
        return _simple(p, budget, strategy, rng)
    pool = AcquisitionPool(embeddings, probabilities, anchors=anchors, cache_mib=0)
    return pool.rank(
        budget,
        strategy=strategy,
        membership=membership,
        evidence=evidence,
        seed=seed,
        weights=weights,
        severity_mode=severity_mode,
    )

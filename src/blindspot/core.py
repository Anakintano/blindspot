"""Validated classification observations and split contracts."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

Float = NDArray[np.float64]
Int = NDArray[np.int64]
Bool = NDArray[np.bool_]
Metadata = dict[str, str | int | float | bool | None]


def valid_text(value: object) -> bool:
    """Require nonblank, round-trippable names and identifiers."""
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def positive_int(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer ≥ {minimum}")
    return int(value)


def number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be finite and numeric")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite and numeric") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite and numeric")
    return result


def matrix(x: ArrayLike, name: str = "matrix") -> Float:
    a = np.asarray(x)
    if a.dtype.kind not in "fiu" or a.ndim != 2 or min(a.shape) < 1:
        raise ValueError(f"{name} must be a nonempty, two-dimensional numeric array")
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains non-finite values")
    return a


def _preserve_winner(source: Float, transformed: Float) -> Float:
    """Keep a strictly increasing row transform from changing the first maximum.

    Two distinct inputs can round to the same output. Only if that would
    change the decision, move the spuriously tied lower scores down one
    representable step. Exact ties at the source maximum remain tied.
    The transformed array must be a fresh, writable result.
    """
    rows = np.flatnonzero(source.argmax(1) != transformed.argmax(1))
    if rows.size:
        before, after = source[rows], transformed[rows]
        lower = before < before.max(1, keepdims=True)
        collapsed = lower & (after == after.max(1, keepdims=True))
        with np.errstate(under="ignore"):
            after[collapsed] = np.nextafter(after[collapsed], -np.inf)
        transformed[rows] = after
    return transformed


def validate_probabilities(p: ArrayLike) -> Float:
    a = matrix(p, "probabilities")
    if (
        a.shape[1] < 2
        or (a < 0).any()
        or (a > 1).any()
        or not np.allclose(a.sum(1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("probabilities must have ≥2 columns in [0,1] summing to one per row")
    return _preserve_winner(a, a / a.sum(1, keepdims=True))


def indices(values: ArrayLike, n: int, classes: int, name: str = "labels") -> Int:
    y = np.asarray(values)
    if y.dtype.kind not in "iu" or y.shape != (n,) or np.any(y < 0) or np.any(y >= classes):
        raise ValueError(f"{name} must contain {n} integers in [0, {classes})")
    return y.astype(np.int64, copy=False)


def softmax(logits: ArrayLike) -> Float:
    z = matrix(logits, "logits")
    if z.shape[1] < 2:
        raise ValueError("provide logits for at least two classes")
    # The difference of two valid finite logits can be below -float64.max.
    # Its exponential is zero, and every row has a maximum with exponential one.
    with np.errstate(over="ignore", under="ignore"):
        p = np.exp(z - z.max(axis=1, keepdims=True))
    return _preserve_winner(z, p / p.sum(axis=1, keepdims=True))


def scale_logits(logits: ArrayLike, temperature: float) -> Float:
    """Divide by temperature, centering rows at risk of losing logit differences."""
    t = number(temperature, "temperature")
    if t <= 0:
        raise ValueError("temperature must be positive")
    z = matrix(logits, "logits")
    with np.errstate(over="ignore", under="ignore"):
        scaled = z / t
        bad = ~np.isfinite(scaled).all(axis=1)
        if t != 1:
            # Keep rounding in the scaled maximum below 1e-12 logit units.
            # A large common offset otherwise erases informative differences.
            bad |= np.abs(scaled.max(axis=1)) * np.finfo(float).eps > 1e-12
        if bad.any():
            # Centering can overflow for opposite extremes. Such a gap in
            # these rows implies a probability indistinguishable from zero.
            part = z[bad]
            delta = part - part.max(axis=1, keepdims=True)
            scaled[bad] = np.maximum(delta / t, -np.finfo(float).max)
    return _preserve_winner(z, scaled)


@dataclass(frozen=True)
class SliceConfig:
    """Settings fixed before inspecting confirmation labels."""

    k: int = 8
    dimensions: int | None = 12
    error_weight: float = 2.0
    variance_floor: float = 1e-3
    confidence_feature: bool = True
    min_support: int = 20
    alpha: float = 0.05
    bootstrap: int = 2000
    max_iter: int = 100
    tol: float = 1e-6

    def __post_init__(self) -> None:
        object.__setattr__(self, "k", positive_int(self.k, "k", 2))
        if self.dimensions is not None:
            object.__setattr__(self, "dimensions", positive_int(self.dimensions, "dimensions"))
        for key in ("min_support", "bootstrap", "max_iter"):
            object.__setattr__(self, key, positive_int(getattr(self, key), key))
        for key in ("variance_floor", "tol", "error_weight", "alpha"):
            object.__setattr__(self, key, number(getattr(self, key), key))
        if not isinstance(self.confidence_feature, bool):
            raise ValueError("confidence_feature must be a boolean")
        if self.variance_floor <= 0 or self.tol <= 0:
            raise ValueError("variance_floor and tol must be positive")
        if self.error_weight < 0 or not 0 < self.alpha < 1:
            raise ValueError("error_weight must be nonnegative and alpha in (0,1)")


def _metadata(item: Any) -> Metadata:
    if not isinstance(item, dict) or any(
        not isinstance(k, str) or not isinstance(v, (str, int, float, bool, type(None)))
        for k, v in item.items()
    ):
        raise ValueError("each metadata row must map string keys to JSON scalars")
    try:
        json.dumps(item, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("metadata must contain valid UTF-8 text") from exc
    return dict(item)


@dataclass(frozen=True, init=False, eq=False)
class Batch:
    """Aligned immutable numeric arrays. IDs are stable across models and roles.

    Supply logits, probabilities, or both if consistent. Class indices use zero-based
    columns. Optional predicted labels must agree with the first maximum.
    """

    ids: tuple[str, ...]
    embeddings: Float
    probabilities: Float
    logits: Float
    labels: Int | None
    predictions: Int
    metadata: tuple[Metadata, ...]

    def __init__(
        self,
        ids: Sequence[str],
        embeddings: ArrayLike,
        *,
        probabilities: ArrayLike | None = None,
        logits: ArrayLike | None = None,
        labels: ArrayLike | None = None,
        predictions: ArrayLike | None = None,
        metadata: Sequence[Metadata] | None = None,
    ) -> None:
        x = matrix(embeddings, "embeddings")
        n = len(x)
        if (
            isinstance(ids, str)
            or len(ids) != n
            or any(not valid_text(i) for i in ids)
            or len(set(ids)) != n
        ):
            raise ValueError("provide one unique nonempty UTF-8 string ID without NUL per row")
        if probabilities is None:
            if logits is None:
                raise ValueError("supply logits or probabilities")
            p = softmax(logits)
        else:
            p = validate_probabilities(probabilities)
        z = (
            _preserve_winner(p, np.log(np.maximum(p, np.finfo(float).tiny)))
            if logits is None
            else matrix(logits, "logits")
        )
        if len(p) != n or p.shape != z.shape:
            raise ValueError("embeddings, logits and probabilities must align and agree")
        pred = p.argmax(1)
        if logits is not None and probabilities is not None:
            inferred = softmax(z)
            if not np.array_equal(pred, inferred.argmax(1)) or not np.allclose(
                p, inferred, atol=1e-6, rtol=0
            ):
                raise ValueError("logits and probabilities must agree on values and predictions")
        if predictions is not None and not np.array_equal(
            pred, indices(predictions, n, p.shape[1], "predictions")
        ):
            raise ValueError("predictions do not match argmax probabilities")
        y = None if labels is None else indices(labels, n, p.shape[1])
        if metadata is not None and len(metadata) != n:
            raise ValueError("metadata length must equal the number of rows")
        object.__setattr__(
            self,
            "metadata",
            tuple(_metadata(v) for v in metadata)
            if metadata is not None
            else tuple({} for _ in ids),
        )
        object.__setattr__(self, "ids", tuple(str(i) for i in ids))
        for name, arr in (
            ("embeddings", x),
            ("probabilities", p),
            ("logits", z),
            ("predictions", pred),
            ("labels", y),
        ):
            copy = None if arr is None else np.array(arr, copy=True, order="C")
            if copy is not None:
                copy.flags.writeable = False
            object.__setattr__(self, name, copy)

    def __len__(self) -> int:
        return len(self.ids)

    def labeled(self) -> Int:
        """Get ground truth, failing explicitly for an unlabeled batch."""
        if self.labels is None:
            raise ValueError("this role requires ground-truth labels")
        return self.labels

    @property
    def errors(self) -> Bool:
        return self.predictions != self.labeled()

    @property
    def losses(self) -> Float:
        """Per-row negative log-likelihood with a finite float64 floor."""
        return -np.log(
            np.maximum(
                self.probabilities[np.arange(len(self)), self.labeled()], np.finfo(float).tiny
            )
        )

    def take(self, rows: ArrayLike) -> Batch:
        i = np.asarray(rows)
        if i.ndim != 1 or i.dtype.kind not in "iu" or np.any(i < 0) or np.any(i >= len(self)):
            raise ValueError("rows must be a vector of valid integer indices")
        return Batch(
            [self.ids[j] for j in i],
            self.embeddings[i],
            logits=self.logits[i],
            probabilities=self.probabilities[i],
            labels=None if self.labels is None else self.labels[i],
            metadata=[self.metadata[j] for j in i],
        )

    def without_labels(self) -> Batch:
        """Drop labels and all metadata before passing observations to a policy."""
        return Batch(
            self.ids, self.embeddings, logits=self.logits, probabilities=self.probabilities
        )

    def scaled(self, temperature: float) -> Batch:
        return Batch(
            self.ids,
            self.embeddings,
            logits=scale_logits(self.logits, temperature),
            labels=self.labels,
            metadata=self.metadata,
        )


def check_disjoint(**roles: Batch) -> None:
    """Reject overlapping IDs or mismatched feature/class spaces across roles."""
    seen: set[str] = set()
    dimensions: set[tuple[int, int]] = set()
    for name, batch in roles.items():
        if not seen.isdisjoint(batch.ids):
            raise ValueError(f"sample ID overlap in {name}, supply disjoint partitions")
        seen.update(batch.ids)
        dimensions.add((batch.embeddings.shape[1], batch.probabilities.shape[1]))
    if len(dimensions) > 1:
        raise ValueError("partitions must share embedding width and class count")


DEFAULT_SLICES = SliceConfig()

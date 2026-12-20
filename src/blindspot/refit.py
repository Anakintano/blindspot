"""Local head retraining with query-label alignment and independent evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from .active_learning import failure_weights
from .core import Batch, check_disjoint, positive_int
from .discovery import Discoverer
from .evaluation import group_metrics
from .training import LinearHead, class_weights
from .uncertainty import apply_temperature, calibrate, metrics

if TYPE_CHECKING:
    from .sdk import Audit


class RoleHistory:
    """Keep ID roles consistent across all fits and evaluations of one audit."""

    def __init__(self, **roles: Batch | None):
        self._assigned: dict[str, str] = {}
        self.remember(**roles)

    def check(self, **roles: Batch | None) -> None:
        # The caller checks disjointness within the new operation.
        for role, batch in roles.items():
            if batch is not None and any(self._assigned.get(i, role) != role for i in batch.ids):
                raise ValueError(f"ID overlap between {role} and a previous role in this audit")

    def remember(self, **roles: Batch | None) -> None:
        for role, batch in roles.items():
            if batch is not None:
                self._assigned.update(dict.fromkeys(batch.ids, role))


@dataclass(frozen=True)
class Refit:
    """One head fit. Frozen reference assignments compare both models on the same rows."""

    head: LinearHead
    temperature: float
    reference_temperature: float
    weighting: str
    n_train: int
    n_queried: int
    train_seconds: float
    _discovery: Discoverer = field(repr=False)
    _history: RoleHistory = field(repr=False)

    def evaluate(self, test: Batch, *, groups: ArrayLike | None = None) -> dict[str, Any]:
        """Descriptive paired outcomes on new labeled inputs. No new hypothesis tests."""
        self._history.check(test=test)
        y = test.labeled()
        before = apply_temperature(test.logits, self.reference_temperature)
        slices = self._discovery.membership(test.embeddings, before).argmax(1)
        after = apply_temperature(self.head.logits(test.embeddings), self.temperature)
        old, new = before.argmax(1), after.argmax(1)

        def outcomes(by: ArrayLike) -> dict[str, Any]:
            return {"before": group_metrics(y, old, by), "after": group_metrics(y, new, by)}

        result: dict[str, Any] = {
            "n": len(test),
            "n_train": self.n_train,
            "n_queried": self.n_queried,
            "weighting": self.weighting,
            "train_seconds": self.train_seconds,
            "converged": self.head.converged_,
            "early_stopped": self.head.early_stopped_,
            "temperature": self.temperature,
            "reference_temperature": self.reference_temperature,
            "before": metrics(before, y),
            "after": metrics(after, y),
            "corrected": int(((old != y) & (new == y)).sum()),
            "regressed": int(((old == y) & (new != y)).sum()),
            "accuracy_delta": float((new == y).mean() - (old == y).mean()),
            "slices": outcomes(slices),
        }
        if groups is not None:
            g = np.asarray(groups)
            if g.dtype.kind not in "biuU":
                raise ValueError("groups must be integers, booleans or strings")
            result["groups"] = outcomes(g)
        self._history.remember(test=test)
        return result


def fit_head(
    audit: Audit,
    training: Batch,
    labels: Mapping[str, int] | None,
    selected: Batch | None,
    history: RoleHistory,
    *,
    weighting: str,
    strength: float,
    l2: float,
    initial: LinearHead | None,
    validation: Batch | None,
    patience: int,
) -> Refit:
    if weighting not in {"erm", "class", "slice"}:
        raise ValueError("weighting must be erm, class or slice")
    roles = {"discovery": audit.discovery, "confirmation": audit.confirmation, "training": training}
    if audit.calibration is not None:
        roles["calibration"] = audit.calibration
    if validation is not None:
        roles["validation"] = validation
    check_disjoint(**roles)
    history.check(training=training, validation=validation)
    x, y = training.embeddings, training.labeled()
    classes = training.probabilities.shape[1]
    n_queried = 0
    query = None
    if labels is not None:
        if selected is None:
            raise ValueError("recommend a nonempty batch before providing its labels")
        if not isinstance(labels, Mapping) or set(labels) != set(selected.ids):
            raise ValueError("supply exactly the IDs in the latest recommendation")
        targets = [positive_int(labels[k], "class index", 0) for k in selected.ids]
        if max(targets) >= classes:
            raise ValueError("class index exceeds model output width")
        query = selected
        x = np.concatenate((x, query.embeddings))
        y = np.concatenate((y, np.asarray(targets, dtype=np.int64)))
        n_queried = len(query)
    weights = None
    if weighting == "slice":
        membership = audit.membership(training)
        if query is not None:
            membership = np.vstack((membership, audit.membership(query)))
        weights = failure_weights(membership, audit.validate_slices(), strength)
    elif weighting == "class":
        weights = class_weights(y, classes)
    val = None if validation is None else (validation.embeddings, validation.labeled())
    start = perf_counter()
    head = LinearHead(classes, l2=l2).fit(
        x, y, weights=weights, initial=initial, validation=val, patience=patience
    )
    seconds = perf_counter() - start
    c = audit.calibration
    temp = 1.0 if c is None else calibrate(head.logits(c.embeddings), c.labeled())
    discovery = audit.discover_slices()
    history.remember(training=training, validation=validation)
    return Refit(
        head,
        temp,
        audit.temperature,
        weighting,
        len(y),
        n_queried,
        seconds,
        discovery,
        history,
    )

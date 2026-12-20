import inspect

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from blindspot.active_learning import (
    STRATEGIES,
    Weights,
    acquire,
    badge_distances,
    failure_weights,
    nearest,
    severity,
)
from blindspot.core import SliceConfig
from blindspot.embeddings import unit_rows
from blindspot.statistics import validate
from blindspot.training import LinearHead


def evidence():
    return validate(
        [0] * 80 + [1] * 80, [1] * 60 + [0] * 20 + [1] * 10 + [0] * 70, SliceConfig(k=2)
    )


def test_scores_and_discount():
    rows = evidence()
    s = severity(rows)
    np.testing.assert_allclose(s, [0.5, 0])
    assert np.all(severity(rows, mode="lower") <= s)
    assert severity(rows, mode="raw")[0] == pytest.approx(0.625)
    membership = np.array([[1.0, 0.0], [0.25, 0.75], [0.0, 1.0]])
    np.testing.assert_allclose(failure_weights(membership, rows), [2.5, 1.375, 1])
    selection = acquire(
        np.eye(3),
        [[0.6, 0.4]] * 3,
        1,
        strategy="failure",
        membership=membership,
        evidence=rows,
        weights=Weights(uncertainty=0, failure=1, diversity=0, coverage=0),
    )
    assert selection.indices.tolist() == [0]
    assert selection.scores[0] == pytest.approx(0.5)


@pytest.mark.parametrize("method", STRATEGIES)
def test_acquisition_is_seeded_prefix_stable_and_does_not_take_labels(method):
    rng = np.random.default_rng(8)
    x = rng.normal(size=(75, 4))
    p = rng.dirichlet(np.ones(3), len(x))
    m = rng.dirichlet(np.ones(2), len(x))
    params = dict(anchors=x[:8], seed=42, strategy=method, membership=m, evidence=evidence())
    a = acquire(x, p, 37, **params)
    b = acquire(x, p, 19, **params)
    assert len(a.indices) == len(set(a.indices)) == 37
    np.testing.assert_array_equal(a.indices[:19], b.indices)
    assert np.isfinite(a.scores).all()
    assert set(inspect.signature(acquire).parameters).isdisjoint({"labels", "groups", "metadata"})
    assert len(acquire(x, p, 0, **params).indices) == 0


def test_scores_select_known_uncertain_samples_and_geometries():
    x = np.array([[1, 0], [0, 1], [-1, 0]], float)
    p = np.array([[0.8, 0.2], [0.5, 0.5], [0.9, 0.1]])
    for strategy in ["entropy", "margin"]:
        assert acquire(x, p, 1, strategy=strategy).indices.tolist() == [1]
    assert acquire(x, p, 1, strategy="coreset", anchors=x[:1]).indices.tolist() == [2]
    assert acquire(x, p, 2, strategy="diversity").indices.tolist() == [0, 2]
    np.testing.assert_allclose(nearest(x, x[:1]), [0, 2**-0.5, 1], atol=1e-12)
    chosen = acquire(np.ones((5, 2)), np.full((5, 2), 0.5), 5, strategy="badge")
    assert len(set(chosen.indices)) == 5


def test_factorized_gradient_distance_equals_materialized_tensor():
    rng = np.random.default_rng(11)
    x = unit_rows(rng.normal(size=(31, 17)))
    p = rng.dirichlet(np.ones(5), len(x))
    delta = p - np.eye(p.shape[1])[p.argmax(1)]
    full = (delta[:, :, None] * x[:, None, :]).reshape(len(x), -1)
    np.testing.assert_allclose(
        badge_distances(x, delta, 8), cdist(full, full[8:9], "sqeuclidean")[:, 0], atol=1e-12
    )
    np.testing.assert_allclose(nearest(x, x[:4]), cdist(x, x[:4]).min(1) / 2, atol=2e-8)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(budget=4),
        dict(budget=-1),
        dict(budget=1.0),
        dict(budget=1, strategy="unknown"),
        dict(budget=1, strategy="failure"),
    ],
)
def test_invalid_requests(kwargs):
    with pytest.raises(ValueError):
        acquire(np.eye(3), np.eye(3), **kwargs)


def test_targeted_update_early_stopping_and_checkpoint_preservation():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(160, 7))
    y = (x[:, 0] > 0).astype(int)
    baseline = LinearHead(2).fit(x[:80], y[:80])
    original = baseline.parameters_.copy()
    updated = LinearHead(2).fit(
        x[:120],
        y[:120],
        initial=baseline,
        weights=np.where(y[:120], 2.0, 1.0),
        validation=(x[120:], 1 - y[120:]),
        patience=2,
    )
    assert updated.early_stopped_
    np.testing.assert_array_equal(baseline.parameters_, original)
    assert np.isfinite(updated.parameters_).all()


@pytest.mark.parametrize("limit", [0, 1])
def test_shared_geometry_is_exact_bounded_and_caller_independent(limit):
    from blindspot.active_learning import AcquisitionPool

    rng = np.random.default_rng(100)
    x = rng.normal(size=(420, 11))
    p = rng.dirichlet(np.ones(4), len(x))
    anchors = x[:9].copy()
    m = rng.dirichlet(np.ones(2), len(x))
    shared = AcquisitionPool(x, p, anchors=anchors, cache_mib=limit)
    kwargs = dict(membership=m, evidence=evidence(), seed=5)
    for method in STRATEGIES:
        baseline = acquire(x, p, 59, anchors=anchors, strategy=method, **kwargs)
        repeated = shared.rank(59, strategy=method, **kwargs)
        np.testing.assert_array_equal(repeated.indices, baseline.indices)
        np.testing.assert_array_equal(repeated.scores, baseline.scores)
    assert shared.cached_bytes <= limit * 1024**2
    if limit:
        assert shared.cached_bytes > 0
    x.fill(0)
    anchors.fill(0)
    p.fill(0)
    np.testing.assert_array_equal(
        shared.rank(59, strategy="failure", **kwargs).indices, baseline.indices
    )

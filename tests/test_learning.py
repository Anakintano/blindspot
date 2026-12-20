import numpy as np
import pytest
from scipy.optimize import check_grad
from sklearn.linear_model import LogisticRegression

from blindspot.embeddings import unit_rows
from blindspot.evaluation import Partition, group_metrics, recovery, split_roles
from blindspot.training import LinearHead, class_weights, objective


def test_weighted_gradient_is_derivative():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(52, 5))
    y = rng.integers(0, 3, len(x))
    w = rng.uniform(0, 2, len(x))
    theta = rng.normal(size=(x.shape[1] + 1) * 3)

    def evaluate(t):
        return objective(t, x, y, w / w.sum(), 0.025, 3)

    assert check_grad(lambda t: evaluate(t)[0], lambda t: evaluate(t)[1], theta) < 1e-6


def test_fitted_linear_head_matches_sklearn_and_roundtrips(tmp_path):
    x = np.random.default_rng(5).normal(size=(200, 12))
    y = np.argmax(x[:, :3], axis=1)
    m = LinearHead(3, l2=0.001).fit(x, y)
    assert m.converged_
    ref = LogisticRegression(
        **(
            {"alpha": len(y) * 0.001}
            if "alpha" in LogisticRegression().get_params()
            else {"C": 1 / (len(y) * 0.001)}
        ),
        tol=1e-10,
        max_iter=500,
    ).fit(unit_rows(x), y)
    np.testing.assert_allclose(m.predict_proba(x), ref.predict_proba(unit_rows(x)), atol=1e-5)
    m.save(tmp_path / "checkpoint.npz")
    copy = LinearHead.load(tmp_path / "checkpoint.npz")
    np.testing.assert_array_equal(m.logits(x), copy.logits(x))
    assert np.array_equal(m.logits(x), LinearHead(3).fit(x, y).logits(x))


def test_missing_class_negative_weight_and_shape_validation():
    x = np.eye(3)
    with pytest.raises(ValueError):
        LinearHead(3).fit(x, [0, 1, 1])
    with pytest.raises(ValueError):
        LinearHead(3).fit(x, [0, 1, 2], weights=[1.0, -1.0, 2.0])
    with pytest.raises(ValueError):
        LinearHead(3).fit(x, [0, 1, 2], weights=[1.0, 1.0, 0.0])
    with pytest.raises(ValueError):
        LinearHead(3, l2=0)
    with pytest.raises(RuntimeError):
        LinearHead(2).logits(x)
    np.testing.assert_allclose(class_weights([0, 1, 1, 1], 2), [2, 2 / 3, 2 / 3, 2 / 3])


def test_fixed_partitions_do_not_overlap():
    src = np.repeat([0, 1, 2], [100, 80, 20])
    roles = split_roles(src, seed=41, initial=13, tune=20, calibration=10, discovery=40)
    assert isinstance(roles, Partition)
    assert len(roles.pool) == 67 and len(roles.confirmation) == 30
    np.testing.assert_array_equal(roles.test, np.arange(180, 200))
    assert len(np.unique(np.concatenate(list(vars(roles).values())))) == 200
    with pytest.raises(ValueError):
        split_roles(src, seed=0, initial=90, tune=20, calibration=10, discovery=50)
    with pytest.raises(ValueError):
        Partition(**{**vars(roles), "test": roles.pool})


def test_frozen_group_metrics_and_union_recovery():
    m = group_metrics([0, 1, 0, 1], [0, 1, 1, 1], [0, 0, 1, 1])
    assert m["overall"] == 0.75 and m["worst"] == 0.5
    assert m["groups"]["0"]["correct"] == 2
    assert m["groups"]["1"]["n"] == 2
    assert recovery([False, False], [True, False]) == dict(
        tp=0, fp=0, fn=1, precision=None, recall=0.0, coverage=0.0
    )
    assert recovery([True, True], [False, False])["recall"] is None


def test_head_weight_normalization_cannot_overflow_and_erase_the_data_term():
    x = np.eye(4)
    y = np.array([0, 0, 1, 1])
    reference = LinearHead(2).fit(x, y, weights=[1, 1, 2, 2])
    with np.errstate(over="raise", invalid="raise"):
        huge = LinearHead(2).fit(x, y, weights=[5e307, 5e307, 1e308, 1e308])
    np.testing.assert_allclose(huge.parameters_, reference.parameters_, atol=1e-10)
    with pytest.raises(ValueError, match="positive"):
        LinearHead(2).fit(x, y, weights=[1e-310, 1e-310, 1e308, 1e308])


def test_invalid_warm_start_and_checkpoint_before_training(tmp_path):
    head = LinearHead(2)
    with pytest.raises(ValueError, match="initial"):
        LinearHead(2).fit(np.eye(2), [0, 1], initial=head)
    with pytest.raises(RuntimeError, match="fit"):
        head.save(tmp_path / "not-fit.npz")
    assert not (tmp_path / "not-fit.npz").exists()

import numpy as np
import pytest
from scipy.special import softmax
from scipy.stats import entropy as reference_entropy
from sklearn.decomposition import PCA as ReferencePCA
from sklearn.metrics import log_loss

from blindspot.core import Batch, SliceConfig, check_disjoint
from blindspot.embeddings import PCA, unit_rows
from blindspot.uncertainty import apply_temperature, calibrate, metrics, reliability, uncertainty


def test_batch_copies_inputs_and_validates_roles():
    x = np.eye(3)
    a = Batch(["x", "y", "z"], x, logits=2 * x, labels=[0, 1, 2])
    assert np.array_equal(a.predictions, [0, 1, 2])
    np.testing.assert_allclose(a.probabilities, softmax(x * 2, axis=1))
    assert a.labeled().tolist() == [0, 1, 2]
    x[:] = -1
    assert a.embeddings[0, 0] == 1
    with pytest.raises(ValueError):
        a.embeddings[0, 0] = 0
    with pytest.raises(ValueError, match="overlap"):
        check_disjoint(training=a, test=a.take([1, 0]))
    with pytest.raises(ValueError, match="label"):
        a.without_labels().labeled()
    assert a.without_labels().metadata == ({}, {}, {})
    assert a.take([2, 0]).ids == ("z", "x")


@pytest.mark.parametrize(
    "override",
    [
        dict(ids=["a", "a"]),
        dict(ids=["a", ""]),
        dict(embeddings=[[0], [np.nan]]),
        dict(labels=[0.1, 1]),
        dict(labels=[-1, 1]),
        dict(labels=[1, 3]),
        dict(labels=[True, False]),
        dict(probabilities=[[0.5, 0.6], [0.5, 0.5]]),
        dict(probabilities=[[2, -1], [0.5, 0.5]]),
        dict(embeddings=[[1]]),
        dict(predictions=[1, 0]),
        dict(probabilities=None),
        dict(logits=[[0, 1], [1, 0]]),
        dict(metadata=[{}]),
        dict(metadata=[{}, {"a": np.inf}]),
    ],
)
def test_batch_rejects_invalid_observations(override):
    inputs = dict(ids=["a", "b"], embeddings=np.eye(2), probabilities=np.eye(2))
    with pytest.raises(ValueError):
        Batch(**{**inputs, **override})


@pytest.mark.parametrize(
    "override",
    [
        dict(k=0),
        dict(k=2.0),
        dict(variance_floor=0),
        dict(error_weight=-1),
        dict(alpha=1),
        dict(bootstrap=0),
        dict(min_support=-5),
        dict(dimensions=0),
        dict(confidence_feature=1),
    ],
)
def test_config_rejects_invalid_settings(override):
    with pytest.raises(ValueError):
        SliceConfig(**override)


def test_pca_matches_reference_up_to_sign():
    a = np.random.default_rng(42).normal(size=(80, 13)) + 10
    p = PCA(5).fit(a)
    ref = ReferencePCA(n_components=5, svd_solver="full").fit(a)
    np.testing.assert_allclose(abs(p.transform(a[:7])), abs(ref.transform(a[:7])), atol=1e-11)
    np.testing.assert_allclose(p.explained_variance_, ref.explained_variance_)
    np.testing.assert_allclose(p.components_ @ p.components_.T, np.eye(5), atol=1e-13)
    np.testing.assert_allclose(unit_rows([[3, 4], [0, 0]]), [[0.6, 0.8], [0, 0]])
    assert np.all(PCA(2).fit(np.ones((8, 3))).transform(np.ones((1, 3))) == 0)
    with pytest.raises(ValueError):
        PCA(91).fit(a)


def test_entropy_margin_and_proper_scores():
    p = np.array([[1.0, 0.0, 0.0], [0.5, 0.25, 0.25], [1 / 3] * 3])
    y = np.array([0, 1, 2])
    u = uncertainty(p)
    np.testing.assert_allclose(u["entropy"], reference_entropy(p.T))
    np.testing.assert_allclose(u["margin"], [1, 0.25, 0])
    np.testing.assert_allclose(u["max_probability"], [1, 0.5, 1 / 3])
    m = metrics(p, y)
    assert m["accuracy"] == pytest.approx(1 / 3)
    assert m["nll"] == pytest.approx(log_loss(y, p))
    assert m["brier"] == pytest.approx((0 + 0.875 + 2 / 3) / 3)
    assert m["ece"] == pytest.approx((0.5 + 1 / 3) / 3)
    assert np.isfinite(metrics(np.eye(2), [1, 0])["nll"])


def test_reliability_includes_boundaries_and_empty_bins():
    bins = reliability([[0.5, 0.5], [0.0, 1.0], [0.75, 0.25]], [1, 1, 0], bins=4)
    assert [b["n"] for b in bins] == [0, 0, 1, 2]
    assert bins[0]["accuracy"] is None
    assert bins[3]["confidence"] == pytest.approx(0.875)
    with pytest.raises(ValueError):
        reliability(np.eye(2), [0, 1], bins=0)


def test_temperature_known_solution_and_ranking():
    z = np.tile([4.0, 0.0], (100, 1))
    y = np.array([0] * 75 + [1] * 25)
    t = calibrate(z, y)
    assert t == pytest.approx(4 / np.log(3), rel=1e-5)
    p = apply_temperature(z, t)
    np.testing.assert_allclose(p[:, 0], 0.75, rtol=1e-5)
    assert np.array_equal(z.argmax(1), p.argmax(1))
    assert metrics(p, y)["nll"] < metrics(softmax(z, axis=1), y)["nll"]
    assert calibrate(np.zeros((100, 2)), y) == pytest.approx(1)
    assert np.isfinite(apply_temperature([[1e5, -1e5]], 0.01)).all()
    with pytest.raises(ValueError):
        apply_temperature(z, 0)


def test_near_tie_inputs_cannot_disagree_about_the_predicted_class():
    with pytest.raises(ValueError, match="agree"):
        Batch(["x"], [[1]], logits=[[1e-7, 0]], probabilities=[[0.4999999, 0.5000001]])


def test_extreme_finite_scores_preserve_probabilities_and_calibration():
    values = np.array([[1e308, -1e308], [-1e308, 1e308], [1e308, 1e308]])
    with np.errstate(over="raise", invalid="raise"):
        batch = Batch(["x", "y", "z"], np.eye(3), logits=values)
        for t in (0.01, 1.0, 100.0):
            p = apply_temperature(values, t)
            np.testing.assert_array_equal(p, [[1, 0], [0, 1], [0.5, 0.5]])
            np.testing.assert_array_equal(batch.scaled(t).probabilities, p)
            assert np.isfinite(batch.scaled(t).logits).all()
        # Scaling down before subtraction must still recover the non-saturated case.
        np.testing.assert_allclose(
            apply_temperature(values, 1e308), softmax(values / 1e308, axis=1)
        )
        assert calibrate(values, [1, 1, 1]) == 100.0
        # A saturated correct example has no influence on the informative rows.
        mixed = np.vstack([values[0], np.tile([np.log(9.0), 0.0], (4, 1))])
        assert calibrate(mixed, [0, 0, 0, 0, 1]) == pytest.approx(2.0)


def test_nonrepresentable_scalar_settings_give_an_actionable_exception():
    with pytest.raises(ValueError, match="finite"):
        SliceConfig(tol=10**500)


def test_calibration_preserves_the_original_decision_at_float64_resolution():
    # Softmax, scaling and probability normalization can each merge neighboring values.
    z = np.array([[0.0, 1e-15, -1.0], [0.0, 1e-17, 1e-17], [1.0, 1.0, 0.0]])
    y = z.argmax(axis=1)
    batch = Batch(["u", "v", "w"], np.eye(3), logits=z, labels=y)
    np.testing.assert_array_equal(batch.predictions, y)
    for temperature in (0.01, 1.0, 100.0):
        scaled = batch.scaled(temperature)
        p = apply_temperature(z, temperature)
        np.testing.assert_array_equal(scaled.predictions, y)
        np.testing.assert_array_equal(scaled.probabilities, p)
        np.testing.assert_allclose(p, softmax(z / temperature, axis=1), atol=2e-16, rtol=1e-15)
        assert p[1, 1] == p[1, 2] and p[2, 0] == p[2, 1]
        assert metrics(p, y)["accuracy"] == 1.0


def test_large_common_logit_offset_does_not_change_temperature_probabilities():
    values = np.array([[0.0, 2.0], [-2.0, 0.0]])
    for offset in (1e16, -1e16):
        np.testing.assert_allclose(
            apply_temperature(values + offset, 100.0),
            softmax(values / 100.0, axis=1),
            atol=1e-15,
            rtol=0,
        )


def test_probabilities_one_float_apart_round_trip_through_log_scores(tmp_path):
    from blindspot.artifacts import read_batches, write_batches

    p = np.full((1, 5), 0.2)
    p[0, 1] = np.nextafter(p[0, 0], 1.0)
    batch = Batch(["tie"], [[1.0]], probabilities=p, labels=[1])
    for b in (batch, batch.take([0]), batch.without_labels()):
        assert b.predictions[0] == b.logits.argmax(1)[0] == 1
        assert b.scaled(100.0).predictions[0] == 1
    path = tmp_path / "near-tie.npz"
    write_batches(path, {"dataset": batch})
    recovered = read_batches(path)["dataset"]
    np.testing.assert_array_equal(recovered.predictions, [1])
    np.testing.assert_allclose(recovered.probabilities, p, atol=1e-15, rtol=0)

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from blindspot.core import Batch, SliceConfig
from blindspot.discovery import Discoverer
from blindspot.mixture import DiagonalGMM, gaussian_log_pdf, kmeans, logsumexp_rows


def clouds(seed=20):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(3), 100)
    return rng.normal(size=(300, 3)) * 0.55 + np.eye(3)[y] * 5, y


def test_density_against_scipy_and_logsumexp_extremes():
    x, _ = clouds()
    mean = np.array([[1.0, -3, 7], [0, 0, 0]])
    var = np.array([[0.3, 2, 0.002], [1, 1, 1]])
    reference = np.array(
        [multivariate_normal.logpdf(x, m, np.diag(v)) for m, v in zip(mean, var, strict=True)]
    ).T
    np.testing.assert_allclose(gaussian_log_pdf(x, mean, var), reference, rtol=1e-13)
    big = np.array([[1000.0, -1000, 999], [-44000, -44001, -44000]])
    np.testing.assert_allclose(logsumexp_rows(big), logsumexp(big, axis=1))
    with pytest.raises(ValueError):
        gaussian_log_pdf(x, mean, -var)


@pytest.mark.parametrize("weight", [0.0, 1.0, 2.0])
def test_em_recovery_normalization_and_monotonicity(weight):
    x, truth = clouds()
    errors = (truth == 1).astype(int)
    model = DiagonalGMM(3, seed=1, error_weight=weight).fit(x, errors)
    r = model.posterior(x)
    assert adjusted_rand_score(truth, r.argmax(1)) > 0.99
    np.testing.assert_allclose(r.sum(1), 1, atol=2e-12)
    assert np.isclose(model.weights_.sum(), 1)
    assert np.all(model.variances_ >= model.variance_floor)
    assert np.min(np.diff(model.history_)) >= -1e-9
    assert model.converged_
    assert np.all(np.isfinite(model.score_samples(x)))
    assert model.error_rates_[model.posterior(x[100:101]).argmax()] > 0.99
    assert np.allclose(r, DiagonalGMM(3, seed=1, error_weight=weight).fit(x, errors).posterior(x))


def test_regularized_m_step_and_reference_scores():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(200, 4))
    fit = DiagonalGMM(1, variance_floor=1e-7).fit(x)
    np.testing.assert_allclose(fit.means_[0], x.mean(0))
    np.testing.assert_allclose(fit.variances_[0], x.var(0))
    ref = GaussianMixture(n_components=1, covariance_type="diag", reg_covar=0, random_state=0).fit(
        x
    )
    np.testing.assert_allclose(fit.score_samples(x), ref.score_samples(x), atol=1e-12)
    shifted = DiagonalGMM(1).fit(x + 1e9)
    np.testing.assert_allclose(shifted.variances_[0], x.var(0), atol=1e-6)


def test_identical_rows_and_boundary_error_rates_stay_finite():
    x = np.ones((30, 4))
    g = DiagonalGMM(12, variance_floor=0.005, error_weight=4).fit(x, np.ones(len(x), dtype=int))
    assert np.isfinite(g.history_).all()
    assert (g.variances_ >= 0.005).all()
    assert (g.weights_ > 0).all()
    np.testing.assert_allclose(g.posterior(x).sum(1), 1)
    assert np.isfinite(kmeans(x, 7, seed=3)).all()
    assert np.isfinite(g.posterior(x * 1e6)).all()


def test_error_channel_changes_fit_without_test_labels():
    x = np.random.default_rng(7).normal(size=(350, 2))
    errors = (x[:, 1] > 0).astype(int)
    aware = DiagonalGMM(2, error_weight=3, seed=1).fit(x, errors)
    plain = DiagonalGMM(2, seed=1).fit(x)
    assert not np.allclose(aware.posterior(x), plain.posterior(x))
    assert np.all(np.diff(aware.history_) >= -1e-9)
    with pytest.raises(ValueError):
        DiagonalGMM(3, error_weight=1).fit(x)
    with pytest.raises(ValueError):
        DiagonalGMM(6).fit(x[:4])
    with pytest.raises(RuntimeError):
        DiagonalGMM(2).posterior(x)


@pytest.mark.parametrize("method", ["aware", "gmm", "kmeans", "errors", "random"])
def test_discovery_assigns_unseen_inputs_without_label_or_metadata(method):
    x, y = clouds()
    d = Batch(
        [str(i) for i in range(len(x))], x, logits=np.eye(3)[y], labels=np.where(y == 1, 2, y)
    )
    model = Discoverer(SliceConfig(k=3, dimensions=2), method=method, seed=14).fit(d)
    new, _ = clouds(seed=88)
    r = model.membership(new, d.probabilities)
    assert r.shape == (300, 3)
    np.testing.assert_allclose(r.sum(1), 1, atol=1e-12)
    np.testing.assert_allclose(model.membership(new[:1], d.probabilities[:1]), r[:1], atol=1e-12)
    if method in ("aware", "gmm", "kmeans"):
        assert adjusted_rand_score(y, r.argmax(1)) > 0.8
    with pytest.raises(ValueError):
        model.membership(new, d.probabilities[:10])
    with pytest.raises(ValueError):
        model.membership(new, np.ones((300, 2)) * 0.5)


def test_joint_fitting_matches_independent_audits_and_owns_parameters():
    from blindspot.discovery import METHODS, fit_family

    rng = np.random.default_rng(681)
    x = rng.normal(size=(100, 9))
    p = rng.dirichlet(np.ones(2), 100)
    batch = Batch([str(i) for i in range(100)], x, probabilities=p, labels=rng.integers(0, 2, 100))
    cfg = SliceConfig(dimensions=5, k=4)
    family = fit_family(batch, cfg, seed=31)
    for method in METHODS:
        model = Discoverer(cfg, method, 31).fit(batch)
        np.testing.assert_array_equal(model.membership(x, p), family[method].membership(x, p))
    before = family["gmm"].membership(x, p)
    family["aware"].pca_.components_.fill(0)
    np.testing.assert_array_equal(before, family["gmm"].membership(x, p))


def test_gaussian_subnormal_variance_and_extreme_log_partition():
    x = np.array([[0.0], [1e-160]])
    var = np.array([[1e-320]])
    density = gaussian_log_pdf(x, [[0.0]], var)
    reference = -0.5 * (np.log(2 * np.pi) + np.log(var) + (x / np.sqrt(var)) ** 2)
    np.testing.assert_allclose(density, reference, rtol=1e-13)
    large = np.finfo(float).max
    np.testing.assert_array_equal(logsumexp_rows([[large, -large]]), [large])
    fit = DiagonalGMM(2, variance_floor=1e-320).fit(np.zeros((5, 2)))
    assert np.isfinite(fit.history_).all()
    np.testing.assert_allclose(fit.posterior(np.zeros((3, 2))).sum(1), 1)


def test_mixture_reports_out_of_range_likelihoods_without_nan():
    with pytest.raises(ValueError, match="range"):
        DiagonalGMM(1, error_weight=1e308).fit(
            [[0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]], [1, 1, 1, 1, 1, 1, 0]
        )
    with pytest.raises(ValueError, match="range"):
        gaussian_log_pdf([[1e100]], [[0.0]], [[1e-230]])

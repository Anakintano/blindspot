import numpy as np
import pytest
from scipy.stats import binomtest, fisher_exact, norm

from blindspot.core import SliceConfig
from blindspot.statistics import bootstrap_difference, holm, validate, wilson


@pytest.mark.parametrize(("hits", "n"), [(0, 20), (20, 20), (53, 130), (1, 1)])
def test_wilson_vs_score_inversion(hits, n):
    result = wilson(hits, n)
    expected = binomtest(hits, n).proportion_ci(method="wilson")
    np.testing.assert_allclose(result, expected, atol=1e-15)


def test_holm_preserves_order_and_monotonicity():
    np.testing.assert_allclose(holm([0.03, 0.04, 0.001, 0.1]), [0.09, 0.09, 0.004, 0.1])
    np.testing.assert_allclose(holm([0.9, 0.9, 0.9]), 1)
    with pytest.raises(ValueError):
        holm([-0.1])
    with pytest.raises(ValueError):
        wilson(2, 1)


def test_confirmation_compares_complement_and_keeps_small_groups():
    ids = np.repeat([0, 1, 2], [50, 100, 5])
    errors = np.zeros(155, dtype=bool)
    errors[:32] = True
    errors[50:58] = True
    errors[-5:] = True
    rows = validate(ids, errors, SliceConfig(k=4), seed=33)
    assert rows[0].status == "confirmed"
    assert rows[0].p_value == pytest.approx(
        fisher_exact([[32, 18], [13, 92]], alternative="greater").pvalue
    )
    assert rows[0].adjusted_p == pytest.approx(4 * rows[0].p_value)
    assert rows[0].difference == pytest.approx(32 / 50 - 13 / 105)
    assert rows[0].baseline == pytest.approx(45 / 155)
    assert rows[0].difference_ci[0] > 0
    assert rows[1].status == "unconfirmed"
    assert rows[2].status == rows[3].status == "insufficient"
    assert rows[2].adjusted_p == 1
    assert rows[3].error_rate is None and rows[3].ci is None
    assert validate(ids, errors, SliceConfig(k=4), seed=33) == rows


def test_bootstrap_and_empty_complement():
    assert bootstrap_difference(10, 10, 0, 13, seed=0) == (1.0, 1.0)
    low, high = bootstrap_difference(20, 100, 40, 100, seed=23)
    assert low < -0.2 < high < 0
    rows = validate([0] * 30, [0] * 30, SliceConfig(k=2))
    assert all(r.status == "insufficient" for r in rows)
    assert rows[0].difference is None
    with pytest.raises(ValueError):
        validate([0, 1], [0, 2], SliceConfig(k=2))
    with pytest.raises(ValueError):
        validate([0, -1], [0, 1], SliceConfig(k=2))


def test_wilson_includes_boundary_proportions_and_resolves_small_tail_probabilities():
    for n in range(1, 150):
        assert wilson(0, n)[0] == 0.0
        assert wilson(n, n)[1] == 1.0

    confidence = np.nextafter(1.0, 0.0)
    low, high = wilson(7, 10, confidence)
    z = norm.isf((1 - confidence) / 2)
    for endpoint in (low, high):
        assert 0 < endpoint < 1
        assert 10 * (0.7 - endpoint) ** 2 == pytest.approx(z**2 * endpoint * (1 - endpoint))

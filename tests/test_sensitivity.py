import numpy as np
import pytest

from benchmarks.sensitivity import bootstrap


def test_paired_resampling_preserves_exact_ties_and_known_group_gap():
    # One perfect policy and two identical baselines, failing on a full group.
    groups = np.repeat([1, 2], [6, 2])
    right = np.ones((3, 2, 8), int)
    right[1:, :, groups == 2] = 0
    out = bootstrap(right, groups, 100, 7)
    for draw in out.values():
        assert draw.shape == (100, 2, 2)
        np.testing.assert_allclose(draw[:, :, 0], 0.25)
        np.testing.assert_allclose(draw[:, :, 1], 1.0)
    # If policies are identical on every image even varying by seed,
    # a common draw must produce exactly zero contrasts.
    rng = np.random.default_rng(21)
    same = np.tile(rng.integers(0, 2, (1, 4, 8)), (3, 1, 1))
    for draw in bootstrap(same, groups, 100, 7).values():
        np.testing.assert_array_equal(draw, 0)
    with pytest.raises(ValueError):
        bootstrap(same[:, :, :-1], groups, 100, 7)

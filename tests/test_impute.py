"""Parity with NumPy's column reductions, with or without Numba JIT."""

import numpy as np
import pytest

from sift._impute import mean_impute


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("copy", [True, False])
def test_mean_impute_matches_numpy_bytes(dtype, order, copy):
    X = np.array(np.random.default_rng(7).normal(size=(1024, 65)), dtype=dtype, order=order)
    X[::37] = np.nan
    X[::17, 1] = np.inf
    X[::23, 2] = -np.inf
    X[:, 0] = np.nan
    X[:2, 3] = [np.finfo(dtype).max, -np.finfo(dtype).max]

    # The default copy changes the reduction order for Fortran inputs.
    work = X.copy() if copy else X
    finite = np.isfinite(work)
    sums = np.where(finite, work, 0.0).sum(axis=0, dtype=np.float64)
    means = sums / np.maximum(finite.sum(axis=0), 1)
    expected = np.where(finite, work, means.astype(dtype))

    result = mean_impute(X, copy=copy)
    assert (result is X) == (not copy)
    assert result.dtype == dtype
    assert result.tobytes() == expected.tobytes()


def test_mean_impute_preserves_numpy_overflow_only_when_imputing():
    X = np.zeros((1024, 65))
    X[:2, :2] = [1e308, -1e308]
    with np.errstate(over="raise"):
        assert mean_impute(X).tobytes() == X.tobytes()

    X[2, :2] = np.nan
    with pytest.warns(RuntimeWarning, match="overflow"):
        result = mean_impute(X)
    np.testing.assert_array_equal(result[2, :2], [np.inf, -np.inf])

"""Centralized imputation utilities."""

from __future__ import annotations

import numpy as np

try:
    from numba.extending import is_jitted

    from sift._numba import njit_optional_cache
except ImportError:
    _IMPUTE_COMPILED = False
else:
    @njit_optional_cache
    def _finite_sums_counts(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, p = X.shape
        sums = np.zeros(p, dtype=np.float64)
        counts = np.zeros(p, dtype=np.int64)
        for i in range(n):
            for j in range(p):
                value = X[i, j]
                finite = np.isfinite(value)
                sums[j] += value if finite else 0.0
                counts[j] += finite
        return sums, counts

    @njit_optional_cache
    def _fill_nonfinite(X: np.ndarray, means: np.ndarray) -> None:
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                if not np.isfinite(X[i, j]):
                    X[i, j] = means[j]

    _IMPUTE_COMPILED = is_jitted(_finite_sums_counts)


def _column_means(sums: np.ndarray, counts: np.ndarray, dtype: np.dtype) -> np.ndarray:
    return np.divide(
        sums,
        counts,
        out=np.zeros_like(sums, dtype=np.float64),
        where=counts > 0,
    ).astype(dtype, copy=False)


def mean_impute(X: np.ndarray, *, copy: bool = True) -> np.ndarray:
    """Replace non-finite values with column means.

    Parameters
    ----------
    X : ndarray of shape (n, p)
        Feature matrix, may contain NaN/inf.
    copy : bool
        If True, operate on a copy. If False, modify in place when possible.
        Non-floating inputs are always cast to float64, which allocates.

    Returns
    -------
    X_imputed : ndarray of shape (n, p)
        Feature matrix with non-finite values replaced by column means.
        Columns that are entirely non-finite are filled with 0.
    """
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("mean_impute expects 2D array")

    if not np.issubdtype(X.dtype, np.floating):
        X = X.astype(np.float64, copy=True)
    elif copy:
        X = X.copy()

    # Avoid JIT startup on small inputs. Only replace NumPy's strided
    # axis-0 sum, since a contiguous reduction can use pairwise summation.
    if (
        _IMPUTE_COMPILED
        and X.size >= 65_536
        and X.flags.c_contiguous
        and X.flags.writeable
        and X.shape[1] > 1
        and X.dtype in (np.float32, np.float64)
    ):
        sums, counts = _finite_sums_counts(X)
        if np.all(counts == X.shape[0]):
            return X
        # On overflow, let NumPy reproduce the original result and errstate.
        if np.isfinite(sums).all():
            _fill_nonfinite(X, _column_means(sums, counts, X.dtype))
            return X

    mask = ~np.isfinite(X)
    if not mask.any():
        return X

    X[mask] = np.nan
    finite = np.isfinite(X)
    counts = finite.sum(axis=0)
    sums = np.where(finite, X, 0.0).sum(axis=0, dtype=np.float64)
    col_means = _column_means(sums, counts, X.dtype)

    row_idx, col_idx = np.where(mask)
    X[row_idx, col_idx] = col_means[col_idx]
    return X

"""Gaussian copula transforms and caching for fast selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from joblib import Parallel, delayed, effective_n_jobs
from numba.extending import is_jitted
from scipy.special import ndtri

from sift._numba import njit_optional_cache

RankBackend = Literal["serial", "threads", "processes"]

# Below the minimum NumPy's comparison sort beats the radix kernel's fixed
# cost of four 65,536-bucket histograms; above the maximum its int32 bucket
# offsets would overflow.  The probe is the row sample that predicts a column
# which has to keep the introsort order.
_RADIX_ARGSORT_MIN_N = 16_384
_RADIX_ARGSORT_MAX_N = 2**31 - 1
_RADIX_ARGSORT_PROBE = 1_024


@dataclass
class FeatureCache:
    """Cached feature-side copula transform.

    Holds the weighted rank-Gaussian (copula) transform of a feature matrix
    together with the row/column bookkeeping needed to map results back to the
    caller's original matrix.  Build one with ``build_cache`` and reuse it
    across many *separate* 1-D targets, or pass a 2-D ``y`` to
    ``sift.select_cached(..., method="cefsplus")`` for joint multi-output
    CEFS+. Reusing one cache across separate single-target calls is not
    itself joint multi-output support: each 1-D call still selects for that
    target alone.  The expensive per-column rank transform (and, when
    requested, the ``p x p`` correlation matrix) is paid once, after which
    ``sift.select_cached``, ``sift.select_fdr`` and the Gaussian filter
    routes only need a fresh ``y``.  Instances are plain mutable dataclasses
    and are safe to pickle, but the consumers validate their structural
    contract on every call, so do not hand-edit the fields.

    Parameters
    ----------
    Z : ndarray of shape (n_cached_rows, n_valid_features), float32
        Weighted rank-Gaussian scores.  Each column is mapped through weighted
        mid-ranks and the normal quantile function, then weighted-standardized
        to mean 0 and variance 1.  Non-finite input entries are replaced by
        their column mean before the transform, so a column that ends up
        constant is dropped rather than stored.
    Rxx : ndarray of shape (n_valid_features, n_valid_features), float32 or None
        Weighted correlation matrix of ``Z``, or ``None`` when the cache was
        built with ``compute_Rxx=False``.  Consumers that need it recompute a
        local copy and, with ``verbose=True``, say so.
    valid_cols : ndarray of shape (n_valid_features,), int
        Column positions in the *original* matrix that survived the constant
        column filter, in increasing order.  ``Z[:, j]`` is original column
        ``valid_cols[j]``.
    row_idx : ndarray of shape (n_cached_rows,), int
        Row positions in the original matrix that the cache retained: the
        positive-weight rows, subsampled without replacement when ``subsample``
        applied.  Consumers index a full-length ``y`` with this array.
    sample_weight : ndarray of shape (n_cached_rows,), float32
        Weights of the retained rows, rescaled to mean 1 up to float32
        rounding; the realized mean is 1 only to about 1e-7.
    n_rows_original : int
        Row count of the matrix the cache was built from.  Consumers require a
        target of exactly this length.
    feature_names : list of str or None, default None
        Labels of *every* original column (length ``n_features``, not
        ``n_valid_features``).  ``build_cache`` always fills this in;
        ``None`` only appears on hand-constructed caches and disables the
        name-based result paths.
    feature_names_are_synthetic : bool, default False
        ``True`` when ``feature_names`` holds the generated positional labels
        ``"x0", "x1", ...`` because the source matrix was an unlabelled array.
        This provenance flag is what lets consumers refuse to treat a
        positional cache as if it carried real DataFrame labels, so a cache
        without it is rejected as too old.

    Attributes
    ----------
    Z, Rxx, valid_cols, row_idx, sample_weight, n_rows_original, feature_names,
    feature_names_are_synthetic
        The constructor parameters above, stored as-is.

    See Also
    --------
    build_cache : Build a cache from a feature matrix.
    sift.select_cached : Select features from a cache for one or jointly several targets.
    sift.select_fdr : Knockoff selection that accepts a prebuilt cache.
    sift.sample_knockoffs : Draw one Gaussian knockoff copy of a cache.

    Notes
    -----
    The cache is a *positional* object: ``valid_cols`` and ``row_idx`` are the
    only bridge back to the caller's matrix, so a cache must only ever be used
    with the same columns, in the same order, that built it.  Named caches
    (``feature_names_are_synthetic=False``) additionally require a DataFrame
    whose labels match exactly; positional caches require the compatible
    ndarray.  Weights and the subsample are frozen into the cache, which is why
    ``sample_weight``, ``subsample`` and ``random_state`` cannot be passed
    again alongside a prebuilt cache.

    Row identity is *not* verified.  Consumers check only the row count
    (``n_rows_original``) and the column names and order; the feature side
    always comes from ``Z``.  A same-shape, same-names matrix holding
    different rows -- a row permutation, a later vintage -- is therefore
    accepted without an error and silently returns results for the *cached*
    rows' features paired with the new ``y``.  Rebuild the cache whenever the
    rows change.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from sift import build_cache
    >>> rng = np.random.default_rng(0)
    >>> X = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    >>> cache = build_cache(X, compute_Rxx=True)
    >>> cache.Z.shape, cache.Rxx.shape
    ((200, 4), (4, 4))
    >>> cache.feature_names, cache.feature_names_are_synthetic
    (['a', 'b', 'c', 'd'], False)
    >>> cache.valid_cols.tolist(), int(cache.n_rows_original)
    ([0, 1, 2, 3], 200)
    >>> float(np.round(cache.sample_weight.mean(), 6))
    1.0
    """

    Z: np.ndarray
    Rxx: np.ndarray | None
    valid_cols: np.ndarray
    row_idx: np.ndarray
    sample_weight: np.ndarray
    n_rows_original: int
    feature_names: list[str] | None = None
    feature_names_are_synthetic: bool = False


def build_cache(
    X,
    sample_weight: np.ndarray | None = None,
    subsample: int | None = 50_000,
    random_state: int = 0,
    compute_Rxx: bool = False,
    min_std: float = 0.0,
    n_jobs: int = 1,
    rank_backend: RankBackend = "serial",
    column_batch_size: int | None = None,
) -> FeatureCache:
    """Build a feature-side copula cache.

    Applies the weighted rank-Gaussian (copula) transform column by column and
    packages the result, together with the retained row and column positions,
    as a ``FeatureCache``.  Reach for this when several 1-D targets share one
    feature matrix, or when a later ``select_cached`` call will pass a 2-D
    ``y`` for joint CEFS+: the transform (and optionally the ``p x p``
    correlation matrix) is computed once here, and ``sift.select_cached``,
    ``sift.select_fdr`` and the Gaussian filter routes then reuse it.
    Reusing the cache across separate 1-D ``y`` calls is not joint
    multi-output selection.  By default it subsamples to 50,000
    positive-weight rows with seed 0, skips the correlation matrix, drops
    only exactly-constant columns, and returns the cache; nothing about the
    target is involved, so one cache is valid for every target measured on
    the same rows.

    Parameters
    ----------
    X : DataFrame or ndarray of shape (n_samples, n_features)
        Numeric feature matrix.  DataFrame column labels are recorded in
        ``FeatureCache.feature_names``; an unlabelled array gets the generated
        labels ``"x0", "x1", ...`` and ``feature_names_are_synthetic=True``.
        Object, category, and string columns are rejected rather than encoded,
        as are datetime-like columns; non-finite entries are mean-imputed over
        the retained rows.
    sample_weight : ndarray of shape (n_samples,) or None, default None
        Non-negative, finite row weights, ``None`` meaning uniform.  Weights
        are normalized to mean 1 before use.  Zero-weight rows are excluded
        from the cache entirely, so they can never be drawn by the subsample.
    subsample : int or None, default 50000
        Maximum number of positive-weight rows to retain.  When more rows
        qualify, exactly ``subsample`` of them are drawn without replacement
        using ``random_state``.  ``None`` keeps every positive-weight row.
    random_state : int, default 0
        Seed for the subsampling draw only; the transform itself is
        deterministic.  Reuse the same seed to rebuild an identical cache.
    compute_Rxx : bool, default False
        When ``True``, also compute the weighted correlation matrix of ``Z``
        and store it as ``FeatureCache.Rxx``.  Costs ``O(n * p^2)`` time and
        ``p^2`` float32 entries of memory, but lets every later selection skip
        that work.  Pass ``True`` when the cache will be reused, particularly
        for ``sift.select_fdr``, which needs the matrix for knockoffs.
    min_std : float, default 0.0
        Columns whose standard deviation over the retained, mean-imputed rows
        is not greater than this are dropped from the cache and omitted from
        ``valid_cols``.  Must be finite and non-negative; the default drops
        only exactly-constant columns.
    n_jobs : int, default 1
        Worker count for the column-wise transform, passed to joblib.  Ignored
        when ``rank_backend="serial"``.  Must not be 0.
    rank_backend : {"serial", "threads", "processes"}, default "serial"
        How to parallelize the per-column transform.  ``"threads"`` is usually
        the right choice for wide matrices because the sort and the normal
        quantile release the GIL; ``"processes"`` isolates workers but copies
        ``X`` into each one.
    column_batch_size : int or None, default None
        Prepare this many columns at a time, avoiding full-width retained-row
        and imputation copies. The rank transform and retained rows are
        unchanged. Batches have at least two columns when the input does, and
        a final single column is included in the preceding batch to preserve
        NumPy's column-reduction order. ``None`` keeps the original path.

    Returns
    -------
    FeatureCache
        Cache holding ``Z`` (float32, shape ``(n_cached_rows, n_valid)``),
        ``Rxx`` (float32 ``(n_valid, n_valid)`` or ``None``), the retained
        ``valid_cols`` and ``row_idx`` position arrays, the rescaled
        ``sample_weight``, ``n_rows_original``, and the feature-name
        provenance.

    Raises
    ------
    ValueError
        If ``X`` holds object/category/string or datetime-like columns; if
        ``min_std`` is negative or non-finite; if ``sample_weight`` has the
        wrong length or contains negative or non-finite values; if the
        retained rows carry zero total weight; or if every column is dropped
        as constant.

    See Also
    --------
    FeatureCache : The returned container and its field contract.
    sift.select_cached : Run one cache-backed selection per target.
    sift.select_fdr : Knockoff selection from a prebuilt cache.
    sift.select_cefsplus : Filter selector that accepts ``cache=``.

    Notes
    -----
    The transform maps each column to weighted mid-ranks, pushes them through
    the normal quantile function, and weighted-standardizes the result, so
    Gaussian correlations of ``Z`` are rank (copula) correlations of ``X`` and
    are invariant to any monotone rescaling of a feature.  Ties share a
    mid-rank, so the output does not depend on tie order.  Cost is
    ``O(n log n)`` per column for the sort, plus ``O(n p^2)`` if
    ``compute_Rxx=True``.  Because the cache freezes the rows and weights it
    was built from, consumers reject ``sample_weight``, ``subsample`` and
    ``random_state`` passed alongside a prebuilt cache rather than silently
    ignoring them.

    What consumers do *not* check is row identity: only the row count and the
    column names and order are validated, and the feature side always comes
    from the cached ``Z``.  Handing a later call a same-shape, same-names
    matrix whose rows differ -- a permutation, a refreshed vintage -- raises
    nothing and silently selects for the *cached* rows' features paired with
    the new ``y``.  Build a new cache whenever the rows change.

    Examples
    --------
    >>> import numpy as np
    >>> from sift import build_cache, select_cached
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(300, 6))
    >>> y1 = X[:, 0] + 0.1 * rng.normal(size=300)
    >>> y2 = X[:, 3] + 0.1 * rng.normal(size=300)
    >>> cache = build_cache(X, compute_Rxx=True, subsample=None)
    >>> cache.Z.shape
    (300, 6)
    >>> select_cached(cache, y1, k=1), select_cached(cache, y2, k=1)
    (['x0'], ['x3'])
    """
    from sift._impute import mean_impute
    from sift._preprocess import (
        ensure_weights,
        extract_feature_names,
        reject_datetime_like_features,
        to_numpy,
    )

    feature_names = extract_feature_names(X)
    feature_names_are_synthetic = feature_names is None
    reject_datetime_like_features(X)
    if hasattr(X, "select_dtypes"):
        non_numeric = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
        if non_numeric:
            sample = non_numeric[:5]
            suffix = "..." if len(non_numeric) > 5 else ""
            raise ValueError(
                f"Non-numeric columns found: {sample}{suffix}. "
                "Encode categorical columns before using gaussian estimator."
            )
    X_arr = to_numpy(X, dtype=np.float64)
    n, p = X_arr.shape
    if feature_names is None:
        feature_names = [f"x{i}" for i in range(p)]

    if not np.isfinite(min_std) or min_std < 0.0:
        raise ValueError("min_std must be finite and non-negative")

    w = ensure_weights(sample_weight, n, normalize=True)
    positive = np.flatnonzero(w > 0.0)
    if subsample is not None and positive.size > subsample:
        rng = np.random.default_rng(random_state)
        row_idx = rng.choice(positive, size=subsample, replace=False)
    else:
        row_idx = positive

    ws = w[row_idx]
    weight_mean = float(ws.mean())
    if not np.isfinite(weight_mean) or weight_mean <= 0.0:
        raise ValueError("Subsample has zero total weight; check sample_weight/subsample.")
    ws = ws / weight_mean
    if column_batch_size is None:
        Xs = mean_impute(X_arr[row_idx], copy=False)
        valid_mask = np.std(Xs, axis=0) > min_std
        valid_cols = np.where(valid_mask)[0]
        Xs = Xs[:, valid_mask]
        if Xs.shape[1] == 0:
            raise ValueError("All features were filtered out (constant or invalid). Cannot build cache.")
        Z = weighted_rank_gauss_2d(Xs, ws, n_jobs=n_jobs, rank_backend=rank_backend)
    else:
        if (isinstance(column_batch_size, (bool, np.bool_))
                or not isinstance(column_batch_size, (int, np.integer))
                or column_batch_size < 1):
            raise ValueError("column_batch_size must be a positive integer or None")
        Z = np.empty((len(row_idx), p), dtype=np.float32)
        kept = []
        offset = 0
        batch_size = max(2, int(column_batch_size))
        start = 0
        while start < p:
            stop = min(p, start + batch_size)
            if p - stop == 1:
                stop = p
            block = mean_impute(X_arr[row_idx, start:stop], copy=False)
            valid = np.flatnonzero(np.std(block, axis=0) > min_std)
            if valid.size:
                scores = weighted_rank_gauss_2d(
                    block[:, valid], ws, n_jobs=n_jobs, rank_backend=rank_backend,
                )
                Z[:, offset:offset + valid.size] = scores
                offset += valid.size
                kept.extend(start + valid)
                del scores
            del block
            start = stop
        if not kept:
            raise ValueError("All features were filtered out (constant or invalid). Cannot build cache.")
        valid_cols = np.asarray(kept, dtype=np.int64)
        Z = Z[:, :offset]

    Rxx = weighted_correlation_matrix(Z, ws) if compute_Rxx else None

    return FeatureCache(
        Z=Z.astype(np.float32, copy=False),
        Rxx=Rxx.astype(np.float32) if Rxx is not None else None,
        valid_cols=valid_cols,
        row_idx=row_idx,
        sample_weight=ws.astype(np.float32),
        n_rows_original=n,
        feature_names=feature_names,
        feature_names_are_synthetic=feature_names_are_synthetic,
    )


def _standardized_gauss_scores(ranks: np.ndarray, w_sorted: np.ndarray, total: float) -> np.ndarray:
    """Map weighted mid-ranks to weighted-standardized Gaussian scores."""
    u = ranks / total
    np.clip(u, 1e-6, 1 - 1e-6, out=u)
    z = ndtri(u)
    z_mean = np.dot(w_sorted, z) / total
    z -= z_mean
    z_var = np.dot(w_sorted, z * z) / total
    z_std = np.sqrt(z_var) if z_var > 1e-12 else 1.0
    z /= z_std
    return z


def _uniform_gauss_template(m: int, weight: float = 1.0) -> np.ndarray:
    """Standardized Gaussian scores for ``m`` untied rows with equal weights.

    With constant weights and no ties the weighted mid-rank of the ``i``-th
    sorted value is ``(i + 0.5) * w`` out of ``m * w``, so the transformed
    column is the same vector for every feature; only the sort order differs.
    The arithmetic mirrors the general path exactly so the template is
    bitwise identical to a per-column computation.
    """
    w_sorted = np.full(m, float(weight), dtype=np.float64)
    return _standardized_gauss_scores(_untied_ranks(w_sorted), w_sorted, float(w_sorted.sum()))


def _untied_ranks(w_sorted: np.ndarray) -> np.ndarray:
    """Weighted mid-ranks for untied sorted rows (same arithmetic as tie blocks)."""
    m = w_sorted.shape[0]
    ranks = np.empty(m, dtype=np.float64)
    ranks[0] = 0.0
    if m > 1:
        np.cumsum(w_sorted[:-1], out=ranks[1:])
    ranks += 0.5 * w_sorted
    return ranks


@njit_optional_cache(cache=True, nogil=True)
def _radix_argsort_float64(x: np.ndarray) -> np.ndarray:
    """Stable argsort of a C-contiguous float64 vector shorter than ``2**31``.

    Returns the permutation of ``np.argsort(x, kind="stable")`` from an LSD
    radix sort over four 16-bit digits of an order-preserving ``uint64`` key:
    the IEEE-754 bits with the sign bit set for non-negative values and every
    bit flipped for negative ones.  ``-0.0`` takes the key of ``+0.0`` and
    every NaN the largest key, so signed zeros tie and NaNs sort last exactly
    as under float comparison.  A digit shared by all keys skips its pass.
    """
    n = x.shape[0]
    if n < 2:
        return np.arange(n)

    zero = np.uint64(0)
    sign = np.uint64(0x8000000000000000)
    magnitude = np.uint64(0x7FFFFFFFFFFFFFFF)
    infinity = np.uint64(0x7FF0000000000000)
    digit = np.uint64(0xFFFF)

    bits = x.view(np.uint64)
    # Each key travels with its row index so a pass scatters one stream.
    records = np.empty((n, 2), dtype=np.uint64)
    counts = np.zeros((4, 65536), dtype=np.int32)
    for i in range(n):
        b = bits[i]
        if b == sign:
            b = zero
        key = b ^ ((zero - (b >> np.uint64(63))) | sign)
        if (b & magnitude) > infinity:
            key = ~zero
        records[i, 0] = key
        records[i, 1] = i
        counts[0, key & digit] += 1
        counts[1, (key >> np.uint64(16)) & digit] += 1
        counts[2, (key >> np.uint64(32)) & digit] += 1
        counts[3, key >> np.uint64(48)] += 1

    first_key = records[0, 0]
    last_pass = -1
    for d in range(4):
        if counts[d, (first_key >> np.uint64(16 * d)) & digit] != n:
            last_pass = d
    if last_pass < 0:
        return np.arange(n)

    order = np.empty(n, dtype=np.intp)
    scratch = np.empty((n, 2), dtype=np.uint64)
    for d in range(last_pass + 1):
        shift = np.uint64(16 * d)
        offsets = counts[d]
        if offsets[(first_key >> shift) & digit] == n:
            continue
        total = 0
        for b in range(65536):
            count = offsets[b]
            offsets[b] = total
            total += count
        if d == last_pass:
            for i in range(n):
                b = (records[i, 0] >> shift) & digit
                pos = offsets[b]
                offsets[b] = pos + 1
                order[pos] = records[i, 1]
        else:
            for i in range(n):
                key = records[i, 0]
                b = (key >> shift) & digit
                pos = offsets[b]
                offsets[b] = pos + 1
                scratch[pos, 0] = key
                scratch[pos, 1] = records[i, 1]
            records, scratch = scratch, records
    return order


# With ``NUMBA_DISABLE_JIT`` the kernel stays a plain Python function, which
# must never run in place of NumPy's compiled sort.
_RADIX_ARGSORT_COMPILED = is_jitted(_radix_argsort_float64)


def _tied_weights_differ(x_sorted: np.ndarray, w_sorted: np.ndarray) -> bool:
    """Whether some run of equal sorted values carries unequal weights.

    Tied weights are summed in sort order, and that float64 rounding reaches
    the float32 scores about once per 10**8 values.  Such a column therefore
    keeps the introsort order it has always been summed in; every other
    column gives the same sums under any order within its ties.
    """
    return bool(((x_sorted[1:] == x_sorted[:-1]) & (w_sorted[1:] != w_sorted[:-1])).any())


def weighted_rank_gauss_1d(
    x: np.ndarray,
    w: np.ndarray,
    *,
    _template: np.ndarray | None = None,
) -> np.ndarray:
    """Weighted rank-based Gaussian transform.

    Ties receive the same weighted mid-rank. Weights are accumulated in
    float64 regardless of the input dtype. ``_template`` is an internal
    fast-path hook used by ``weighted_rank_gauss_2d``: when all weights are
    equal and a column has no ties or missing values, the standardized scores
    of the sorted column equal a precomputed template and only need to be
    scattered back into row order.
    """
    mask = np.isfinite(x)
    m = int(mask.sum())
    if m <= 1:
        return np.zeros_like(x, dtype=np.float32)

    w64 = np.asarray(w, dtype=np.float64)
    all_finite = m == x.shape[0]
    x_valid = x if all_finite else x[mask]
    w_valid = w64 if all_finite else w64[mask]

    # The sorted values and tie blocks are the same for any order within a
    # tie block, so NumPy's unstable default introsort and the stable radix
    # kernel differ only for the columns ``_tied_weights_differ`` reports.
    use_radix = (
        _RADIX_ARGSORT_COMPILED
        and type(x_valid) is np.ndarray
        and x_valid.dtype == np.float64
        and x_valid.flags.c_contiguous
        and _RADIX_ARGSORT_MIN_N <= m <= _RADIX_ARGSORT_MAX_N
    )
    if use_radix and _template is None:
        # A row sample that already shows such ties skips the radix sort
        # that the check after it would only discard.
        x_probe = x_valid[:: m // _RADIX_ARGSORT_PROBE]
        w_probe = w_valid[:: m // _RADIX_ARGSORT_PROBE]
        probe = np.argsort(x_probe, kind="stable")
        use_radix = not _tied_weights_differ(x_probe[probe], w_probe[probe])
    if use_radix:
        order = _radix_argsort_float64(x_valid)
    else:
        order = np.argsort(x_valid, kind="quicksort")
    x_sorted = x_valid[order]

    block_start = np.empty(m, dtype=bool)
    block_start[0] = True
    np.not_equal(x_sorted[1:], x_sorted[:-1], out=block_start[1:])
    no_ties = bool(block_start.all())

    if no_ties and all_finite and _template is not None and _template.shape[0] == m:
        out = np.empty(x.shape[0], dtype=np.float32)
        out[order] = _template
        return out

    w_sorted = w_valid[order]
    if use_radix and not no_ties and _tied_weights_differ(x_sorted, w_sorted):
        order = np.argsort(x_valid, kind="quicksort")
        w_sorted = w_valid[order]
    total = float(w_sorted.sum())
    if not np.isfinite(total) or total <= 0.0:
        return np.zeros_like(x, dtype=np.float32)

    if no_ties:
        ranks = _untied_ranks(w_sorted)
    else:
        starts = np.flatnonzero(block_start)
        block_weights = np.add.reduceat(w_sorted, starts)
        cum_before = np.empty_like(block_weights, dtype=np.float64)
        cum_before[0] = 0.0
        if block_weights.shape[0] > 1:
            np.cumsum(block_weights[:-1], out=cum_before[1:])
        block_ranks = cum_before + 0.5 * block_weights
        block_lengths = np.diff(np.append(starts, m))
        ranks = np.repeat(block_ranks, block_lengths)

    z = _standardized_gauss_scores(ranks, w_sorted, total)

    if all_finite:
        out = np.empty(x.shape[0], dtype=np.float32)
        out[order] = z
        return out
    scattered = np.empty(m, dtype=np.float32)
    scattered[order] = z
    out = np.zeros(x.shape[0], dtype=np.float32)
    out[mask] = scattered
    return out


def _validate_rank_backend(rank_backend: RankBackend, n_jobs: int) -> RankBackend:
    if n_jobs == 0:
        raise ValueError("n_jobs must not be 0")
    if rank_backend not in ("serial", "threads", "processes"):
        raise ValueError("rank_backend must be one of 'serial', 'threads', or 'processes'")
    return rank_backend


def _rank_gauss_template(w: np.ndarray, n: int) -> np.ndarray | None:
    """Return the shared no-tie template when all weights are equal."""
    w_arr = np.asarray(w)
    if n <= 1 or w_arr.shape[0] != n:
        return None
    if not np.all(w_arr == w_arr[0]) or not np.isfinite(w_arr[0]) or w_arr[0] <= 0.0:
        return None
    return _uniform_gauss_template(n, float(w_arr[0])).astype(np.float32)


def _weighted_rank_gauss_chunk(
    X: np.ndarray,
    w: np.ndarray,
    start: int,
    stop: int,
    template: np.ndarray | None = None,
) -> tuple[int, np.ndarray]:
    chunk = np.empty((X.shape[0], stop - start), dtype=np.float32)
    column = np.empty(X.shape[0], dtype=X.dtype)
    for offset, j in enumerate(range(start, stop)):
        np.copyto(column, X[:, j])
        chunk[:, offset] = weighted_rank_gauss_1d(column, w, _template=template)
    return start, chunk


def _weighted_rank_gauss_into(
    Z: np.ndarray,
    X: np.ndarray,
    w: np.ndarray,
    start: int,
    stop: int,
    template: np.ndarray | None,
) -> None:
    # One contiguous copy per column serves the sort and every later gather
    # in place of repeated strided reads of ``X``.
    column = np.empty(X.shape[0], dtype=X.dtype)
    for j in range(start, stop):
        np.copyto(column, X[:, j])
        Z[:, j] = weighted_rank_gauss_1d(column, w, _template=template)


def weighted_rank_gauss_2d(
    X: np.ndarray,
    w: np.ndarray,
    *,
    n_jobs: int = 1,
    rank_backend: RankBackend = "serial",
) -> np.ndarray:
    """Column-wise weighted rank-Gaussian transform.

    ``rank_backend="threads"`` parallelizes columns with threads (the sort and
    the Gaussian quantile release the GIL); ``"processes"`` uses joblib process
    workers, which costs a copy of ``X`` per worker.
    """
    rank_backend = _validate_rank_backend(rank_backend, n_jobs)
    n, p = X.shape
    Z = np.empty((n, p), dtype=np.float32)
    template = _rank_gauss_template(w, n)
    n_workers = max(1, min(p, effective_n_jobs(n_jobs))) if p else 1
    if rank_backend == "serial" or n_workers <= 1:
        _weighted_rank_gauss_into(Z, X, w, 0, p, template)
        return Z

    bounds = np.linspace(0, p, n_workers + 1, dtype=np.int64)
    if rank_backend == "threads":
        Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_weighted_rank_gauss_into)(Z, X, w, int(bounds[i]), int(bounds[i + 1]), template)
            for i in range(n_workers)
            if bounds[i] < bounds[i + 1]
        )
        return Z

    chunks = Parallel(n_jobs=n_jobs, prefer="processes", max_nbytes="16M", batch_size=1)(
        delayed(_weighted_rank_gauss_chunk)(X, w, int(bounds[i]), int(bounds[i + 1]), template)
        for i in range(n_workers)
        if bounds[i] < bounds[i + 1]
    )
    for start, chunk in chunks:
        Z[:, start : start + chunk.shape[1]] = chunk
    return Z


@njit_optional_cache(cache=True)
def weighted_correlation_matrix_numba(Z: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Numba fallback for small matrices or when BLAS is slower."""
    n, p = Z.shape
    w_sum = 0.0
    for i in range(n):
        w_sum += w[i]

    R = np.empty((p, p), dtype=np.float64)
    for j in range(p):
        for k in range(j, p):
            val = 0.0
            for i in range(n):
                val += w[i] * Z[i, j] * Z[i, k]
            val /= w_sum
            val = max(-0.999999, min(0.999999, val))
            R[j, k] = val
            R[k, j] = val
        R[j, j] = 1.0
    return R


def weighted_correlation_matrix_blas(
    Z: np.ndarray,
    w: np.ndarray,
    batch_size: int = 50_000,
) -> np.ndarray:
    """Weighted correlation matrix using chunked BLAS."""
    if Z.ndim != 2:
        raise ValueError("Z must be 2D")

    Z = np.asarray(Z)
    n, p = Z.shape
    w = np.asarray(w, dtype=np.float64).ravel()

    if w.shape[0] != n:
        raise ValueError("w length must match Z rows")
    if not np.isfinite(w).all():
        raise ValueError("Non-finite weights are not allowed")
    if np.any(w < 0):
        raise ValueError("Negative weights are not allowed")

    w_sum = float(w.sum())
    if w_sum <= 0.0:
        raise ValueError("Weights must sum to > 0")

    R = np.zeros((p, p), dtype=np.float64)
    batch_size = max(1, int(batch_size))
    sqrt_w = np.sqrt(w)

    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        # Scale rows by sqrt(w) so the weighted Gram is a symmetric rank-k
        # update (Zw' Zw), which BLAS computes with half the flops of Z' (w Z).
        Zw = Z[start:stop] * sqrt_w[start:stop, None]
        if Zw.dtype != np.float64:
            Zw = Zw.astype(np.float64, copy=False)
        # Some CatBoost/OpenMP builds leave stale floating-point status flags
        # that NumPy reports on the next finite BLAS matmul. Suppress only the
        # operation-level warning and validate the accumulated Gram below so
        # genuine overflow/non-finite output still fails explicitly.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            R += Zw.T @ Zw

    if not np.isfinite(R).all():
        raise FloatingPointError("Weighted correlation Gram was non-finite")

    R /= w_sum
    R = 0.5 * (R + R.T)
    np.clip(R, -0.999999, 0.999999, out=R)
    np.fill_diagonal(R, 1.0)

    return R


def weighted_correlation_matrix(
    Z: np.ndarray,
    w: np.ndarray,
    *,
    backend: Literal["auto", "blas", "numba"] = "auto",
    batch_size: int = 50_000,
) -> np.ndarray:
    """
    Weighted correlation matrix.

    backend="blas" (default): chunked BLAS, fast for moderate/large p
    backend="numba": njit loop fallback, useful for tiny p or njit-call sites
    """
    if backend == "auto":
        Z0 = np.asarray(Z)
        n, p = Z0.shape
        backend = "numba" if p <= 32 and n <= 50_000 else "blas"
    if backend == "blas":
        return weighted_correlation_matrix_blas(Z, w, batch_size=batch_size)
    if backend == "numba":
        Z64 = np.asarray(Z, dtype=np.float64)
        w64 = np.asarray(w, dtype=np.float64).ravel()
        if Z64.shape[0] != w64.shape[0]:
            raise ValueError("w length must match Z rows")
        if not np.isfinite(w64).all():
            raise ValueError("Non-finite weights are not allowed")
        if np.any(w64 < 0):
            raise ValueError("Negative weights are not allowed")
        if float(w64.sum()) <= 0.0:
            raise ValueError("Weights must sum to > 0")
        return weighted_correlation_matrix_numba(Z64, w64)
    raise ValueError(f"Unknown backend: {backend}")


@njit_optional_cache(cache=True)
def _weighted_corr_with_vector_numba(Z: np.ndarray, zy: np.ndarray, w: np.ndarray) -> np.ndarray:
    n, p = Z.shape
    w_sum = 0.0
    for i in range(n):
        w_sum += w[i]

    r = np.empty(p, dtype=np.float32)
    for j in range(p):
        val = 0.0
        for i in range(n):
            val += w[i] * Z[i, j] * zy[i]
        r[j] = val / w_sum
    return np.clip(r, -0.999999, 0.999999)


def weighted_corr_with_vector_blas(
    Z: np.ndarray,
    zy: np.ndarray,
    w: np.ndarray,
    *,
    batch_size: int = 50_000,
) -> np.ndarray:
    """Uncentered weighted Z'y moments using chunked BLAS."""
    Z_arr = np.asarray(Z)
    if Z_arr.ndim != 2:
        raise ValueError("Z must be 2D")
    n, p = Z_arr.shape
    zy64 = np.asarray(zy, dtype=np.float64).ravel()
    w64 = np.asarray(w, dtype=np.float64).ravel()
    if zy64.shape[0] != n:
        raise ValueError("zy length must match Z rows")
    if w64.shape[0] != n:
        raise ValueError("w length must match Z rows")
    if not np.isfinite(w64).all():
        raise ValueError("Non-finite weights are not allowed")
    if np.any(w64 < 0):
        raise ValueError("Negative weights are not allowed")
    w_sum = float(w64.sum())
    if w_sum <= 0.0:
        raise ValueError("Weights must sum to > 0")

    acc = np.zeros(p, dtype=np.float64)
    wy = w64 * zy64
    batch_size = max(1, int(batch_size))
    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        Zb = Z_arr[start:stop]
        if Zb.dtype != np.float64:
            Zb = Zb.astype(np.float64, copy=False)
        acc += Zb.T @ wy[start:stop]

    r = acc / w_sum
    np.clip(r, -0.999999, 0.999999, out=r)
    return r.astype(np.float32)


def weighted_corr_with_vector(
    Z: np.ndarray,
    zy: np.ndarray,
    w: np.ndarray,
    *,
    backend: Literal["auto", "blas", "numba"] = "auto",
    batch_size: int = 50_000,
) -> np.ndarray:
    """
    Uncentered weighted correlation with one standardized vector.

    This computes weighted second moments; callers rely on cache columns and
    ``zy`` being weighted-standardized before calling.
    """
    Z_arr = np.asarray(Z)
    if Z_arr.ndim != 2:
        raise ValueError("Z must be 2D")
    zy_arr = np.asarray(zy).ravel()
    w_arr = np.asarray(w).ravel()
    if zy_arr.shape[0] != Z_arr.shape[0]:
        raise ValueError("zy length must match Z rows")
    if w_arr.shape[0] != Z_arr.shape[0]:
        raise ValueError("w length must match Z rows")
    if backend == "auto":
        n, p = Z_arr.shape
        backend = "blas" if n * p >= 1_000_000 else "numba"
    if backend == "blas":
        return weighted_corr_with_vector_blas(Z_arr, zy_arr, w_arr, batch_size=batch_size)
    if backend == "numba":
        return _weighted_corr_with_vector_numba(Z_arr, zy_arr, w_arr)
    raise ValueError(f"Unknown backend: {backend}")


@njit_optional_cache(cache=True)
def gaussian_mi_from_corr(r: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Gaussian MI approximation: I(X;Y) = -0.5 * log(1 - r²)."""
    r2 = np.clip(r * r, 0.0, 1.0 - eps)
    return -0.5 * np.log(1.0 - r2)


def greedy_corr_prune(
    candidates: np.ndarray,
    Rxx: np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.95,
) -> np.ndarray:
    """Prune candidates with high correlation to higher-scoring features."""
    if len(candidates) == 0:
        return candidates

    order = candidates[np.lexsort((candidates, -scores[candidates]))]
    keep = []
    active = np.ones(len(order), dtype=bool)

    for i, fi in enumerate(order):
        if not active[i]:
            continue
        keep.append(fi)
        later = order[i + 1 :]
        active[i + 1 :] &= ~(np.abs(Rxx[fi, later]) >= threshold)

    return np.array(keep, dtype=np.int64)

"""Feature-cache reuse, provenance, numerical consistency and input validation."""

from __future__ import annotations

import pickle
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import sift
from sift import (
    ClassicFeatureCache,
    FeatureCache,
    build_cache,
    build_classic_cache,
    select_cached,
    select_cefsplus,
    select_fdr,
    select_jmi,
    select_jmim,
    select_mrmr,
)
from sift.estimators import copula
from sift.selection.knockoff_filter import sample_knockoffs
from sift.selectors import KnockoffSelector, MRMRSelector


@pytest.mark.parametrize(
    "indices,objective", [(False, False), (True, False), (False, True), (True, True)]
)
def test_select_cached_four_legacy_shapes(contract_data, indices, objective):
    value = sift.select_cached(
        contract_data.cache,
        contract_data.y,
        k=2,
        return_indices=indices,
        return_objective=objective,
    )
    if not (indices or objective):
        assert type(value) is list and value == ["signal", "weak"]
        return
    assert type(value) is tuple and len(value) == 1 + indices + objective
    assert value[0] == ["signal", "weak"]
    if indices:
        assert value[1] == [0, 2]
    if objective:
        assert value[-1].shape == (2,) and np.isfinite(value[-1]).all()


def _matrix(n: int, p: int = 4) -> np.ndarray:
    rng = np.random.default_rng(123)
    X = rng.normal(size=(n, p))
    X[:, 0] = np.linspace(-1.0, 1.0, n)
    return X


def test_build_cache_weighted_subsample_retains_all_positive_rows_when_under_cap():
    n = 10000
    X = _matrix(n)
    positive = np.arange(7, 7 + 50 * 101, 101)
    w = np.zeros(n, dtype=np.float64)
    w[positive] = 1.0
    cache = build_cache(X, sample_weight=w, subsample=100, random_state=0)
    np.testing.assert_array_equal(np.sort(cache.row_idx), positive)
    assert cache.sample_weight.shape[0] == positive.shape[0]


def test_build_cache_weighted_subsample_draws_only_positive_rows_when_over_cap():
    n = 10000
    X = _matrix(n)
    positive = np.arange(0, n, 2)
    w = np.zeros(n, dtype=np.float64)
    w[positive] = 1.0
    cache = build_cache(X, sample_weight=w, subsample=100, random_state=7)
    assert cache.row_idx.shape[0] == 100
    assert np.all(w[cache.row_idx] > 0.0)


def test_select_fdr_weighted_x_path_handles_sparse_positive_support():
    n = 400
    rng = np.random.default_rng(45)
    X = rng.normal(size=(n, 8))
    positive = np.arange(0, n, 4)
    w = np.zeros(n, dtype=np.float64)
    w[positive] = rng.uniform(0.5, 2.0, size=positive.shape[0])
    y = X[:, 0] + 0.1 * rng.normal(size=n)
    result = select_fdr(
        X, y, q=0.2, sample_weight=w, subsample=120, random_state=3, verbose=False
    )
    assert result.selector_metadata["weighted_model"] is True
    assert result.selector_metadata["n_rows_used"] == positive.shape[0]


def test_build_cache_rejects_single_positive_weight_row_as_constant():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(20, 4)))
    sample_weight = np.zeros(20)
    sample_weight[0] = 1.0
    with pytest.raises(ValueError, match="All features were filtered out"):
        build_cache(X, sample_weight=sample_weight, subsample=5, random_state=0)


def _regression_frame(n=80, p=5, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y1 = X["f0"] + 0.2 * X["f1"] + 0.05 * rng.normal(size=n)
    y2 = X["f3"] + 0.15 * X["f2"] + 0.05 * rng.normal(size=n)
    return (X, y1, y2)


def test_classic_mrmr_imputation_ignores_zero_weight_rows():
    rng = np.random.default_rng(91)
    y = rng.normal(size=500)
    X = np.column_stack([y + 0.15 * rng.normal(size=500), y + rng.normal(size=500)])
    X[::4, 0] = np.nan
    weights = np.ones(500)
    weights[-20:] = 0
    opts = dict(k=1, task="regression", estimator="classic")
    expected = select_mrmr(X[:-20], y[:-20], **opts)
    assert expected == ["x0"]
    reference = build_classic_cache(X[:-20])
    for value in (0.0, 100.0):
        X[-20:, 0] = value
        cache = build_classic_cache(X, sample_weight=weights)
        np.testing.assert_array_equal(cache.X, reference.X)
        assert select_mrmr(X, y, sample_weight=weights, **opts) == expected
        assert select_mrmr(X, y, cache=cache, **opts) == expected


def test_classic_cache_preserves_binned_mi_w_and_unweighted_eval():
    rng = np.random.default_rng(4)
    n = 40
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + rng.normal(size=n) > 0).astype(int))
    weights = np.array([0.0, 2.0, 3.0, 4.0] * 10, dtype=np.float64)
    cache = build_classic_cache(X, sample_weight=weights, subsample=None)
    assert cache.weights_supplied is True
    np.testing.assert_allclose(cache.mi_w, weights[cache.row_idx])
    assert not np.allclose(cache.mi_w, cache.sample_weight)
    cached = select_jmi(
        X,
        y,
        k=2,
        task="classification",
        estimator="binned",
        cache=cache,
        verbose=False,
        return_result=True,
    )
    plain = select_jmi(
        X,
        y,
        k=2,
        task="classification",
        estimator="binned",
        sample_weight=weights,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    assert cached.selected_features == plain.selected_features
    unweighted_cache = build_classic_cache(X, subsample=None)
    assert unweighted_cache.weights_supplied is False
    result = select_mrmr(
        X,
        X["a"],
        k=1,
        task="regression",
        cache=unweighted_cache,
        verbose=False,
        return_result=True,
        auto_k_config=None,
    )
    assert result.selected_features


def test_classic_cache_type_and_override_walls():
    X, y1, _ = _regression_frame()
    classic = build_classic_cache(X, subsample=None)
    gaussian = build_cache(X, subsample=None)
    with pytest.raises(TypeError, match="select_mrmr"):
        select_cached(classic, y1, k=1)
    with pytest.raises(ValueError, match="estimator='gaussian'"):
        select_mrmr(
            X, y1, k=1, task="regression", estimator="gaussian", cache=classic, verbose=False
        )
    with pytest.raises(ValueError, match="estimator='gaussian'"):
        select_mrmr(
            X, y1, k=1, task="regression", estimator="classic", cache=gaussian, verbose=False
        )
    with pytest.raises(ValueError, match="sample_weight"):
        select_mrmr(
            X,
            y1,
            k=1,
            task="regression",
            cache=classic,
            sample_weight=np.ones(len(X)),
            verbose=False,
        )
    with pytest.raises(ValueError, match="subsample"):
        select_mrmr(X, y1, k=1, task="regression", cache=classic, subsample=20, verbose=False)
    with pytest.raises(ValueError, match="random_state"):
        select_mrmr(X, y1, k=1, task="regression", cache=classic, random_state=3, verbose=False)
    with pytest.raises(ValueError, match="within"):
        select_mrmr(
            X,
            y1,
            k=1,
            task="regression",
            cache=classic,
            within="groups",
            groups=np.repeat(np.arange(8), 10),
            verbose=False,
        )
    # A cache cannot apply an encoding to a column it would have to encode.
    first = X.columns[0]
    with pytest.raises(
        ValueError,
        match=f"cat_encoding='target_cv' cannot be combined with a prebuilt cache because the cache has no encoding provenance, so it cannot encode \\['{first}'\\]",
    ):
        select_mrmr(
            X,
            y1,
            k=1,
            task="regression",
            cache=classic,
            cat_features=[first],
            cat_encoding="target_cv",
            verbose=False,
        )
    weighted = build_classic_cache(X, sample_weight=np.ones(len(X)), subsample=None)
    with pytest.raises(ValueError, match="ksg"):
        select_jmi(
            X, y1, k=1, task="regression", estimator="ksg", cache=weighted, verbose=False
        )
    positional = build_classic_cache(X.to_numpy(), subsample=None)
    with pytest.raises(ValueError, match="positional ndarray"):
        select_mrmr(X, y1, k=1, task="regression", cache=positional, verbose=False)
    named = build_classic_cache(X, subsample=None)
    with pytest.raises(ValueError, match="DataFrame"):
        select_mrmr(X.to_numpy(), y1, k=1, task="regression", cache=named, verbose=False)


def test_classic_cache_pickle_and_provenance():
    X, y1, y2 = _regression_frame()
    cache = build_classic_cache(X, subsample=None, random_state=0)
    restored = pickle.loads(pickle.dumps(cache))
    assert type(restored) is ClassicFeatureCache
    assert restored.subsample_applied is False
    first = select_mrmr(X, y1, k=1, task="regression", cache=cache, verbose=False)
    second = select_mrmr(X, y2, k=1, task="regression", cache=cache, verbose=False)
    assert first != second
    result = select_mrmr(
        X, y1, k=1, task="regression", cache=cache, verbose=False, return_result=True
    )
    meta = result.selector_metadata
    assert meta["cache_kind"] == "classic"
    assert meta["cache_backed"] is True
    assert "random_state" not in meta
    drawn = build_classic_cache(X, subsample=20, random_state=7)
    assert drawn.subsample_applied is True
    drawn_result = select_mrmr(
        X, y1, k=1, task="regression", cache=drawn, verbose=False, return_result=True
    )
    assert drawn_result.selector_metadata["random_state"] == 7
    assert type(build_cache(X, subsample=None)) is FeatureCache


@pytest.mark.parametrize("select_fn", [select_mrmr, select_jmi, select_jmim])
def test_subsampled_cache_matches_the_same_uncached_draw(select_fn):
    """A cache built with subsample/random_state reproduces the uncached run."""
    X, y1, _ = _regression_frame()
    drawn = build_classic_cache(X, subsample=20, random_state=7)
    assert drawn.subsample_applied is True
    assert drawn.X.shape == (20, X.shape[1])
    for k in (1, 3):
        cached = select_fn(
            X, y1, k=k, task="regression", cache=drawn, verbose=False, return_result=True
        )
        plain = select_fn(
            X,
            y1,
            k=k,
            task="regression",
            verbose=False,
            return_result=True,
            subsample=20,
            random_state=7,
        )
        assert cached.selected_features == plain.selected_features
        assert cached.selected_indices == plain.selected_indices
        cached_rank = cached.get_feature_ranking()
        plain_rank = plain.get_feature_ranking()
        assert list(cached_rank["feature"]) == list(plain_rank["feature"])
        assert list(cached_rank["rank"]) == list(plain_rank["rank"])
        assert list(cached_rank["selected"]) == list(plain_rank["selected"])
        np.testing.assert_allclose(cached_rank["relevance"], plain_rank["relevance"])
        pd.testing.assert_frame_equal(cached.ranking_, plain.ranking_)
    # The frozen draw is a real subsample, not the whole matrix: selecting on
    # all 80 rows is a different computation.
    full = select_fn(
        X, y1, k=3, task="regression", verbose=False, subsample=None, return_result=True
    )
    np.testing.assert_array_equal(
        np.sort(np.asarray(drawn.row_idx)),
        np.sort(np.random.default_rng(7).choice(len(X), size=20, replace=False)),
    )
    assert not np.allclose(
        full.get_feature_ranking()["relevance"].to_numpy(), plain_rank["relevance"].to_numpy()
    )


def test_classic_cache_rejects_duplicate_and_nan_labels():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(40, 6))
    y = pd.Series(values[:, 0])
    duplicated = pd.DataFrame(values, columns=["a", "a", "c", "d", "e", "f"])
    with pytest.raises(ValueError, match="Duplicate feature names"):
        build_classic_cache(duplicated, subsample=None)
    nan_cols = pd.DataFrame(values, columns=[np.nan, np.nan, "c", "d", "e", "f"])
    with pytest.raises(ValueError, match="Duplicate feature names"):
        build_classic_cache(nan_cols, subsample=None)
    unique = pd.DataFrame(values, columns=list("abcdef"))
    cache = build_classic_cache(unique, subsample=None)
    duplicated_names = replace(cache, feature_names=["a", "a", "c", "d", "e", "f"])
    with pytest.raises(ValueError, match="Duplicate feature names"):
        select_mrmr(unique, y, k=1, task="regression", cache=duplicated_names, verbose=False)
    nan_names = replace(cache, feature_names=[np.nan, np.nan, "c", "d", "e", "f"])
    with pytest.raises(ValueError, match="Duplicate feature names"):
        select_mrmr(unique, y, k=1, task="regression", cache=nan_names, verbose=False)


def _data(n=80, p=4):
    rng = np.random.default_rng(19)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = X["f0"].to_numpy() + 0.1 * rng.normal(size=n)
    return (X, y)


def test_gaussian_positional_cache_uses_feature_count_and_omitted_overrides():
    X, y = _data()
    X_arr = X.to_numpy()
    cache = build_cache(X_arr, subsample=None)
    result = select_cefsplus(X_arr, y, k=1, cache=cache, verbose=False)
    assert result[0].startswith("x")
    with pytest.raises(ValueError, match="X has 3 columns"):
        select_cefsplus(X_arr[:, :3], y, k=1, cache=cache, verbose=False)
    with pytest.raises(ValueError, match="unnamed/positional"):
        select_cefsplus(X, y, k=1, cache=cache, verbose=False)
    with pytest.raises(ValueError, match="unnamed/positional"):
        KnockoffSelector(cache=cache, verbose=False).fit(X, y)
    with pytest.raises(ValueError, match="subsample"):
        select_cefsplus(X_arr, y, k=1, cache=cache, subsample=None, verbose=False)
    with pytest.raises(ValueError, match="random_state"):
        select_cefsplus(X_arr, y, k=1, cache=cache, random_state=3, verbose=False)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda R: np.full_like(R, np.nan),
        lambda R: np.zeros_like(R),
        lambda R: R + np.triu(np.ones_like(R), 1) * 0.2,
        lambda R: R.astype(np.complex128) + 1j,
    ],
    ids=["nonfinite", "nonunit-diagonal", "nonsymmetric", "complex"],
)
def test_cached_gaussian_selection_rejects_invalid_correlation_matrix(corrupt):
    X, y = _data()
    cache = build_cache(X, subsample=None, compute_Rxx=True)
    cache.Rxx = corrupt(cache.Rxx)
    with pytest.raises(ValueError, match="cache.Rxx"):
        select_cached(cache, y, k=2)
    with pytest.raises(ValueError, match="cache.Rxx"):
        select_cefsplus(X, y, k=2, cache=cache, verbose=False)


@pytest.mark.parametrize(
    "missing_field,entrypoint",
    [
        pytest.param("row_idx", "cached", id="cached-row_idx"),
        pytest.param("row_idx", "sample", id="sample-row_idx"),
    ],
)
def test_public_cache_consumers_report_missing_required_fields(missing_field, entrypoint):
    X, y = _data()
    cache = build_cache(X, subsample=None, compute_Rxx=True)
    delattr(cache, missing_field)
    with pytest.raises(ValueError, match="missing required structural fields"):
        if entrypoint == "cached":
            select_cached(cache, y, k=2)
        elif entrypoint == "fdr":
            select_fdr(cache=cache, y=y, verbose=False)
        else:
            sample_knockoffs(cache)


def test_prebuilt_cache_rejects_an_encoding_it_would_have_to_apply():
    frame = pd.DataFrame({"cat": [0, 1, 0, 1, 0, 1], "x": [1, 4, 2, 0, 5, 3]})
    cache = build_classic_cache(frame)
    with pytest.raises(ValueError, match="prebuilt cache"):
        select_mrmr(
            frame,
            np.arange(6),
            k=1,
            estimator="classic",
            task="regression",
            cache=cache,
            cat_features=["cat"],
            cat_encoding="ordinal",
        )


def test_prebuilt_gaussian_cache_accepts_inert_encoding(contract_data):
    selector = MRMRSelector(
        k=1, estimator="gaussian", task="regression", cache=contract_data.cache
    )
    plain = selector.set_params(cat_encoding="none").fit(contract_data.X, contract_data.y)
    expected = plain.selected_features_.copy()
    assert len(expected) == 1
    encoded = selector.set_params(cat_encoding="target_cv").fit(
        contract_data.X, contract_data.y
    )
    np.testing.assert_array_equal(encoded.selected_features_, expected)


def test_classic_cache_resolves_categorical_column_names_on_arrays(contract_data):
    X = contract_data.X.to_numpy()
    selector = MRMRSelector(
        k=2, task="regression", cache=build_classic_cache(X), cat_encoding="ordinal"
    )
    fitted = selector.fit(X, contract_data.y)
    expected = fitted.selected_features_.copy()
    selector.set_params(cat_features=["unmatched"]).fit(X, contract_data.y)
    np.testing.assert_array_equal(selector.selected_features_, expected)
    with pytest.raises(ValueError, match="prebuilt cache.*x3"):
        selector.set_params(cat_features=["x3"]).fit(X, contract_data.y)


def test_classic_cache_rejects_onehot_without_dataframe_columns(contract_data):
    X = contract_data.X.to_numpy()
    selector = MRMRSelector(
        k=2,
        task="regression",
        cache=build_classic_cache(X),
        cat_encoding="onehot",
        cat_features=["unmatched"],
    )
    with pytest.raises(TypeError, match="requires a pandas DataFrame"):
        selector.fit(X, contract_data.y)


def test_gaussian_cache_rejects_call_time_sample_weight():
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(100, 5)))
    y = X[0].to_numpy() + 0.1 * rng.normal(size=len(X))
    cache = build_cache(X, subsample=None)
    weights = np.linspace(0.5, 1.5, len(X))
    with pytest.raises(ValueError, match="fixed by the supplied cache"):
        select_cefsplus(X, y, k=2, cache=cache, sample_weight=weights, verbose=False)


def test_radix_rank_transform_matches_stable_numpy_sort_on_special_values(monkeypatch):
    if not copula._RADIX_ARGSORT_COMPILED:
        pytest.skip("the radix kernel needs the Numba JIT")
    rng = np.random.default_rng(11)
    n = 20_000
    special = np.array(
        [np.nan, np.copysign(np.nan, -1.0), np.inf, -np.inf, 0.0, -0.0, 1.5, -2.25]
    )
    X = np.column_stack(
        [rng.choice(special, size=n), np.round(rng.normal(size=n), 1), rng.normal(size=n)]
    )
    np.testing.assert_array_equal(
        copula._radix_argsort_float64(X[:, 0].copy()), np.argsort(X[:, 0], kind="stable")
    )
    weights = (np.ones(n), rng.lognormal(sigma=0.6, size=n))
    radix = [copula.weighted_rank_gauss_2d(X, w) for w in weights]
    monkeypatch.setattr(
        copula, "_radix_argsort_float64", lambda x: np.argsort(x, kind="stable")
    )
    for w, Z in zip(weights, radix):
        np.testing.assert_array_equal(copula.weighted_rank_gauss_2d(X, w), Z)

"""Multi-target CEFS+ objectives, paths and stopping decisions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from sift import (
    AutoKConfig,
    CEFSPlusSelector,
    build_cache,
    evaluate_feature_path,
    select_cached,
    select_cefsplus,
    select_cefsplus_binary,
    select_fdr,
    select_jmi,
)
from sift.selection.auto_k_core import weighted_regression_score
from sift.selection.auto_k_objective import _log_comb, _penalty_array
from sift.selection.cefsplus_multi import multivariate_ic_df
from sift.selection.panel import build_candidate_panel

_SHRINK = 1e-06


def _joint_mi_oracle(R, C, Ryy, selected, shrink=_SHRINK):
    """``log|Σ_Y| - log|Σ_{Y|S}|`` for a fixed set ``S``, in plain numpy."""
    scale = 1.0 - float(shrink)
    sigma_y = scale * np.asarray(Ryy, dtype=np.float64)
    np.fill_diagonal(sigma_y, 1.0)
    sign_y, logdet_y = np.linalg.slogdet(sigma_y)
    assert sign_y > 0
    idx = np.asarray(list(selected), dtype=np.int64)
    if idx.size == 0:
        return 0.0
    g = scale * np.asarray(R, dtype=np.float64)[np.ix_(idx, idx)]
    np.fill_diagonal(g, 1.0)
    c = scale * np.asarray(C, dtype=np.float64)[idx]
    resid = sigma_y - c.T @ np.linalg.solve(g, c)
    sign_r, logdet_r = np.linalg.slogdet(resid)
    assert sign_r > 0
    return float(logdet_y - logdet_r)


def _shared_signal_frame(n=240, p=12, q=3, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    noise = 0.15 * rng.normal(size=(n, q))
    loads = [(1.0, 0.8), (1.0, 0.5), (0.7, 1.0), (0.6, 0.6)]
    cols = [
        loads[j % len(loads)][0] * X["f0"] + loads[j % len(loads)][1] * X["f1"] + noise[:, j]
        for j in range(q)
    ]
    return (X, np.column_stack(cols))


def test_one_column_target_matches_1d_cached_and_uncached():
    rng = np.random.default_rng(1)
    n, p = (160, 8)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = (X["f2"] - 1.5 * X["f4"] + 0.2 * rng.normal(size=n)).to_numpy()
    y_col = y.reshape(-1, 1)
    cache = build_cache(X, subsample=None, compute_Rxx=True)
    names_1d = select_cefsplus(X, y, k=3, verbose=False)
    names_col = select_cefsplus(X, y_col, k=3, verbose=False)
    assert names_col == names_1d
    cached_1d, obj_1d = select_cached(cache, y, k=3, return_objective=True)
    cached_col, obj_col = select_cached(cache, y_col, k=3, return_objective=True)
    assert cached_col == cached_1d == names_1d
    np.testing.assert_allclose(obj_col, obj_1d, rtol=0.0, atol=0.0)
    wrapper = CEFSPlusSelector(k=3, verbose=False).fit(X, y_col)
    assert list(wrapper.selected_features_) == names_1d


def test_joint_gain_matches_direct_logdet_oracle():
    X, Y = _shared_signal_frame()
    cache = build_cache(X, subsample=None, compute_Rxx=True)
    names, indices, objective = select_cached(
        cache, Y, k=3, return_indices=True, return_objective=True
    )
    assert len(names) == 3
    assert "f0" in names[:2] and "f1" in names[:2]
    panel = build_candidate_panel(cache, Y, k=3, top_m=20, method="cefsplus")
    local = [int(np.flatnonzero(panel.original == idx)[0]) for idx in indices]
    oracle = _joint_mi_oracle(panel.R, panel.C, panel.Ryy, local)
    np.testing.assert_allclose(float(objective[-1]), float(oracle), rtol=1e-08, atol=1e-08)


def test_include_conditions_path_keeps_k_discoveries_and_conditional_objective():
    X, Y = _shared_signal_frame(p=8)
    base = select_cefsplus(X, Y, k=2, verbose=False)
    k1 = select_cefsplus(X, Y, k=1, include=["f3"], verbose=False)
    assert k1[0] == "f3"
    assert len(k1) == 2
    assert k1[1] in {"f0", "f1"}
    got = select_cefsplus(X, Y, k=2, include=["f3"], verbose=False)
    assert got[0] == "f3"
    assert len(got) == 3
    assert got != ["f3"] + base[1:]
    assert "f0" in got
    one_d = select_cefsplus(X, Y[:, 0], k=2, include=["f3"], verbose=False)
    assert one_d[0] == "f3" and len(one_d) == 3
    singleton = select_cefsplus(
        X,
        Y,
        k=2,
        include=["f3"],
        feature_blocks={name: [name] for name in X.columns},
        verbose=False,
    )
    assert singleton == got
    cache = build_cache(X, subsample=None, compute_Rxx=True)
    names, idx, obj = select_cached(
        cache, Y, k=2, include=["f3"], return_indices=True, return_objective=True
    )
    assert names == got
    assert len(obj) == 2
    panel = build_candidate_panel(cache, Y, k=3, top_m=20, method="cefsplus")
    orig_to_local = {int(o): i for i, o in enumerate(panel.original)}
    include_local = [orig_to_local[int(X.columns.get_loc("f3"))]]
    disc_local = [orig_to_local[int(i)] for i in idx if int(i) != int(X.columns.get_loc("f3"))]
    oracle_full = _joint_mi_oracle(panel.R, panel.C, panel.Ryy, include_local + disc_local)
    oracle_inc = _joint_mi_oracle(panel.R, panel.C, panel.Ryy, include_local)
    np.testing.assert_allclose(
        float(obj[-1]), float(oracle_full - oracle_inc), rtol=1e-08, atol=1e-08
    )
    blocked = select_cefsplus(
        X, Y, k=1, feature_blocks={"signal": ["f0", "f1"], "noise": ["f2", "f3"]}, verbose=False
    )
    assert set(blocked[:2]) == {"f0", "f1"}


def test_weighted_restricted_path_with_include_and_duplicate_matches_oracle():
    X, Y = _shared_signal_frame(p=6, q=5)
    X["f5"] = X["f0"]
    weights = np.linspace(0.5, 1.5, len(X))
    weights[::5] = 0.0
    cache = build_cache(X, sample_weight=weights, subsample=None, compute_Rxx=True)
    names, indices, objective = select_cached(
        cache, Y, k=4, include=["f3"], candidates=["f0", "f2", "f5"],
        return_indices=True, return_objective=True,
    )
    assert names == ["f3", "f0", "f2", "f5"]
    panel = build_candidate_panel(cache, Y, k=4)
    local = np.argsort(panel.original)[indices]
    baseline = _joint_mi_oracle(panel.R, panel.C, panel.Ryy, local[:1])
    expected = [
        _joint_mi_oracle(panel.R, panel.C, panel.Ryy, local[:i]) - baseline
        for i in range(2, len(local) + 1)
    ]
    np.testing.assert_allclose(objective, expected, rtol=0.0, atol=1e-10)


def test_collinear_targets_rejected_with_drop_or_combine_guidance():
    X, Y = _shared_signal_frame(q=2)
    Y[:, 1] = Y[:, 0]
    with pytest.raises(ValueError, match="Drop or combine"):
        select_cefsplus(X, Y, k=2, verbose=False)


def test_constant_multi_target_columns_rejected_on_retained_rows():
    rng = np.random.default_rng(5)
    n, p = (80, 6)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    signal = X["f0"].to_numpy() + 0.2 * rng.normal(size=n)
    ones = np.ones(n)
    with pytest.raises(ValueError, match="Drop or combine"):
        select_cefsplus(X, np.column_stack([signal, ones]), k=2, verbose=False)
    with pytest.raises(ValueError, match="Drop or combine"):
        select_cefsplus(X, np.ones((n, 2)), k=2, verbose=False)
    select_cefsplus(X, ones, k=2, verbose=False)
    weights = np.ones(n)
    weights[:20] = 0.0
    y_hidden = np.ones(n)
    y_hidden[:20] = rng.normal(size=20)
    cache = build_cache(X, sample_weight=weights, subsample=None)
    with pytest.raises(ValueError, match="Drop or combine"):
        select_cached(cache, np.column_stack([signal, y_hidden]), k=2)
    sub = build_cache(X, subsample=40, random_state=0)
    y_sub = np.ones(n)
    keep = np.asarray(sub.row_idx)
    y_sub[keep] = 1.0
    outside = np.setdiff1d(np.arange(n), keep)
    if outside.size:
        y_sub[outside] = rng.normal(size=outside.size)
    with pytest.raises(ValueError, match="Drop or combine"):
        select_cached(sub, np.column_stack([signal, y_sub]), k=2)


def test_unsupported_2d_combinations_are_rejected():
    X, Y = _shared_signal_frame()
    groups = np.repeat(np.arange(4), len(X) // 4)
    with pytest.raises(ValueError, match="method='cefsplus'"):
        select_cached(build_cache(X, subsample=None), Y, k=2, method="jmi")
    with pytest.raises(ValueError, match="select_cefsplus"):
        select_jmi(X, Y, k=2, task="regression", verbose=False)
    with pytest.raises(ValueError, match="binary CEFS"):
        select_cefsplus_binary(X, (Y > 0).astype(int), k=2, verbose=False)
    with pytest.raises(ValueError, match="within"):
        select_cefsplus(X, Y, k=2, groups=groups, within="groups", verbose=False)
    with pytest.raises(ValueError, match="supervised cat_encoding"):
        labeled = X.copy()
        labeled["city"] = np.array(["a", "b", "c", "d"])[np.arange(len(X)) % 4]
        select_cefsplus(labeled, Y, k=2, cat_encoding="target_cv", verbose=False)
    with pytest.raises(ValueError, match="auto-k method"):
        select_cefsplus(
            X,
            Y,
            k="auto",
            auto_k_config=AutoKConfig(
                k_method="gaussian_cv", strategy="kfold", min_k=1, max_k=4
            ),
            verbose=False,
        )
    with pytest.raises(ValueError, match="auto-k method"):
        select_cefsplus(
            X,
            Y,
            k="auto",
            auto_k_config=AutoKConfig(k_method="perm_gap", max_k=4, min_k=0),
            verbose=False,
        )
    with pytest.raises(ValueError, match="2-D y is only supported"):
        select_fdr(X, Y, q=0.2)


def test_evaluate_multioutput_ridge_row_weights_and_public_path():
    rng = np.random.default_rng(3)
    n = 80
    X = pd.DataFrame(
        {"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n)}
    )
    Y = np.column_stack([2.0 * X["a"], -X["b"]]) + 0.05 * rng.normal(size=(n, 2))
    w = np.linspace(0.4, 1.6, n)
    result = evaluate_feature_path(
        X,
        Y,
        feature_path=["a", "b", "c"],
        k_grid=[1, 2, 3],
        estimator=LinearRegression(),
        scoring="rmse",
        sample_weight=w,
        splitter=(np.arange(0, 50), np.arange(50, 80)),
    )
    assert result.best_k in {1, 2, 3}
    y_va = Y[50:]
    w_va = w[50:] / w[50:].mean()
    pred = (
        LinearRegression()
        .fit(X.iloc[:50, :2], Y[:50], sample_weight=w[:50])
        .predict(X.iloc[50:, :2])
    )
    expected = weighted_regression_score(y_va, pred, "rmse", sample_weight=w_va)
    np.testing.assert_allclose(result.scores[2], expected, rtol=1e-06, atol=1e-06)
    one_d = evaluate_feature_path(
        X,
        Y[:, 0],
        feature_path=["a", "b", "c"],
        k_grid=[1, 2],
        estimator=LinearRegression(),
        scoring="rmse",
        splitter=(np.arange(0, 50), np.arange(50, 80)),
        random_state=0,
    )
    col = evaluate_feature_path(
        X,
        Y[:, :1],
        feature_path=["a", "b", "c"],
        k_grid=[1, 2],
        estimator=LinearRegression(),
        scoring="rmse",
        splitter=(np.arange(0, 50), np.arange(50, 80)),
        random_state=0,
    )
    assert one_d.best_k == col.best_k
    np.testing.assert_allclose(one_d.scores[1], col.scores[1])


def test_ic_df_is_qk_likelihood_not_search_index_or_independent_sum():
    cfg = AutoKConfig(
        k_method="penalized_objective", objective_penalty="ebic", min_k=0, max_k=10
    )
    ks = np.arange(0, 6, dtype=np.int64)
    n_eff = 400.0
    p = 20
    q = 3
    pen_k, _, gamma, _ = _penalty_array(cfg, ks, n_eff=n_eff, n_candidates=p, dimension=None)
    pen_qk, _, _, _ = _penalty_array(
        cfg, ks, n_eff=n_eff, n_candidates=p, dimension=q * ks.astype(np.float64)
    )
    logn = np.log(n_eff)
    comb = 2.0 * gamma * _log_comb(p, ks)
    np.testing.assert_allclose(pen_k, ks * logn + comb)
    np.testing.assert_allclose(pen_qk, q * ks * logn + comb)
    independent_sum = q * pen_k
    np.testing.assert_allclose(pen_qk, independent_sum - (q - 1) * comb)
    np.testing.assert_array_equal(multivariate_ic_df(ks[1:], q), q * ks[1:])

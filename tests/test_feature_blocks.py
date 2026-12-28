"""Atomic feature blocks, joint gains and block-level feature names."""

from __future__ import annotations

import warnings
from contextlib import contextmanager, nullcontext
from math import log
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from sift import (
    AutoKConfig,
    CEFSPlusBinarySelector,
    as_result,
    build_cache,
    select_cached,
    select_cefsplus,
    select_cefsplus_binary,
    select_fdr,
    select_jmi,
    select_jmim,
    select_mrmr,
)
from sift.selection.blocks import (
    gaussian_copula_prefix_df,
    prune_blocks_by_corr,
    require_block_auto_k,
    resolve_feature_blocks,
)
from sift.selection.cefsplus_binary import (
    intercept_only_prob,
    logistic_joint_score_test,
)


def test_elbow_uses_block_units_after_dead_member_is_removed():
    extra = {"formula": "difference"}
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(200, 10)), columns=[f"f{i}" for i in range(10)])
    X["dead"] = np.nan
    y = X["f0"] + 0.9 * X["f1"] + 0.7 * X["f2"] + 0.3 * rng.normal(size=len(X))
    options = {
        "task": "regression",
        "estimator": "gaussian",
        "k": "auto",
        "auto_k_config": AutoKConfig(k_method="elbow", max_k=4, min_k=0),
        "verbose": False,
        "return_result": True,
        "subsample": None,
        **extra,
    }
    clean = select_mrmr(
        X,
        y,
        feature_blocks={"g": ["f0", "f1"], "h": ["f2", "f3"], "i": ["f4", "f5"]},
        candidates=["f0", "f1", "f2", "f3", "f4", "f5"],
        **options,
    )
    dropped = select_mrmr(
        X,
        y,
        feature_blocks={"g": ["f0", "f1", "dead"], "h": ["f2", "f3"], "i": ["f4", "f5"]},
        candidates=["f0", "f1", "dead", "f2", "f3", "f4", "f5"],
        **options,
    )
    clean_curve = clean.diagnostics_["auto_k_curve"]["curve"]
    dropped_curve = dropped.diagnostics_["auto_k_curve"]["curve"]
    assert clean_curve["k"].tolist() == [1, 2, 3]
    assert dropped_curve["k"].tolist() == [1, 2, 3]
    np.testing.assert_allclose(
        clean_curve["criterion"], dropped_curve["criterion"], rtol=0.0, atol=1e-12
    )
    assert clean.selector_metadata["selected_blocks"] == ["g", "h", "i"]
    assert dropped.selector_metadata["selected_blocks"] == ["g", "h", "i"]


def _binary_block_frame(n=160, seed=4):
    rng = np.random.default_rng(seed)
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "ab__0": z1 + 0.05 * rng.normal(size=n),
            "ab__1": z1 + 0.2 * rng.normal(size=n),
            "c": z2,
            "n0": rng.normal(size=n),
            "const": np.ones(n),
        }
    )
    logits = 2.2 * z1 + 0.7 * z2
    y = (logits + 0.4 * rng.normal(size=n) > 0.0).astype(int)
    blocks = {"ab": ["ab__0", "ab__1"], "pad": ["const"]}
    return (X, y, blocks)


def _irls_logistic_probabilities(design, y, w, tol=1e-13, max_iter=200):
    """Weighted logistic MLE by plain IRLS; returns the fitted probabilities."""
    beta = np.zeros(design.shape[1], dtype=np.float64)
    for _ in range(max_iter):
        prob = 1.0 / (1.0 + np.exp(-(design @ beta)))
        gradient = design.T @ (w * (y - prob))
        hessian = design.T @ (design * (w * prob * (1.0 - prob))[:, None])
        step = np.linalg.solve(hessian, gradient)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    return 1.0 / (1.0 + np.exp(-(design @ beta)))


def test_joint_block_score_matches_an_independent_rao_statistic():
    rng = np.random.default_rng(11)
    n = 150
    nuisance = rng.normal(size=(n, 2))
    shared = rng.normal(size=n)
    # Correlated with the nuisance columns, so the adjustment carries weight:
    # dropping it inflates the statistic by about a quarter.
    block = np.column_stack(
        [
            shared + 0.9 * nuisance[:, 0] + 0.3 * rng.normal(size=n),
            shared - 0.6 * nuisance[:, 1] - 0.5 * rng.normal(size=n),
        ]
    )
    w = rng.uniform(0.5, 1.5, size=n)
    logits = 0.8 * nuisance[:, 0] + 1.1 * shared
    y = (logits + rng.normal(size=n) > 0.0).astype(np.float64)
    # Null model: intercept plus the nuisance columns, fitted by IRLS.
    null_design = np.column_stack([np.ones(n), nuisance])
    p = _irls_logistic_probabilities(null_design, y, w)
    assert np.max(np.abs(null_design.T @ (w * (y - p)))) < 1e-09
    np.testing.assert_allclose(
        intercept_only_prob(y, w),
        _irls_logistic_probabilities(np.ones((n, 1)), y, w),
        rtol=1e-12,
    )
    joint, failures, invalid = logistic_joint_score_test(
        block, y, w, p, Z_selected=nuisance, ridge=0.0
    )
    assert (failures, invalid) == (0, 0)
    full_design = np.column_stack([null_design, block])
    fisher = full_design.T @ (full_design * (w * p * (1.0 - p))[:, None])
    score = full_design.T @ (w * (y - p))
    covariance = np.linalg.inv(fisher)
    start = null_design.shape[1]
    block_score = score[start:]
    rao = float(block_score @ covariance[start:, start:] @ block_score)
    assert rao > 0.0
    assert 2.0 * joint == pytest.approx(rao, rel=1e-08)
    adjusted, _, _ = logistic_joint_score_test(
        block, y, w, p, Z_selected=nuisance, ridge=0.0, adjust_score=True
    )
    assert adjusted == pytest.approx(joint, rel=1e-08)


def test_binary_ebic_uses_model_df_not_block_count():
    X, y, blocks = _binary_block_frame()
    result = select_cefsplus_binary(
        X,
        y,
        k="auto",
        auto_k_config=AutoKConfig(
            k_method="penalized_objective",
            objective_penalty="ebic",
            ebic_gamma=0.5,
            min_k=0,
            max_k=3,
        ),
        feature_blocks=blocks,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    diag = result.diagnostics_["auto_k_diagnostics"]
    row = diag[diag["k"] > 0].iloc[0]
    assert float(row["df"]) != float(row["k"]) or int(row["k"]) == 0
    b = int(row["n_candidates"])
    from math import comb, log

    expected = float(row["df"]) * log(float(row["n_eff"])) + 2.0 * float(
        row["ebic_gamma"]
    ) * log(comb(b, int(row["k"])))
    assert float(row["penalty"]) == pytest.approx(expected, rel=1e-10, abs=1e-08)
    score_test = select_cefsplus_binary(
        X,
        y,
        k="auto",
        auto_k_config=AutoKConfig(
            k_method="penalized_objective",
            objective_penalty="ebic",
            binary_objective_mode="score_test",
            ebic_gamma=0.5,
            min_k=0,
            max_k=3,
        ),
        feature_blocks=blocks,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    sdiag = score_test.diagnostics_["auto_k_diagnostics"]
    assert bool(sdiag["score_test_ic_approximation"].iloc[0])
    assert int(sdiag["k"].max()) <= 3


def test_constant_include_on_all_invalid_block_path_raises():
    X = pd.DataFrame(np.ones((40, 3)), columns=list("abc"))
    y = np.arange(40) % 2
    blocks = {"pair": ["a", "b"]}
    with pytest.raises(ValueError, match="to condition on: 'a', 'b'. Drop them from include"):
        select_cefsplus_binary(
            X, y, k=1, include=["a", "b"], feature_blocks=blocks, subsample=None, verbose=False
        )
    with pytest.raises(ValueError, match="to condition on: 'a', 'b'. Drop them from include"):
        select_cefsplus_binary(X, y, k=1, include=["a", "b"], subsample=None, verbose=False)
    w = np.random.default_rng(0).uniform(0.2, 2.0, 40)
    with pytest.raises(ValueError, match="to condition on: 'a', 'b'. Drop them from include"):
        select_cefsplus_binary(
            X,
            y,
            k=1,
            include=["a", "b"],
            feature_blocks=blocks,
            sample_weight=w,
            subsample=None,
            verbose=False,
        )
    assert (
        select_cefsplus_binary(X, y, k=1, feature_blocks=blocks, subsample=None, verbose=False)
        == []
    )


def test_include_blocks_are_not_additional_k():
    rng = np.random.default_rng(2)
    n = 120
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=list("abcdef"))
    y = (X["a"] + X["c"] - X["d"] > 0).astype(int)
    blocks = {"inc": ["a", "b"], "pair": ["c", "d"]}
    result = select_cefsplus_binary(
        X,
        y,
        k=1,
        include=["a", "b"],
        feature_blocks=blocks,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    assert {"a", "b", "c", "d"} <= set(result.selected_features)
    md = result.selector_metadata
    assert md["k_requested"] == 1
    assert md["k"] == 1
    assert md["n_blocks_selected"] == 1
    assert md["n_blocks_selected_total"] == 2
    assert md["selected_blocks"] == ["pair"]
    assert md["n_columns_selected"] == len(result.selected_features)
    view = as_result(result, input_features=list(X.columns))
    assert view.k == len(result.selected_features)
    cfg = AutoKConfig(
        k_method="evaluate",
        strategy="time_holdout",
        min_k=1,
        max_k=1,
        val_frac=0.3,
        selection_rule="best",
    )
    auto = select_cefsplus_binary(
        X,
        y,
        k="auto",
        auto_k_config=cfg,
        time=np.arange(n),
        include=["a", "b"],
        feature_blocks=blocks,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    amd = auto.selector_metadata
    assert amd["k"] == amd["n_blocks_selected"]
    assert amd["k"] == auto.diagnostics_["auto_k"]["selected_k"]
    assert amd["n_blocks_selected_total"] == amd["n_blocks_selected"] + 1
    assert "inc" not in amd["selected_blocks"]
    assert {"a", "b"} <= set(auto.selected_features)
    nested_cfg = AutoKConfig(
        k_method="evaluate",
        auto_k_mode="nested",
        strategy="group_cv",
        n_splits=4,
        min_k=1,
        max_k=1,
        selection_rule="best",
    )
    groups = np.repeat(np.arange(8), n // 8 + 1)[:n]
    selector = CEFSPlusBinarySelector(
        k="auto",
        auto_k_config=nested_cfg,
        include=["a", "b"],
        feature_blocks=blocks,
        subsample=None,
        verbose=False,
    )
    selector.fit(X, y, groups=groups)
    assert selector.k_ == 1
    assert {"a", "b"} <= set(selector.selected_features_)
    assert selector.transform(X).shape[1] == len(selector.selected_features_)


@contextmanager
def _ignore_gaussian_mrmr_floor():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, message="Gaussian mRMR")
        yield


def _regression_frame(n=120, p=6, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = X["f0"] + 0.8 * X["f1"] + 0.1 * rng.normal(size=n)
    return (X, y)


def _copula_scores(x, w):
    """Weighted rank-Gaussian scores written from scratch (numpy + stdlib)."""
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    assert np.all(np.diff(x[order]) > 0), "oracle assumes untied columns"
    w_sorted = w[order]
    u = (np.cumsum(w_sorted) - 0.5 * w_sorted) / w_sorted.sum()
    u = np.clip(u, 1e-06, 1.0 - 1e-06)
    quantile = NormalDist().inv_cdf
    z = np.empty_like(x)
    z[order] = [quantile(float(value)) for value in u]
    z -= np.dot(w, z) / w.sum()
    z /= np.sqrt(np.dot(w, z * z) / w.sum())
    return z


def _copula_moments(X, y, w):
    """Feature correlation matrix and target correlations of the scores."""
    w = np.asarray(w, dtype=np.float64)
    Z = np.column_stack([_copula_scores(X[column], w) for column in X.columns])
    zy = _copula_scores(y, w)
    R = (Z * w[:, None]).T @ Z / w.sum()
    r = Z.T @ (w * zy) / w.sum()
    return (R, r)


def _joint_gain_oracle(R, r, members, shrink=1e-06):
    scale = 1.0 - shrink
    idx = np.asarray(members, dtype=np.int64)
    g = scale * np.asarray(R, dtype=np.float64)[np.ix_(idx, idx)]
    np.fill_diagonal(g, 1.0)
    c = scale * np.asarray(r, dtype=np.float64)[idx]
    g_y = g - np.outer(c, c)
    sign_g, logdet_g = np.linalg.slogdet(g)
    sign_y, logdet_y = np.linalg.slogdet(g_y)
    assert sign_g > 0 and sign_y > 0
    return float(logdet_g - logdet_y)


def test_explicit_blocks_reject_overlap_and_unknown():
    names = ["a", "b", "c"]
    with pytest.raises(ValueError, match="overlap"):
        resolve_feature_blocks({"g1": ["a", "b"], "g2": ["b"]}, feature_names=names, named=True)
    with pytest.raises(ValueError, match="unknown"):
        resolve_feature_blocks({"g": ["a", "missing"]}, feature_names=names, named=True)


def test_block_objective_path_matches_oracle_after_include_block_and_free_step():
    rng = np.random.default_rng(4)
    n = 400
    z1, z2, z3, z4 = (rng.normal(size=n) for _ in range(4))
    X = pd.DataFrame(
        {
            "ctl__a": z4 + 0.3 * rng.normal(size=n),
            "ctl__b": z1 + 0.8 * rng.normal(size=n),
            "sig__a": z1 + 0.05 * rng.normal(size=n),
            "sig__b": z2 + 0.05 * rng.normal(size=n),
            "sec__a": z3 + 0.2 * rng.normal(size=n),
            "sec__b": z3 + 0.6 * rng.normal(size=n),
            "decoy": z1 + 0.4 * rng.normal(size=n),
            "noise": rng.normal(size=n),
        }
    )
    y = z1 + z2 + 0.6 * z3 + 0.3 * z4 + 0.1 * rng.normal(size=n)
    weights = np.linspace(0.5, 1.5, n)
    R, r = _copula_moments(X, y, weights)
    include = [0, 1]
    blocks = {"sig": [2, 3], "sec": [4, 5], "decoy": [6], "noise": [7]}
    # Independent greedy replay: at each step add the block with the largest
    # joint objective over the include block plus everything chosen so far.
    chosen: list[int] = list(include)
    expected_path = []
    base = _joint_gain_oracle(R, r, include)
    for _step in range(2):
        totals = {
            label: _joint_gain_oracle(R, r, chosen + members)
            for label, members in blocks.items()
            if not set(members) & set(chosen)
        }
        best = max(totals, key=totals.get)
        runner_up = max((value for label, value in totals.items() if label != best))
        assert totals[best] > runner_up + 0.001
        chosen += blocks[best]
        expected_path.append(totals[best] - base)
    result = select_cefsplus(
        X,
        y,
        k=2,
        feature_blocks="auto",
        include=["ctl__a", "ctl__b"],
        sample_weight=weights,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    assert result.selected_features == [X.columns[j] for j in chosen]
    assert result.selected_features == [
        "ctl__a",
        "ctl__b",
        "sig__a",
        "sig__b",
        "sec__a",
        "sec__b",
    ]
    # Step 0 conditions on the include block; step 1 is a free step t > 0
    # conditioned on the include block and the first discovery block.
    path = result.diagnostics_["objective_path"]
    assert len(path) == 2
    assert path == pytest.approx(expected_path, rel=1e-05)


def test_classic_estimator_identity_and_split_restriction():
    X, y = _regression_frame()
    blocks = {"ab": ["f0", "f1"], "c": ["f2"]}
    classic = select_mrmr(
        X,
        y,
        k=1,
        task="regression",
        verbose=False,
        feature_blocks=blocks,
        subsample=None,
        estimator="classic",
        relevance="f",
    )
    assert classic == ["f0", "f1"]
    with pytest.raises(ValueError, match="split"):
        select_mrmr(
            X,
            y,
            k=1,
            task="regression",
            verbose=False,
            feature_blocks=blocks,
            include=["f0"],
            subsample=None,
        )
    r2 = select_jmi(
        X,
        y,
        k=1,
        task="regression",
        estimator="r2",
        verbose=False,
        feature_blocks=blocks,
        subsample=None,
    )
    assert r2 == ["f0", "f1"]


def test_knockoff_alias_parity_and_conflict():
    rng = np.random.default_rng(0)
    n, p = (60, 6)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=list("abcdef"))
    y = X["a"] + X["b"] + 0.1 * rng.normal(size=n)
    mapping = {"ab": ["a", "b"], "cd": ["c", "d"]}
    labels = ["ab", "ab", "cd", "cd", "e", "f"]
    via_blocks = select_fdr(X, y, q=0.5, feature_blocks=mapping, verbose=False, subsample=None)
    via_groups = select_fdr(X, y, q=0.5, feature_groups=labels, verbose=False, subsample=None)
    assert via_blocks.selected_features == via_groups.selected_features
    with pytest.raises(ValueError, match="feature_blocks and feature_groups"):
        select_fdr(
            X,
            y,
            q=0.5,
            feature_groups=labels,
            feature_blocks={"other": ["a", "c"]},
            verbose=False,
            subsample=None,
        )
    both = select_fdr(
        X,
        y,
        q=0.5,
        feature_groups=labels,
        feature_blocks=mapping,
        verbose=False,
        subsample=None,
    )
    assert both.selected_features == via_groups.selected_features


def test_block_corr_pruning_preserves_protected_blocks_and_pairwise_nan_semantics():
    blocks = [[0, 1], [2, 3], [4, 5], [6]]
    scores = np.array([0.8, 0.1, 0.3, 0.8, 0.0, 0.0, 0.9])
    R = np.eye(7)
    R[6, 5] = R[5, 6] = -0.95  # Pruned by the protected block.
    R[0, 4] = R[4, 0] = np.nan
    R[1, 5] = R[5, 1] = 0.99  # Same pair as the NaN, so block 0 survives.
    R[2, 4] = R[4, 2] = np.nan
    R[3, 1] = R[1, 3] = -0.95  # Block 0 wins the score tie and prunes block 1.

    assert prune_blocks_by_corr(blocks, R, scores, 0.95, protect=[2]) == [2, 0]


def test_included_blocks_do_not_consume_discovery_top_m():
    rng = np.random.default_rng(80)
    X = pd.DataFrame(rng.normal(size=(180, 6)), columns=list("abcdef"))
    y = 2 * X.a + X.b + 0.4 * X.c + rng.normal(size=len(X))
    blocks = {"ab": ["a", "b"], "cd": ["c", "d"]}
    include = ["a", "b"]
    for fn, extra in (
        (select_cefsplus, {}),
        (select_mrmr, {"task": "regression", "estimator": "gaussian"}),
        (select_jmi, {"task": "regression", "estimator": "gaussian"}),
        (select_jmim, {"task": "regression", "estimator": "gaussian"}),
        (select_mrmr, {"task": "regression", "estimator": "classic"}),
    ):
        warn_ctx = (
            _ignore_gaussian_mrmr_floor()
            if extra.get("estimator") == "gaussian" and fn is select_mrmr
            else nullcontext()
        )
        with warn_ctx:
            result = fn(
                X,
                y,
                k=1,
                feature_blocks=blocks,
                include=include,
                top_m=1,
                subsample=None,
                verbose=False,
                return_result=True,
                **extra,
            )
        assert set(include) <= set(result.selected_features), (fn, extra)
        assert len(result.selected_features) > 2, (fn, extra, result.selected_features)
        md = result.selector_metadata
        assert md["k"] == 1, (fn, extra, md)
        assert md["n_blocks_selected"] == 1, (fn, extra, md)
        assert md["k_requested"] == 1
        assert md["n_blocks_selected_total"] == 2, (fn, extra, md)
        assert md["n_columns_selected"] == len(result.selected_features)
        assert "ab" not in md["selected_blocks"]


def test_duplicate_block_labels_are_rejected_including_knockoff_alias():
    names = ["a", "b", "c"]
    with pytest.raises(ValueError, match="duplicate block labels"):
        resolve_feature_blocks({"b": ["a"]}, feature_names=names, named=True)
    with pytest.raises(ValueError, match="duplicate block labels"):
        resolve_feature_blocks("auto", feature_names=["a__x", "a__y", "a"], named=True)
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 3)), columns=names)
    y = X["a"] + 0.1 * rng.normal(size=len(X))
    with pytest.raises(ValueError, match="duplicate block labels"):
        select_fdr(X, y, q=0.5, feature_blocks={"b": ["a"]}, verbose=False, subsample=None)


def test_singleton_mapping_preserves_ties_and_conditioning():
    rng = np.random.default_rng(80)
    X = pd.DataFrame(rng.normal(size=(180, 6)), columns=list("abcdef"))
    y = 2 * X.a + X.b + 0.4 * X.c + rng.normal(size=len(X))
    Xt = X.copy()
    Xt["b"] = Xt["a"]
    reversed_blocks = {c: [c] for c in reversed(Xt.columns)}
    cases = (
        (select_cefsplus, {}),
        (select_mrmr, {"task": "regression", "estimator": "gaussian"}),
        (select_jmi, {"task": "regression", "estimator": "gaussian"}),
        (select_jmim, {"task": "regression", "estimator": "gaussian"}),
        (select_mrmr, {"task": "regression", "estimator": "classic"}),
        (select_jmi, {"task": "regression", "estimator": "r2"}),
    )
    for fn, extra in cases:
        args = dict(k=2, subsample=None, verbose=False, **extra)

        def _warn():
            if extra.get("estimator") == "gaussian" and fn is select_mrmr:
                return _ignore_gaussian_mrmr_floor()
            return nullcontext()

        with _warn():
            plain = fn(Xt, y, **args)
        with _warn():
            blocked = fn(Xt, y, feature_blocks=reversed_blocks, **args)
        assert blocked == plain, (fn.__name__, extra, plain, blocked)
        cond_args = dict(args, k=1, include=["a"], top_m=1)
        with _warn():
            plain_c = fn(Xt, y, **cond_args)
        with _warn():
            blocked_c = fn(Xt, y, feature_blocks=reversed_blocks, **cond_args)
        assert blocked_c == plain_c, (fn.__name__, extra, plain_c, blocked_c)


def test_atomic_proxy_panel_and_constant_member_error():
    rng = np.random.default_rng(14)
    X = pd.DataFrame(rng.normal(size=(120, 5)), columns=list("abcde"))
    y = X.a + X.b + 0.1 * rng.normal(size=len(X))
    blocks = {"pair": ["a", "b"]}
    result = select_cefsplus(
        X,
        y,
        k=1,
        feature_blocks=blocks,
        top_m=1,
        subsample=None,
        store_proxies=True,
        return_result=True,
        verbose=False,
    )
    assert set(result.selected_features) == {"a", "b"}
    view = as_result(result, input_features=list(X.columns))
    proxies = view.proxies("a", r_min=0.0)
    assert list(proxies.columns) == ["feature", "selected_index", "correlation"]
    Xc = X.copy()
    Xc["b"] = 1.0
    cache = build_cache(Xc, subsample=None, compute_Rxx=True)
    expanded = select_cached(cache, y, k=1, feature_blocks=blocks, return_result=True)
    assert "b" in expanded.features
    with pytest.raises(ValueError, match="unavailable block members"):
        select_cached(
            cache, y, k=1, feature_blocks=blocks, store_proxies=True, return_result=True
        )


def _block_frame(n=160, seed=3):
    rng = np.random.default_rng(seed)
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "ab__0": z1 + 0.05 * rng.normal(size=n),
            "ab__1": z1 + 0.2 * rng.normal(size=n),
            "c": z2,
            "n0": rng.normal(size=n),
            "n1": rng.normal(size=n),
        }
    )
    y = z1 + 0.8 * z2 + 0.15 * rng.normal(size=n)
    blocks = {"ab": ["ab__0", "ab__1"]}
    return (X, y, blocks)


def test_unsupported_calibrated_block_auto_k_errors():
    X, y, blocks = _block_frame()
    with pytest.raises(ValueError, match="scalar column steps"):
        select_cefsplus(
            X,
            y,
            k="auto",
            auto_k_config=AutoKConfig(k_method="perm_gap", max_k=3),
            feature_blocks=blocks,
            subsample=None,
            verbose=False,
        )
    require_block_auto_k("evaluate")
    with pytest.raises(ValueError, match="k_method='stability'"):
        require_block_auto_k("stability")


def test_bic_df_is_model_dimension_ebic_uses_block_k():
    rng = np.random.default_rng(0)
    n = 80
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "const": np.ones(n)})
    y = X["a"] + 0.1 * rng.normal(size=n)
    blocks = {"ab": ["a", "b"], "z": ["const"]}
    bic = select_cefsplus(
        X,
        y,
        k="auto",
        auto_k_config=AutoKConfig(
            k_method="penalized_objective", objective_penalty="bic", min_k=1, max_k=2
        ),
        feature_blocks=blocks,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    bdiag = bic.diagnostics_["auto_k_diagnostics"]
    row1 = bdiag[bdiag["k"] == 1].iloc[0]
    assert int(row1["k"]) == 1
    assert float(row1["df"]) == pytest.approx(2.0, abs=1e-08)
    ebic = select_cefsplus(
        X,
        y,
        k="auto",
        auto_k_config=AutoKConfig(
            k_method="penalized_objective", objective_penalty="ebic", min_k=1, max_k=2
        ),
        feature_blocks=blocks,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    ediag = ebic.diagnostics_["auto_k_diagnostics"]
    # The constant block has no cache-valid member, so it is not in B.
    assert int(ediag["n_candidates"].iloc[0]) == 1
    assert int(ediag["k"].max()) <= 2


def test_copula_df_is_weighted_rank_not_shrinkage():
    rng = np.random.default_rng(14)
    n = 80
    a = rng.normal(size=n)
    X = pd.DataFrame({"a": a, "b": a, "c": rng.normal(size=n), "constant": np.ones(n)})
    cache = build_cache(X, compute_Rxx=True, subsample=None)
    dfs = gaussian_copula_prefix_df(cache, [0, 1, 2, 3], (2, 3, 4))
    assert dfs.tolist() == pytest.approx([1.0, 2.0, 2.0], abs=1e-09)
    cache_no_r = build_cache(X, compute_Rxx=False, subsample=None)
    dfs_no_r = gaussian_copula_prefix_df(cache_no_r, [0, 1, 2, 3], (2, 3, 4))
    assert dfs_no_r.tolist() == pytest.approx([1.0, 2.0, 2.0], abs=1e-09)
    included = gaussian_copula_prefix_df(cache, [0, 1, 2], (2, 3), include_indices=(1,))
    assert included.tolist() == pytest.approx([0.0, 1.0], abs=1e-09)


def test_ric_block_penalty_uses_model_df_and_block_universe():
    rng = np.random.default_rng(0)
    n = 80
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=list("abcdef"))
    y = 0.2 * X.a + 0.2 * X.b + rng.normal(size=n)
    blocks = {"ab": ["a", "b"], "cde": ["c", "d", "e"]}
    res = select_cefsplus(
        X,
        y,
        k="auto",
        auto_k_config=AutoKConfig(
            k_method="penalized_objective", objective_penalty="ric", min_k=0, max_k=3
        ),
        feature_blocks=blocks,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    diag = res.diagnostics_["auto_k_diagnostics"]
    b = int(diag["n_candidates"].iloc[0])
    assert b == 3
    for _, row in diag[diag["k"] > 0].iterrows():
        expected = 2.0 * float(row["df"]) * log(b)
        assert float(row["penalty"]) == pytest.approx(expected, rel=1e-12, abs=1e-09)

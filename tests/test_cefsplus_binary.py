"""Binary CEFS+ paths, null models and likelihood-based stopping."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import sift.selection.auto_k_nested as auto_k_nested_module
import sift.selection.cefsplus_binary as cefsplus_binary_module
from sift import CEFSPlusBinarySelector, select_cefsplus, select_cefsplus_binary
from sift._preprocess import LeaveOneOutLogitEncoder
from sift.selection.auto_k import AutoKConfig
from sift.selection.cefsplus_binary import (
    compute_logistic_block_gram,
    intercept_only_prob,
    logistic_score_test_scores,
    logistic_score_test_scores_from_gram,
    weighted_standardize,
)
from sift.selection.result import FilterSelectionResult


def _classification_frame(seed=0, n=220, p=8):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    logits = 3.0 * X["f0"].to_numpy() + 0.5 * X["f1"].to_numpy()
    y = (logits + rng.normal(scale=0.8, size=n) > 0.0).astype(int)
    return (X, y)


def _balanced_binary_weights(y, sample_weight):
    y01 = np.asarray(y, dtype=float)
    weights = np.asarray(sample_weight, dtype=float).copy()
    total = float(weights.sum())
    for cls in (0.0, 1.0):
        mask = y01 == cls
        weights[mask] *= total / (2.0 * float(weights[mask].sum()))
    return weights / float(weights.mean())


def test_binary_first_step_matches_univariate_score_test():
    X, y = _classification_frame(seed=1)
    w = np.ones(len(y))
    Z, valid, _, _ = weighted_standardize(X.to_numpy(dtype=float), w)
    p0 = intercept_only_prob(y.astype(float), w)
    scores, _, _ = logistic_score_test_scores(Z, y.astype(float), w, p0)
    expected = X.columns[np.flatnonzero(valid)[int(np.argmax(scores))]]
    selected = select_cefsplus_binary(X, y, k=1, corr_prune=None, subsample=None, verbose=False)
    assert selected == [expected]


def test_score_test_adjusts_stale_selected_feature_score():
    rng = np.random.default_rng(102)
    Z = rng.normal(size=(90, 3))
    w = rng.uniform(0.5, 2.0, size=90)
    y = (rng.normal(size=90) + 1.1 * Z[:, 0] + 0.4 * Z[:, 1] > 0.0).astype(float)
    p = np.full(len(y), np.average(y, weights=w), dtype=float)
    ridge = 0.0001
    scores, _, _ = logistic_score_test_scores(
        Z[:, 1:],
        y,
        w,
        p,
        Z_selected=Z[:, :1],
        ridge=ridge,
        adjust_score=True,
        nuisance_penalty_gradient=np.zeros(2),
    )
    W = w * p * (1.0 - p)
    base = np.column_stack([np.ones(len(y)), Z[:, :1]])
    A = base.T @ (base * W[:, None])
    A[1:, 1:] += np.eye(1) * ridge
    B = base.T @ (Z[:, 1:] * W[:, None])
    solved = np.linalg.solve(A, B)
    cond = np.sum(W[:, None] * Z[:, 1:] * Z[:, 1:], axis=0) + ridge - np.sum(B * solved, axis=0)
    U = Z[:, 1:].T @ (w * (y - p))
    U_base = base.T @ (w * (y - p))
    U_eff = U - B.T @ np.linalg.solve(A, U_base)
    expected = 0.5 * U_eff * U_eff / cond
    np.testing.assert_allclose(scores, expected)


def test_block_gram_scores_match_row_level_scores():
    rng = np.random.default_rng(103)
    Z = rng.normal(size=(100, 5))
    w = rng.uniform(0.5, 1.5, size=100)
    y = (rng.normal(size=100) + 0.9 * Z[:, 0] > 0.0).astype(float)
    p = 1.0 / (1.0 + np.exp(-(0.4 + 0.8 * Z[:, 0])))
    selected = [0, 2]
    candidates = np.array([1, 3, 4])
    penalty = np.array([0.0, 0.0001 * 0.3, 0.0])
    row_scores, row_failures, row_invalid = logistic_score_test_scores(
        Z[:, candidates],
        y,
        w,
        p,
        Z_selected=Z[:, selected],
        ridge=0.0001,
        adjust_score=True,
        nuisance_penalty_gradient=penalty,
    )
    block = compute_logistic_block_gram(Z, y, w, p)
    gram_scores, gram_failures, gram_invalid = logistic_score_test_scores_from_gram(
        block,
        candidates,
        selected=selected,
        ridge=0.0001,
        adjust_score=True,
        nuisance_penalty_gradient=penalty,
    )
    assert gram_failures == row_failures
    assert gram_invalid == row_invalid
    np.testing.assert_allclose(gram_scores, row_scores, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("order", ["C", "F"])
def test_score_test_row_blocks_match_direct_formula(order):
    rng = np.random.default_rng(104)
    n = 9000  # spans several row blocks in either memory order
    Z = np.array(rng.normal(size=(n, 5)), order=order)
    w = rng.uniform(0.5, 1.5, size=n)
    w[0] = 0.0
    Z[0, 1] = 1e160  # Z**2 overflows, but the row carries no weight
    Z[1, 2] = np.nan
    y = (rng.normal(size=n) + Z[:, 0] > 0.0).astype(float)
    p = np.full(n, 0.4)
    Z.setflags(write=False)

    scores, failures, invalid = logistic_score_test_scores(Z, y, w, p, ridge=1e-4)

    W = w * p * (1.0 - p)
    cond = np.sum(W[:, None] * Z * Z, axis=0) + 1e-4 - (W @ Z) ** 2 / np.sum(W)
    expected = 0.5 * (Z.T @ (w * (y - p))) ** 2 / cond
    expected[2] = -np.inf
    assert (failures, invalid) == (0, 1)
    np.testing.assert_allclose(scores, expected, rtol=1e-9)


def test_exact_path_adjusts_score_after_selected_feature_refit(monkeypatch):
    X, y = _classification_frame(seed=24)
    calls = []
    original = cefsplus_binary_module.logistic_score_test_scores

    def wrapped(*args, **kwargs):
        z_selected = kwargs.get("Z_selected")
        has_selected = z_selected is not None and z_selected.shape[1] > 0
        calls.append((has_selected, bool(kwargs.get("adjust_score", False))))
        return original(*args, **kwargs)

    monkeypatch.setattr(cefsplus_binary_module, "logistic_score_test_scores", wrapped)
    select_cefsplus_binary(
        X, y, k=3, corr_prune=None, refit_every=1, subsample=None, verbose=False
    )
    selected_calls = [adjust for has_selected, adjust in calls if has_selected]
    assert selected_calls
    assert all(selected_calls)


def test_block_gram_uses_post_screen_candidate_matrix(monkeypatch):
    X, y = _classification_frame(seed=23, n=180, p=12)
    widths = []
    original = cefsplus_binary_module.compute_logistic_block_gram

    def wrapped(Z, y_arg, w_arg, p_arg):
        widths.append(Z.shape[1])
        return original(Z, y_arg, w_arg, p_arg)

    monkeypatch.setattr(cefsplus_binary_module, "compute_logistic_block_gram", wrapped)
    result = select_cefsplus_binary(
        X,
        y,
        k=4,
        top_m=5,
        corr_prune=None,
        refit_every=2,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    candidate_count = len(result.diagnostics_["candidate_indices"])
    assert X.shape[1] > candidate_count
    assert candidate_count == 5
    assert widths
    assert all((width == candidate_count for width in widths))


def test_weighted_logloss_is_rejected():
    X, y = _classification_frame(seed=4)
    with pytest.raises(ValueError, match="loss must be one of 'logloss' or 'brier'"):
        select_cefsplus_binary(X, y, k=2, loss="weighted_logloss", verbose=False)


@pytest.mark.parametrize(
    ("bad_y", "match"),
    [
        (np.zeros(20, dtype=int), "exactly two"),
        (np.arange(20) % 3, "exactly two"),
        (np.r_[np.zeros(19), np.nan], "Missing"),
    ],
)
def test_binary_target_validation_errors(bad_y, match):
    X = np.random.default_rng(7).normal(size=(20, 3))
    with pytest.raises(ValueError, match=match):
        select_cefsplus_binary(X, bad_y, k=2, verbose=False)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        pytest.param(
            {"sample_weight": np.r_[np.ones(19), -1.0]}, "negative", id="kwargs0-negative"
        ),
        pytest.param(
            {"sample_weight": np.zeros(20)},
            "at least one positive",
            id="kwargs1-at least one positive",
        ),
        pytest.param({"ridge": None}, "ridge", id="kwargs3-ridge"),
        pytest.param({"refit_every": 0}, "refit_every", id="kwargs4-refit_every"),
        pytest.param({"refit_every": "2"}, "refit_every", id="kwargs6-refit_every"),
        pytest.param({"loo_smoothing": None}, "finite numeric", id="kwargs8-finite numeric"),
        pytest.param({"loo_smoothing": 0.0}, "loo_smoothing", id="kwargs9-loo_smoothing"),
        pytest.param({"class_weight": np.ones(2)}, "class_weight", id="kwargs11-class_weight"),
        pytest.param(
            {"class_weight": {0: 1.0, 1: None}},
            "class_weight values",
            id="kwargs12-class_weight values",
        ),
        pytest.param({"corr_prune": 0.0}, "corr_prune", id="kwargs14-corr_prune"),
        pytest.param({"corr_prune": 1.5}, "corr_prune", id="kwargs15-corr_prune"),
        pytest.param({"corr_prune": "bad"}, "corr_prune", id="kwargs16-corr_prune"),
        pytest.param({"top_m": 0}, "top_m", id="kwargs17-top_m"),
        pytest.param({"subsample": 1.5}, "subsample", id="kwargs19-subsample"),
    ],
)
def test_binary_parameter_and_weight_validation_errors(kwargs, match):
    rng = np.random.default_rng(8)
    X = rng.normal(size=(20, 3))
    y = np.arange(20) % 2
    with pytest.raises(ValueError, match=match):
        select_cefsplus_binary(X, y, k=2, verbose=False, **kwargs)


def test_zero_effective_class_weight_errors():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(40, 4))
    y = np.arange(40) % 2
    with pytest.raises(ValueError, match="positive effective weight"):
        select_cefsplus_binary(X, y, k=2, sample_weight=(y == 0).astype(float), verbose=False)


def test_class_weight_dict_supports_non_numeric_labels():
    X, y_num = _classification_frame(seed=91)
    y = np.where(y_num == 1, "yes", "no")
    result = select_cefsplus_binary(
        X,
        y,
        k=2,
        class_weight={"no": 1.0, "yes": 3.0},
        subsample=None,
        verbose=False,
        return_result=True,
    )
    assert len(result.selected_features) == 2
    assert result.selector_metadata["weighted"] is True
    assert result.selector_metadata["class_weight_scope"] == "pre_subsample"


def test_class_weight_dict_rejects_encoded_keys_for_numeric_non_01_labels():
    X, y_num = _classification_frame(seed=912)
    y = np.where(y_num == 1, 2, 1)
    with pytest.raises(ValueError, match="raw binary class labels"):
        select_cefsplus_binary(
            X, y, k=2, class_weight={0: 10.0, 1: 1.0}, subsample=None, verbose=False
        )


def test_bounded_memory_corr_prune_matches_dense_reference():
    rng = np.random.default_rng(1010)
    raw = rng.normal(size=(160, 15))
    w = rng.uniform(0.2, 2.0, size=raw.shape[0])
    Z, valid, _, _ = weighted_standardize(raw, w)
    assert valid.all()
    candidates = np.array([12, 2, 8, 5, 0, 14, 6, 9], dtype=np.int64)
    scores = rng.normal(size=Z.shape[1])
    threshold = 0.15
    dense_R = cefsplus_binary_module.weighted_corr_matrix(Z[:, candidates], w)
    ordered = np.lexsort((candidates, -scores[candidates]))
    active = np.ones(ordered.size, dtype=bool)
    kept_local = []
    for pos, local_idx in enumerate(ordered):
        if not active[pos]:
            continue
        kept_local.append(int(local_idx))
        for later_pos in range(pos + 1, ordered.size):
            if (
                active[later_pos]
                and abs(float(dense_R[local_idx, ordered[later_pos]])) >= threshold
            ):
                active[later_pos] = False
    expected_kept = candidates[np.asarray(kept_local, dtype=np.int64)]
    expected_pruned = {int(candidates[i]) for i in ordered[~active]}
    kept, pruned = cefsplus_binary_module._corr_prune_candidates(
        Z, w, candidates, scores, threshold
    )
    np.testing.assert_array_equal(kept, expected_kept)
    assert pruned == expected_pruned


@pytest.mark.parametrize("top_m", [5, 12])
def test_binary_corr_prune_refills_in_score_order(top_m):
    rng = np.random.default_rng(42)
    base = rng.normal(size=(400, 8))
    X = np.repeat(base, 6, axis=1) + 0.15 * rng.normal(size=(400, 48))
    y = (2 * base[:, 0] + base[:, 1] + rng.normal(size=400) > 0).astype(int)
    w = rng.lognormal(sigma=0.5, size=len(y))
    result = select_cefsplus_binary(
        X, y, k=5, top_m=top_m, corr_prune=0.9, sample_weight=w,
        include=[0], return_result=True,
    )
    diag = result.diagnostics_
    Z, _, _, _ = weighted_standardize(X, w)
    R = cefsplus_binary_module.weighted_corr_matrix(Z, w)
    ranked = np.argsort(-np.asarray(diag["univariate_scores"])[1:], kind="stable") + 1
    kept = []
    for scanned, col in enumerate(ranked, 1):
        if not np.any(np.abs(R[col, kept]) >= 0.9):
            kept.append(col)
        if len(kept) == top_m:
            break
    assert diag["candidate_indices"] == kept
    assert len(kept) == min(top_m, 8)
    assert kept[0] < 6  # The included column does not prune its own family.
    assert diag["n_corr_pruned"] == scanned - len(kept)
    assert diag["n_outside_top_m"] == len(ranked) - scanned
    assert len(result.selected_features) == 6


def test_near_separation_does_not_crash():
    rng = np.random.default_rng(11)
    X = pd.DataFrame({"x": np.r_[np.linspace(-3, -1, 50), np.linspace(1, 3, 50)]})
    X["noise"] = rng.normal(size=len(X))
    y = (X["x"] > 0).astype(int).to_numpy()
    selected = select_cefsplus_binary(X, y, k=2, subsample=None, verbose=False)
    assert selected[0] == "x"


def test_binary_auto_k_time_holdout_return_result_metadata():
    X, y = _classification_frame(seed=130, n=180, p=6)
    cfg = AutoKConfig(
        k_method="evaluate",
        strategy="time_holdout",
        metric="logloss",
        min_k=1,
        max_k=5,
        val_frac=0.25,
    )
    result = select_cefsplus_binary(
        X,
        y,
        k="auto",
        time=np.arange(len(y)),
        auto_k_config=cfg,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    assert isinstance(result, FilterSelectionResult)
    assert 1 <= len(result.selected_features) <= 5
    assert [X.columns[i] for i in result.selected_indices] == result.selected_features
    assert result.selector_metadata["auto_k"] is True
    assert result.selector_metadata["k_requested"] == "auto"
    assert result.selector_metadata["k_method"] == "evaluate"
    assert result.selector_metadata["auto_k_strategy"] == "time_holdout"
    assert result.selector_metadata["k"] == len(result.selected_features)
    assert not result.diagnostics_["auto_k_diagnostics"].empty


def test_binary_auto_k_group_cv():
    X, y = _classification_frame(seed=131, n=180, p=6)
    groups = np.repeat(np.arange(6), 30)
    cfg = AutoKConfig(
        k_method="evaluate", strategy="group_cv", metric="logloss", min_k=1, max_k=4, n_splits=3
    )
    selected = select_cefsplus_binary(
        X, y, k="auto", groups=groups, auto_k_config=cfg, subsample=None, verbose=False
    )
    assert 1 <= len(selected) <= 4


def test_binary_auto_k_elbow_uses_score_test_objective():
    X, y = _classification_frame(seed=132, n=180, p=6)
    cfg = AutoKConfig(
        k_method="elbow", min_k=1, max_k=5, elbow_min_rel_gain=0.01, elbow_patience=2
    )
    result = select_cefsplus_binary(
        X, y, k="auto", auto_k_config=cfg, subsample=None, verbose=False, return_result=True
    )
    objective = np.asarray(result.diagnostics_["auto_k_objective"])
    assert 1 <= len(result.selected_features) <= 5
    assert result.selector_metadata["k_method"] == "elbow"
    assert len(objective) >= len(result.selected_features)
    assert np.all(np.diff(objective) >= -1e-12)


def test_binary_class_weighted_penalized_objective_reports_pseudo_likelihood():
    X, y = _classification_frame(seed=138, n=180, p=6)
    cfg = AutoKConfig(k_method="penalized_objective", min_k=1, max_k=4)
    result = select_cefsplus_binary(
        X,
        y,
        k="auto",
        auto_k_config=cfg,
        class_weight="balanced",
        subsample=None,
        verbose=False,
        return_result=True,
    )
    assert result.selector_metadata["weighted"] is True
    assert result.diagnostics_["auto_k"]["ic_likelihood_type"] == "weighted_pseudo_likelihood"
    assert (
        result.diagnostics_["auto_k_diagnostics"]["ic_likelihood_type"].iloc[0]
        == "weighted_pseudo_likelihood"
    )


@pytest.mark.parametrize("k_method", ["penalized_objective", "k_posterior", "changepoint"])
def test_weighted_binary_auto_k_does_not_admit_noise(k_method):
    rng = np.random.default_rng(0)
    n = 6000
    X = pd.DataFrame(rng.normal(size=(n, 60)), columns=[f"f{i}" for i in range(60)])
    logits = -2.75 + 0.8 * X["f0"] + 0.7 * X["f1"]
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logits))).astype(int)

    def run(**weights):
        return select_cefsplus_binary(
            X, y, k="auto", auto_k_config=AutoKConfig(k_method=k_method, min_k=0, max_k=30),
            subsample=None, verbose=False, return_result=True, **weights,
        )

    unweighted = run()
    assert unweighted.diagnostics_["auto_k_diagnostics"]["objective_scale"].eq(2.0).all()
    for weights in (
        {"class_weight": "balanced"},
        {"class_weight": {0: 1.0, 1: 3.0}},
        {"sample_weight": rng.lognormal(0.0, 1.2, n)},
    ):
        selected = run(**weights).selected_features
        assert {"f0", "f1"} <= set(selected)
        assert len(selected) <= 4


def test_binary_selector_class_rejects_return_result_fit_param():
    X, y = _classification_frame(seed=124)
    selector = CEFSPlusBinarySelector(k=2, verbose=False)
    with pytest.raises(ValueError, match="return_result"):
        selector.fit(X, y, return_result=False)


def test_binary_selector_nested_auto_k_class_weight_scores_with_natural_weights(monkeypatch):
    rng = np.random.default_rng(136)
    n = 180
    y = (np.arange(n) % 6 == 0).astype(int)
    X = pd.DataFrame(
        {
            "signal": y + rng.normal(scale=0.25, size=n),
            "noise": rng.normal(size=n),
            "trend": np.linspace(-1.0, 1.0, n),
        }
    )
    cfg = AutoKConfig(
        auto_k_mode="nested",
        strategy="time_holdout",
        metric="logloss",
        min_k=1,
        max_k=3,
        val_frac=0.25,
    )
    captured_weights = []
    original = auto_k_nested_module.evaluate_numeric_prefixes

    def spy_eval(X_train_path, X_val_path, y_train, y_val, w_train, w_val, **kwargs):
        captured_weights.append(
            (np.asarray(y_train), np.asarray(w_train), np.asarray(y_val), np.asarray(w_val))
        )
        return original(X_train_path, X_val_path, y_train, y_val, w_train, w_val, **kwargs)

    monkeypatch.setattr(auto_k_nested_module, "evaluate_numeric_prefixes", spy_eval)
    CEFSPlusBinarySelector(
        k="auto", class_weight="balanced", auto_k_config=cfg, verbose=False
    ).fit(X, y, time=np.arange(n))
    assert captured_weights
    y_train, w_train, y_val, w_val = captured_weights[0]
    assert np.allclose(w_train[y_train == 1].mean(), w_train[y_train == 0].mean())
    assert np.allclose(w_val[y_val == 1].mean(), w_val[y_val == 0].mean())


def test_weighted_brier_mode_matches_resolved_weighted_cefsplus():
    X, y = _classification_frame(seed=142)
    sample_weight = np.linspace(0.5, 3.0, len(y))
    y01 = y.astype(float)
    weights = _balanced_binary_weights(y, sample_weight)
    expected = select_cefsplus(
        X, y01.astype(float), k=3, sample_weight=weights, subsample=None, verbose=False
    )
    selected = select_cefsplus_binary(
        X,
        y,
        k=3,
        loss="brier",
        sample_weight=sample_weight,
        class_weight="balanced",
        cat_encoding="none",
        subsample=None,
        verbose=False,
    )
    assert selected == expected


def test_loo_logit_encoder_smooths_singletons_and_unknowns():
    X = pd.DataFrame({"team": ["a", "a", "b", "c"]})
    y = np.array([1, 0, 1, 0])
    encoder = LeaveOneOutLogitEncoder(["team"], smoothing=2.0)
    encoded = encoder.fit_transform(X, y)
    transformed = encoder.transform(pd.DataFrame({"team": ["unknown", "b"]}))
    assert np.isfinite(encoded["team"]).all()
    assert encoded.loc[2, "team"] == pytest.approx(0.0)
    assert encoded.loc[3, "team"] == pytest.approx(0.0)
    assert transformed.loc[0, "team"] == pytest.approx(0.0)


def test_loo_logit_encoder_honors_sample_weight():
    X = pd.DataFrame({"team": ["a", "a", "b", "b"]})
    y = np.array([1, 0, 0, 0])
    sample_weight = np.array([10.0, 1.0, 1.0, 1.0])
    unweighted = LeaveOneOutLogitEncoder(["team"], smoothing=1.0).fit_transform(X, y)
    weighted = LeaveOneOutLogitEncoder(["team"], smoothing=1.0).fit_transform(
        X, y, sample_weight=sample_weight
    )
    assert weighted.loc[1, "team"] > unweighted.loc[1, "team"]


def test_loo_logit_encoder_handles_mixed_object_binary_labels_cleanly():
    X = pd.DataFrame({"team": ["a", "a", "b", "b"]})
    y = np.array([0, "yes", 0, "yes"], dtype=object)
    encoded = LeaveOneOutLogitEncoder(["team"], smoothing=1.0).fit_transform(X, y)
    assert np.isfinite(encoded["team"]).all()


def test_loo_logit_function_selector_requires_explicit_opt_in():
    X = pd.DataFrame({"team": ["a", "a", "b", "b"], "x": [0.0, 1.0, 0.0, 1.0]})
    y = np.array([0, 1, 0, 1])
    with pytest.raises(ValueError, match="allow_full_data_target_encoding=True"):
        select_cefsplus_binary(
            X, y, k=1, cat_features=["team"], cat_encoding="loo_logit", verbose=False
        )
    selected = select_cefsplus_binary(
        X,
        y,
        k=1,
        cat_features=["team"],
        cat_encoding="loo_logit",
        allow_full_data_target_encoding=True,
        verbose=False,
    )
    assert len(selected) == 1


def test_binary_cefsplus_keeps_large_offset_and_tiny_scale_features():
    from sift import select_cefsplus_binary

    rng = np.random.default_rng(0)
    n = 1500
    s1 = rng.normal(size=n)
    s2 = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "offset_signal": 1000000000.0 + s1,
            "tiny_signal": 1e-07 * s2,
            "noise_a": rng.normal(size=n),
            "noise_b": rng.normal(size=n),
        }
    )
    y = (s1 + s2 + 0.5 * rng.normal(size=n) > 0).astype(int)
    result = select_cefsplus_binary(X, y, k=2, verbose=False, return_result=True)
    assert set(result.selected_features) == {"offset_signal", "tiny_signal"}
    dropped = result.diagnostics_["dropped_features"]
    assert "offset_signal" not in dropped and "tiny_signal" not in dropped


def test_binary_auto_router_rejects_auto_dense_options():
    from sift import AutoKConfig

    rng = np.random.default_rng(27)
    X = pd.DataFrame(rng.normal(size=(200, 12)), columns=[f"f{i}" for i in range(12)])
    y = (X["f0"].to_numpy() + 0.2 * rng.normal(size=len(X)) > 0).astype(int)
    config = AutoKConfig(
        k_method="auto", auto_dense_check=True, auto_dense_min_k=2, auto_dense_min_frac=0.05
    )
    with pytest.raises(ValueError, match="not supported for binary log-loss CEFS"):
        select_cefsplus_binary(X, y, k="auto", auto_k_config=config, verbose=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        select_cefsplus_binary(
            X, y, k="auto", auto_k_config=AutoKConfig(k_method="auto"), verbose=False
        )
    assert [w for w in caught if "does not use it" in str(w.message)] == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = select_cefsplus_binary(
            X,
            y,
            k="auto",
            loss="brier",
            auto_k_config=config,
            verbose=False,
            return_result=True,
        )
    assert "f0" in result.selected_features
    dense_check = result.diagnostics_["auto_k"]["auto_routing"]["dense_check"]
    assert dense_check["enabled"] is True
    assert dense_check["ran"] is True
    assert [w for w in caught if "does not use it" in str(w.message)] == []

"""Held-out evaluation of feature paths, fold construction and model comparisons."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import make_scorer, r2_score
from sklearn.model_selection import GroupKFold, KFold, ShuffleSplit

import sift
import sift.selection.auto_k_xfit as auto_k_xfit
from sift import (
    AutoKConfig,
    CEFSPlusSelector,
    KnockoffSelector,
    ModelSelector,
    PurgedTimeSeriesSplit,
    build_cache,
    compare,
)
from sift.selection.auto_k_xfit import gaussian_cv_curves
from sift.selection.path_eval import evaluate_feature_path


def _two_argument_mse(y_true, y_pred):
    return float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


@pytest.fixture
def b2_data():
    rng = np.random.default_rng(20260901)
    n_rows = 72
    signal = rng.normal(size=n_rows)
    weak = rng.normal(size=n_rows)
    noise = rng.normal(size=n_rows)
    y = 2.0 * signal - 0.3 * weak + rng.normal(scale=0.15, size=n_rows)
    groups = np.repeat(np.arange(8), 9)
    time = np.tile(np.arange(9), 8)
    weights = np.linspace(0.5, 1.5, n_rows)
    X = pd.DataFrame(
        {"signal": signal, "weak": weak, "noise": noise, "group": groups, "time": time}
    )
    return (X, y, groups, time, weights)


def _evaluate_config(metric="rmse", *, nested=False):
    return sift.AutoKConfig(
        k_method="evaluate",
        strategy="group_cv",
        metric=metric,
        min_k=1,
        max_k=3,
        n_splits=4,
        auto_k_mode="nested" if nested else "prefix_only",
    )


def test_weighted_scorer_without_weight_support_raises_clearly(b2_data):
    X, y, groups, _time, weights = b2_data
    features = X[["signal", "weak", "noise"]]
    path = list(features.columns)
    scorer = make_scorer(_two_argument_mse, greater_is_better=False)
    with pytest.raises(TypeError, match="does not accept sample_weight"):
        sift.evaluate_feature_path(
            features,
            y,
            path,
            [1, 2],
            estimator=LinearRegression(),
            scoring=scorer,
            splitter=GroupKFold(n_splits=4),
            groups=groups,
            sample_weight=weights,
        )
    with pytest.raises(TypeError, match="does not accept sample_weight"):
        sift.select_k_auto(
            features, y, path, _evaluate_config(scorer), groups=groups, sample_weight=weights
        )
    selector = sift.StabilitySelector(
        n_bootstrap=2, alpha=0.2, threshold=0.0, n_jobs=1, random_state=0, verbose=False
    ).fit(features, y, sample_weight=weights)
    with pytest.raises(TypeError, match="does not accept sample_weight"):
        selector.tune_threshold(
            features, y, thresholds=(0.0,), cv=2, scoring=scorer, sample_weight=weights
        )
    unweighted = sift.evaluate_feature_path(
        features,
        y,
        path,
        [1, 2],
        estimator=LinearRegression(),
        scoring=scorer,
        splitter=GroupKFold(n_splits=4),
        groups=groups,
    )
    assert np.isfinite(list(unweighted.scores.values())).all()


def test_compare_prefix_scores_path_order_not_transform_position():
    rng = np.random.default_rng(0)
    n = 180
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = (5 * X["d"] + 0.5 * X["a"] + 0.01 * rng.normal(size=n)).to_numpy()

    class PathSel(BaseEstimator, TransformerMixin):
        def fit(self, frame, target=None, **kwargs):
            self.n_features_in_ = int(frame.shape[1])
            self.feature_names_in_ = np.asarray(list(frame.columns), dtype=object)
            self.selected_indices_ = np.asarray([3, 0], dtype=np.int64)
            self.selected_features_ = ["d", "a"]
            return self

        def transform(self, frame):
            return np.asarray(frame, dtype=float)[:, [0, 3]]

        def get_feature_names_out(self, input_features=None):
            return np.asarray(["a", "d"], dtype=object)

    cv = KFold(3)
    result = compare(
        {"s": lambda: PathSel()}, X, y, estimator=Ridge(), cv=cv, mode="in_sample_path"
    )
    got = result.prefix_scores.query("k == 1")["score"].to_numpy()
    expected = [
        r2_score(y[va], Ridge().fit(X.iloc[tr][["d"]], y[tr]).predict(X.iloc[va][["d"]]))
        for tr, va in cv.split(X)
    ]
    np.testing.assert_allclose(got, expected, atol=1e-10, rtol=1e-10)

    class Nameless(PathSel):
        def get_feature_names_out(self, input_features=None):
            raise AttributeError("no names")

    with pytest.raises(ValueError, match="transformed-column identity"):
        compare(
            {"s": lambda: Nameless()}, X, y, estimator=Ridge(), cv=cv, mode="in_sample_path"
        )


class _ZeroWidthTransform(BaseEstimator):
    def fit(self, X, y):
        self.selected_indices_ = np.array([0])
        return self

    def transform(self, X):
        return np.empty((len(X), 0))


def test_requested_holdout_size_belongs_to_cv_splitter():
    X = np.arange(60.0).reshape(30, 2)
    result = compare(
        {"zero": _ZeroWidthTransform},
        X,
        np.arange(30),
        cv=ShuffleSplit(n_splits=1, test_size=0.7, random_state=9),
    )
    assert result.folds["n_val"].tolist() == [21]


def test_xfit_curve_builder_drops_degenerate_folds_or_stops():
    cfg = AutoKConfig(k_method="xfit_objective", min_k=1, max_k=3)
    extra = {"xfit_mode": "shared_z", "fold_max_k": (0, 3, 2), "fold_n_eff": (10.0, 10.0, 10.0)}
    with pytest.warns(UserWarning, match="dropped 1 degenerate"):
        diag = auto_k_xfit._curve_from_fold_scores(
            [np.array([]), np.array([1.0, 1.1, 1.2]), np.array([0.9, 1.0])],
            cfg,
            extra=extra,
            score_kind="xfit_objective",
        )
    assert diag["xfit_folds"].iloc[0] == 2
    assert diag["dropped_folds"].iloc[0] == 1
    assert diag["k"].tolist() == [1, 2]
    with pytest.warns(UserWarning, match="only 1 healthy fold"):
        stopped = auto_k_xfit._curve_from_fold_scores(
            [np.array([]), np.array([1.0, 1.1]), np.array([])],
            cfg,
            extra=extra,
            score_kind="xfit_objective",
        )
    assert stopped.empty
    assert stopped.attrs["stopped_by"] == "degenerate_folds"
    assert stopped.attrs["healthy_folds"] == 1
    assert stopped.attrs["dropped_folds"] == 2


def test_gaussian_cv_scores_match_actual_standardized_holdout_mse():
    rng = np.random.default_rng(891)
    Z_train = rng.normal(size=(1200, 6))
    Z_val = rng.normal(size=(800, 6))
    beta_true = np.array([1.2, -0.9, 0.7, 0.0, 0.0, 0.0])
    zy_train = Z_train @ beta_true + rng.normal(scale=0.8, size=1200)
    zy_val = Z_val @ beta_true + rng.normal(scale=0.8, size=800)
    Z_train = (Z_train - Z_train.mean(axis=0)) / Z_train.std(axis=0)
    Z_val = (Z_val - Z_val.mean(axis=0)) / Z_val.std(axis=0)
    zy_train = (zy_train - zy_train.mean()) / zy_train.std()
    zy_val = (zy_val - zy_val.mean()) / zy_val.std()
    R_train = Z_train.T @ Z_train / Z_train.shape[0]
    R_val = Z_val.T @ Z_val / Z_val.shape[0]
    r_train = Z_train.T @ zy_train / Z_train.shape[0]
    r_val = Z_val.T @ zy_val / Z_val.shape[0]
    ridge = 0.001
    scores = auto_k_xfit._gaussian_cv_scores(R_train, r_train, R_val, r_val, ridge=ridge)
    actual_mse = []
    for k in range(1, 7):
        beta_hat = np.linalg.solve(R_train[:k, :k] + ridge * np.eye(k), r_train[:k])
        pred = Z_val[:, :k] @ beta_hat
        actual_mse.append(float(np.mean((zy_val - pred) ** 2)))
    np.testing.assert_allclose(scores, actual_mse, rtol=1e-12, atol=1e-12)
    assert np.corrcoef(scores, actual_mse)[0, 1] > 0.99


def test_xfit_helpers_slice_full_length_metadata_to_cache_rows():
    rng = np.random.default_rng(889)
    X = pd.DataFrame(rng.normal(size=(140, 10)), columns=[f"x{i}" for i in range(10)])
    y = X["x0"].to_numpy() + rng.normal(scale=0.4, size=140)
    cache = build_cache(X, subsample=70, random_state=5, compute_Rxx=True)
    time = np.arange(len(y))
    cfg = AutoKConfig(
        k_method="gaussian_cv", strategy="time_holdout", selection_rule="best", min_k=1, max_k=4
    )
    curves = gaussian_cv_curves(
        cache, y, config=cfg, time=time, top_m=10, corr_prune="auto", method="cefsplus"
    )
    assert not curves.empty
    assert curves["n_splits"].iloc[0] == 1


def test_score_curve_rejects_partial_fold_coverage_and_all_invalid_uses_floor():
    from sift.selection.auto_k import choose_k_from_score_curve
    from sift.selection.auto_k_core import build_score_curve_diagnostics

    diagnostics = build_score_curve_diagnostics(
        [1, 2, 3],
        {
            1: [1.0, 1.0, 1.0, 1.0, 1.0],
            2: [0.5, np.inf, np.inf, np.inf, np.inf],
            3: [0.9, 0.9, 0.9, 0.9, 0.9],
        },
    )
    assert diagnostics.loc[diagnostics["k"] == 1, "score_mean"].iloc[0] == 1.0
    assert np.isinf(diagnostics.loc[diagnostics["k"] == 2, "score_mean"].iloc[0])
    assert diagnostics.loc[diagnostics["k"] == 2, "n_finite"].iloc[0] == 1
    selected_k, _ = choose_k_from_score_curve(
        diagnostics, AutoKConfig(k_method="evaluate", min_k=1, max_k=3, selection_rule="best")
    )
    assert selected_k == 3
    with pytest.warns(UserWarning, match="method floor k=1"):
        selected_k, selected_diag = choose_k_from_score_curve(
            diagnostics.loc[diagnostics["k"] == 2],
            AutoKConfig(k_method="evaluate", min_k=1, max_k=2),
        )
    assert selected_k == 1
    assert not selected_diag["selected"].any()


def _frame(n=90, p=4, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = pd.Series(X["f0"] * 2.0 - X["f1"] + rng.normal(scale=0.3, size=n))
    return (X, y)


def _kbest(k=2):
    return {"kb": lambda: SelectKBest(f_regression, k=k)}


def _index_sha(idx) -> str:
    """Recompute compare's fold fingerprint without importing its helper."""
    arr = np.ascontiguousarray(np.asarray(idx, dtype=np.int64).reshape(-1))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def test_compare_event_end_folds_equal_the_splitters_own_and_differ_from_points():
    X, y = _frame(n=80, p=3, seed=11)
    time = np.arange(80, dtype=np.int64)
    event_end = time + 6
    splitter = PurgedTimeSeriesSplit(n_splits=3, embargo=2)
    with_horizon = compare(_kbest(), X, y, cv=splitter, time=time, event_end=event_end)
    without = compare(_kbest(), X, y, cv=splitter, time=time)
    own_horizon = list(
        PurgedTimeSeriesSplit(n_splits=3, embargo=2).split(
            np.zeros((80, 1)), np.asarray(y), time=time, event_end=event_end
        )
    )
    own_points = list(
        PurgedTimeSeriesSplit(n_splits=3, embargo=2).split(
            np.zeros((80, 1)), np.asarray(y), time=time
        )
    )
    assert with_horizon.folds["train_index_sha256"].tolist() == [
        _index_sha(train) for train, _ in own_horizon
    ]
    assert with_horizon.folds["val_index_sha256"].tolist() == [
        _index_sha(val) for _, val in own_horizon
    ]
    assert without.folds["train_index_sha256"].tolist() == [
        _index_sha(train) for train, _ in own_points
    ]
    assert with_horizon.folds["n_train"].tolist() != without.folds["n_train"].tolist()
    assert all(
        (
            a < b
            for a, b in zip(
                with_horizon.folds["n_train"].tolist(), without.folds["n_train"].tolist()
            )
        )
    )
    digest = with_horizon.diagnostics["split"]["event_end_sha256"]
    assert isinstance(digest, str) and len(digest) == 64
    assert without.diagnostics["split"]["event_end_sha256"] is None
    assert isinstance(with_horizon.diagnostics["split"]["time_sha256"], str)


def test_compare_event_end_accepts_the_time_column_shorthand():
    X, y = _frame(n=60, p=3, seed=12)
    time = np.arange(60, dtype=np.int64)
    framed = X.copy()
    framed["ts"] = time
    framed["te"] = time + 5
    splitter = PurgedTimeSeriesSplit(n_splits=2)
    via_columns = compare(_kbest(), framed, y, cv=splitter, time="ts", event_end="te")
    via_arrays = compare(_kbest(), X, y, cv=splitter, time=time, event_end=time + 5)
    assert (
        via_columns.folds["train_index_sha256"].tolist()
        == via_arrays.folds["train_index_sha256"].tolist()
    )
    # Both metadata columns are dropped from the design matrix.
    assert via_columns.diagnostics["n_features"] == 3


def test_compare_rejects_event_end_the_split_route_cannot_use():
    kwargs = dict(cv=PurgedTimeSeriesSplit(n_splits=2))
    X, y = _frame(n=60, p=3, seed=13)
    with pytest.raises(ValueError, match="event_end requires time"):
        compare(_kbest(), X, y, event_end=np.arange(60) + 3, **kwargs)


def test_generator_of_split_pairs_is_materialized_once():
    X, y = _frame(n=60, p=3, seed=21)
    pairs = [(np.arange(0, 40), np.arange(40, 60)), (np.arange(20, 60), np.arange(0, 20))]
    from_list = compare(_kbest(), X, y, cv=list(pairs))
    from_generator = compare(_kbest(), X, y, cv=(pair for pair in pairs))
    from_map = compare(_kbest(), X, y, cv=map(tuple, pairs))
    for produced in (from_generator, from_map):
        assert (
            produced.folds["train_index_sha256"].tolist()
            == from_list.folds["train_index_sha256"].tolist()
        )
        assert produced.scores["score"].tolist() == from_list.scores["score"].tolist()
    with pytest.raises(TypeError, match="splitter must be None"):
        compare(_kbest(), X, y, cv=iter([1, 2, 3]))
    with pytest.raises(ValueError, match="at least one split"):
        compare(_kbest(), X, y, cv=iter([]))


def test_cv_provenance_records_the_effective_splitter_beside_the_request():
    rng = np.random.default_rng(26)
    n = 90
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    y = pd.Series(X["a"] * 3 + X["b"] + rng.normal(size=n) * 0.2)
    groups = np.repeat(np.arange(3), n // 3)
    time = np.arange(n, dtype=np.int64)
    grouped = ModelSelector(Ridge(), n_features_to_select=None, cv=5).fit(X, y, groups=groups)
    options = grouped.result_view().metadata["configured_options"]
    assert options["cv"] == 5
    effective = options["cv_effective"]
    assert effective["type"].endswith("GroupKFold")
    assert effective["params"]["n_splits"] == 3
    # GroupKFold with three groups can only run three folds, whatever cv said.
    assert effective["n_splits_effective"] == GroupKFold(n_splits=3).get_n_splits()
    assert effective["source"] == "resolved"
    timed = ModelSelector(Ridge(), n_features_to_select=None).fit(X, y, time=time)
    timed_options = timed.result_view().metadata["configured_options"]
    plain = ModelSelector(Ridge(), n_features_to_select=None).fit(X, y)
    plain_options = plain.result_view().metadata["configured_options"]
    assert timed_options["cv"] is None and plain_options["cv"] is None
    assert timed_options["cv_effective"]["type"].endswith("PurgedTimeSeriesSplit")
    assert timed_options["cv_effective"]["params"]["mode"] == "forward"
    assert plain_options["cv_effective"]["type"].endswith("KFold")
    assert plain_options["cv_effective"]["params"]["shuffle"] is True
    # The two runs that snapshot `cv: null` are now distinguishable.
    assert timed_options["cv_effective"] != plain_options["cv_effective"]
    caller = ModelSelector(
        Ridge(), n_features_to_select=None, cv=KFold(n_splits=2, shuffle=False)
    ).fit(X, y)
    caller_effective = caller.result_view().metadata["configured_options"]["cv_effective"]
    assert caller_effective["source"] == "caller"
    assert caller_effective["n_splits_effective"] == 2
    explicit = ModelSelector(Ridge(), n_features_to_select=2).fit(X, y)
    assert explicit.result_view().metadata["configured_options"]["cv_effective"] is None
    assert "cv_effective" in str(grouped.result_view().reproducibility_())


def _regression_frame(n=90, p=6, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    y = 2.2 * X["x0"] + 1.4 * X["x1"] + 0.15 * rng.normal(size=n)
    groups = np.repeat(np.arange(6), n // 6)[:n]
    return (X, y, groups)


def test_compare_cv_does_not_fit_on_held_out_rows_or_targets(monkeypatch):
    X, y, groups = _regression_frame()
    y_arr = np.asarray(y)
    selector_y = []
    estimator_y = []
    orig_sel = CEFSPlusSelector._fit_impl
    orig_est = Ridge.fit

    def spy_sel(self, X_fit, y_fit, **kwargs):
        selector_y.append(np.asarray(y_fit).reshape(-1).copy())
        return orig_sel(self, X_fit, y_fit, **kwargs)

    def spy_est(self, X_fit, y_fit, **kwargs):
        estimator_y.append(np.asarray(y_fit).reshape(-1).copy())
        return orig_est(self, X_fit, y_fit, **kwargs)

    monkeypatch.setattr(CEFSPlusSelector, "_fit_impl", spy_sel)
    monkeypatch.setattr(Ridge, "fit", spy_est)
    splitter = GroupKFold(n_splits=3)
    splits = list(splitter.split(X, y_arr, groups))
    train_ys = {tuple(y_arr[train_idx]) for train_idx, _val in splits}
    val_ys = {tuple(y_arr[val_idx]) for _train, val_idx in splits}
    result = compare(
        {"cefs": lambda: CEFSPlusSelector(k=2, verbose=False)},
        X,
        y_arr,
        estimator=Ridge(),
        cv=splitter,
        groups=groups,
    )
    assert result.mode == "cv"
    assert result.in_sample is False
    assert selector_y and estimator_y
    for seen in selector_y + estimator_y:
        key = tuple(seen)
        assert key in train_ys
        assert key not in val_ys


def test_compare_grouped_cefs_and_knockoff_and_empty_sets():
    X, y, groups = _regression_frame(n=120, p=8, seed=2)
    result = compare(
        {
            "cefs": lambda: CEFSPlusSelector(k="auto", verbose=False),
            "fdr": lambda: KnockoffSelector(q=0.2, random_state=0, verbose=False),
        },
        X,
        np.asarray(y),
        estimator=Ridge(),
        cv=GroupKFold(n_splits=3),
        groups=groups,
    )
    assert set(result.summary["selector"]) == {"cefs", "fdr"}
    assert result.k_unit in {"raw_features", "additional_blocks"}
    assert result.selection_identity == "raw_features"
    assert "mean_k" in result.summary.columns
    assert result.folds["train_index_sha256"].nunique() == 3
    assert {"selector_a", "selector_b", "mean_jaccard"} <= set(result.overlap.columns)
    assert result.prefix_scores.empty
    assert all((item["train_index_sha256"] for item in result.fold_bookkeeping))
    from sklearn.base import BaseEstimator, TransformerMixin

    class _EmptySelector(BaseEstimator, TransformerMixin):
        def fit(self, X, y=None, **kwargs):
            n_features = int(np.asarray(X).shape[1])
            self.n_features_in_ = n_features
            cols = (
                list(X.columns)
                if hasattr(X, "columns")
                else [f"x{i}" for i in range(n_features)]
            )
            self.feature_names_in_ = np.asarray(cols, dtype=object)
            self.selected_features_ = []
            self.selected_indices_ = np.empty(0, dtype=np.int64)
            return self

        def transform(self, X):
            arr = np.asarray(X)
            return arr[:, :0]

    empty = compare(
        {"empty": lambda: _EmptySelector()},
        X,
        np.asarray(y),
        estimator=Ridge(),
        cv=KFold(n_splits=3, shuffle=True, random_state=0),
    )
    assert empty.scores["empty"].all()
    assert (empty.scores["k"] == 0).all()
    assert int(empty.summary["n_empty"].iloc[0]) == 3
    assert np.isfinite(empty.summary["score_mean"].iloc[0])


def test_compare_weights_are_fold_sliced(monkeypatch):
    X, y, _groups = _regression_frame(n=60, p=4, seed=8)
    y_arr = np.asarray(y)
    weights = np.linspace(0.5, 2.0, len(X))
    seen = []
    orig = CEFSPlusSelector._fit_impl

    def spy(self, X_fit, y_fit, **kwargs):
        seen.append(np.asarray(kwargs.get("sample_weight")).copy())
        return orig(self, X_fit, y_fit, **kwargs)

    monkeypatch.setattr(CEFSPlusSelector, "_fit_impl", spy)
    splitter = KFold(n_splits=3, shuffle=False)
    compare(
        {"cefs": lambda: CEFSPlusSelector(k=1, verbose=False)},
        X,
        y_arr,
        estimator=Ridge(),
        cv=splitter,
        sample_weight=weights,
    )
    for (train_idx, _val_idx), got in zip(splitter.split(X), seen):
        np.testing.assert_allclose(got, weights[train_idx])


def test_compare_forwards_accepted_row_context_and_scorer_direction():
    rng = np.random.default_rng(22)
    n = 60
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    y = X["a"] + 0.1 * rng.normal(size=n)
    groups = np.repeat(np.arange(6), 10)
    times = np.arange(n)
    seen = []
    from sklearn.base import BaseEstimator
    from sklearn.feature_selection import SelectorMixin

    class _Ctx(SelectorMixin, BaseEstimator):
        def fit(self, frame, target, sample_weight=None, groups=None, time=None):
            seen.append((groups is not None, time is not None))
            self.support_ = np.array([True, False, False])
            self.n_features_in_ = int(frame.shape[1])
            if hasattr(frame, "columns"):
                self.feature_names_in_ = np.asarray(list(frame.columns), dtype=object)
            return self

        def _get_support_mask(self):
            return self.support_

    compare(
        {"ctx": lambda: _Ctx()},
        X,
        np.asarray(y),
        estimator=Ridge(),
        cv=GroupKFold(n_splits=3),
        groups=groups,
        time=times,
    )
    assert seen and all(seen)
    from sklearn.metrics import mean_absolute_error

    class _Good(SelectorMixin, BaseEstimator):
        def fit(self, frame, target, **kwargs):
            self.support_ = np.array([True, False, False])
            self.n_features_in_ = int(frame.shape[1])
            if hasattr(frame, "columns"):
                self.feature_names_in_ = np.asarray(list(frame.columns), dtype=object)
            return self

        def _get_support_mask(self):
            return self.support_

    class _Bad(SelectorMixin, BaseEstimator):
        def fit(self, frame, target, **kwargs):
            self.support_ = np.array([False, False, True])
            self.n_features_in_ = int(frame.shape[1])
            if hasattr(frame, "columns"):
                self.feature_names_in_ = np.asarray(list(frame.columns), dtype=object)
            return self

        def _get_support_mask(self):
            return self.support_

    ranked = compare(
        {"good": lambda: _Good(), "bad": lambda: _Bad()},
        X,
        np.asarray(y),
        estimator=Ridge(),
        cv=KFold(n_splits=3, shuffle=True, random_state=0),
        scoring=make_scorer(mean_absolute_error, greater_is_better=False),
    )
    assert ranked.higher_is_better is True
    means = ranked.summary.set_index("selector")["score_mean"]
    assert means.loc["good"] > means.loc["bad"]


def test_compare_empty_classifier_prior_and_json_labels():
    np.random.default_rng(23)
    n = 60
    X = pd.DataFrame({"cat": np.array(["u", "v"] * (n // 2), dtype=object)})
    y = np.array([0, 0, 0, 1] * (n // 4))
    from sklearn.base import BaseEstimator
    from sklearn.feature_selection import SelectorMixin
    from sklearn.metrics import get_scorer

    class _Empty(SelectorMixin, BaseEstimator):
        def fit(self, frame, target, **kwargs):
            n_features = int(frame.shape[1])
            self.n_features_in_ = n_features
            self.support_ = np.zeros(n_features, dtype=bool)
            if hasattr(frame, "columns"):
                self.feature_names_in_ = np.asarray(list(frame.columns), dtype=object)
            return self

        def transform(self, X):
            return np.zeros((int(X.shape[0]), 0), dtype=np.float64)

        def _get_support_mask(self):
            return self.support_

    out = compare(
        {"empty": lambda: _Empty()},
        X,
        y,
        estimator=LogisticRegression(max_iter=200),
        cv=KFold(n_splits=3, shuffle=False),
        task="classification",
        scoring=get_scorer("neg_log_loss"),
    )
    assert out.scores["empty"].all()
    assert np.isfinite(out.summary["score_mean"].iloc[0])
    assert out.summary["score_mean"].iloc[0] > -2.0
    assert list(out.prefix_scores.columns) == list(
        __import__("sift.selection.compare", fromlist=["PREFIX_COLUMNS"]).PREFIX_COLUMNS
    )
    assert "in_sample" in out.folds.columns
    import json

    json.dumps(out.to_dict())


def test_compare_target_cv_matches_pipeline_oracle():
    rng = np.random.default_rng(28)
    n = 120
    levels = np.array(list("abcdefghijkl"))
    cat = rng.permutation(np.repeat(levels, n // len(levels)))[:n]
    X = pd.DataFrame({"cat": cat, "noise": rng.normal(size=n)})
    effect = pd.Series(cat).map({ch: i for i, ch in enumerate(levels)}).astype(float)
    y = 2.0 * effect.to_numpy() + rng.normal(size=n)
    cv = KFold(n_splits=3, shuffle=True, random_state=8)
    from sklearn.pipeline import make_pipeline

    def factory():
        return CEFSPlusSelector(k=1, cat_encoding="target_cv", verbose=False)

    compared = compare({"cv": factory}, X, y, estimator=Ridge(), cv=cv)
    oracle = []
    for train_idx, val_idx in cv.split(X, y):
        pipe = make_pipeline(
            CEFSPlusSelector(k=1, cat_encoding="target_cv", verbose=False), Ridge()
        )
        pipe.fit(X.iloc[train_idx], y[train_idx])
        oracle.append(float(pipe.score(X.iloc[val_idx], y[val_idx])))
    got = compared.scores.sort_values("split_id")["score"].to_numpy()
    np.testing.assert_allclose(got, oracle, rtol=1e-07, atol=1e-07)


def _prefix_path_frame():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(180, 4)), columns=list("abcd"))
    y = 5 * X.c + 0.7 * X.a + 0.01 * rng.normal(size=len(X))
    return (X, y, KFold(3))


def test_compare_in_sample_path_follows_learned_order_not_output_order():
    X, y, cv = _prefix_path_frame()

    def factory():
        return CEFSPlusSelector(k=2, output_order="original", verbose=False)

    assert factory().fit(X, y).selected_features_ == ["c", "a"]
    result = compare({"s": factory}, X, y, estimator=Ridge(), cv=cv, mode="in_sample_path")
    observed = result.prefix_scores.query("k == 1").score.to_numpy()
    expected = [
        r2_score(
            y.iloc[va], Ridge().fit(X.iloc[tr][["c"]], y.iloc[tr]).predict(X.iloc[va][["c"]])
        )
        for tr, va in cv.split(X)
    ]
    np.testing.assert_allclose(observed, expected, atol=1e-10, rtol=1e-10)


def test_compare_in_sample_path_keeps_noncontiguous_blocks_atomic():
    X, y, cv = _prefix_path_frame()
    result = compare(
        {
            "s": lambda: CEFSPlusSelector(
                k=2,
                feature_blocks={"ac": ["a", "c"], "bd": ["b", "d"]},
                output_order="original",
                verbose=False,
            )
        },
        X,
        y,
        estimator=Ridge(),
        cv=cv,
        mode="in_sample_path",
    )
    assert set(result.prefix_scores.k) == {1, 2}
    assert (result.prefix_scores.query("k == 1").n_encoded_columns == 2).all()
    assert (result.prefix_scores.query("k == 2").n_encoded_columns == 4).all()


def test_compare_in_sample_path_scores_include_only_k0_prefix():
    X, y, cv = _prefix_path_frame()
    result = compare(
        {
            "s": lambda: CEFSPlusSelector(
                k="auto",
                include=["a", "c"],
                feature_blocks={"ac": ["a", "c"], "bd": ["b", "d"]},
                auto_k_config=AutoKConfig(k_method="penalized_objective", min_k=0),
                verbose=False,
            )
        },
        X,
        y,
        estimator=Ridge(),
        cv=cv,
        mode="in_sample_path",
    )
    assert (result.scores.k == 0).all()
    assert (result.prefix_scores.k == 0).all()
    assert (result.prefix_scores.n_encoded_columns == 2).all()
    np.testing.assert_allclose(
        result.prefix_scores.score, result.scores.score, atol=1e-12, rtol=1e-12
    )


def _toy_regression_data(n: int = 500):
    rng = np.random.default_rng(42)
    x0 = rng.normal(size=n)
    x1 = 0.05 * rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = x0 + 0.05 * rng.normal(size=n)
    X = pd.DataFrame({"x0": x0, "x1": x1, "x2": x2})
    return (X, y)


def test_evaluate_feature_path_ties_prefer_smallest_k_not_grid_order():
    X, y = _toy_regression_data()

    def tied_scorer(y_true: np.ndarray, y_pred: np.ndarray, weight: np.ndarray) -> float:
        return 1.0

    result = evaluate_feature_path(
        X,
        y,
        feature_path=["x0", "x1", "x2"],
        k_grid=[3, 1, 2],
        estimator=LinearRegression(),
        scoring=tied_scorer,
        val_frac=0.2,
        random_state=2,
    )
    assert result.best_k == 1
    assert result.features == ["x0"]


def test_internal_fit_type_error_is_not_retried_without_weights():
    X, y = _toy_regression_data(40)
    calls = []

    class BrokenEstimator:
        def fit(self, X_fit, y_fit, sample_weight=None):
            del X_fit, y_fit, sample_weight
            calls.append(1)
            raise TypeError("internal shape failure")

        def predict(self, X_pred):
            return np.zeros(len(X_pred))

    estimator = BrokenEstimator()
    with pytest.warns(RuntimeWarning, match="internal shape failure"):
        result = evaluate_feature_path(
            X, y, feature_path=["x0"], k_grid=[1], estimator=estimator
        )
    assert len(calls) == 1
    assert np.isinf(result.scores[1])


def test_partial_fold_failure_cannot_win_feature_path_evaluation():
    n = 60
    X = pd.DataFrame(np.arange(n * 3, dtype=float).reshape(n, 3), columns=list("abc"))
    y = np.ones(n)
    splits = [(np.arange(10, n), np.arange(0, 10)), (np.arange(0, 30), np.arange(30, n))]

    class PartialFailureEstimator:
        def fit(self, X_fit, y_fit, sample_weight=None):
            del X_fit, y_fit, sample_weight
            return self

        def predict(self, X_pred):
            if X_pred.shape[1] == 2:
                if len(X_pred) > 20:
                    raise RuntimeError("intentional partial-fold failure")
                return np.ones(len(X_pred))
            return np.zeros(len(X_pred))

    with pytest.warns(RuntimeWarning, match="intentional partial-fold failure"):
        result = evaluate_feature_path(
            X,
            y,
            feature_path=list("abc"),
            k_grid=[1, 2, 3],
            estimator=PartialFailureEstimator(),
            scoring="rmse",
            splitter=splits,
        )
    assert result.diagnostics.set_index("k").loc[2, "n_finite"] == 1
    assert np.isinf(result.scores[2])
    assert result.best_k == 1


class _MatrixSpy:
    """Record the exact matrices evaluate_feature_path hands the estimator."""

    def __init__(self, log):
        self.log = log

    def fit(self, X, y, sample_weight=None):
        self.log.append(("fit", np.array(X, dtype=np.float64, copy=True)))
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        self.log.append(("predict", np.array(X, dtype=np.float64, copy=True)))
        return np.full(len(X), self.mean_)


def _finite_training_mean_oracle(X_train, X_val):
    """Fill every NaN/+-inf cell with its column's finite training mean."""
    train_out = [list(row) for row in X_train.tolist()]
    val_out = [list(row) for row in X_val.tolist()]
    for col in range(X_train.shape[1]):
        finite = [row[col] for row in X_train.tolist() if np.isfinite(row[col])]
        fill = sum(finite) / len(finite) if finite else 0.0
        for rows in (train_out, val_out):
            for row in rows:
                if not np.isfinite(row[col]):
                    row[col] = fill
    return (np.asarray(train_out), np.asarray(val_out))


def test_infinite_cells_are_imputed_like_missing_ones_with_the_training_mean():
    inf = np.inf
    X = np.array(
        [
            [1.0, 10.0, np.nan, inf],
            [inf, 20.0, np.nan, np.nan],
            [3.0, -inf, np.nan, -inf],
            [5.0, 40.0, np.nan, 4.0],
            [np.nan, inf, 7.0, inf],
            [-inf, 60.0, 8.0, -9.0],
        ]
    )
    y = np.arange(6, dtype=np.float64)
    train_idx, val_idx = (np.array([0, 1, 2, 3]), np.array([4, 5]))
    log = []
    evaluate_feature_path(
        X,
        y,
        feature_path=[0, 1, 2, 3],
        k_grid=[4],
        estimator_factory=lambda: _MatrixSpy(log),
        splitter=[(train_idx, val_idx)],
    )
    expected_train, expected_val = _finite_training_mean_oracle(X[train_idx], X[val_idx])
    assert [kind for kind, _ in log] == ["fit", "predict"]
    np.testing.assert_allclose(log[0][1], expected_train, rtol=0, atol=1e-12)
    np.testing.assert_allclose(log[1][1], expected_val, rtol=0, atol=1e-12)
    assert expected_train[1, 0] == pytest.approx(3.0)
    assert expected_train[2, 1] == pytest.approx(70.0 / 3.0)
    assert expected_val[0, 3] == pytest.approx(4.0)


def test_feature_path_imputation_ignores_zero_weight_training_rows():
    rng = np.random.default_rng(22)
    y = rng.normal(size=600)
    X = np.column_stack([y + 0.1 * rng.normal(size=600), y + rng.normal(size=600)])
    X[:350:4, 0] = np.nan
    weights = np.ones(600)
    weights[350:400] = 0
    train, val = np.arange(400), np.arange(400, 600)
    expected = evaluate_feature_path(X, y, [0, 1], [1, 2], splitter=(train[:350], val))
    assert expected.best_k == 1
    for value in (0.0, 100.0):
        X[350:400, 0] = value
        result = evaluate_feature_path(
            X, y, [0, 1], [1, 2], splitter=(train, val), sample_weight=weights
        )
        assert result.best_k == expected.best_k
        assert result.scores == pytest.approx(expected.scores, abs=1e-10, rel=0)


def test_training_means_near_the_float_limit_are_imputed_without_overflow():
    from fractions import Fraction

    inf, nan = (np.inf, np.nan)
    X = np.array(
        [
            [1.5e308, 1.7e308, -1.6e308, 1.0],
            [1.5e308, 1.7e308, -1.6e308, 2.0],
            [nan, -1.7e308, -1.6e308, nan],
            [1.2e308, -1.7e308, nan, 4.0],
            [inf, 1e308, -1e308, 5.0],
            [1.3e308, nan, -inf, 6.0],
            [nan, inf, nan, nan],
            [-inf, nan, inf, 7.0],
        ]
    )
    y = np.arange(8, dtype=np.float64)
    train_idx, val_idx = (np.arange(6), np.array([6, 7]))
    log = []
    evaluate_feature_path(
        X,
        y,
        feature_path=[0, 1, 2, 3],
        k_grid=[4],
        estimator_factory=lambda: _MatrixSpy(log),
        splitter=[(train_idx, val_idx)],
    )
    # Exact oracle: rational mean of each column's finite training values.
    fills = []
    for col in range(X.shape[1]):
        finite = [Fraction(float(v)) for v in X[train_idx, col] if np.isfinite(v)]
        fills.append(float(sum(finite) / len(finite)))
    assert fills[:3] == pytest.approx([1.375e308, 2e307, -1.45e308], rel=1e-15)
    expected_train = np.where(np.isfinite(X[train_idx]), X[train_idx], fills)
    expected_val = np.where(np.isfinite(X[val_idx]), X[val_idx], fills)
    assert [kind for kind, _ in log] == ["fit", "predict"]
    for actual, expected in ((log[0][1], expected_train), (log[1][1], expected_val)):
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, rtol=4 * np.finfo(float).eps, atol=0)
    # The ordinary column keeps the plain-sum mean bit for bit.
    assert log[0][1][2, 3] == np.sum([1.0, 2.0, 4.0, 5.0, 6.0]) / 5

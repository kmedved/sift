"""Model-based selection, scoring, fit metadata and public failures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted

from sift import ModelSelector, PurgedTimeSeriesSplit


def test_model_selector_callable_nan_matches_extracted():
    rng = np.random.default_rng(0)
    n, p = (100, 4)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=list("abcd"))
    y = pd.Series(X["a"] * 3 + X["b"] * 2 + rng.normal(size=n) * 0.2)

    def imp_nan(est):
        values = np.abs(est.coef_).astype(float)
        values[-1] = np.nan
        return values

    class NanRidge(Ridge):
        @property
        def feature_importances_(self):
            values = np.abs(self.coef_).astype(float)
            values[-1] = np.nan
            return values

    callable_sel = ModelSelector(Ridge(), n_features_to_select=2, importance=imp_nan).fit(X, y)
    extracted = ModelSelector(
        NanRidge(), n_features_to_select=2, importance="feature_importances"
    ).fit(X, y)
    assert callable_sel.selected_features_ == extracted.selected_features_
    np.testing.assert_array_equal(callable_sel.ranking_, extracted.ranking_)


def test_model_selector_default_group_purged_split_surfaces_guidance():
    rng = np.random.default_rng(7)
    entities, periods = (5, 20)
    groups = np.tile(np.arange(entities), periods)
    time = np.repeat(np.arange(periods, dtype=np.int64), entities)
    X = pd.DataFrame(rng.normal(size=(entities * periods, 3)), columns=list("abc"))
    y = pd.Series(X["a"] * 2 + rng.normal(size=entities * periods) * 0.2)
    with pytest.raises(ValueError, match="defaulted to GroupPurgedTimeSeriesSplit"):
        ModelSelector(Ridge(), n_features_to_select=None).fit(X, y, groups=groups, time=time)
    fitted = ModelSelector(
        Ridge(), n_features_to_select=None, cv=PurgedTimeSeriesSplit(n_splits=3)
    ).fit(X, y, time=time)
    assert fitted.selected_features_


class NoWeightEstimator(BaseEstimator):
    def fit(self, X, y):
        values = np.asarray(X, dtype=np.float64)
        self.coef_ = values.mean(axis=0)
        self.n_features_in_ = values.shape[1]
        return self

    def predict(self, X):
        return np.asarray(X, dtype=np.float64) @ self.coef_

    def score(self, X, y):
        pred = self.predict(X)
        y_arr = np.asarray(y, dtype=np.float64)
        return float(1.0 - np.mean((y_arr - pred) ** 2))


class SpyRidge(Ridge):
    seen_index: list[set[int]] = []

    def fit(self, X, y, sample_weight=None):
        if isinstance(X, pd.DataFrame):
            SpyRidge.seen_index.append(set((int(i) for i in X.index.tolist())))
        else:
            SpyRidge.seen_index.append(set(range(np.asarray(X).shape[0])))
        return super().fit(X, y, sample_weight=sample_weight)


def _regression_data(n=48, p=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = X[:, 0] + 0.9 * X[:, 1] + 0.05 * rng.normal(size=n)
    return (X, y)


def test_ridge_rfe_explicit_k_does_not_mutate_caller_estimator():
    X, y = _regression_data()
    estimator = Ridge()
    selector = ModelSelector(
        estimator, n_features_to_select=2, cv=2, random_state=0, verbose=False
    )
    fitted = selector.fit(X, y)
    assert fitted.selected_indices_.tolist() == [0, 1]
    assert fitted.n_features_to_select_ == 2
    assert fitted.scores_by_k_ is None
    with pytest.raises(Exception):
        check_is_fitted(estimator)
    cloned = clone(selector)
    assert cloned.estimator is not selector.estimator
    assert cloned.get_params()["n_features_to_select"] == 2
    Xt = fitted.transform(X)
    assert Xt.shape == (X.shape[0], 2)
    names = fitted.get_feature_names_out()
    assert list(names) == ["x0", "x1"]
    restored = fitted.inverse_transform(Xt)
    assert restored.shape == X.shape


def test_dataframe_names_and_original_output_order():
    X, y = _regression_data()
    frame = pd.DataFrame(X, columns=list("abcde"))
    selector = ModelSelector(
        Ridge(),
        method="forward",
        n_features_to_select=2,
        cv=2,
        output_order="original",
        random_state=0,
    ).fit(frame, y)
    assert set(selector.selected_features_) == {"a", "b"}
    np.testing.assert_array_equal(
        selector.get_support(indices=True), np.sort(selector.selected_indices_)
    )
    out = selector.transform(frame)
    assert list(out.columns) == ["a", "b"]


def test_sample_weight_honored_or_rejected():
    X, y = _regression_data(n=40, p=3)
    weights = np.ones(40)
    weights[:10] = 0.0
    with_w = ModelSelector(Ridge(), n_features_to_select=1, cv=2, random_state=0).fit(
        X, y, sample_weight=weights
    )
    without = ModelSelector(Ridge(), n_features_to_select=1, cv=2, random_state=0).fit(X, y)
    assert with_w.selected_indices_.shape[0] == 1
    assert without.selected_indices_.shape[0] == 1
    with pytest.raises(TypeError, match="sample_weight"):
        ModelSelector(NoWeightEstimator(), n_features_to_select=1, cv=2, random_state=0).fit(
            X, y, sample_weight=np.ones(40)
        )


def test_nested_spy_outer_validation_cannot_affect_fold_local_subset():
    X, y = _regression_data(n=30, p=4)
    frame = pd.DataFrame(X, columns=list("abcd"))
    SpyRidge.seen_index = []
    cv = KFold(n_splits=3, shuffle=False)
    outer = list(cv.split(frame, y))
    ModelSelector(SpyRidge(), n_features_to_select=2, cv=cv, nested=True, random_state=0).fit(
        frame, y
    )
    full = set(range(30))
    subset_seen = [seen for seen in SpyRidge.seen_index if seen != full]
    assert subset_seen
    outer_trains = [set(train.tolist()) for train, _val in outer]
    outer_vals = [set(val.tolist()) for _train, val in outer]
    for seen in subset_seen:
        matching = [i for i, train in enumerate(outer_trains) if seen <= train]
        assert matching, seen
        for i in matching:
            assert seen.isdisjoint(outer_vals[i])


def test_precomputed_pairs_validated_and_not_reused_inside_nested_subset():
    X, y = _regression_data(n=20, p=3)
    n = 20
    good = [(np.arange(0, 12), np.arange(12, 20)), (np.arange(8, 20), np.arange(0, 8))]
    ModelSelector(Ridge(), n_features_to_select=1, cv=good, nested=True, random_state=0).fit(
        X, y
    )
    with pytest.raises(ValueError, match="overlapping"):
        ModelSelector(
            Ridge(), n_features_to_select=1, cv=[(np.arange(10), np.arange(8, 16))]
        ).fit(X, y)
    with pytest.raises(ValueError, match="boolean"):
        ModelSelector(
            Ridge(),
            n_features_to_select=1,
            cv=[(np.zeros(n, dtype=bool), np.ones(n, dtype=bool))],
        ).fit(X, y)
    with pytest.raises(ValueError, match="outside"):
        ModelSelector(
            Ridge(), n_features_to_select=1, cv=[(np.array([0, 1, 99]), np.array([2, 3]))]
        ).fit(X, y)


def test_forward_adds_conditionally_on_selected_training_columns():
    rng = np.random.default_rng(19)
    a = rng.normal(size=120)
    z = rng.normal(size=120)
    X = np.column_stack([a, a + 0.005 * rng.normal(size=120), z])
    y = 3 * a + 0.8 * z + 0.03 * rng.normal(size=120)
    selected = (
        ModelSelector(Ridge(alpha=0.1), method="forward", n_features_to_select=2)
        .fit(X, y)
        .selected_indices_.tolist()
    )
    expected: list[int] = []
    for _ in range(2):
        choices = [j for j in range(3) if j not in expected]
        scores = {
            j: Ridge(alpha=0.1).fit(X[:, expected + [j]], y).score(X[:, expected + [j]], y)
            for j in choices
        }
        expected.append(max(scores, key=scores.get))
    assert selected == expected


class WeightSpyRidge(Ridge):
    seen: list[np.ndarray | None] = []

    def fit(self, X, y, sample_weight=None):
        WeightSpyRidge.seen.append(
            None
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64).copy()
        )
        return super().fit(X, y, sample_weight=sample_weight)


def test_pipeline_forwards_sample_weight_to_final_estimator():
    X, y = _regression_data(n=40, p=3)
    weights = np.linspace(0.5, 2.0, 40)
    WeightSpyRidge.seen = []
    pipe = make_pipeline(StandardScaler(), WeightSpyRidge())
    ModelSelector(pipe, n_features_to_select=2, random_state=0).fit(X, y, sample_weight=weights)
    forwarded = [w for w in WeightSpyRidge.seen if w is not None]
    assert forwarded
    assert any((np.allclose(w, weights) for w in forwarded))


def test_dataframe_identity_survives_scorers_and_permutation():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(48, 4))
    y = 2 * X[:, 0] + 0.8 * X[:, 1] + rng.normal(size=48) * 0.1
    frame = pd.DataFrame(X, columns=list("abcd"))
    ModelSelector(Ridge(), n_features_to_select=[1, 2], scoring="r2", cv=2).fit(frame, y)
    ModelSelector(Ridge(), n_features_to_select=[1, 2], scoring="neg_mse", cv=2).fit(frame, y)
    ModelSelector(
        Ridge(), n_features_to_select=2, importance="permutation", random_state=0
    ).fit(frame, y)
    from sklearn.compose import ColumnTransformer, make_column_selector

    pipe = make_pipeline(
        ColumnTransformer(
            [("scale", StandardScaler(), make_column_selector(dtype_include=np.number))]
        ),
        Ridge(),
    )
    ModelSelector(pipe, n_features_to_select=[1, 2], scoring="r2", cv=2).fit(frame, y)


class PredictOnly(BaseEstimator):
    def fit(self, X, y):
        self.model_ = Ridge().fit(X, y)
        self.coef_ = self.model_.coef_
        return self

    def predict(self, X):
        return self.model_.predict(X)


def test_permutation_keeps_sift_scoring_names():
    X, y = _regression_data(n=40, p=3)
    fitted = ModelSelector(
        PredictOnly(),
        n_features_to_select=2,
        importance="permutation",
        scoring="neg_mse",
        random_state=0,
    ).fit(X, y)
    assert fitted.n_features_selected_ == 2


def test_permutation_ignores_zero_weight_noise_in_full_and_nested_rankings():
    rng = np.random.default_rng(123)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=["noise", "b", "signal"])
    y = X["signal"].to_numpy() + 0.1 * rng.normal(size=len(X))
    weights = np.ones(len(X))
    weights[:30] = 0
    groups = np.arange(len(X)) % 3
    selector = ModelSelector(
        LinearRegression(), n_features_to_select=1, importance="permutation", nested=True
    )
    original = clone(selector).fit(X, y, sample_weight=weights, groups=groups)
    X.loc[weights == 0, "noise"] = 10_000
    changed = selector.fit(X, y, sample_weight=weights, groups=groups)

    assert changed.selected_features_ == original.selected_features_ == ["signal"]
    np.testing.assert_allclose(changed.nested_scores_, original.nested_scores_)


def test_permutation_pipeline_matches_dropping_zero_weight_rows_before_fit():
    X = np.random.default_rng(0).normal(size=(100, 2))
    y = 2 * X[:, 0] + X[:, 1]
    weights = np.linspace(0.5, 2.0, len(X))
    weights[::5] = 0
    keep = weights > 0
    X[~keep, 0] = 10_000  # Would distort the scaler even with weighted Ridge.
    selector = ModelSelector(
        make_pipeline(StandardScaler(), Ridge()),
        n_features_to_select=1,
        importance="permutation",
    )
    dropped = clone(selector).fit(X[keep], y[keep], sample_weight=weights[keep])
    weighted = selector.fit(X, y, sample_weight=weights)

    assert weighted.selected_features_ == dropped.selected_features_ == ["x0"]


def test_nested_precomputed_count_search_requires_reusable_splitter():
    X, y = _regression_data(n=20, p=3)
    pairs = [(np.arange(0, 12), np.arange(12, 20)), (np.arange(8, 20), np.arange(0, 8))]
    with pytest.raises(ValueError, match="reusable splitter"):
        ModelSelector(Ridge(), n_features_to_select=[1, 2], cv=pairs, nested=True).fit(X, y)
    ModelSelector(Ridge(), n_features_to_select=1, cv=pairs, nested=True, random_state=0).fit(
        X, y
    )


def test_nested_empty_stability_uses_weighted_dummy_baseline():
    from sklearn.dummy import DummyClassifier, DummyRegressor

    rng = np.random.default_rng(51)
    X = rng.normal(size=(90, 4))
    noise = rng.normal(size=90)
    weights = np.linspace(0.4, 1.8, 90)
    cv = KFold(n_splits=3, shuffle=False)
    fitted = ModelSelector(
        Ridge(),
        method="stability",
        threshold=1.0,
        n_resamples=4,
        nested=True,
        cv=cv,
        random_state=0,
    ).fit(X, noise, sample_weight=weights)
    assert fitted.n_features_selected_ == 0
    assert fitted.nested_scores_ is not None
    notes = fitted.nested_fold_diagnostics_
    assert notes is not None
    assert fitted.result_view().diagnostics["nested_fold_diagnostics"] == notes
    expected = []
    for fold, (train, val) in enumerate(cv.split(X, noise)):
        assert notes[fold]["empty_selection"] is True
        assert notes[fold]["baseline"] == "DummyRegressor"
        dummy = DummyRegressor(strategy="mean")
        dummy.fit(np.zeros((train.size, 0)), noise[train], sample_weight=weights[train])
        expected.append(
            dummy.score(np.zeros((val.size, 0)), noise[val], sample_weight=weights[val])
        )
    np.testing.assert_allclose(fitted.nested_scores_, expected)
    y_cls = (noise > np.median(noise)).astype(int)
    classif = ModelSelector(
        LogisticRegression(max_iter=200),
        method="stability",
        threshold=1.0,
        n_resamples=8,
        nested=True,
        cv=cv,
        random_state=0,
    ).fit(X, y_cls, sample_weight=weights)
    assert classif.n_features_selected_ == 0
    cls_expected = []
    for fold, (train, val) in enumerate(cv.split(X, y_cls)):
        assert classif.nested_fold_diagnostics_[fold]["baseline"] == "DummyClassifier"
        dummy = DummyClassifier(strategy="prior")
        dummy.fit(np.zeros((train.size, 0)), y_cls[train], sample_weight=weights[train])
        cls_expected.append(
            dummy.score(np.zeros((val.size, 0)), y_cls[val], sample_weight=weights[val])
        )
    np.testing.assert_allclose(classif.nested_scores_, cls_expected)


def _reordered_ridge_frame():
    rng = np.random.default_rng(17)
    frame = pd.DataFrame(rng.normal(size=(120, 2)), columns=["signal", "noise"])
    y = 10.0 * frame["signal"]
    transformer = FunctionTransformer(
        lambda x: x.iloc[:, ::-1], feature_names_out=lambda self, names: names[::-1]
    )
    pipe = Pipeline([("reverse", transformer), ("ridge", Ridge(alpha=1e-06))])
    return (frame, y, pipe)


def test_model_selector_rejects_same_width_reordered_pipeline_coefficients():
    frame, y, pipe = _reordered_ridge_frame()
    with pytest.raises(ValueError, match="importance='permutation'"):
        ModelSelector(pipe, n_features_to_select=1, importance="auto").fit(frame, y)
    selected = (
        ModelSelector(pipe, n_features_to_select=1, importance="permutation", random_state=0)
        .fit(frame, y)
        .selected_features_
    )
    assert selected == ["signal"]


def test_model_selector_standardscaler_pipeline_keeps_auto_importance():
    frame, y, _ = _reordered_ridge_frame()
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=1e-06))
    selected = (
        ModelSelector(pipe, n_features_to_select=1, importance="auto")
        .fit(frame, y)
        .selected_features_
    )
    assert selected == ["signal"]


def test_model_selector_alignment_guard_covers_search_cv_and_pca():
    frame, y, pipe = _reordered_ridge_frame()
    wrapped = GridSearchCV(pipe, {"ridge__alpha": [1e-06, 1e-05]}, cv=2)
    with pytest.raises(ValueError, match="importance='permutation'"):
        ModelSelector(wrapped, n_features_to_select=1, importance="auto").fit(frame, y)
    mixed = make_pipeline(PCA(n_components=2), Ridge(alpha=1e-06))
    with pytest.raises(ValueError, match="callable"):
        ModelSelector(mixed, n_features_to_select=1, importance="auto").fit(frame, y)

"""Boruta shadow comparisons, multiplicity corrections and held-out importance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import NotFittedError

import sift.boruta as boruta_mod
from sift.boruta import (
    BorutaLoopResult,
    BorutaSelector,
    select_boruta,
    select_boruta_shap,
)
from sift.boruta_helpers import _group_time_holdout_split, _weighted_mean_abs


def test_selects_informative_feature():
    """Boruta should select the most informative feature."""
    rng = np.random.default_rng(42)
    n, p = (500, 8)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = 5.0 * X["f0"] + rng.normal(size=n) * 0.3
    selected = select_boruta(
        X, y, task="regression", max_iter=30, alpha=0.1, verbose=False, random_state=42
    )
    assert "f0" in selected


def test_numpy_input_rejects_dataframe_only_options():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4))
    y = X[:, 0] + rng.normal(size=40) * 0.1
    selected = select_boruta(X, y, cat_features=[], max_iter=1, verbose=False)
    assert isinstance(selected, list)
    with pytest.raises(ValueError, match="group_col requires X"):
        select_boruta(X, y, group_col="group", max_iter=1, verbose=False)
    with pytest.raises(ValueError, match="time_col requires X"):
        select_boruta(X, y, time_col="time", max_iter=1, verbose=False)
    with pytest.raises(ValueError, match="cat_features requires X"):
        select_boruta(X, y, cat_features=["cat"], max_iter=1, verbose=False)


def test_classification():
    """Should work for classification."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 6)), columns=[f"f{i}" for i in range(6)])
    y = (X["f0"] + X["f1"] > 0).astype(int)
    selected = select_boruta(X, y, task="classification", max_iter=15, verbose=False)
    assert isinstance(selected, list)


def test_weight_scaling_invariance():
    """Weights scaled by constant should give same results."""
    rng = np.random.default_rng(123)
    n, p = (150, 5)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = 2.0 * X["f0"] + rng.normal(size=n) * 0.3
    w = rng.uniform(0.5, 2.0, size=n)
    sel1 = select_boruta(X, y, sample_weight=w, max_iter=10, verbose=False, random_state=0)
    sel2 = select_boruta(X, y, sample_weight=w * 10, max_iter=10, verbose=False, random_state=0)
    assert sel1 == sel2


def test_transform_reapplies_fitted_categorical_encoder(monkeypatch):
    X = pd.DataFrame(
        {
            "cat": pd.Series(["a", "b", "a", "b", "a", "b"], dtype="category"),
            "num": [0.0, 1.0, 0.2, 1.2, 0.1, 1.1],
        }
    )
    y = np.array([0, 1, 0, 1, 0, 1])

    def fake_run(self, fit_data):
        return BorutaLoopResult(
            status=np.array([1, -1]),
            hits=np.array([1, 0]),
            n_trials=1,
            shadow_thresholds=np.array([0.0]),
            mean_importance=np.array([1.0, 0.0]),
        )

    monkeypatch.setattr(BorutaSelector, "_run_boruta_iterations", fake_run)
    selector = BorutaSelector(
        task="classification",
        cat_encoding="loo_logit",
        allow_full_data_target_encoding=True,
        max_iter=1,
        verbose=False,
    ).fit(X, y)
    transformed = selector.transform(X)
    assert transformed.columns.tolist() == ["cat"]
    assert pd.api.types.is_numeric_dtype(transformed["cat"])
    with pytest.raises(ValueError, match="requires a DataFrame"):
        selector.transform(X.to_numpy())


def test_supervised_categorical_encoding_requires_explicit_opt_in():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "cat": pd.Series(rng.choice(list("abcdef"), size=60), dtype="category"),
            "num": rng.normal(size=60),
        }
    )
    y = (X["num"] > 0).astype(int).to_numpy()
    with pytest.raises(ValueError, match="Non-numeric"):
        BorutaSelector(task="classification", max_iter=1, verbose=False).fit(X, y)
    with pytest.raises(ValueError, match="allow_full_data_target_encoding"):
        select_boruta(
            X, y, task="classification", cat_encoding="loo_logit", max_iter=1, verbose=False
        )
    with pytest.raises(ValueError, match="Non-numeric"):
        select_boruta(
            X, y, task="classification", cat_encoding="none", max_iter=1, verbose=False
        )
    out = select_boruta(
        X,
        y,
        task="classification",
        cat_encoding="loo_logit",
        allow_full_data_target_encoding=True,
        max_iter=2,
        verbose=False,
    )
    assert isinstance(out, list)


def test_failed_refit_clears_previous_fit_state(monkeypatch):
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(40, 3)), columns=list("abc"))
    y = X["a"].to_numpy()
    selector = BorutaSelector(max_iter=2, verbose=False).fit(X, y)
    assert selector.selected_features_ is not None

    def fail_run(self, fit_data):
        raise RuntimeError("boom")

    monkeypatch.setattr(BorutaSelector, "_run_boruta_iterations", fail_run)
    with pytest.raises(RuntimeError, match="boom"):
        selector.fit(X, y)
    for attr in (
        "categorical_encoder_",
        "categorical_features_",
        "_categorical_encoding_applied_",
        "selected_features_",
        "status_",
        "feature_names_in_",
    ):
        assert not hasattr(selector, attr)
    with pytest.raises(NotFittedError):
        selector.transform(X)


def test_max_features_cap_ties_keep_lowest_feature_index():
    selector = BorutaSelector(max_features=2, verbose=False)
    status = np.array([1, 1, 1, -1], dtype=np.int8)
    mean_importance = np.array([0.5, 0.5, 0.5, 0.0], dtype=np.float64)
    resolved = selector._resolve_boruta_final_status(
        status, mean_importance, np.array([0.0], dtype=np.float64)
    )
    np.testing.assert_array_equal(resolved, np.array([1, 1, -1, -1], dtype=np.int8))


def test_native_importance_data_test_raises():
    """Native importances cannot honestly score held-out data."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 5)), columns=list("abcde"))
    y = X["a"] + rng.normal(size=200) * 0.1
    selector = BorutaSelector(
        importance="native", importance_data="test", test_size=0.3, max_iter=5, verbose=False
    )
    with pytest.raises(
        ValueError, match="importance_data='test'.*importance='native'.*importance='shap'"
    ):
        selector.fit(X, y)


def test_binomial_rejection_can_reject_zero_hit_features(monkeypatch):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 4)), columns=list("abcd"))
    y = rng.normal(size=120)

    def zero_importance(self, est, X, y, w_score, **kwargs):
        del kwargs
        return np.zeros(X.shape[1] * 2, dtype=np.float64)

    monkeypatch.setattr(BorutaSelector, "_compute_importance", zero_importance)
    selector = BorutaSelector(
        max_iter=8, alpha=0.5, resolve_tentative=False, early_stop_rounds=20, verbose=False
    )
    selector.fit(X, y)
    assert np.all(selector.status_ == -1)


def test_early_stopping_waits_until_binomial_decision_horizon(monkeypatch):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 10)), columns=[f"f{i}" for i in range(10)])
    y = rng.normal(size=120)

    def strong_signal_importance(self, est, X, y, w_score, **kwargs):
        del kwargs
        n_active = X.shape[1]
        real = np.zeros(n_active, dtype=np.float64)
        real[: min(2, n_active)] = 2.0
        shadow = np.ones(n_active, dtype=np.float64)
        return np.concatenate([real, shadow])

    monkeypatch.setattr(BorutaSelector, "_compute_importance", strong_signal_importance)
    selector = BorutaSelector(max_iter=20, resolve_tentative=False, verbose=False)
    selector.fit(X, y)
    assert selector.n_iter_ >= 8
    assert selector.selected_features_ == ["f0", "f1"]


def test_grouped_target_cv_is_train_only_and_reports_context(monkeypatch):
    X = pd.DataFrame({"category": np.tile(["a", "b"], 30), "signal": np.linspace(0.0, 1.0, 60)})
    y = X["signal"].to_numpy()
    groups = np.repeat(np.arange(6), 10)

    def fixed_importance(self, est, X, y, w_score, **kwargs):
        del est, y, w_score, kwargs
        return np.ones(X.shape[1] * 2, dtype=float)

    monkeypatch.setattr(BorutaSelector, "_compute_importance", fixed_importance)
    selector = BorutaSelector(
        cat_features=["category"],
        cat_encoding="target_cv",
        target_cv_n_splits=3,
        target_cv_smoothing=1.0,
        max_iter=1,
        early_stop_rounds=1,
        verbose=False,
    ).fit(X, y, groups=groups)
    assert selector.categorical_encoding_metadata_ == {"kind": "group", "n_splits": 3}


def test_weighted_mean_abs_handles_modern_shap_ndarray_shape():
    values = np.array(
        [[[1.0, -3.0], [2.0, -4.0], [5.0, -7.0]], [[2.0, -4.0], [4.0, -6.0], [6.0, -8.0]]]
    )
    weights = np.array([1.0, 3.0])
    out = _weighted_mean_abs(values, weights, n_features=3)
    expected_per_row = np.array([[2.0, 3.0, 6.0], [3.0, 5.0, 7.0]])
    expected = (expected_per_row * weights[:, None]).sum(axis=0) / weights.sum()
    np.testing.assert_allclose(out, expected)


def test_weighted_mean_abs_handles_catboost_native_shape():
    values = np.array(
        [[[1.0, 2.0, 5.0], [-3.0, -4.0, -7.0]], [[2.0, 4.0, 6.0], [-4.0, -6.0, -8.0]]]
    )
    weights = np.array([1.0, 3.0])
    out = _weighted_mean_abs(values, weights, n_features=3, feature_axis=2)
    expected_per_row = np.array([[2.0, 3.0, 6.0], [3.0, 5.0, 7.0]])
    expected = (expected_per_row * weights[:, None]).sum(axis=0) / weights.sum()
    np.testing.assert_allclose(out, expected)


@pytest.mark.catboost
def test_shap_backend():
    """select_boruta_shap should use SHAP importance."""
    pytest.importorskip("catboost")
    rng = np.random.default_rng(42)
    n, p = (200, 6)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = X["f0"] + rng.normal(size=n) * 0.3
    selected = select_boruta_shap(X, y, max_iter=10, verbose=False)
    assert isinstance(selected, list)


@pytest.mark.parametrize(
    "kwargs,pattern",
    [
        pytest.param(
            {"task": "bogus"},
            "task must be one of .*'regression'.*'classification'",
            id="kwargs0-task must be one of .*'regression'.*'classification'",
        ),
        pytest.param(
            {"importance_data": "bogus"},
            "importance_data must be one of .*'train'.*'test'",
            id="kwargs2-importance_data must be one of .*'train'.*'test'",
        ),
        pytest.param(
            {"shadow_method": "bogus"},
            "shadow_method must be one of .*'auto'.*'global'.*'within_group'.*'block'.*'circular_shift'",
            id="kwargs3-shadow_method must be one of .*'auto'.*'global'.*'within_group'.*'block'.*'circular_shift'",
        ),
        pytest.param(
            {"shadow_mode": "bogus"},
            "shadow_mode must be one of .*'columns'.*'rows'",
            id="kwargs4-shadow_mode must be one of .*'columns'.*'rows'",
        ),
        pytest.param(
            {"block_size": "bogus"},
            "block_size must be a positive integer or 'auto'",
            id="kwargs5-block_size must be a positive integer or 'auto'",
        ),
        pytest.param(
            {"block_size": 0},
            "block_size must be a positive integer or 'auto'",
            id="kwargs6-block_size must be a positive integer or 'auto'",
        ),
    ],
)
def test_invalid_options_raise_clear_value_error(kwargs, pattern):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 4)), columns=list("abcd"))
    y = X["a"] + rng.normal(size=40) * 0.1
    selector = BorutaSelector(max_iter=1, verbose=False, **kwargs)
    with pytest.raises(ValueError, match=pattern):
        selector.fit(X, y)


def test_group_time_holdout_keeps_nan_group_rows():
    groups = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, np.nan, np.nan, np.nan])
    time = np.arange(len(groups))
    train_idx, test_idx = _group_time_holdout_split(groups, time, test_size=0.34)
    # Group three has a missing label and must keep the same time ordering.
    np.testing.assert_array_equal(np.sort(train_idx), [0, 3, 6])
    np.testing.assert_array_equal(np.sort(test_idx), [1, 2, 4, 5, 7, 8])


@pytest.mark.categorical
def test_cat_encoding_runs():
    """Categorical columns should be encodable for Boruta."""
    pytest.importorskip("category_encoders")
    rng = np.random.default_rng(0)
    n = 200
    X = pd.DataFrame(
        {
            "num": rng.normal(size=n),
            "cat": pd.Series(rng.choice(["a", "b", "c"], size=n), dtype="category"),
        }
    )
    y = X["num"] + rng.normal(size=n) * 0.1
    selected = select_boruta(
        X,
        y,
        cat_encoding="loo",
        allow_full_data_target_encoding=True,
        max_iter=10,
        verbose=False,
    )
    assert isinstance(selected, list)


def test_shadow_mode_rows_runs():
    """shadow_mode='rows' should run without error."""
    rng = np.random.default_rng(0)
    n, p = (200, 6)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = X["f0"] + rng.normal(size=n) * 0.2
    groups = np.repeat(np.arange(10), 20)
    time = np.tile(np.arange(20), 10)
    selected = select_boruta(
        X,
        y,
        groups=groups,
        time=time,
        shadow_method="circular_shift",
        shadow_mode="rows",
        max_iter=10,
        verbose=False,
    )
    assert isinstance(selected, list)


@pytest.mark.catboost
def test_boruta_holdout_cannot_make_a_constant_training_feature_predictive():
    catboost = pytest.importorskip("catboost")
    rng = np.random.default_rng(98)
    X = rng.normal(size=(400, 4))
    X[:300, 0] = 1.0
    X[:300:2, 0] = np.nan
    X[300:, 0] = 2.0
    y = np.zeros(400)
    y[:300:2] = 1.0  # Only the missingness pattern predicts the training target.
    y[300:] = rng.normal(size=100)
    selector = BorutaSelector(
        estimator=catboost.CatBoostRegressor(
            iterations=20, depth=3, thread_count=1, allow_writing_files=False, verbose=False
        ),
        importance="shap",
        importance_data="test",
        test_size=0.25,
        max_iter=10,
        random_state=0,
    ).fit(X, y, time=np.arange(400))

    assert selector.status_[0] == -1
    assert selector.hits_[0] == 0
    assert selector.mean_importance_[0] == 0.0


@pytest.mark.catboost
@pytest.mark.parametrize("mode, fill", [("test", 2.0), ("train", 3.8)])
def test_boruta_imputation_matches_explicit_fill(mode, fill):
    pytest.importorskip("catboost")
    # Positive-weight means: 2 over the training split, 3.8 over the full column.
    X = np.array([np.nan, 1.0, 3.0, 11.0, 1.0, 3.0, np.inf, 11.0])[:, None]
    weights = np.ones(8)
    weights[3] = 0.0
    time = np.arange(8)

    def fit(values):
        return BorutaSelector(
            importance="shap", importance_data=mode, test_size=0.25, max_iter=1, n_estimators=10
        ).fit(values, time, sample_weight=weights, time=time)

    actual = fit(X)
    expected = fit(np.where(np.isfinite(X), X, fill))
    np.testing.assert_allclose(actual.mean_importance_, expected.mean_importance_)
    np.testing.assert_allclose(actual.shadow_thresholds_, expected.shadow_thresholds_)


@pytest.mark.parametrize(
    "options, metadata",
    [
        ({}, ()),
        ({"shadow_mode": "rows"}, ()),
        ({}, ("groups",)),
        ({}, ("time",)),
        ({"shadow_method": "block"}, ("groups", "time")),
        ({"task": "classification"}, ()),
        pytest.param(
            {"importance": "shap", "importance_data": "test"},
            ("groups", "time"),
            marks=pytest.mark.catboost,
        ),
    ],
)
def test_zero_weight_rows_match_dropping_them(options, metadata):
    if options.get("importance") == "shap":
        pytest.importorskip("catboost")
    rng = np.random.default_rng(0)
    n = 120
    X = rng.normal(size=(n, 5))
    y = X[:, 0] + rng.normal(size=n)
    weights = rng.uniform(0.5, 2.0, size=n)
    rows = {"groups": rng.integers(0, 4, size=n), "time": rng.permutation(n)}
    rows = {name: rows[name] for name in metadata}
    if options.get("task") == "classification":
        y = (y > 0).astype(int)
    X[rng.random(X.shape) < 0.1] = np.nan

    dropped = rng.random(n) < 0.4
    weights[dropped] = 0.0
    X[dropped] = 50.0
    y[dropped] = 2  # For classification, a class no positive-weight row has.
    keep = ~dropped

    def fit(mask):
        return BorutaSelector(n_estimators=10, max_iter=5, **options).fit(
            X[mask],
            y[mask],
            sample_weight=weights[mask],
            **{name: values[mask] for name, values in rows.items()},
        )

    actual, expected = fit(np.ones(n, dtype=bool)), fit(keep)
    np.testing.assert_array_equal(actual.status_, expected.status_)
    np.testing.assert_array_equal(actual.mean_importance_, expected.mean_importance_)
    np.testing.assert_array_equal(actual.shadow_thresholds_, expected.shadow_thresholds_)


def test_boruta_importance_data_test_builds_shadows_after_split(monkeypatch):
    n = 40
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 3))
    y = rng.normal(size=n)
    w = np.ones(n, dtype=np.float64)
    seen_rows = []

    class RecordingEstimator:
        def fit(self, X_fit, y_fit, sample_weight=None):
            self.feature_importances_ = np.ones(X_fit.shape[1], dtype=np.float64)
            return self

    def record_permute_matrix(X_part, **kwargs):
        seen_rows.append(X_part.shape[0])
        return np.zeros_like(X_part)

    monkeypatch.setattr(boruta_mod, "permute_matrix", record_permute_matrix)
    sel = boruta_mod.BorutaSelector(
        task="regression",
        importance="native",
        importance_data="test",
        test_size=0.25,
        max_iter=1,
        verbose=False,
    )
    imp = sel._compute_importance(
        RecordingEstimator(),
        X,
        y,
        w_score=w,
        w_fit=w,
        groups=None,
        time=None,
        seed=0,
        shadow_method="global",
        shadow_mode="columns",
        block_size="auto",
    )
    assert sorted(seen_rows) == [10, 30]
    assert n not in seen_rows
    assert imp.shape[0] == X.shape[1] * 2


def test_boruta_importance_data_test_rejects_single_group_holdout():
    n = 30
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 4))
    y = rng.normal(size=n)
    groups = np.zeros(n, dtype=int)
    sel = boruta_mod.BorutaSelector(
        task="regression",
        importance="native",
        importance_data="test",
        test_size=0.3,
        max_iter=1,
        verbose=False,
    )
    est = RandomForestRegressor(n_estimators=5, max_depth=2, random_state=0)
    w = np.ones(n, dtype=np.float64)
    with pytest.raises(ValueError, match="requires at least 2 groups"):
        sel._compute_importance(
            est,
            X,
            y,
            w_score=w,
            w_fit=w,
            groups=groups,
            time=None,
            seed=0,
            shadow_method="within_group",
            shadow_mode="columns",
            block_size="auto",
        )


def _frame(n=40, seed=3):
    rng = np.random.default_rng(seed)
    city = np.array(["NY", "LA", "CHI", "NY"] * (n // 4 + 1), dtype=object)[:n]
    X = pd.DataFrame({"city": city, "x0": rng.normal(size=n)})
    y = X["city"].eq("NY").astype(float) * 1.8 + 0.4 * X["x0"] + 0.1 * rng.normal(size=n)
    return (X, y)


def test_boruta_train_ok_test_importance_rejected():
    from sift import select_boruta

    X, y = _frame(n=50)
    selected = select_boruta(
        X,
        y,
        task="regression",
        cat_encoding="frequency",
        max_iter=3,
        random_state=0,
        verbose=False,
    )
    assert set(selected) <= set(X.columns)
    with pytest.raises(ValueError, match="importance_data='test'") as exc:
        select_boruta(
            X,
            y,
            task="regression",
            cat_encoding="ordinal",
            importance_data="test",
            importance="shap",
            max_iter=2,
            random_state=0,
            verbose=False,
        )
    assert "supervised" not in str(exc.value).lower()


def _regression_frame(seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(80, 5)), columns=[f"f{i}" for i in range(5)])
    y = pd.Series(2.0 * X["f0"] - X["f1"] + rng.normal(scale=0.2, size=len(X)))
    return (X, y)


def _boruta_kwargs() -> dict:
    return {
        "estimator": RandomForestRegressor(
            n_estimators=12, max_depth=3, n_jobs=1, random_state=7
        ),
        "n_estimators": 12,
        "max_iter": 3,
        "early_stop_rounds": 10,
        "random_state": 7,
        "verbose": False,
    }


def test_boruta_wrapper_forwards_callback_and_callback_errors_propagate():
    X, y = _regression_frame(3)
    events = []
    result = select_boruta(
        X,
        y,
        **_boruta_kwargs(),
        callback=lambda step, total, info: events.append((step, total, info)),
    )
    assert isinstance(result, list)
    assert [step for step, _, _ in events] == [1, 2, 3]
    selector = BorutaSelector(
        **_boruta_kwargs(),
        callback=lambda *_args: (_ for _ in ()).throw(RuntimeError("stop boruta")),
    )
    with pytest.raises(RuntimeError, match="stop boruta"):
        selector.fit(X, y)
    assert not hasattr(selector, "status_")

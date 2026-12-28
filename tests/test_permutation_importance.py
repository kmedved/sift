"""Permutation losses, weighting, row restrictions and reproducibility."""

from __future__ import annotations

import inspect
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    log_loss,
    make_scorer,
    mean_squared_error,
    r2_score,
)

import sift
from sift import permutation_importance
from sift._permute import permute_matrix
from sift.importance import ImportanceResult
from sift.scoring import get_scoring


def test_permutation_importance_requires_time_for_block():
    rng = np.random.default_rng(1)
    n = 40
    X = pd.DataFrame(rng.normal(size=(n, 2)), columns=["f0", "f1"])
    y = X["f0"] + rng.normal(size=n) * 0.1
    groups = np.repeat(np.arange(4), 10)
    model = LinearRegression().fit(X, y)
    try:
        permutation_importance(
            model,
            X,
            y.values,
            groups=groups,
            permute_method="block",
            n_repeats=2,
            n_jobs=1,
            random_state=0,
        )
    except ValueError as exc:
        assert "requires time" in str(exc)
    else:
        raise AssertionError("Expected ValueError when time is missing for block permutation.")


def test_permutation_importance_processes_match_threads_for_dataframe_and_array():
    rng = np.random.default_rng(14)
    n = 70
    X_df = pd.DataFrame(rng.normal(size=(n, 4)), columns=["f0", "f1", "f2", "f3"])
    y = 2.0 * X_df["f0"].to_numpy() - X_df["f1"].to_numpy()
    model = LinearRegression().fit(X_df, y)
    df_threads = permutation_importance(
        model, X_df, y, n_repeats=2, n_jobs=2, parallel_backend="threads", random_state=0
    )
    df_processes = permutation_importance(
        model, X_df, y, n_repeats=2, n_jobs=2, parallel_backend="processes", random_state=0
    )
    pd.testing.assert_frame_equal(
        df_threads.sort_values("feature").reset_index(drop=True),
        df_processes.sort_values("feature").reset_index(drop=True),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
    X_arr = X_df.to_numpy()
    array_model = LinearRegression().fit(X_arr, y)
    array_threads = permutation_importance(
        array_model, X_arr, y, n_repeats=2, n_jobs=2, parallel_backend="threads", random_state=0
    )
    array_processes = permutation_importance(
        array_model,
        X_arr,
        y,
        n_repeats=2,
        n_jobs=2,
        parallel_backend="processes",
        random_state=0,
    )
    pd.testing.assert_frame_equal(
        array_threads.sort_values("feature").reset_index(drop=True),
        array_processes.sort_values("feature").reset_index(drop=True),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_permutation_importance_neg_logloss_multiclass_ranks_signal():
    rng = np.random.default_rng(12)
    n_per_class = 60
    y = np.repeat([0, 1, 2], n_per_class)
    f0 = np.concatenate(
        [
            rng.normal(-2.0, 0.5, size=n_per_class),
            rng.normal(0.0, 0.5, size=n_per_class),
            rng.normal(2.0, 0.5, size=n_per_class),
        ]
    )
    order = rng.permutation(len(y))
    X = pd.DataFrame(
        {"f0": f0[order], "f1": rng.normal(size=len(y)), "f2": rng.normal(size=len(y))}
    )
    y = y[order]
    model = LogisticRegression(max_iter=1000).fit(X, y)
    result = permutation_importance(
        model, X, y, scoring="neg_logloss", n_repeats=5, n_jobs=1, random_state=0
    )
    assert result.iloc[0]["feature"] == "f0"
    assert result.loc[result["feature"] == "f0", "importance_mean"].iloc[0] > 0
    assert result["baseline_score"].iloc[0] < 0.0


def test_permutation_importance_accepts_sklearn_scorer_with_weights():
    rng = np.random.default_rng(151)
    n = 120
    X = pd.DataFrame({"signal": rng.normal(size=n), "noise": rng.normal(size=n)})
    y = 3.0 * X["signal"].to_numpy() + rng.normal(scale=0.05, size=n)
    weights = np.linspace(0.5, 2.0, n)
    model = LinearRegression().fit(X, y, sample_weight=weights)
    result = permutation_importance(
        model,
        X,
        y,
        sample_weight=weights,
        scoring=make_scorer(mean_squared_error, greater_is_better=False),
        n_repeats=5,
        n_jobs=1,
        random_state=0,
    )
    assert result.iloc[0]["feature"] == "signal"
    assert result.iloc[0]["importance_mean"] > 0.0


def test_permutation_importance_raw_loss_accepts_explicit_direction():

    def weighted_mse(y_true, y_pred, sample_weight):
        return float(np.average((y_true - y_pred) ** 2, weights=sample_weight))

    rng = np.random.default_rng(152)
    X = pd.DataFrame({"signal": rng.normal(size=100), "noise": rng.normal(size=100)})
    y = 2.0 * X["signal"].to_numpy()
    model = LinearRegression().fit(X, y)
    result = permutation_importance(
        model,
        X,
        y,
        scoring=weighted_mse,
        higher_is_better=False,
        n_repeats=4,
        n_jobs=1,
        random_state=0,
    )
    assert result.iloc[0]["feature"] == "signal"
    assert result.iloc[0]["importance_mean"] > 0.0


def test_permutation_importance_rejects_direction_override_for_signed_scorers():
    X = np.arange(20.0).reshape(10, 2)
    y = X[:, 0]
    model = LinearRegression().fit(X, y)
    with pytest.raises(ValueError, match="only supported for legacy"):
        permutation_importance(
            model,
            X,
            y,
            scoring="neg_mse",
            higher_is_better=False,
            n_repeats=2,
            n_jobs=1,
            random_state=0,
        )


def test_permutation_importance_logloss_requires_predict_proba():

    class PredictOnlyClassifier:
        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    X = pd.DataFrame({"f0": [0.0, 1.0, 2.0, 3.0], "f1": [1.0, 1.0, 0.0, 0.0]})
    y = np.array([0, 0, 1, 1])
    model = PredictOnlyClassifier()
    try:
        permutation_importance(
            model, X, y, scoring="neg_logloss", n_repeats=2, n_jobs=1, random_state=0
        )
    except ValueError as exc:
        assert "predict_proba" in str(exc)
    else:
        raise AssertionError("Expected ValueError for neg_logloss without predict_proba.")


def test_permutation_importance_rejects_nonpositive_repeats():
    rng = np.random.default_rng(8)
    X = pd.DataFrame(rng.normal(size=(20, 2)), columns=["f0", "f1"])
    y = X["f0"].to_numpy()
    model = LinearRegression().fit(X, y)
    for n_repeats in [0, -1]:
        try:
            permutation_importance(model, X, y, n_repeats=n_repeats, n_jobs=1)
        except ValueError as exc:
            assert "n_repeats" in str(exc)
        else:
            raise AssertionError("Expected ValueError for invalid n_repeats.")


class _ConstantReprLabel:
    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return "constant-label-repr"


def _regression_problem(*, dataframe: bool = True):
    rng = np.random.default_rng(20260831)
    values = rng.normal(size=(80, 3))
    y = 2.5 * values[:, 0] - 0.75 * values[:, 1]
    if dataframe:
        return (pd.DataFrame(values, columns=["signal", "weak", "noise"]), y)
    return (values, y)


def test_importance_result_reproduces_legacy_table_and_repeat_aggregates():
    X, y = _regression_problem()
    model = LinearRegression().fit(X, y)
    options = dict(n_repeats=5, n_jobs=1, random_state=23)
    legacy = permutation_importance(model, X, y, **options)
    result = permutation_importance(model, X, y, return_result=True, **options)
    assert type(result) is ImportanceResult
    pd.testing.assert_frame_equal(result.ranking_, legacy, check_exact=True)
    assert result.importances_.shape == (X.shape[1], options["n_repeats"])
    assert result.feature_names == list(X.columns)
    assert set(result.ranking_indices) == set(range(X.shape[1]))
    np.testing.assert_allclose(
        result.ranking_["importance_mean"],
        result.importances_.mean(axis=1)[result.ranking_indices],
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        result.ranking_["importance_std"],
        result.importances_.std(axis=1)[result.ranking_indices],
        rtol=0.0,
        atol=0.0,
    )


def test_importance_result_accessors_are_defensive_and_pickle_stable():
    X, y = _regression_problem()
    model = LinearRegression().fit(X, y)
    result = permutation_importance(
        model, X, y, n_repeats=3, n_jobs=1, random_state=7, return_result=True
    )
    ranking = result.ranking_
    ranking.iloc[0, 1] = -999.0
    importances = result.importances_
    importances[0, 0] = -999.0
    names = result.feature_names
    names[0] = "changed"
    indices = result.ranking_indices
    indices[0] = 999
    metadata = result.selector_metadata
    metadata["selector"] = "changed"
    diagnostics = result.diagnostics_
    diagnostics["std_ddof"] = 99
    assert result.ranking_.iloc[0, 1] != -999.0
    assert result.importances_[0, 0] != -999.0
    assert result.feature_names[0] == "signal"
    assert 999 not in result.ranking_indices
    assert result.selector_metadata["selector"] == "permutation_importance"
    assert result.diagnostics_["std_ddof"] == 0
    restored = pickle.loads(pickle.dumps(result))
    assert type(restored) is ImportanceResult
    pd.testing.assert_frame_equal(restored.ranking_, result.ranking_, check_exact=True)
    np.testing.assert_array_equal(restored.importances_, result.importances_)
    assert restored.selector_metadata == result.selector_metadata


def test_duplicate_dataframe_labels_remain_distinct_by_position():

    class _PositionalPredictor:
        def predict(self, X):
            assert isinstance(X, pd.DataFrame)
            return 3.0 * X.iloc[:, 1].to_numpy()

    rng = np.random.default_rng(91)
    values = rng.normal(size=(70, 3))
    X = pd.DataFrame(values, columns=["dup", "dup", "noise"])
    y = 3.0 * values[:, 1]
    model = _PositionalPredictor()
    result = permutation_importance(
        model, X, y, n_repeats=4, n_jobs=1, random_state=2, return_result=True
    )
    view = result.result_view()
    assert result.feature_names == ["dup", "dup", "noise"]
    assert sorted(result.ranking_indices) == [0, 1, 2]
    assert view.table["selected_index"].tolist() == [0, 1, 2]
    assert view.table["feature"].tolist() == ["dup", "dup", "noise"]
    assert view.indices == result.ranking_indices


def test_positional_result_can_receive_display_names_without_losing_positions():
    X, y = _regression_problem(dataframe=False)
    model = LinearRegression().fit(X, y)
    result = permutation_importance(
        model, X, y, n_repeats=3, n_jobs=1, random_state=3, return_result=True
    )
    assert result.feature_names == [0, 1, 2]
    view = result.result_view(input_features=["a", "b", "c"])
    assert view.metadata["input_kind"] == "positional"
    assert view.raw_features == ["a", "b", "c"]
    assert view.features == [["a", "b", "c"][index] for index in result.ranking_indices]
    with pytest.raises(ValueError, match="length must match"):
        result.result_view(input_features=["a", "b"])


def test_rich_threads_and_processes_match():
    X, y = _regression_problem()
    model = LinearRegression().fit(X, y)
    options = dict(n_repeats=3, n_jobs=2, random_state=11, return_result=True)
    threads = permutation_importance(model, X, y, parallel_backend="threads", **options)
    processes = permutation_importance(model, X, y, parallel_backend="processes", **options)
    pd.testing.assert_frame_equal(threads.ranking_, processes.ranking_, check_exact=True)
    np.testing.assert_array_equal(threads.importances_, processes.importances_)


def test_importance_result_api_validation_and_export_boundary():
    assert (
        inspect.signature(permutation_importance).parameters["return_result"].default is False
    )
    assert "ImportanceResult" in __import__("sift.importance", fromlist=["__all__"]).__all__
    assert "ImportanceResult" not in sift.__all__
    assert not hasattr(sift, "ImportanceResult")
    X, y = _regression_problem()
    model = LinearRegression().fit(X, y)
    legacy = permutation_importance(model, X, y, n_repeats=2, n_jobs=1, random_state=0)
    with pytest.raises(TypeError, match="return_result=True"):
        sift.as_result(legacy)
    with pytest.raises(ValueError, match="return_result must be a boolean"):
        permutation_importance(model, X, y, n_repeats=2, n_jobs=1, return_result="yes")


def test_importance_result_view_rejects_corrupted_repeat_shape():
    X, y = _regression_problem()
    model = LinearRegression().fit(X, y)
    result = permutation_importance(
        model, X, y, n_repeats=3, n_jobs=1, random_state=0, return_result=True
    )
    object.__setattr__(result, "_importances", np.zeros((2, 3)))
    with pytest.raises(ValueError, match="shape must be"):
        sift.as_result(result)


def test_identity_only_labels_reject_unrelated_objects_with_the_same_repr():
    left = _ConstantReprLabel("left")
    right = _ConstantReprLabel("right")
    X = pd.DataFrame(np.arange(40.0).reshape(20, 2), columns=[left, right])
    y = X.iloc[:, 0].to_numpy()
    result = permutation_importance(
        LinearRegression().fit(X, y),
        X,
        y,
        n_repeats=2,
        n_jobs=1,
        random_state=0,
        return_result=True,
    )
    result.result_view(input_features=X.columns)
    result.result_view(input_features=result.feature_names)
    unrelated = [_ConstantReprLabel("other-1"), _ConstantReprLabel("other-2")]
    with pytest.raises(ValueError, match="exact order"):
        result.result_view(input_features=unrelated)
    replaced = result.feature_names
    replaced[0] = _ConstantReprLabel("replacement")
    with pytest.raises(ValueError, match="exact order"):
        result.result_view(input_features=replaced)
    mutated = result.feature_names
    mutated[0].value = "mutated"
    with pytest.raises(ValueError, match="exact order"):
        result.result_view(input_features=mutated)


def test_time_only_block_is_deterministic_and_permutation_preserving():
    X = np.arange(18, dtype=np.float64).reshape(6, 3)
    time = np.array([5, 1, 4, 2, 3, 0])
    seed = 11
    permuted = permute_matrix(
        X, method="block", groups=None, time=time, block_size=2, seed=seed, axis="rows"
    )
    permuted_again = permute_matrix(
        X, method="block", groups=None, time=time, block_size=2, seed=seed, axis="rows"
    )
    assert permuted.shape == X.shape
    assert np.array_equal(permuted, permuted_again)
    assert sorted(map(tuple, permuted.tolist())) == sorted(map(tuple, X.tolist()))


def test_block_size_at_least_group_size_cannot_return_identity():
    X = np.arange(24, dtype=np.float64).reshape(8, 3)
    time = np.arange(8)
    permuted = permute_matrix(
        X, method="block", groups=None, time=time, block_size=1000, seed=0, axis="columns"
    )
    assert not np.array_equal(permuted, X)


class _PredictThenProbaModel:
    def __init__(self, predictions, probabilities=None, classes=None):
        self._predictions = np.asarray(predictions)
        self._probabilities = None if probabilities is None else np.asarray(probabilities)
        if self._probabilities is not None and classes is not None:
            self.classes_ = np.asarray(classes)

    def predict(self, X):
        return self._predictions

    def predict_proba(self, X):
        if self._probabilities is None:
            raise AttributeError("No probabilities configured")
        return self._probabilities


class _PredictOnlyModel:
    def __init__(self, predictions):
        self._predictions = np.asarray(predictions)

    def predict(self, X):
        return self._predictions


def test_scoring_registry_scores_match_expected_values():
    X = np.zeros((4, 1))
    y = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 2.8, 4.2])
    w = np.array([1.0, 2.0, 1.0, 1.0])
    model = _PredictThenProbaModel(y_pred)
    regression_expected = {
        "neg_mse": -0.022,
        "neg_rmse": -np.sqrt(0.022),
        "neg_mae": -0.14,
        "r2": 1.0 - 0.022 / 1.04,
    }
    for name, target in regression_expected.items():
        scorer = get_scoring(name)
        assert scorer.higher_is_better is True
        result = scorer(model, X, y, w)
        assert result == pytest.approx(target, rel=1e-12, abs=1e-12)
    y_class = np.array([1, 0, 1, 0])
    y_class_pred = np.array([1, 1, 0, 0])
    w_class = np.array([1.0, 2.0, 1.0, 1.0])
    class_model = _PredictThenProbaModel(y_class_pred)
    class_expected = {
        "accuracy": 0.4,
        "balanced_accuracy": float(
            balanced_accuracy_score(y_class, y_class_pred, sample_weight=w_class)
        ),
        "neg_error": -0.6,
    }
    for name, target in class_expected.items():
        scorer = get_scoring(name)
        assert scorer.higher_is_better is True
        result = scorer(class_model, X, y_class, w_class)
        assert result == pytest.approx(target, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("scale", [1.0, 1e-6, 1e-7])
def test_weighted_r2_matches_sklearn_across_scales(scale):
    y = scale * np.array([-1.0, 1.0, -1.0, 1.0])
    y_pred = np.zeros_like(y)
    w = np.array([1.0, 3.0, 1.0, 3.0])
    score = get_scoring("r2")(_PredictOnlyModel(y_pred), None, y, w)
    assert score == pytest.approx(r2_score(y, y_pred, sample_weight=w), abs=1e-12)


@pytest.mark.parametrize("prediction, expected", [(1.0, 1.0), (0.0, 0.0)])
def test_r2_constant_on_positive_weight_rows(prediction, expected):
    y = np.array([1.0, 1.0, 2.0])
    w = np.array([1.0, 2.0, 0.0])
    model = _PredictOnlyModel(np.full_like(y, prediction))
    assert get_scoring("r2")(model, None, y, w) == expected


@pytest.mark.parametrize("value", [0.1, 0.3, 1e-7])
def test_weighted_r2_constant_decimal_target(value):
    y = np.full(3, value)
    w = np.array([1.0, 2.0, 0.0])
    score = get_scoring("r2")
    assert score(_PredictOnlyModel([0.0, 1.0, 2.0]), None, y, w) == 0.0
    assert score(_PredictOnlyModel(y), None, y, w) == 1.0


def test_scoring_registry_neg_logloss_uses_probabilities():
    y = np.array([0, 0, 1, 1])
    X = np.zeros((4, 2))
    proba = np.array([[0.9, 0.1], [0.65, 0.35], [0.2, 0.8], [0.3, 0.7]])
    w = np.array([1.0, 1.0, 2.0, 1.0])
    model = _PredictThenProbaModel(
        predictions=np.array([0, 0, 1, 1]), probabilities=proba, classes=(0, 1)
    )
    scorer = get_scoring("neg_logloss")
    expected = -float(log_loss(y, proba, labels=np.array([0, 1]), sample_weight=w))
    result = scorer(model, X, y, w)
    assert result == pytest.approx(expected, rel=1e-12, abs=1e-12)
    no_proba_model = _PredictOnlyModel(predictions=np.array([0, 0, 1, 1]))
    with pytest.raises(ValueError, match="requires model.predict_proba"):
        get_scoring("neg_logloss")(no_proba_model, X, y, w)


def test_weighted_permutation_drops_match_forced_pair_swaps():

    class FirstColumn:
        def predict(self, X):
            return X[:, 0]

    X = np.array([[0.0, 9], [2.0, 0], [3.0, 1], [8.0, 2]])
    y = X[:, 0].copy()
    w = np.array([1.0, 3.0, 2.0, 4.0])
    result = permutation_importance(
        FirstColumn(),
        X,
        y,
        scoring="neg_mse",
        groups=[0, 0, 1, 1],
        time=[0, 1, 0, 1],
        permute_method="circular_shift",
        sample_weight=w,
        n_repeats=3,
        random_state=7,
        return_result=True,
    )
    assert result.baseline_score == 0.0
    expected = np.average([4.0, 4.0, 25.0, 25.0], weights=w)
    np.testing.assert_allclose(result.importances_, [[expected] * 3, [0.0] * 3])


def test_grouped_circular_drops_match_seeded_rolls_with_ties_and_singleton():
    X = np.arange(10.0)[:, None]
    y = X[:, 0].copy()
    weights = np.array([2, 1, 0, 1, 1, 1, 1, 1, 1, 1])
    model = LinearRegression().fit(X, y)
    result = permutation_importance(
        model,
        X,
        y,
        sample_weight=weights,
        groups=[3, 1, 3, 2, 1, 3, 1, 3, 1, 3],
        time=[4, 2, 3, 7, 0, 1, 2, 2, 1, 1],
        n_repeats=4,
        random_state=17,
        return_result=True,
    )

    expected = []
    for seed in np.random.default_rng(17).integers(0, 2**31, size=4):
        rng = np.random.default_rng(seed)
        shifted = X.copy()
        # Stable time order within labels 1 and 3. Label 2 consumes no draw.
        for rows in ([4, 8, 1, 6], [5, 9, 7, 2, 0]):
            shifted[rows] = np.roll(X[rows], rng.integers(1, len(rows)), axis=0)
        loss = np.average((y - model.predict(shifted)) ** 2, weights=weights)
        expected.append(result.baseline_score + loss)
    np.testing.assert_array_equal(result.importances_[0], expected)


@pytest.mark.parametrize("missing", [None, np.nan])
@pytest.mark.parametrize("method", ["within_group", "circular_shift", "block"])
def test_missing_group_labels_form_one_final_group(missing, method):
    codes = np.array([9, 2, 1, 9, 1, 2, 9, 1, 2, 9])
    labels = np.array([missing if c == 9 else int(c) for c in codes], dtype=object)
    X = np.arange(20.0).reshape(10, 2)
    options = dict(method=method, time=np.arange(10), block_size=2, seed=3)
    for axis in ("rows", "columns"):
        np.testing.assert_array_equal(
            permute_matrix(X, groups=labels, axis=axis, **options),
            permute_matrix(X, groups=codes, axis=axis, **options),
        )
    model = LinearRegression().fit(X, X[:, 0])
    options = dict(time=np.arange(10), permute_method=method, n_repeats=2)
    pd.testing.assert_frame_equal(
        permutation_importance(model, X, X[:, 0], groups=labels, **options),
        permutation_importance(model, X, X[:, 0], groups=codes, **options),
        check_exact=True,
    )


@pytest.mark.parametrize("dataframe", [True, False])
@pytest.mark.parametrize("grouped", [True, False])
def test_ridge_drops_match_validated_predict_exactly(dataframe, grouped):
    X, y = _regression_problem(dataframe=dataframe)
    if dataframe:
        X["count"] = np.arange(len(X)) % 7
    model = Ridge().fit(X, y)

    class Wrapped:
        def predict(self, X):
            return model.predict(X)

    options = dict(
        groups=np.arange(len(y)) % 9 if grouped else None,
        sample_weight=np.arange(len(y)) % 4,
        n_repeats=3,
        return_result=True,
    )
    actual = permutation_importance(model, X, y, **options)
    expected = permutation_importance(Wrapped(), X, y, **options)
    np.testing.assert_array_equal(actual.importances_, expected.importances_)
    pd.testing.assert_frame_equal(actual.ranking_, expected.ranking_, check_exact=True)

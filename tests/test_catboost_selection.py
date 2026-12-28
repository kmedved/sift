"""CatBoost feature selection, evaluation curves and input contracts."""

from __future__ import annotations

import importlib.util
import warnings

import numpy as np
import pandas as pd
import pytest

from sift import catboost as cb
from sift import catboost_classif, catboost_regression, catboost_select
from sift.catboost import (
    CatBoostSelectionResult,
    _build_catboost_model_params,
    _resolve_metric_and_direction,
)

requires_catboost = pytest.mark.skipif(
    importlib.util.find_spec("catboost") is None, reason="requires catboost"
)


@pytest.fixture
def catboost_contract_data() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(901)
    n_rows = 96
    X = pd.DataFrame(
        {
            "signal": rng.normal(size=n_rows),
            "proxy": rng.normal(size=n_rows),
            "weak": rng.normal(size=n_rows),
            "noise": rng.normal(size=n_rows),
        }
    )
    y_reg = pd.Series(2.0 * X["signal"] - 0.5 * X["proxy"] + rng.normal(scale=0.2, size=n_rows))
    y_class = pd.Series(
        (X["signal"] + 0.4 * X["proxy"] + rng.normal(scale=0.1, size=n_rows) > 0).astype(int)
    )
    return (X, y_reg, y_class)


@pytest.fixture
def bounded_catboost_kwargs() -> dict[str, object]:
    return {
        "n_splits": 2,
        "prefilter_k": None,
        "n_estimators": 20,
        "algorithm": "shap",
        "steps": 2,
        "train_early_stopping_rounds": 5,
        "n_jobs": 1,
        "random_state": 0,
        "verbose": False,
    }


@pytest.mark.catboost
@requires_catboost
def test_catboost_direct_row_arrays_match_legacy_columns(
    catboost_contract_data: tuple[pd.DataFrame, pd.Series, pd.Series],
    bounded_catboost_kwargs: dict[str, object],
) -> None:
    X, y_reg, _ = catboost_contract_data
    groups = np.repeat(np.arange(8), 12)
    weights = np.linspace(0.5, 1.5, len(X))
    with_metadata = X.assign(group=groups, weight=weights)
    legacy = catboost_select(
        with_metadata,
        y_reg,
        k=2,
        group_col="group",
        sample_weight_col="weight",
        **bounded_catboost_kwargs,
    )
    direct = catboost_select(
        X, y_reg, k=2, groups=groups, sample_weight=weights, **bounded_catboost_kwargs
    )
    assert direct.selected_features == legacy.selected_features
    assert direct.best_k == legacy.best_k
    assert direct.scores_by_k == legacy.scores_by_k
    assert direct.features_by_k == legacy.features_by_k


@pytest.mark.catboost
@requires_catboost
def test_catboost_time_column_is_removed_and_orders_rows(
    catboost_contract_data: tuple[pd.DataFrame, pd.Series, pd.Series],
    bounded_catboost_kwargs: dict[str, object],
) -> None:
    X, y_reg, _ = catboost_contract_data
    order = np.arange(len(X))[::-1]
    with_time = X.assign(when=order)
    result = catboost_select(with_time, y_reg, k=2, time="when", **bounded_catboost_kwargs)
    assert "when" not in result.selected_features
    assert all(("when" not in features for features in result.features_by_k.values()))


@pytest.mark.catboost
@requires_catboost
def test_catboost_params_collision_warns_and_dictionary_still_wins(
    catboost_contract_data: tuple[pd.DataFrame, pd.Series, pd.Series],
) -> None:
    _X, y_reg, _ = catboost_contract_data
    with pytest.warns(UserWarning, match="depth.*iterations.*random_seed.*thread_count"):
        params, metric, higher_is_better = _build_catboost_model_params(
            task="regression",
            y=y_reg,
            n_estimators=30,
            learning_rate=None,
            max_depth=6,
            eval_metric=None,
            loss_function=None,
            catboost_params={"iterations": 7, "depth": 2, "random_seed": 19, "thread_count": 3},
            higher_is_better=None,
            random_state=0,
            gpu=False,
            n_jobs=1,
        )
    assert params["iterations"] == 7
    assert params["depth"] == 2
    assert params["random_seed"] == 19
    assert params["thread_count"] == 3
    assert metric == "RMSE"
    assert higher_is_better is False


@pytest.mark.catboost
@requires_catboost
def test_unknown_metric_requires_explicit_direction():
    with pytest.raises(ValueError, match="higher_is_better"):
        _resolve_metric_and_direction(
            task="classification",
            y=pd.Series([0, 1, 0, 1]),
            eval_metric="AUC_MACRO_BOGUS",
            higher_is_better=None,
        )
    metric, hib = _resolve_metric_and_direction(
        task="classification",
        y=pd.Series([0, 1, 0, 1]),
        eval_metric="AUC_MACRO_BOGUS",
        higher_is_better=True,
    )
    assert metric == "AUC_MACRO_BOGUS"
    assert hib is True


@pytest.mark.catboost
@requires_catboost
def test_cv_and_stability_are_mutually_exclusive():
    from sklearn.model_selection import KFold

    X = pd.DataFrame({"f0": [0.0, 1.0, 2.0, 3.0], "f1": [1.0, 0.0, 1.0, 0.0]})
    y = pd.Series([0.0, 1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="mutually exclusive"):
        catboost_select(
            X,
            y,
            k=1,
            cv=KFold(n_splits=2),
            use_stability=True,
            prefilter_k=None,
            n_estimators=10,
            verbose=False,
            random_state=0,
        )


@pytest.mark.catboost
@requires_catboost
def test_internal_custom_splitter_type_error_propagates():

    class BrokenSplitter:
        def split(self, X, y):
            del X, y
            raise TypeError("internal splitter failure")

    X = pd.DataFrame({"f0": [0.0, 1.0, 2.0, 3.0]})
    y = pd.Series([0.0, 1.0, 2.0, 3.0])
    with pytest.raises(TypeError, match="internal splitter failure"):
        catboost_select(
            X,
            y,
            k=1,
            cv=BrokenSplitter(),
            prefilter_k=None,
            n_estimators=10,
            verbose=False,
            random_state=0,
        )


@pytest.mark.catboost
@requires_catboost
def test_with_prefilter():
    np.random.seed(42)
    n, p = (200, 30)
    X = pd.DataFrame(np.random.randn(n, p), columns=[f"f{i}" for i in range(p)])
    y = X["f0"] + np.random.randn(n) * 0.3
    selected = catboost_regression(
        X,
        y,
        k=5,
        n_splits=2,
        prefilter_k=15,
        prefilter_method="catboost",
        n_estimators=50,
        verbose=False,
        random_state=42,
    )
    assert len(selected) == 5


@pytest.mark.catboost
@requires_catboost
@pytest.mark.parametrize("method", ["cefsplus", "mrmr"])
def test_prefilter_declared_integer_category_matches_string(method):
    rng = np.random.default_rng(123)
    codes = rng.integers(0, 6, 1000)
    y = 2 * (codes % 2) - 1 + rng.normal(scale=0.05, size=len(codes))
    X = pd.DataFrame(
        {
            "id": codes,
            "proxy": y + rng.normal(scale=1.5, size=len(codes)),
            "junk": rng.normal(size=len(codes)),
        }
    )
    kwargs = dict(
        k=1,
        prefilter_k=1,
        prefilter_method=method,
        algorithm="forward",
        n_splits=3,
        n_estimators=50,
        max_depth=4,
        random_state=0,
    )
    declared = catboost_select(X, y, cat_features=["id"], **kwargs)
    detected = catboost_select(X.astype({"id": str}), y, **kwargs)

    assert declared.prefilter_features == detected.prefilter_features == ["proxy", "id"]
    assert declared.selected_features == detected.selected_features == ["id"]
    assert declared.scores_by_k == pytest.approx(detected.scores_by_k)


def _integer_category_frame() -> tuple[pd.DataFrame, pd.Series]:
    """The signal is an integer ID in the second column, behind a noisy proxy."""
    rng = np.random.default_rng(123)
    codes = rng.integers(0, 6, 600)
    y = pd.Series(2 * (codes % 2) - 1 + rng.normal(scale=0.05, size=len(codes)))
    X = pd.DataFrame(
        {
            "proxy": y + rng.normal(scale=1.5, size=len(codes)),
            "id": codes,
            "junk": rng.normal(size=len(codes)),
        }
    )
    return X, y


_INTEGER_CATEGORY_OPTIONS = dict(
    k=1,
    prefilter_k=1,
    prefilter_method="cefsplus",
    n_splits=2,
    n_estimators=20,
    max_depth=3,
    steps=1,
    random_state=0,
)


@pytest.mark.catboost
@requires_catboost
@pytest.mark.parametrize("algorithm", ["forward", "shap"])
@pytest.mark.parametrize(
    ("columns", "cat_features"),
    [
        (["proxy", "id", "junk"], [1]),
        (["proxy", "id", "junk"], np.array([1])),
        (["proxy", "id", "junk"], ["id", 1]),
        ([0, 1, 2], [1]),
        ([10, 20, 30], [20]),
        ([2, 0, 1], [0]),
        ([2, 0, 1], np.array([0])),
    ],
)
def test_integer_cat_features_match_selection_by_name(columns, cat_features, algorithm):
    X, y = _integer_category_frame()
    options = {**_INTEGER_CATEGORY_OPTIONS, "algorithm": algorithm}
    by_name = catboost_select(X, y, cat_features=["id"], **options)
    label = dict(zip(X.columns, columns))
    relabelled = X.set_axis(columns, axis=1)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = catboost_select(relabelled, y, cat_features=cat_features, **options)

    assert by_name.selected_features == ["id"]
    assert result.selected_features == [label["id"]]
    assert result.prefilter_features == [label[f] for f in by_name.prefilter_features]
    assert result.features_by_k == {1: [label["id"]]}
    assert result.feature_importances.index.tolist() == [label["id"]]
    assert result.scores_by_k == by_name.scores_by_k
    assert list(relabelled.columns) == columns


@pytest.mark.catboost
@requires_catboost
def test_integer_text_features_match_selection_by_name():
    X, y = _integer_category_frame()
    X["id"] = np.where(X["id"] % 2, "red apple ", "blue sky ") + X["id"].astype(str)
    options = {**_INTEGER_CATEGORY_OPTIONS, "algorithm": "forward"}
    by_name = catboost_select(X, y, text_features=["id"], **options)
    by_position = catboost_select(X, y, text_features=[1], **options)
    by_label = catboost_select(X.set_axis([2, 0, 1], axis=1), y, text_features=[0], **options)

    assert by_name.selected_features == by_position.selected_features == ["id"]
    assert by_label.selected_features == [0]
    assert by_name.scores_by_k == by_position.scores_by_k == by_label.scores_by_k


@pytest.mark.catboost
@requires_catboost
def test_positional_cat_features_count_metadata_columns():
    X, y = _integer_category_frame()
    X.insert(0, "entity", np.repeat(np.arange(60), 10))
    options = {**_INTEGER_CATEGORY_OPTIONS, "algorithm": "forward", "group_col": "entity"}
    by_position = catboost_select(X, y, cat_features=[2], **options)
    by_name = catboost_select(X, y, cat_features=["id"], **options)
    assert by_position.prefilter_features == by_name.prefilter_features == ["proxy", "id"]
    assert by_position.scores_by_k == by_name.scores_by_k


@pytest.mark.catboost
@requires_catboost
@pytest.mark.parametrize("select", [catboost_regression, catboost_classif])
def test_wrappers_accept_integer_cat_features(select):
    X, y = _integer_category_frame()
    target = (y > 0).astype(int) if select is catboost_classif else y
    options = {**_INTEGER_CATEGORY_OPTIONS, "algorithm": "forward"}
    assert select(X, target, cat_features=[1], **options) == ["id"]
    labelled = X.set_axis([10, 20, 30], axis=1)
    assert select(labelled, target, cat_features=[20], **options) == [20]


@pytest.mark.catboost
@requires_catboost
def test_integers_are_never_positions_on_integer_labelled_columns():
    X, y = _integer_category_frame()
    X.columns = [10, 20, 30]
    options = {**_INTEGER_CATEGORY_OPTIONS, "algorithm": "forward"}
    with pytest.warns(UserWarning, match=r"cat_features not found in X \(ignoring\): \[1\]"):
        result = catboost_select(X, y, cat_features=[1], **options)
    assert result.prefilter_features == [10]


@pytest.mark.catboost
@requires_catboost
def test_stability_scores_keep_integer_labels():
    X, y = _integer_category_frame()
    X.columns = [10, 20, 30]
    options = {**_INTEGER_CATEGORY_OPTIONS, "algorithm": "forward"}
    result = catboost_select(
        X, y, cat_features=[20], use_stability=True, n_bootstrap=3, **options
    )
    assert result.stability_scores.to_dict() == {20: 1.0}


@pytest.mark.catboost
@requires_catboost
def test_duplicate_integer_labels_are_still_rejected():
    from catboost import CatBoostError

    X, y = _integer_category_frame()
    X.columns = [1, 1, 2]
    with pytest.raises(CatBoostError, match="feature names should be different"):
        catboost_select(X, y, k=1, prefilter_k=None, n_splits=2, n_estimators=5)


@pytest.mark.parametrize("method", ["cefsplus", "mrmr"])
def test_prefilter_excludes_declared_positions_from_numeric_budget(method):
    values = np.arange(60)
    X = pd.DataFrame(
        {"numeric": values % 7, "text": values, "detected": "a", "id": values % 6}
    )
    selected = cb._prefilter_features(
        X, X["text"], k=1, task="regression", method=method, cat_features=[3], text_features=[1]
    )
    assert selected == ["numeric", "text", "detected", "id"]


@pytest.mark.catboost
@requires_catboost
def test_prediction_algorithm():
    np.random.seed(42)
    n, p = (200, 15)
    X = pd.DataFrame(np.random.randn(n, p), columns=[f"f{i}" for i in range(p)])
    y = X["f0"] + np.random.randn(n) * 0.3
    selected = catboost_regression(
        X,
        y,
        k=5,
        n_splits=2,
        prefilter_k=None,
        n_estimators=50,
        algorithm="prediction",
        verbose=False,
        random_state=42,
    )
    assert len(selected) == 5


@pytest.mark.catboost
@requires_catboost
def test_forward_selection():
    np.random.seed(42)
    n, p = (200, 15)
    X = pd.DataFrame(np.random.randn(n, p), columns=[f"f{i}" for i in range(p)])
    y = X["f0"] + 0.5 * X["f1"] + np.random.randn(n) * 0.3
    selected = catboost_regression(
        X,
        y,
        k=5,
        n_splits=2,
        prefilter_k=None,
        n_estimators=50,
        algorithm="forward",
        verbose=False,
        random_state=42,
    )
    assert len(selected) == 5
    assert "f0" in selected or "f1" in selected


@pytest.mark.catboost
@requires_catboost
def test_multiclass():
    np.random.seed(42)
    n, p = (200, 15)
    X = pd.DataFrame(np.random.randn(n, p), columns=[f"f{i}" for i in range(p)])
    y = pd.Series(np.random.choice([0, 1, 2], n))
    result = catboost_select(
        X,
        y,
        k=5,
        task="classification",
        n_splits=2,
        prefilter_k=None,
        n_estimators=50,
        verbose=False,
        random_state=42,
    )
    assert len(result.selected_features) == 5
    assert result.metric == "MultiClass"


@pytest.mark.catboost
@requires_catboost
def test_exact_k_with_stability():
    """K guarantee should hold even with stability selection."""
    np.random.seed(42)
    n, p = (200, 15)
    X = pd.DataFrame(np.random.randn(n, p), columns=[f"f{i}" for i in range(p)])
    y = X["f0"] + np.random.randn(n) * 0.3
    result = catboost_select(
        X,
        y,
        k=7,
        task="regression",
        use_stability=True,
        n_bootstrap=10,
        stability_threshold=0.8,
        prefilter_k=None,
        n_estimators=50,
        verbose=False,
        random_state=42,
    )
    # Should still return exactly 7 features even if fewer pass threshold
    assert len(result.selected_features) == 7


@pytest.mark.catboost
@requires_catboost
def test_result_dataclass():
    np.random.seed(42)
    n, p = (150, 15)
    X = pd.DataFrame(np.random.randn(n, p), columns=[f"f{i}" for i in range(p)])
    y = X["f0"] + np.random.randn(n) * 0.3
    result = catboost_select(
        X,
        y,
        k=None,
        task="regression",
        min_features=3,
        selection_patience=2,
        n_splits=2,
        prefilter_k=None,
        n_estimators=50,
        verbose=False,
        random_state=42,
    )
    assert isinstance(result, CatBoostSelectionResult)
    assert len(result.selected_features) > 0
    assert result.best_k in result.scores_by_k
    assert isinstance(result.feature_importances, pd.Series)
    assert result.higher_is_better is False
    assert result.selection_patience == 2
    mean, std = result.score_at_k(result.best_k)
    assert np.isfinite(mean)


@pytest.mark.catboost
@requires_catboost
def test_with_categorical():
    np.random.seed(42)
    n = 200
    X = pd.DataFrame(
        {
            "num1": np.random.randn(n),
            "num2": np.random.randn(n),
            "cat1": pd.Categorical(np.random.choice(["A", "B", "C"], n)),
        }
    )
    y = X["num1"] + (X["cat1"] == "A").astype(float) + np.random.randn(n) * 0.3
    selected = catboost_regression(
        X, y, k=3, n_splits=2, prefilter_k=None, n_estimators=50, verbose=False, random_state=42
    )
    assert len(selected) == 3


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.catboost
@requires_catboost
def test_stability_selection(grouped):
    rng = np.random.default_rng(22)
    frame = pd.DataFrame(rng.normal(size=(160, 6)), columns=list("abcdef"))
    y = frame.a + frame.b + rng.normal(0.0, 0.1, len(frame))
    opts = {}
    if grouped:
        frame = frame.assign(entity=np.repeat(np.arange(20), 8))
        opts["group_col"] = "entity"
    result = catboost_select(
        frame,
        y,
        k=2,
        use_stability=True,
        n_bootstrap=3,
        algorithm="forward",
        stability_threshold=0.4,
        prefilter_k=None,
        n_estimators=12,
        n_jobs=1,
        random_state=22,
        verbose=False,
        **opts,
    )
    scores = result.stability_scores
    assert scores is not None
    assert scores.between(0, 1).all()
    assert set(result.selected_features) <= set(scores.index) <= set("abcdef")
    assert len(result.selected_features) == 2


@pytest.mark.catboost
@requires_catboost
def test_features_within_tolerance_handles_negative_lower_is_better_scores():
    result = CatBoostSelectionResult(
        selected_features=["f0", "f1", "f2", "f3", "f4"],
        best_k=5,
        scores_by_k={5: -1.0, 3: -0.95, 2: -0.8},
        scores_std_by_k={},
        feature_importances=pd.Series(dtype=float),
        features_by_k={5: ["f0", "f1", "f2", "f3", "f4"], 3: ["f0", "f1", "f2"]},
        metric="NEG_LOSS",
        higher_is_better=False,
    )
    assert result.features_within_tolerance(tolerance=0.1) == ["f0", "f1", "f2"]


@pytest.mark.catboost
@requires_catboost
def test_cat_features_merged_with_detected():
    np.random.seed(42)
    n = 200
    X = pd.DataFrame(
        {
            "num1": np.random.randn(n),
            "int_cat": np.random.choice([1, 2, 3], n),
            "str_cat": pd.Categorical(np.random.choice(["A", "B"], n)),
        }
    )
    y = X["num1"] + np.random.randn(n) * 0.3
    result = catboost_select(
        X,
        y,
        k=3,
        task="regression",
        cat_features=["int_cat"],
        n_splits=2,
        prefilter_k=None,
        n_estimators=50,
        verbose=False,
        random_state=42,
    )
    assert len(result.selected_features) == 3


@pytest.mark.catboost
@requires_catboost
def test_treat_object_as_categorical_false_warning():
    np.random.seed(42)
    n = 100
    X = pd.DataFrame(
        {"num1": np.random.randn(n), "obj_col": np.random.choice(["A", "B", "C"], n)}
    )
    y = pd.Series(np.random.randn(n))
    import warnings as w

    with w.catch_warnings(record=True) as caught:
        w.simplefilter("always")
        catboost_select(
            X,
            y,
            k=2,
            task="regression",
            treat_object_as_categorical=False,
            n_splits=2,
            prefilter_k=None,
            n_estimators=30,
            verbose=False,
            random_state=42,
        )
        # Should have warned about orphan object column
        orphan_warnings = [x for x in caught if "object column" in str(x.message)]
        assert len(orphan_warnings) >= 1


@pytest.mark.catboost
@requires_catboost
def test_forward_greedy_too_many_features_raises():
    np.random.seed(42)
    n = 100
    X = pd.DataFrame({f"f{i}": np.random.randn(n) for i in range(250)})
    y = pd.Series(np.random.randn(n))
    import pytest

    with pytest.raises(ValueError, match="forward_greedy is O"):
        catboost_select(
            X,
            y,
            k=10,
            algorithm="forward_greedy",
            prefilter_k=None,
            n_splits=2,
            verbose=False,
            random_state=0,
        )


@pytest.mark.catboost
def test_catboost_select_features_reorders_survivors():
    pytest.importorskip("catboost")
    rng = np.random.default_rng(0)
    n, p = (300, 20)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = pd.Series(rng.normal(size=n))
    X_train = X.iloc[:200]
    X_val = X.iloc[200:]
    y_train = y.iloc[:200]
    y_val = y.iloc[200:]
    feature_counts = [5, 10]
    model_params = {
        "iterations": 50,
        "depth": 6,
        "learning_rate": 0.1,
        "loss_function": "RMSE",
        "random_seed": 0,
    }
    scores, features_by_k = cb._select_features_single_split(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        task="regression",
        model_params=model_params,
        feature_counts=feature_counts,
        features=list(X.columns),
        cat_features=[],
        text_features=[],
        eval_metric="RMSE",
        higher_is_better=False,
        algorithm="prediction",
        steps=2,
        train_early_stopping_rounds=10,
    )
    assert scores
    for k in feature_counts:
        assert k in features_by_k
        assert len(features_by_k[k]) == k


def _choose(scores, *, hib, tolerance=0.01, patience=3, k_req=None):
    return cb._choose_catboost_target_k(
        {k: [v] for k, v in scores.items()},
        k_req=k_req,
        resolved_hib=hib,
        tolerance=tolerance,
        selection_patience=patience,
        verbose=False,
    )


def test_choose_target_k_global_argbest_optimum_in_the_middle_both_directions():
    target_k, best_k, best_score, _, _ = _choose(
        {10: 0.5, 5: 0.3, 3: 0.4}, hib=False, tolerance=0.0
    )
    assert (target_k, best_k, best_score) == (5, 5, 0.3)
    target_k, best_k, best_score, _, _ = _choose(
        {10: 0.5, 5: 0.9, 3: 0.7}, hib=True, tolerance=0.0
    )
    assert (target_k, best_k, best_score) == (5, 5, 0.9)


def test_choose_target_k_parsimony_uses_tolerance_band_and_patience():
    scores = {20: 0.3, 15: 0.31, 10: 0.305, 5: 0.302, 3: 0.6}
    target_k, best_k, best_score, _, _ = _choose(scores, hib=False, tolerance=0.01, patience=3)
    assert (best_k, best_score) == (20, 0.3)
    assert target_k == 5
    target_k, best_k, _, _, _ = _choose(scores, hib=False, tolerance=0.01, patience=1)
    assert (target_k, best_k) == (20, 20)
    # tolerance 0 only admits exact ties, and exact ties prefer fewer features.
    target_k, best_k, _, _, _ = _choose({10: 0.5, 5: 0.5, 3: 0.6}, hib=False, tolerance=0.0)
    assert (target_k, best_k) == (5, 5)


@pytest.mark.catboost
@pytest.mark.parametrize("select", [catboost_select, catboost_regression, catboost_classif])
@requires_catboost
def test_catboost_entry_inner_axes_when_extra_is_present(select):
    """Temporal feature columns must raise at each public CatBoost entry point."""
    from catboost import CatBoostError

    rng = np.random.default_rng(0)
    X = rng.normal(size=(32, 4))
    X[:, 0] = np.linspace(-1.0, 1.0, 32)
    y = X[:, 0] + 0.15 * X[:, 1] + 0.05 * rng.normal(size=32)
    frame = pd.DataFrame(X, columns=["x0", "x1", "x2", "x3"])
    frame["when"] = pd.date_range("2024-01-01", periods=32, freq="D")
    frame["elapsed"] = pd.to_timedelta(np.arange(32), unit="h")
    target = (y > np.median(y)).astype(int) if select is catboost_classif else y
    options = dict(
        k=2,
        n_splits=2,
        prefilter_k=None,
        n_estimators=8,
        algorithm="prediction",
        steps=1,
        train_early_stopping_rounds=1,
        n_jobs=1,
        random_state=0,
        verbose=False,
    )
    if select is catboost_select:
        options["task"] = "regression"
    with pytest.raises((ValueError, TypeError, CatBoostError)):
        select(frame, target, **options)


def _regression_frame(seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(80, 5)), columns=[f"f{i}" for i in range(5)])
    y = pd.Series(2.0 * X["f0"] - X["f1"] + rng.normal(scale=0.2, size=len(X)))
    return (X, y)


@pytest.mark.catboost
def test_catboost_public_callback_preserves_result_when_installed():
    pytest.importorskip("catboost")
    X, y = _regression_frame(5)
    common = dict(
        k=2,
        n_splits=2,
        test_size=0.25,
        prefilter_k=None,
        n_estimators=8,
        max_depth=2,
        algorithm="prediction",
        train_early_stopping_rounds=3,
        random_state=5,
        n_jobs=1,
        verbose=False,
    )
    baseline = cb.catboost_select(X, y, **common)
    events = []
    observed = cb.catboost_select(
        X, y, **common, callback=lambda step, total, info: events.append((step, total, info))
    )
    assert observed.selected_features == baseline.selected_features
    assert observed.scores_by_k == baseline.scores_by_k
    assert [step for step, _, _ in events] == [1, 2]

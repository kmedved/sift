"""Unified results, comparison, views and threshold changes."""

from __future__ import annotations

import datetime
import json
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

import sift
from sift.catboost_common import CatBoostSelectionResult
from sift.selection.view import CURVE_COLUMNS, _json_safe


@pytest.fixture(scope="module")
def selection_data() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(912)
    X = pd.DataFrame(rng.normal(size=(160, 6)), columns=[f"f{i}" for i in range(6)])
    y = 3.0 * X["f0"].to_numpy() - 2.0 * X["f2"].to_numpy() + 0.15 * rng.normal(size=len(X))
    return (X, y)


@pytest.fixture(scope="module")
def real_filter_result(selection_data):
    X, y = selection_data
    return sift.select_mrmr(
        X,
        y,
        k=2,
        task="regression",
        estimator="classic",
        subsample=None,
        n_jobs=1,
        verbose=False,
        return_result=True,
    )


def _full_filter_result(
    labels, *, selected_indices=(), relevance=None
) -> sift.FilterSelectionResult:
    labels = list(labels)
    selected_indices = list(selected_indices)
    selected_set = set(selected_indices)
    if relevance is None:
        relevance = np.arange(len(labels), 0, -1, dtype=np.float64)
    ranking = pd.DataFrame(
        {
            "feature": labels,
            "rank": np.arange(1, len(labels) + 1, dtype=np.int64),
            "selected": [index in selected_set for index in range(len(labels))],
            "selected_index": np.arange(len(labels), dtype=np.int64),
            "relevance": relevance,
            "selector": "fixture",
        }
    )
    return sift.FilterSelectionResult(
        selected_features=[labels[index] for index in selected_indices],
        selected_indices=selected_indices,
        selector_metadata={
            "selector": "fixture",
            "k": len(selected_indices),
            "n_features": len(labels),
        },
        ranking_=ranking,
        diagnostics_={"source": "test"},
    )


def _knockoff_result(
    W: pd.DataFrame, *, selected_features=("a",), selected_indices=(0,)
) -> sift.KnockoffSelectionResult:
    return sift.KnockoffSelectionResult(
        selected_features=list(selected_features),
        selected_indices=list(selected_indices),
        selector_metadata={"selector": "knockoff_fdr", "n_features": len(W)},
        W=W,
        threshold=0.5,
        selection_frequency=None,
    )


def test_as_result_identity_and_existing_view_rejects_input_features(real_filter_result):
    view = sift.as_result(real_filter_result)
    assert sift.as_result(view) is view
    with pytest.raises(ValueError, match="already a SelectionView"):
        sift.as_result(view, input_features=["unused"])


def test_legacy_filter_dataclass_fields_equality_and_pickle_are_unchanged():
    original = sift.FilterSelectionResult(
        selected_features=["a"],
        selected_indices=[0],
        selector_metadata={"selector": "fixture", "n_features": 1},
    )
    equal_value = sift.FilterSelectionResult(
        selected_features=["a"],
        selected_indices=[0],
        selector_metadata={"selector": "fixture", "n_features": 1},
    )
    assert original == equal_value
    assert pickle.loads(pickle.dumps(original)) == original


def test_legacy_knockoff_dataclass_fields_and_pickle_are_unchanged():
    W = pd.DataFrame(
        {
            "feature": ["a", "b"],
            "selected_index": [0, 1],
            "W": [1.0, -0.25],
            "selected": [True, False],
        }
    )
    original = sift.KnockoffSelectionResult(
        selected_features=["a"],
        selected_indices=[0],
        selector_metadata={"selector": "knockoff_fdr", "n_features": 2},
        W=W,
        threshold=0.5,
        selection_frequency=None,
        diagnostics_={"thresholds": [0.5]},
    )
    shared_frame = sift.KnockoffSelectionResult(
        selected_features=["a"],
        selected_indices=[0],
        selector_metadata={"selector": "knockoff_fdr", "n_features": 2},
        W=W,
        threshold=0.5,
        selection_frequency=None,
        diagnostics_={"thresholds": [0.5]},
    )
    assert original == shared_frame
    restored = pickle.loads(pickle.dumps(original))
    assert type(restored) is sift.KnockoffSelectionResult
    assert restored.selected_features == original.selected_features
    assert restored.selected_indices == original.selected_indices
    assert restored.selector_metadata == original.selector_metadata
    pd.testing.assert_frame_equal(restored.W, original.W)
    assert restored.threshold == original.threshold
    assert restored.selection_frequency is original.selection_frequency is None
    assert restored.diagnostics_ == original.diagnostics_


def test_filter_adapter_rejects_invalid_selected_identity():
    result = sift.FilterSelectionResult(["dup"], None, {"n_features": 2})
    input_features = ["dup", "dup"]
    with pytest.raises(ValueError, match="missing or ambiguous"):
        sift.as_result(result, input_features=input_features)


def test_knockoff_adapter_rejects_selected_mask_disagreement():
    W = pd.DataFrame(
        {
            "feature": ["a", "b"],
            "selected_index": [0, 1],
            "W": [1.0, -0.5],
            "selected": [False, False],
        }
    )
    result = _knockoff_result(W)
    with pytest.raises(
        ValueError,
        match="selected features.*W selected mask|selected rows do not match features",
    ):
        sift.as_result(result, input_features=["a", "b"])


def test_duplicate_raw_labels_are_preserved_and_selected_positionally():
    result = _full_filter_result(["dup", "dup", "other"], selected_indices=[1])
    view = sift.as_result(result, input_features=["dup", "dup", "other"])
    assert view.raw_features == ["dup", "dup", "other"]
    assert view.table["feature"].tolist() == ["dup", "dup", "other"]
    assert view.indices == [1]
    np.testing.assert_array_equal(view.support_, [False, True, False])
    assert view.table["path_rank"].tolist() == [pd.NA, 1, pd.NA]


def test_result_only_optional_operations_fail_with_actionable_messages(real_filter_result):
    view = sift.as_result(real_filter_result)
    with pytest.raises(NotImplementedError, match="result-only view.*fitted selector"):
        view.transform(np.zeros((1, 1)))
    with pytest.raises(NotImplementedError, match="inverse_transform.*fitted inverse encoder"):
        view.inverse_transform(np.zeros((1, 1)))
    with pytest.raises(NotImplementedError, match="store_proxies=True"):
        view.proxies(view.features[0])


def test_json_payload_is_strict_for_mixed_numpy_and_nan_labels():
    labels = [1, "1", np.int64(2), np.nan, ("pair", np.int32(3))]
    result = _full_filter_result(
        labels,
        selected_indices=[0, 3],
        relevance=np.array([1.0, np.nan, np.inf, -np.inf, np.float32(0.5)]),
    )
    view = sift.as_result(result, input_features=labels)
    payload = view.to_dict()
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    assert encoded == json.dumps(view.to_dict(), allow_nan=False, separators=(",", ":"))
    assert payload["schema_version"] == "1"
    assert payload["raw_table"]["columns"] == [
        "feature",
        "selected_index",
        "path_rank",
        "selected",
        "relevance",
    ]
    assert payload["raw_table"]["data"][1][-1] is None
    assert payload["raw_table"]["data"][2][-1] is None
    assert payload["raw_table"]["data"][3][-1] is None


def _boruta_result(**overrides) -> sift.BorutaResult:
    values = {
        "feature_names": ["dup", "dup", "noise", "tentative"],
        "status": np.array([-1, 1, -1, 0], dtype=np.int8),
        "hits": np.array([0, 3, 1, 2], dtype=np.int64),
        "n_iter": 3,
        "shadow_thresholds": np.array([0.4, 0.5, 0.6]),
        "mean_importance": np.array([0.1, 1.5, np.nan, 0.3]),
    }
    values.update(overrides)
    return sift.BorutaResult(**values)


def _path_result(**overrides) -> sift.FeaturePathEvaluationResult:
    diagnostics = pd.DataFrame(
        {
            "k": [1, 3],
            "score": [1.0, 2.0],
            "std": [0.2, 0.4],
            "n_finite": [4, 4],
            "n_splits": [4, 4],
            "best_score": [1.0, 1.0],
        }
    )
    values = {
        "feature_path": ["b", "a", "c"],
        "k": [1, 3],
        "features": ["b"],
        "scores": {1: 1.0, 3: 2.0},
        "best_k": 1,
        "diagnostics": diagnostics,
    }
    values.update(overrides)
    return sift.FeaturePathEvaluationResult(**values)


def test_boruta_adapter_rejects_incompatible_explicit_identity():
    input_features = ["dup", "noise", "dup", "tentative"]
    with pytest.raises(ValueError, match="exact order"):
        sift.as_result(_boruta_result(), input_features=input_features)


def test_boruta_legacy_shape_and_pickle_remain_unchanged():
    result = _boruta_result()
    restored = pickle.loads(pickle.dumps(result))
    assert restored.selector_metadata is None
    assert callable(result.selected_features)
    assert result.selected_features() == ["dup"]
    assert type(restored) is sift.BorutaResult
    assert restored.feature_names == result.feature_names
    np.testing.assert_array_equal(restored.status, result.status)
    np.testing.assert_array_equal(restored.hits, result.hits)
    np.testing.assert_array_equal(restored.shadow_thresholds, result.shadow_thresholds)
    np.testing.assert_allclose(restored.mean_importance, result.mean_importance, equal_nan=True)


def test_feature_path_all_failed_result_has_empty_selection_and_no_curve_winner():
    diagnostics = pd.DataFrame(
        {
            "k": [1, 2],
            "score": [np.inf, np.inf],
            "std": [np.nan, np.nan],
            "n_finite": [0, 0],
            "n_splits": [2, 2],
            "best_score": [np.nan, np.nan],
        }
    )
    result = _path_result(
        feature_path=["a", "b"],
        k=[1, 2],
        features=[],
        scores={1: np.inf, 2: np.inf},
        best_k=0,
        diagnostics=diagnostics,
    )
    view = sift.as_result(result, input_features=["a", "b", "unused"])
    assert view.features == []
    assert view.indices == []
    assert view.k == 0
    np.testing.assert_array_equal(view.support_, [False, False, False])
    assert not view.curve["selected"].any()
    assert view.curve["criterion_se"].isna().all()
    json.dumps(view.to_dict(), allow_nan=False)


def test_feature_path_duplicate_labels_remain_partial_but_cannot_claim_positions():
    result = _path_result(feature_path=["dup", "dup", "z"], features=["dup"])
    view = sift.as_result(result)
    assert view.table["feature"].tolist() == ["dup", "dup", "z"]
    assert view.indices is None
    with pytest.raises(ValueError, match="missing or ambiguous"):
        sift.as_result(result, input_features=["dup", "dup", "z"])


def test_feature_path_legacy_shape_and_pickle_remain_unchanged():
    result = _path_result()
    restored = pickle.loads(pickle.dumps(result))
    assert type(restored) is sift.FeaturePathEvaluationResult
    assert restored.feature_path == result.feature_path
    assert restored.k == result.k
    assert restored.features == result.features
    assert restored.scores == result.scores
    assert restored.best_k == result.best_k
    pd.testing.assert_frame_equal(restored.diagnostics, result.diagnostics)


def _catboost_result(**overrides) -> CatBoostSelectionResult:
    values = {
        "selected_features": ["b", "a"],
        "best_k": 2,
        "scores_by_k": {1: 0.62, 2: 0.58, 3: 0.57},
        "scores_std_by_k": {1: 0.02, 2: 0.02, 3: 0.02},
        "feature_importances": pd.Series({"b": 0.8, "a": 0.4}),
        "features_by_k": {1: ["b"], 2: ["b", "a"], 3: ["b", "a", "c"]},
        "stability_scores": pd.Series({"b": 1.0, "a": 0.75, "c": 0.25}),
        "prefilter_features": ["b", "a", "c", "d"],
        "metric": "RMSE",
        "higher_is_better": False,
        "all_scores": {1: [0.6, 0.64], 2: [0.56, 0.6], 3: [0.55, 0.59]},
        "selection_patience": 3,
    }
    values.update(overrides)
    return CatBoostSelectionResult(**values)


def test_catboost_curve_preserves_higher_is_better_direction_and_missing_se():
    result = _catboost_result(
        best_k=2,
        scores_by_k={1: 0.7, 2: 0.8},
        scores_std_by_k={},
        all_scores=None,
        metric="AUC",
        higher_is_better=True,
    )
    view = sift.as_result(result)
    assert view.curve["criterion"].tolist() == [0.7, 0.8]
    assert view.curve["criterion_se"].isna().all()
    assert view.curve["selected"].tolist() == [False, True]
    assert view.metadata["criterion_direction"] == "maximize"
    assert view.metadata["best_scoring_k"] == 2


@pytest.mark.parametrize(
    "overrides,match",
    [
        pytest.param(
            {"selected_features": ["b", "b"]},
            "unique feature identities",
            id="overrides0-unique feature identities",
        ),
        pytest.param({"best_k": 1}, "more than best_k", id="overrides3-more than best_k"),
        pytest.param(
            {"scores_by_k": {}},
            "at least one finite score",
            id="overrides5-at least one finite score",
        ),
        pytest.param(
            {"scores_std_by_k": {2: -0.1}},
            "scores_std_by_k values must be non-negative",
            id="overrides10-scores_std_by_k values must be non-negative",
        ),
        pytest.param(
            {"all_scores": {2: [0.5, 0.7]}},
            "must match the finite all_scores mean",
            id="overrides12-must match the finite all_scores mean",
        ),
        pytest.param(
            {"stability_scores": pd.Series({"b": 1.2, "a": 0.5})},
            "between 0 and 1",
            id="overrides18-between 0 and 1",
        ),
    ],
)
def test_catboost_adapter_rejects_malformed_result_states(overrides, match):
    with pytest.raises(ValueError, match=match):
        sift.as_result(_catboost_result(**overrides))


def test_catboost_legacy_shape_and_pickle_remain_unchanged():
    result = _catboost_result()
    restored = pickle.loads(pickle.dumps(result))
    assert type(restored) is CatBoostSelectionResult
    assert restored.selected_features == result.selected_features
    assert restored.best_k == result.best_k
    assert restored.scores_by_k == result.scores_by_k
    assert restored.scores_std_by_k == result.scores_std_by_k
    pd.testing.assert_series_equal(restored.feature_importances, result.feature_importances)
    assert restored.features_by_k == result.features_by_k
    pd.testing.assert_series_equal(restored.stability_scores, result.stability_scores)
    assert restored.prefilter_features == result.prefilter_features
    assert restored.metric == result.metric
    assert restored.higher_is_better == result.higher_is_better
    assert restored.all_scores == result.all_scores
    assert restored.selection_patience == result.selection_patience


@pytest.fixture(scope="module")
def auto_k_frame() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 12)), columns=[f"f{i}" for i in range(12)])
    y = 2.0 * X["f0"].to_numpy() - 1.5 * X["f3"].to_numpy() + rng.normal(scale=0.5, size=len(X))
    return (X, y)


@pytest.mark.parametrize(
    "k_method,config_kwargs,criterion,direction",
    [
        pytest.param(
            "k_posterior",
            {},
            "post",
            "higher_is_better",
            id="k_posterior-config_kwargs2-post-higher_is_better",
        ),
        pytest.param(
            "changepoint",
            {},
            "log_scaled_gain",
            "higher_is_better",
            id="changepoint-config_kwargs5-log_scaled_gain-higher_is_better",
        ),
    ],
)
def test_auto_k_routes_publish_their_criterion_curve(
    auto_k_frame, k_method, config_kwargs, criterion, direction
):
    X, y = auto_k_frame
    config = sift.AutoKConfig(k_method=k_method, max_k=8, **config_kwargs)
    result = sift.select_cefsplus(
        X, y, k="auto", auto_k_config=config, return_result=True, verbose=False
    )
    view = sift.as_result(result)
    assert view.metadata["curve_available"] is True
    assert view.metadata["criterion"] == criterion
    assert view.metadata["criterion_direction"] == direction
    curve = view.curve
    assert list(curve.columns) == list(CURVE_COLUMNS)
    assert curve["k"].is_monotonic_increasing
    assert not curve["k"].duplicated().any()
    diagnostics = result.diagnostics_["auto_k_diagnostics"]
    assert curve["k"].tolist() == sorted((int(k) for k in diagnostics["k"]))
    selected_k = curve.loc[curve["selected"], "k"].tolist()
    assert selected_k in ([], [len(view.features)])
    assert view.metadata["table_complete"] is True
    assert len(view.table) == X.shape[1]


@pytest.mark.parametrize("k_method", ["evaluate", "gaussian_cv", "xfit_objective"])
def test_auto_k_best_matches_exported_curve_direction(auto_k_frame, k_method):
    X, y = auto_k_frame
    config = sift.AutoKConfig(
        k_method=k_method, strategy="group_cv", min_k=1, max_k=3, selection_rule="best"
    )
    result = sift.select_cefsplus(
        X, y, groups=np.arange(len(X)) % 10, k="auto", auto_k_config=config,
        return_result=True, verbose=False,
    )
    view = sift.as_result(result)
    payload = view.to_dict()
    for curve, metadata in (
        (view.curve, view.metadata),
        (pd.DataFrame(**payload["curve"]), payload["metadata"]),
    ):
        best = {"lower_is_better": "idxmin", "higher_is_better": "idxmax"}[
            metadata["criterion_direction"]
        ]
        assert curve.loc[curve["criterion"].agg(best), "k"] == len(view.features)


def test_malformed_auto_k_curve_payloads_are_rejected(auto_k_frame):
    X, y = auto_k_frame
    result = sift.select_cefsplus(X, y, k="auto", return_result=True, verbose=False)
    good = result.diagnostics_["auto_k_curve"]
    result.diagnostics_["auto_k_curve"] = "not-a-mapping"
    with pytest.raises(ValueError, match="curve payload must be a mapping"):
        sift.as_result(result)
    result.diagnostics_["auto_k_curve"] = {**good, "criterion_direction": "maximize"}
    with pytest.raises(ValueError, match="criterion_direction must be"):
        sift.as_result(result)
    result.diagnostics_["auto_k_curve"] = {**good, "curve": None}
    with pytest.raises(ValueError, match="must carry a DataFrame curve"):
        sift.as_result(result)
    result.diagnostics_["auto_k_curve"] = {
        **good,
        "curve": good["curve"].drop(columns=["criterion_se"]),
    }
    with pytest.raises(ValueError, match="missing required columns"):
        sift.as_result(result)


@pytest.fixture(scope="module")
def knockoff_constant_result(auto_k_frame):
    X, y = auto_k_frame
    X = X.copy()
    X["f7"] = 1.0
    return (X, sift.select_fdr(X, y, q=0.3, verbose=False))


def test_knockoff_view_names_dropped_columns_when_identity_is_supplied(
    knockoff_constant_result,
):
    X, result = knockoff_constant_result
    named = sift.as_result(result, input_features=X.columns)
    dropped = named.table.loc[named.table["reason_dropped"].notna()]
    assert dropped["feature"].tolist() == ["f7"]
    assert named.metadata["table_complete"] is True
    assert named.raw_features == list(X.columns)


def test_legacy_knockoff_results_without_raw_width_stay_partial():
    W = pd.DataFrame(
        {
            "feature": ["a", "c"],
            "selected_index": [0, 2],
            "W": [2.0, -0.5],
            "selected": [True, False],
        }
    )
    result = sift.KnockoffSelectionResult(
        selected_features=["a"],
        selected_indices=[0],
        selector_metadata={"selector": "knockoff_fdr", "n_features": 2},
        W=W,
        threshold=1.0,
        selection_frequency=None,
    )
    view = sift.as_result(result)
    assert view.support_ is None
    assert view.metadata["table_complete"] is False
    assert "reason_dropped" not in view.table.columns


def test_mixed_key_mapping_survives_a_json_round_trip():
    payload = _json_safe({1: "int", "1": "str"})
    restored = json.loads(json.dumps(payload))
    assert restored["__sift_mapping__"] == "typed_key_entries"
    entries = restored["entries"]
    assert len(entries) == 2
    assert entries[0] == {"key": {"type": "builtins.int", "value": 1}, "value": "int"}
    assert entries[1] == {"key": {"type": "builtins.str", "value": "1"}, "value": "str"}
    rebuilt = {
        (entry["key"]["type"], entry["key"]["value"]): entry["value"] for entry in entries
    }
    assert rebuilt == {("builtins.int", 1): "int", ("builtins.str", "1"): "str"}


def test_unsupported_objects_raise_instead_of_leaking_repr():
    with pytest.raises(TypeError, match="no JSON-safe representation"):
        _json_safe(b"ab")


def _pair_by_first_equal(features, rows):
    """The previous fallback: pair each feature with the first equal row left."""
    from sift.selection.view import _labels_equal

    unmatched = list(rows)
    for feature in features:
        position = next(
            (i for i, row in enumerate(unmatched) if _labels_equal(feature, row)), None
        )
        if position is None:
            return False
        del unmatched[position]
    return not unmatched


def _equality_label_pool():
    """Labels on every branch of _labels_equal, with equal and near-equal pairs."""
    import collections
    import decimal
    import fractions

    point = collections.namedtuple("Point", "x y")
    return [
        pd.Interval(0, 1),
        pd.Interval(0, 1),
        pd.Interval(0, 1, closed="left"),
        pd.Interval(0.0, 1.0),
        (pd.Interval(0, 1), 2),
        pd.Period("2020-01", "M"),
        pd.Period("2020-01", "D"),
        decimal.Decimal("1.50"),
        decimal.Decimal("1.5"),
        decimal.Decimal("NaN"),
        decimal.Decimal("NaN"),
        decimal.Decimal("sNaN"),
        fractions.Fraction(3, 2),
        1.5,
        np.float64(1.5),
        0.0,
        -0.0,
        float("nan"),
        np.float64("nan"),
        complex(float("nan"), 1.0),
        complex(float("nan"), 1.0),
        complex(0.0, 1.0),
        complex(-0.0, 1.0),
        np.complex128(1j),
        1,
        True,
        np.int64(1),
        np.bool_(True),
        "a",
        np.str_("a"),
        b"a",
        (1, "a"),
        (1.0, "a"),
        (np.int64(1), "a"),
        point(1, "a"),
        pd.Timestamp("2020-01-01"),
        datetime.datetime(2020, 1, 1),
        np.datetime64("2020-01-01"),
        np.datetime64("2020-01-01T00:00", "ns"),
        None,
        pd.NA,
        pd.NaT,
        frozenset({1, 2}),
        frozenset({2, 1}),
    ]


def test_equality_fallback_pairs_labels_exactly_like_pairwise_matching():
    from sift.selection.view import _labels_match_as_multisets

    pool = _equality_label_pool()
    rng = np.random.default_rng(11)
    outcomes = []
    for _ in range(3000):
        features = [pool[i] for i in rng.integers(len(pool), size=int(rng.integers(1, 7)))]
        rows = [features[i] for i in rng.permutation(len(features))]
        if rng.random() < 0.5:
            rows[int(rng.integers(len(rows)))] = pool[int(rng.integers(len(pool)))]
        expected = _pair_by_first_equal(features, rows)
        assert _labels_match_as_multisets(features, rows) is expected, (features, rows)
        outcomes.append(expected)
    assert 0.2 < np.mean(outcomes) < 0.9


@pytest.fixture
def stability_data():
    rng = np.random.default_rng(711)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=["signal", "proxy", "noise", "weak"])
    y = 2.5 * X["signal"].to_numpy() + 0.1 * rng.normal(size=len(X))
    return (X, y)


def _selector(**kwargs):
    options = {
        "n_bootstrap": 5,
        "alpha": 0.15,
        "n_jobs": 1,
        "random_state": 0,
        "verbose": False,
    }
    options.update(kwargs)
    return sift.StabilitySelector(**options)


def test_view_and_fitted_selector_pickle_without_live_state(stability_data):
    X, y = stability_data
    selector = _selector().fit(X, y)
    view = selector.result_view_
    restored_view = pickle.loads(pickle.dumps(view))
    restored_selector = pickle.loads(pickle.dumps(selector))
    assert restored_view.to_dict() == view.to_dict()
    np.testing.assert_array_equal(restored_view.transform(X), view.transform(X))
    assert restored_selector.result_view_.to_dict() == view.to_dict()
    cloned = clone(selector)
    with pytest.raises(NotFittedError):
        _ = cloned.result_view_


def test_pre_provenance_fitted_state_uses_safe_legacy_fallback(stability_data):
    X, y = stability_data
    positional = _selector().fit(X.to_numpy(), y)
    del positional._fit_feature_names_generated_
    del positional._fit_input_kind_
    positional_view = positional.result_view_
    assert positional_view.metadata["input_kind"] == "unknown"
    synthetic_frame = X.set_axis(positional.feature_names_in_, axis=1)
    np.testing.assert_array_equal(
        positional_view.transform(synthetic_frame), positional.transform(X.to_numpy())
    )
    named = _selector().fit(X, y)
    del named._fit_feature_names_generated_
    del named._fit_input_kind_
    assert named.result_view_.metadata["input_kind"] == "unknown"
    np.testing.assert_array_equal(named.result_view_.transform(X), named.transform(X))
    synthetic_named = _selector().fit(synthetic_frame, y)
    del synthetic_named._fit_feature_names_generated_
    del synthetic_named._fit_input_kind_
    synthetic_view = synthetic_named.result_view_
    assert synthetic_view.metadata["input_kind"] == "unknown"
    np.testing.assert_array_equal(
        synthetic_view.transform(synthetic_frame), synthetic_named.transform(synthetic_frame)
    )


def test_view_transform_preserves_named_validation(stability_data):
    X, y = stability_data
    view = _selector().fit(X, y).result_view_
    duplicate = X.copy()
    duplicate.columns = ["signal", "signal", "noise", "weak"]
    with pytest.raises(ValueError, match="Duplicate DataFrame"):
        view.transform(duplicate)
    with pytest.raises(ValueError, match="missing selected feature"):
        view.transform(X.drop(columns=view.features[0]))


def _differing_order_selector():
    """Fit a selector whose legacy order really differs from original order."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(150, 8)), columns=[f"f{i}" for i in range(8)])
    # Signal strength grows with column position, so descending-frequency
    # (legacy) order is the reverse of ascending-position (original) order.
    y = (
        0.35 * X["f1"].to_numpy()
        + 0.9 * X["f4"].to_numpy()
        + 2.5 * X["f7"].to_numpy()
        + rng.normal(size=len(X))
    )
    return (X, y)


def test_non_default_output_order_actually_reorders_the_view():
    """Guard the regression: the two orders must not be trivially identical."""
    X, y = _differing_order_selector()
    legacy = _selector(n_bootstrap=40, alpha=0.05, threshold=0.5, output_order="legacy").fit(
        X, y
    )
    original = _selector(
        n_bootstrap=40, alpha=0.05, threshold=0.5, output_order="original"
    ).fit(X, y)
    legacy_view = legacy.result_view_
    original_view = original.result_view_
    assert set(legacy_view.features) == set(original_view.features)
    assert legacy_view.features != original_view.features
    assert original_view.indices == sorted(original_view.indices)
    assert legacy_view.indices != sorted(legacy_view.indices)
    np.testing.assert_array_equal(original_view.transform(X), original.transform(X))
    assert not np.array_equal(original_view.transform(X), legacy_view.transform(X))

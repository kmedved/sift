"""Selector fitting, transformation and scikit-learn pipeline contracts."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import sklearn
from scipy import sparse
from sklearn import config_context
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import sift
import sift.selectors as selectors_mod
from sift import MRMRSelector
from sift._metadata import resolve_row_metadata
from sift.estimators.copula import build_cache
from sift.selection.auto_k import AutoKConfig


@pytest.mark.parametrize("label", ["group", 7, ("group", 1)])
def test_metadata_column_preserves_labels_and_values(label):
    X = pd.DataFrame([[1, 8], [2, 9]], columns=["feature", label])
    result = resolve_row_metadata(X, group_col=label)
    np.testing.assert_array_equal(result.groups, [8, 9])
    assert result.extracted_columns == (label,)
    pd.testing.assert_frame_equal(result.X, X.iloc[:, :1])


@pytest.mark.parametrize(
    "columns, reason",
    [
        (["feature", "other"], "was not found in X"),
        (["group", "group"], "is ambiguous because X contains duplicate column labels"),
    ],
)
def test_metadata_column_errors(columns, reason):
    with pytest.raises(ValueError) as error:
        resolve_row_metadata(pd.DataFrame(columns=columns), groups="group")
    assert str(error.value) == f"groups='group' {reason}"


def test_selector_auto_k_sugar_excludes_metadata_and_transform_accepts_original(contract_data):
    X = contract_data.X.assign(group=np.repeat(np.arange(6), 16))
    config = sift.AutoKConfig(k_method="evaluate", strategy="group_cv", min_k=1, max_k=3)
    selector = sift.MRMRSelector(k="auto", task="regression", auto_k_config=config).fit(
        X, contract_data.y, groups="group"
    )
    assert list(selector.feature_names_in_) == list(contract_data.X)
    assert "group" not in selector.selected_features_
    assert selector.transform(X).shape == (len(X), len(selector.selected_features_))


SKLEARN_VERSION = tuple((int(part) for part in sklearn.__version__.split(".")[:2]))


def _fitted_filter_selector(output_order: str):
    selector = sift.MRMRSelector(k=2, output_order=output_order, verbose=False)
    selector.n_features_in_ = 4
    selector.feature_names_in_ = ["a", "b", "c", "d"]
    selector.selected_indices_ = np.array([2, 0], dtype=np.int64)
    selector.selected_features_ = ["c", "a"]
    selector._row_metadata_columns_ = ()
    selector._categorical_encoding_applied_ = False
    return selector


def _fitted_boruta_selector(output_order: str):
    selector = sift.BorutaSelector(output_order=output_order, verbose=False)
    selector.n_features_in_ = 4
    selector.feature_names_in_ = ["a", "b", "c", "d"]
    selector.status_ = np.array([1, -1, 1, -1], dtype=np.int8)
    selector._row_metadata_columns_ = ()
    selector._categorical_encoding_applied_ = False
    return selector


def _fitted_stability_selector(output_order: str):
    selector = sift.StabilitySelector(output_order=output_order, verbose=False)
    selector.n_features_in_ = 4
    selector.feature_names_in_ = ["a", "b", "c", "d"]
    selector.selected_features_ = np.array([2, 0], dtype=np.int64)
    selector.selected_feature_names_ = ["c", "a"]
    selector._fit_feature_names_generated_ = False
    return selector


@pytest.mark.parametrize(
    "factory,legacy_indices,output_order",
    [
        pytest.param(_fitted_filter_selector, [2, 0], "legacy", id="legacy-filter"),
        pytest.param(_fitted_boruta_selector, [0, 2], "legacy", id="legacy-boruta"),
        pytest.param(_fitted_stability_selector, [2, 0], "legacy", id="legacy-stability"),
        pytest.param(_fitted_filter_selector, [2, 0], "original", id="original-filter"),
    ],
)
def test_output_order_support_transform_names_and_inverse(
    factory, legacy_indices, output_order
):
    selector = factory(output_order)
    expected = legacy_indices if output_order == "legacy" else sorted(legacy_indices)
    X = np.arange(20, dtype=np.float64).reshape(5, 4)
    np.testing.assert_array_equal(selector.get_support(indices=True), expected)
    np.testing.assert_array_equal(selector.get_support(), np.isin(np.arange(4), expected))
    assert selector.get_feature_names_out().tolist() == [
        selector.feature_names_in_[index] for index in expected
    ]
    transformed = selector.transform(X)
    np.testing.assert_array_equal(transformed, X[:, expected])
    restored = selector.inverse_transform(transformed)
    expected_restored = np.zeros_like(X)
    expected_restored[:, expected] = X[:, expected]
    np.testing.assert_array_equal(restored, expected_restored)


def test_all_selector_fits_reject_sparse_input_consistently():
    X = sparse.csr_matrix(np.eye(4, dtype=np.float64))
    y = np.arange(4, dtype=np.float64)
    with pytest.raises(TypeError, match="Sparse matrices are not supported.*fit"):
        sift.MRMRSelector(verbose=False).fit(X, y)


@pytest.mark.parametrize(
    "selector,target_kind",
    [
        pytest.param(
            sift.BorutaSelector(
                n_estimators=10, max_iter=2, early_stop_rounds=2, verbose=False
            ),
            "regression",
            id="BorutaSelector",
        ),
        pytest.param(
            sift.StabilitySelector(
                n_bootstrap=2, alpha=0.5, threshold=0.0, n_jobs=1, random_state=0, verbose=False
            ),
            "regression",
            id="StabilitySelector",
        ),
    ],
)
def test_allow_nan_tag_matches_fit_behavior(selector, target_kind):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 3))
    X[0, 1] = np.nan
    y_regression = np.nan_to_num(X[:, 0]) + rng.normal(scale=0.1, size=len(X))
    y = (np.nan_to_num(X[:, 0]) > 0).astype(np.int64)
    if target_kind == "regression":
        y = y_regression
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        selector.fit(X, y)
    assert selector.get_support().shape == (X.shape[1],)


def test_invalid_configured_metadata_requests_fail_before_fit():
    with config_context(enable_metadata_routing=True):
        fixed = sift.MRMRSelector(k=1, verbose=False).set_fit_request(groups=True)
        with pytest.raises(ValueError, match="only when k='auto'"):
            fixed.get_metadata_routing()
        smart = sift.StabilitySelector(use_smart_sampler=True, verbose=False).set_fit_request(
            sample_weight=True
        )
        with pytest.raises(ValueError, match="use_smart_sampler=True"):
            smart.get_metadata_routing()
        frequency = sift.Stabilized(
            sift.CEFSPlusSelector(k=1, verbose=False), resample="half", verbose=False
        ).set_fit_request(groups=True)
        with pytest.raises(ValueError, match="resample='blocks'"):
            frequency.get_metadata_routing()


@pytest.mark.skipif(
    SKLEARN_VERSION < (1, 4), reason="cross_validate(params=...) requires sklearn 1.4+"
)
def test_group_metadata_routes_through_pipeline_cross_validate():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(6), 10)
    X = rng.normal(size=(60, 4))
    y = 2.0 * X[:, 0] + rng.normal(scale=0.2, size=60)
    selector = sift.MRMRSelector(
        k="auto",
        task="regression",
        estimator="classic",
        mrmr_backend="serial",
        subsample=None,
        verbose=False,
        auto_k_config=sift.AutoKConfig(
            k_method="evaluate",
            strategy="group_cv",
            metric="rmse",
            min_k=1,
            max_k=2,
            n_splits=3,
            random_state=42,
        ),
    )
    with config_context(enable_metadata_routing=True):
        selector.set_fit_request(groups=True)
        result = cross_validate(
            make_pipeline(selector, Ridge()),
            X,
            y,
            cv=GroupKFold(3),
            params={"groups": groups},
            error_score="raise",
            return_estimator=True,
        )
    assert np.isfinite(result["test_score"]).all()
    assert [
        estimator.steps[0][1].get_support(indices=True).tolist()
        for estimator in result["estimator"]
    ] == [[0], [0], [0]]


@pytest.mark.parametrize(
    "selector",
    [
        sift.MRMRSelector(k=2, verbose=False),
        sift.JMISelector(k=2, verbose=False),
        sift.JMIMSelector(k=2, verbose=False),
        sift.CEFSPlusSelector(k=2, verbose=False),
        sift.CEFSPlusBinarySelector(k=2, verbose=False),
        sift.KnockoffSelector(q=0.5, verbose=False),
        sift.BorutaSelector(max_iter=10, verbose=False),
        sift.StabilitySelector(n_bootstrap=10, verbose=False),
        sift.ModelSelector(Ridge(), n_features_to_select=2),
        sift.Stabilized(sift.MRMRSelector(k=2, verbose=False)),
    ],
    ids=lambda selector: type(selector).__name__,
)
def test_pipeline_names_survive_a_step_that_drops_dataframe_columns(selector):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(150, 5)), columns=list("abcde"))
    y = 3 * X["c"] + 2 * X["a"] + rng.normal(scale=0.1, size=150)
    if isinstance(selector, sift.CEFSPlusBinarySelector):
        y = (y > 0).astype(int)
    pipe = make_pipeline(StandardScaler(), selector).fit(X, y)
    names = pipe.get_feature_names_out().tolist()
    assert set(names) == {"a", "c"}
    np.testing.assert_allclose(
        pipe.transform(X), StandardScaler().fit_transform(X[names]), atol=1e-12
    )
    with pytest.raises(ValueError, match="same number of features|one name for each"):
        selector.get_feature_names_out(["a", "b"])


@pytest.mark.parametrize(
    "selector",
    [
        sift.MRMRSelector(k=2, verbose=False),
        sift.BorutaSelector(max_iter=10, verbose=False),
        sift.StabilitySelector(n_bootstrap=10, verbose=False),
        sift.ModelSelector(Ridge(), n_features_to_select=2),
        sift.Stabilized(sift.MRMRSelector(k=2, verbose=False)),
    ],
    ids=lambda selector: type(selector).__name__,
)
def test_named_fit_still_rejects_mismatched_input_features(selector):
    X, y = _regression_frame()
    selector.fit(X, y)
    with pytest.raises(ValueError, match="(is not equal to|do not match) feature_names_in_"):
        selector.get_feature_names_out(list(reversed(X.columns)))


def test_compare_scores_pipeline_that_drops_dataframe_columns():
    X, y = _regression_frame()

    def pipeline():
        return make_pipeline(StandardScaler(), sift.CEFSPlusSelector(k=2, verbose=False))

    def score(data):
        result = sift.compare({"s": pipeline}, data, y, estimator=Ridge(), cv=KFold(3))
        return result.scores["score"].to_numpy()

    np.testing.assert_allclose(score(X), score(X.to_numpy()))


def test_one_shot_conditioning_iterable_is_refused_at_fit():
    from sift import MRMRSelector

    X = pd.DataFrame({"a": [1.0, 3.0, 2.0, 4.0], "b": [0.0, 2.0, 4.0, 3.0]})
    with pytest.raises((TypeError, ValueError), match="one-shot|iterator|reusable"):
        MRMRSelector(k=1, include=iter(["a"])).fit(X, np.arange(4.0))


def test_get_support_is_raw_while_transform_is_expanded_under_onehot():
    rng = np.random.default_rng(3)
    n = 200
    levels = rng.choice(list("abcd"), size=n)
    X = pd.DataFrame({"cat": levels, "n1": rng.normal(size=n), "n2": rng.normal(size=n)})
    y = 2.0 * (levels == "a") + X["n1"].to_numpy() + 0.1 * rng.normal(size=n)
    est = MRMRSelector(
        k=2, task="regression", cat_features=["cat"], cat_encoding="onehot", verbose=False
    ).fit(X, y)
    mask = est.get_support()
    assert mask.shape == (X.shape[1],)
    assert "cat" in est.selected_features_
    # Oracle: one raw column per selected feature, one dummy per observed level.
    assert int(mask.sum()) == len(est.selected_features_)
    expected_width = len(est.selected_features_) - 1 + len(set(levels))
    assert est.transform(X).shape[1] == expected_width
    assert len(est.get_feature_names_out()) == expected_width
    assert int(mask.sum()) < est.transform(X).shape[1]
    assert set(est.get_support(indices=True)) <= set(range(X.shape[1]))


def _regression_frame(seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(80, 5)), columns=[f"f{i}" for i in range(5)])
    y = pd.Series(2.0 * X["f0"] - X["f1"] + rng.normal(scale=0.2, size=len(X)))
    return (X, y)


def test_filter_callback_exception_propagates_and_selector_state_is_cleared():
    X, y = _regression_frame(11)

    def fail(*_args):
        raise RuntimeError("stop path")

    with pytest.raises(RuntimeError, match="stop path"):
        sift.select_cached(build_cache(X, subsample=None), y, 3, callback=fail)
    selector = sift.CEFSPlusSelector(k=3, subsample=None, verbose=False, callback=fail)
    with pytest.raises(RuntimeError, match="stop path"):
        selector.fit(X, y)
    assert not hasattr(selector, "selected_features_")


def test_selector_not_fitted_raises():
    kwargs = dict(k=2, task="regression", verbose=False)
    selector = MRMRSelector(**kwargs)
    with pytest.raises(NotFittedError):
        selector.get_support()
    with pytest.raises(NotFittedError):
        selector.get_support(indices=True)
    with pytest.raises(NotFittedError):
        selector.transform([[1, 2, 3], [4, 5, 6]])


def test_selector_dataframe_transform_rejects_reordered_columns():
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(120, 5)), columns=[f"f{i}" for i in range(5)])
    y = X["f0"] + rng.normal(size=120) * 0.05
    selector = MRMRSelector(k=2, task="regression", verbose=False).fit(X, y)
    # String columns use sklearn's standard feature-name mismatch wording so
    # check_dataframe_column_names_consistency passes.
    with pytest.raises(
        ValueError, match="Feature names must be in the same order as they were in fit"
    ):
        selector.transform(X[list(reversed(X.columns))])
    numeric = pd.DataFrame(X.to_numpy(), columns=range(5))
    numeric_selector = MRMRSelector(k=2, task="regression", verbose=False).fit(numeric, y)
    with pytest.raises(
        ValueError, match="DataFrame columns must match fitted columns and order"
    ):
        numeric_selector.transform(numeric[list(reversed(numeric.columns))])


def test_selector_nested_target_cv_passes_context_to_fold_local_encoder():
    X = pd.DataFrame({"category": np.tile(["a", "b"], 40), "signal": np.linspace(0.0, 1.0, 80)})
    y = X["signal"].to_numpy()
    config = AutoKConfig(
        k_method="evaluate", auto_k_mode="nested", strategy="time_holdout", min_k=1, max_k=2
    )
    selector = MRMRSelector(
        k="auto",
        cat_features=["category"],
        cat_encoding="target_cv",
        target_cv_n_splits=3,
        target_cv_smoothing=1.0,
        auto_k_config=config,
        verbose=False,
    ).fit(X, y, time=np.arange(len(X)))
    assert selector.categorical_encoding_metadata_ == {"kind": "time", "n_splits": 3}
    np.testing.assert_array_equal(
        selector.categorical_encoder_.effective_sample_weight_[:3], np.zeros(3)
    )


def test_failed_refit_clears_previous_selector_state():
    rng = np.random.default_rng(48)
    X = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("abcd"))
    y = X["a"] + rng.normal(size=80) * 0.1
    selector = MRMRSelector(k=1, task="regression", verbose=False).fit(X, y)
    assert selector.selected_features_
    selector.set_params(k="auto")
    with pytest.raises(ValueError, match="k='auto' requires time"):
        selector.fit(X, y)
    with pytest.raises(NotFittedError):
        selector.transform(X)
    with pytest.raises(NotFittedError):
        selector.get_support()


def test_failed_mid_fit_clears_partial_selector_state():
    rng = np.random.default_rng(49)
    X = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("abcd"))
    y = X["a"] + rng.normal(size=80) * 0.1
    selector = MRMRSelector(k=1, task="regression", verbose=False).fit(X, y)
    bad_X = pd.DataFrame({"team": ["a", "b"] * 40, "x": rng.normal(size=80)})
    selector.set_params(cat_features=["team"], cat_encoding="bad")
    with pytest.raises(ValueError, match="cat_encoding"):
        selector.fit(bad_X, y)
    for attr in (
        "categorical_encoder_",
        "categorical_features_",
        "_categorical_encoding_applied_",
        "selected_features_",
        "selected_indices_",
        "feature_names_in_",
        "n_features_in_",
    ):
        assert not hasattr(selector, attr)
    with pytest.raises(NotFittedError):
        selector.transform(bad_X)
    with pytest.raises(NotFittedError):
        selector.get_support()


def test_selector_nested_auto_k_passes_fit_params_to_fold_and_final_paths(monkeypatch):
    rng = np.random.default_rng(50)
    X = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("abcd"))
    y = X["a"] + rng.normal(size=80) * 0.1
    calls = []

    def fake_selector(X, y, k, **kwargs):
        calls.append(kwargs.get("top_m"))
        return list(X.columns[: min(int(k), X.shape[1])])

    monkeypatch.setattr(selectors_mod, "select_mrmr", fake_selector)
    cfg = AutoKConfig(
        auto_k_mode="nested", strategy="time_holdout", min_k=1, max_k=2, val_frac=0.25
    )
    selector = MRMRSelector(k="auto", task="regression", auto_k_config=cfg, verbose=False)
    selector.fit(X, y, time=np.arange(len(X)), top_m=1)
    assert calls == [1, 1]


def test_selector_nested_auto_k_rejects_cache():
    rng = np.random.default_rng(6)
    X = pd.DataFrame(rng.normal(size=(80, 4)), columns=[f"f{i}" for i in range(4)])
    y = X["f0"] + rng.normal(size=80) * 0.1
    cfg = AutoKConfig(auto_k_mode="nested", strategy="time_holdout", min_k=1, max_k=2)
    selector = MRMRSelector(k="auto", task="regression", auto_k_config=cfg, cache=object())
    with pytest.raises(ValueError, match="prebuilt caches"):
        selector.fit(X, y, time=np.arange(len(X)))

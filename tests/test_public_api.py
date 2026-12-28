"""Public imports, executable README examples and package logging."""

from __future__ import annotations

import logging
import pathlib
import re

import numpy as np
import pandas as pd
import pytest
from sklearn import config_context
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import sift

EXPECTED_ALL = [
    "__version__",
    "FeatureCache",
    "build_cache",
    "KnockoffSelectionResult",
    "sample_knockoffs",
    "select_cached",
    "select_cefsplus",
    "select_cefsplus_binary",
    "select_fdr",
    "select_jmi",
    "select_jmim",
    "select_mrmr",
    "AutoKConfig",
    "FeaturePathEvaluationResult",
    "FilterSelectionResult",
    "evaluate_feature_path",
    "select_k_auto",
    "select_k_elbow",
    "select_k_penalized_objective",
    "select_k_posterior",
    "path_gain_pvalues",
    "select_k_changepoint",
    "select_k_chi2_stop",
    "select_k_forward_stop",
    "bootstrap_paths",
    "null_objective_paths",
    "select_k_perm_gap",
    "select_k_stability",
    "gaussian_cv_curves",
    "select_k_gaussian_cv",
    "select_k_xfit_objective",
    "select_k_knockoff_path",
    "xfit_objective_curves",
    "compute_objective_for_path",
    "BorutaSelector",
    "BorutaResult",
    "select_boruta",
    "select_boruta_shap",
    "MRMRSelector",
    "JMISelector",
    "JMIMSelector",
    "CEFSPlusSelector",
    "CEFSPlusBinarySelector",
    "KnockoffSelector",
    "permutation_importance",
    "RowSample",
    "SmartSamplerConfig",
    "sample_rows",
    "smart_sample",
    "panel_config",
    "StabilitySelector",
    "stability_regression",
    "stability_classif",
    "catboost_select",
    "catboost_regression",
    "catboost_classif",
    "set_verbosity",
    "SelectionView",
    "as_result",
    "compare",
    "CompareResult",
    "Stabilized",
    "PurgedTimeSeriesSplit",
    "GroupPurgedTimeSeriesSplit",
    "ModelSelector",
    "ClassicFeatureCache",
    "build_classic_cache",
]


@pytest.mark.parametrize("name", EXPECTED_ALL)
def test_every_public_export_resolves(name):
    assert name in sift.__all__
    assert getattr(sift, name) is not None


ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "example",
    re.findall("```python\\n(.*?)\\n```", (ROOT / "README.md").read_text(), re.S),
    ids=lambda example: example.splitlines()[0],
)
def test_readme_python_examples_execute(example):
    exec(compile(example, "README.md", "exec"), {})


@pytest.fixture
def _restore_package_verbosity():
    sift.set_verbosity("info")
    yield
    sift.set_verbosity("info")


def test_set_verbosity_controls_info_debug_and_none(caplog, _restore_package_verbosity):
    caplog.set_level(logging.DEBUG)
    package_logger = logging.getLogger("sift")
    sift.set_verbosity("info")
    package_logger.debug("hidden-debug")
    package_logger.info("shown-info")
    sift.set_verbosity("debug")
    package_logger.debug("shown-debug")
    sift.set_verbosity(None)
    package_logger.info("hidden-info")
    messages = [record.getMessage() for record in caplog.records if record.name == "sift"]
    assert messages == ["shown-info", "shown-debug"]


def test_set_verbosity_rejects_unknown_levels(_restore_package_verbosity):
    with pytest.raises(ValueError, match="'info', 'debug', or None"):
        sift.set_verbosity("warning")


def test_compare_selector_pipeline_matches_sklearn_and_preserves_empty_folds():
    rng = np.random.default_rng(123)
    X = pd.DataFrame(rng.normal(size=(300, 5)), columns=list("abcde"))
    y = 3 * X["c"] + 0.1 * rng.normal(size=len(X))
    cv = KFold(3)

    def selector(k=1):
        return make_pipeline(StandardScaler(), SelectKBest(f_regression, k=k))

    expected = cross_val_score(make_pipeline(selector(), Ridge()), X, y, cv=cv)
    result = sift.compare({"pipeline": selector}, X, y, estimator=Ridge(), cv=cv)
    np.testing.assert_allclose(result.scores["score"], expected, atol=1e-10, rtol=0)
    assert result.summary["n_empty"].item() == 0
    assert result.selection_frequency.set_index("feature").loc["c", "frequency"] == 1

    with pytest.warns(UserWarning, match="No features were selected"):
        empty = sift.compare({"empty": lambda: selector(0)}, X, y, cv=cv)
    assert empty.summary["n_empty"].item() == 3
    assert (empty.scores["k"] == 0).all()


@pytest.mark.parametrize("routing", [False, True])
def test_compare_groups_split_only_for_pipeline_without_group_steps(routing):
    rng = np.random.default_rng(123)
    X = pd.DataFrame(rng.normal(size=(120, 5)), columns=list("abcde"))
    y = 3 * X["c"] + 0.1 * rng.normal(size=len(X))
    groups = rng.integers(0, 12, size=len(X))

    def selector():
        scale = ColumnTransformer(
            [("scale", StandardScaler(), list(X.columns))], verbose_feature_names_out=False
        )
        return make_pipeline(scale, SelectKBest(f_regression, k=1))

    cv = GroupKFold(3)
    expected = cross_val_score(
        make_pipeline(selector(), Ridge()), X, y, cv=list(cv.split(X, y, groups))
    )
    with config_context(enable_metadata_routing=routing):
        result = sift.compare(
            {"pipeline": selector}, X, y, estimator=Ridge(), cv=cv, groups=groups
        )
    np.testing.assert_allclose(result.scores["score"], expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("mode", ["cv", "in_sample_path"])
def test_compare_forwards_row_metadata_to_accepting_pipeline_steps(mode):
    rng = np.random.default_rng(123)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
    y = 3 * X["c"] + 0.1 * rng.normal(size=len(X))
    row = np.arange(len(X))
    seen = []

    class RowContextKBest(SelectKBest):
        def fit(self, X, y, sample_weight=None, groups=None, time=None):
            seen.append((sample_weight, groups, time))
            return super().fit(X, y)

    def selector():
        # A fixed-k SIFT filter rejects groups/time, so it must not get them.
        fixed_k = sift.CEFSPlusSelector(k=2, verbose=False)
        inner = make_pipeline(StandardScaler(), RowContextKBest(f_regression, k=3))
        return make_pipeline(inner.set_output(transform="pandas"), fixed_k)

    cv = GroupKFold(3)
    sift.compare(
        {"pipeline": selector}, X, y, cv=cv, mode=mode,
        groups=row, time=row + 100, sample_weight=row + 1.0,
    )
    expected = [train for train, _ in cv.split(X, groups=row)] if mode == "cv" else [row]
    assert len(seen) == len(expected)
    for (weight, groups, time), rows in zip(seen, expected):
        np.testing.assert_array_equal(groups, rows)
        np.testing.assert_array_equal(time, rows + 100)
        np.testing.assert_array_equal(weight, rows + 1.0)


def test_compare_rejects_ambiguous_pipeline_output_names():
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(30, 2)), columns=["a", "a"])

    def selector():
        return make_pipeline(StandardScaler(), SelectKBest(f_regression, k=1))

    # Newer sklearn rejects duplicate column names before compare() sees the output.
    message = "get_feature_names_out.*ambiguous|unique column names"
    with pytest.raises(ValueError, match=message):
        sift.compare({"pipeline": selector}, X, X.iloc[:, 0], cv=3)

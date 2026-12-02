"""Public imports, executable README examples and package logging."""

from __future__ import annotations

import logging
import pathlib
import re

import pytest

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

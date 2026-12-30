"""SIFT feature selection. Run ``python -m sift`` for the map of what exists and when to use it."""

from importlib import import_module
from typing import TYPE_CHECKING

from sift._logging import set_verbosity

__version__ = "2.4.0"

if TYPE_CHECKING:
    from sift.api import (
        ClassicFeatureCache,
        FeatureCache,
        KnockoffSelectionResult,
        build_cache,
        build_classic_cache,
        sample_knockoffs,
        select_cached,
        select_cefsplus,
        select_cefsplus_binary,
        select_fdr,
        select_jmi,
        select_jmim,
        select_mrmr,
    )
    from sift.boruta import BorutaResult, BorutaSelector, select_boruta, select_boruta_shap
    from sift.catboost import catboost_classif, catboost_regression, catboost_select
    from sift.importance import permutation_importance
    from sift.sampling import RowSample, SmartSamplerConfig, panel_config, sample_rows, smart_sample
    from sift.selection.auto_k import (
        AutoKConfig,
        compute_objective_for_path,
        select_k_auto,
        select_k_elbow,
        select_k_penalized_objective,
        select_k_posterior,
    )
    from sift.selection.auto_k_knockoff import select_k_knockoff_path
    from sift.selection.auto_k_resample import (
        bootstrap_paths,
        null_objective_paths,
        select_k_perm_gap,
        select_k_stability,
    )
    from sift.selection.auto_k_stop import (
        path_gain_pvalues,
        select_k_changepoint,
        select_k_chi2_stop,
        select_k_forward_stop,
    )
    from sift.selection.auto_k_xfit import (
        gaussian_cv_curves,
        select_k_gaussian_cv,
        select_k_xfit_objective,
        xfit_objective_curves,
    )
    from sift.selection.bayes import select_bayes
    from sift.selection.compare import CompareResult, compare
    from sift.selection.model_selector import ModelSelector
    from sift.selection.path_eval import FeaturePathEvaluationResult, evaluate_feature_path
    from sift.selection.purged_cv import GroupPurgedTimeSeriesSplit, PurgedTimeSeriesSplit
    from sift.selection.result import FilterSelectionResult
    from sift.selection.stabilized import Stabilized
    from sift.selection.view import SelectionView, as_result
    from sift.selectors import (
        CEFSPlusBinarySelector,
        CEFSPlusSelector,
        JMIMSelector,
        JMISelector,
        KnockoffSelector,
        MRMRSelector,
    )
    from sift.stability import StabilitySelector, stability_classif, stability_regression

# Where each public name lives. Names load on first use, so that ``python -m sift`` and a bare
# ``import sift`` do not wait for numba, scikit-learn or CatBoost.
_HOME = {
    name: module
    for module, names in {
        "sift.api": "ClassicFeatureCache FeatureCache KnockoffSelectionResult build_cache build_classic_cache"
        " sample_knockoffs select_cached select_cefsplus select_cefsplus_binary select_fdr select_jmi"
        " select_jmim select_mrmr",
        "sift.boruta": "BorutaResult BorutaSelector select_boruta select_boruta_shap",
        "sift.catboost": "catboost_classif catboost_regression catboost_select",
        "sift.importance": "permutation_importance",
        "sift.sampling": "RowSample SmartSamplerConfig panel_config sample_rows smart_sample",
        "sift.selection.auto_k": "AutoKConfig compute_objective_for_path select_k_auto select_k_elbow"
        " select_k_penalized_objective select_k_posterior",
        "sift.selection.auto_k_knockoff": "select_k_knockoff_path",
        "sift.selection.auto_k_resample": "bootstrap_paths null_objective_paths select_k_perm_gap"
        " select_k_stability",
        "sift.selection.auto_k_stop": "path_gain_pvalues select_k_changepoint select_k_chi2_stop"
        " select_k_forward_stop",
        "sift.selection.auto_k_xfit": "gaussian_cv_curves select_k_gaussian_cv select_k_xfit_objective"
        " xfit_objective_curves",
        "sift.selection.bayes": "select_bayes",
        "sift.selection.compare": "CompareResult compare",
        "sift.selection.model_selector": "ModelSelector",
        "sift.selection.path_eval": "FeaturePathEvaluationResult evaluate_feature_path",
        "sift.selection.purged_cv": "GroupPurgedTimeSeriesSplit PurgedTimeSeriesSplit",
        "sift.selection.result": "FilterSelectionResult",
        "sift.selection.stabilized": "Stabilized",
        "sift.selection.view": "SelectionView as_result",
        "sift.selectors": "CEFSPlusBinarySelector CEFSPlusSelector JMIMSelector JMISelector KnockoffSelector"
        " MRMRSelector",
        "sift.stability": "StabilitySelector stability_classif stability_regression",
    }.items()
    for name in names.split()
}
# Submodules that ``import sift`` alone has always made reachable as attributes.
_SUBMODULES = frozenset(
    "api boruta boruta_helpers estimators importance sampling scoring selection selectors stability".split()
)


def __getattr__(name):
    if name in _HOME:
        value = getattr(import_module(_HOME[name]), name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        return import_module(f"sift.{name}")
    raise AttributeError(f"module 'sift' has no attribute '{name}'")


def __dir__():
    return sorted({*globals(), *__all__, *_SUBMODULES})


__all__ = [
    "__version__",
    "FeatureCache",
    "build_cache",
    "KnockoffSelectionResult",
    "sample_knockoffs",
    "select_bayes",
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

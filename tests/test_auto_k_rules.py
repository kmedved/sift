"""Automatic subset size selection, objective curves and stopping rules."""

from __future__ import annotations

import dataclasses
import math
import pickle
import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from scipy.special import digamma
from scipy.stats import f, kstest

import sift
import sift.experimental as experimental
import sift.selection.auto_k as auto_k_module
import sift.selection.auto_k_knockoff as auto_k_knockoff
import sift.selection.auto_k_resample as auto_k_resample
import sift.selection.auto_k_xfit as auto_k_xfit
import sift.selection.filter_auto_k as filter_auto_k
from sift import (
    AutoKConfig,
    build_cache,
    compute_objective_for_path,
    select_cefsplus,
    select_cefsplus_binary,
    select_jmi,
    select_jmim,
    select_k_elbow,
    select_mrmr,
)
from sift.estimators.copula import gaussian_mi_from_corr
from sift.selection.auto_k import (
    choose_k_from_score_curve,
    select_k_auto,
    select_k_penalized_objective,
    select_k_posterior,
    validate_auto_k_config,
)
from sift.selection.auto_k_knockoff import select_k_knockoff_path
from sift.selection.auto_k_nested import NestedAutoKFold, select_k_nested
from sift.selection.auto_k_options import (
    AutoKObjectiveOptions,
    AutoKPermutationOptions,
    AutoKTestOptions,
)
from sift.selection.auto_k_resample import (
    bootstrap_paths,
    null_objective_paths,
    select_k_perm_gap,
    select_k_stability,
)
from sift.selection.auto_k_stop import (
    path_gain_pvalues,
    select_k_changepoint,
    select_k_forward_stop,
)
from sift.selection.auto_k_xfit import select_k_xfit_objective
from sift.selection.cefsplus import cefsplus_loop_with_objective, select_cached
from sift.selection.filter_auto_k_common import _cluster_design_effects


def test_fixed_k_rejects_auto_k_split_metadata(contract_data):
    with pytest.raises(ValueError, match="groups and time"):
        sift.select_mrmr(
            contract_data.X,
            contract_data.y,
            k=2,
            groups=np.arange(len(contract_data.y)),
            task="regression",
        )


EXPERIMENTAL_NAMES = [
    "FeaturePathEvaluationResult",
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
]


def test_autok_presets_are_exact_flat_configs():
    assert AutoKConfig.default() == AutoKConfig(k_method="auto")
    assert AutoKConfig.predictive() == AutoKConfig(
        k_method="gaussian_cv", strategy="kfold", selection_rule="best", xfit_folds=5
    )
    assert AutoKConfig.predictive(strategy="group_cv", rule="one_se", n_folds=7) == AutoKConfig(
        k_method="gaussian_cv", strategy="group_cv", selection_rule="one_se", xfit_folds=7
    )
    assert AutoKConfig.discovery(alpha=0.1) == AutoKConfig(
        k_method="chi2_stop", min_k=0, alpha=0.1
    )
    assert AutoKConfig.downstream("group_cv", "rmse", "best") == AutoKConfig(
        k_method="evaluate", strategy="group_cv", metric="rmse", selection_rule="best"
    )
    with pytest.raises(ValueError, match="kfold.*gaussian_cv"):
        AutoKConfig.downstream("kfold", "rmse", "best")


def test_group_views_are_frozen_snapshots_and_builder_rejects_ambiguity():
    config = AutoKConfig(alpha=0.1)
    view = config.test
    with pytest.raises(dataclasses.FrozenInstanceError):
        view.alpha = 0.2
    config.alpha = 0.3
    assert view.alpha == 0.1
    assert config.test.alpha == 0.3
    with pytest.raises(ValueError, match="both.*perm"):
        AutoKConfig.from_groups(
            k_method="perm_gap", perm=AutoKPermutationOptions(perm_B=7), perm_B=8
        )
    with pytest.raises(TypeError, match="Unknown AutoKConfig field"):
        AutoKConfig.from_groups(k_method="auto", unknown_option=True)
    with pytest.raises(TypeError, match="objective must be AutoKObjectiveOptions"):
        AutoKConfig.from_groups(k_method="auto", objective=AutoKTestOptions())
    with pytest.raises(TypeError, match="unexpected keyword argument 'objective'"):
        AutoKConfig(objective=AutoKObjectiveOptions())


def test_experimental_import_forms_and_missing_name_contract():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        namespace: dict[str, object] = {}
        exec("from sift.experimental import select_k_posterior", namespace)
    assert namespace["select_k_posterior"] is sift.select_k_posterior
    assert len(caught) == 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        namespace = {}
        exec("from sift.experimental import *", namespace)
    assert {name for name in namespace if not name.startswith("__")} == set(EXPERIMENTAL_NAMES)
    assert len(caught) == len(EXPERIMENTAL_NAMES)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(AttributeError, match="missing_name"):
            getattr(experimental, "missing_name")
    assert caught == []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exec("from sift import *", {})
    assert caught == []
    with pytest.warns(FutureWarning):
        result_type = experimental.FeaturePathEvaluationResult
    assert pickle.loads(pickle.dumps(result_type)) is sift.FeaturePathEvaluationResult


def _regression_data(n: int = 240):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    y = X["f0"] + 0.5 * X["f1"] + rng.normal(scale=0.5, size=n)
    return (X, y)


def _collinear_table(signal: bool):
    """Twenty factors with six near copies each; the first four carry the signal."""
    rng = np.random.default_rng(1)
    latent = rng.normal(size=(1000, 20))
    values = np.repeat(latent, 6, axis=1) + 0.23 * rng.normal(size=(1000, 120))
    X = pd.DataFrame(values, columns=[f"f{i // 6}_{i % 6}" for i in range(120)])
    y = rng.normal(size=1000) + (latent[:, :4] @ [1.0, -0.8, 0.7, 0.6] if signal else 0.0)
    return X, y, {"groups": np.repeat(np.arange(50), 20), "time": np.arange(1000)}


@pytest.mark.parametrize("select", [select_cefsplus, select_cefsplus_binary])
@pytest.mark.parametrize("container", [pd.DataFrame, np.asarray])
def test_a_config_with_bounds_only_caps_the_router(select, container):
    def picked(signal, config):
        X, y, context = _collinear_table(signal)
        y = (y > 0).astype(int) if select is select_cefsplus_binary else y
        return select(container(X), y, k="auto", auto_k_config=config, verbose=False, **context)

    config = AutoKConfig(max_k=60)
    with pytest.warns(UserWarning, match="selected 0 features"):
        assert picked(False, config) == []
    found = picked(True, config)
    assert found == picked(True, AutoKConfig(k_method="auto", max_k=60)) == picked(True, None)
    columns = list(_collinear_table(True)[0])
    factors = {(name if container is pd.DataFrame else columns[int(name[1:])]).split("_")[0] for name in found}
    assert factors == {"f0", "f1", "f2", "f3"}


@pytest.mark.parametrize("select", [select_cefsplus, select_cefsplus_binary])
def test_router_names_the_held_out_settings_it_does_not_read(select):
    X, y = _regression_data()
    y = (y > 0).astype(int) if select is select_cefsplus_binary else y
    context = {"groups": np.repeat(np.arange(24), 10), "verbose": False}
    metric = "logloss" if select is select_cefsplus_binary else "mae"
    config = AutoKConfig(strategy="group_cv", metric=metric, min_k=1, max_k=4)
    with pytest.warns(UserWarning, match="sets metric, strategy, but k_method='auto'.*'evaluate'"):
        select(X, y, k="auto", auto_k_config=config, **context)
    select(X, y, k="auto", auto_k_config=dataclasses.replace(config, k_method="evaluate"), **context)


def test_gaussian_mrmr_router_reads_the_strategy_but_not_the_metric():
    X, y = _regression_data()
    options = {"task": "regression", "estimator": "gaussian", "groups": np.repeat(np.arange(24), 10)}
    config = AutoKConfig(strategy="group_cv", min_k=1, max_k=4)
    result = select_mrmr(X, y, k="auto", auto_k_config=config, return_result=True, verbose=False, **options)
    assert result.diagnostics_["auto_k"]["auto_routing"]["chosen"] == "gaussian_cv"
    with pytest.warns(UserWarning, match="sets metric, but"):
        select_mrmr(X, y, k="auto", auto_k_config=dataclasses.replace(config, metric="mae"), verbose=False, **options)


@pytest.mark.parametrize("weights", [None, np.linspace(0.5, 1.5, 240)])
def test_without_a_router_auto_means_evaluate(weights):
    X, y = _regression_data()
    time = np.arange(len(y))
    auto = AutoKConfig(min_k=1, max_k=4)
    evaluate = dataclasses.replace(auto, k_method="evaluate")

    def runs(config):
        nested = dataclasses.replace(config, auto_k_mode="nested")
        fit = {"time": time, "sample_weight": weights}
        return (
            select_mrmr(X, y, k="auto", task="regression", auto_k_config=config, verbose=False, **fit),
            select_jmi(X, y, k="auto", task="regression", auto_k_config=config, verbose=False, **fit),
            select_k_auto(X, y.to_numpy(), list(X), config, **fit)[:2],
            sift.MRMRSelector(k="auto", auto_k_config=config, verbose=False).fit(X, y, **fit).selected_features_,
            sift.CEFSPlusSelector(k="auto", auto_k_config=nested, verbose=False).fit(X, y, **fit).selected_features_,
        )

    assert runs(auto) == runs(evaluate)


def test_shuffled_gaussian_cv_rejects_a_missing_seed():
    X, y = _regression_data()
    config = AutoKConfig(k_method="gaussian_cv", strategy="kfold", random_state=None)
    with pytest.raises(ValueError, match="random_state.*gaussian_cv.*kfold"):
        select_cefsplus(X, y, k="auto", time=np.arange(len(y)), auto_k_config=config)


@pytest.mark.filterwarnings(
    "ignore:consensus auto-k methods disagree by more than 2x:UserWarning"
)
def test_consensus_replays_integer_seeds():
    X, y = _regression_data()
    methods = ("ebic", "perm_gap", "gaussian_cv", "stability")

    def run(seed):
        config = AutoKConfig(
            k_method="consensus",
            consensus_methods=methods,
            random_state=seed,
            perm_B=6,
            boot_B=6,
        )
        result = select_cefsplus(X, y, k="auto", auto_k_config=config, return_result=True)
        votes = result.diagnostics_["auto_k_diagnostics"]
        return (result.selected_features, votes[["method", "k_hat"]].to_dict("list"))

    assert run(-1) == run(2**32 - 1)
    assert run(2**32 + 7) == run(7)
    assert run(True) == run(1)
    assert run(np.uint64(7)) == run(7)
    assert run(Decimal(7)) == run(7.0) == run(np.array(7)) == run(7)


def test_weighted_multi_target_auto_k_uses_supported_ebic_route():
    rng = np.random.default_rng(9)
    n, p = (200, 8)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    Y = np.column_stack(
        [X["f0"] + 0.4 * rng.normal(size=n), 0.8 * X["f1"] + 0.4 * rng.normal(size=n)]
    )
    weights = np.linspace(0.2, 5.0, n)
    result = select_cefsplus(
        X, Y, k="auto", sample_weight=weights, verbose=False, return_result=True
    )
    route = result.diagnostics_["auto_k"]["auto_routing"]
    assert route["chosen"] == "penalized_objective"
    assert route["objective_penalty"] == "ebic"
    assert route["reason"] == "heavy_weight_skew_multi_target_ebic"
    assert {"f0", "f1"} & set(result.selected_features)


def test_auto_k_config_loads_from_its_historical_pickle_path():
    config = AutoKConfig(min_k=2, alpha=0.2)
    assert pickle.loads(pickle.dumps(config)) == config
    assert pickle.loads(b"csift.selection.auto_k\nAutoKConfig\n.") is AutoKConfig


def test_compute_objective_for_path_cached_uncached_and_errors() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("abcd"))
    y = (X["a"] + 0.7 * X["b"] + 0.2 * rng.normal(size=80)).to_numpy()
    cached = build_cache(X, compute_Rxx=True, subsample=None)
    uncached = build_cache(X, compute_Rxx=False, subsample=None)
    cached_obj = compute_objective_for_path(cached, y, ["a", "b", "c"])
    uncached_obj = compute_objective_for_path(uncached, y, ["a", "b", "c"])
    assert cached_obj.shape == (3,)
    assert cached_obj.dtype == np.float64
    assert np.isfinite(cached_obj).all()
    assert np.all(np.diff(cached_obj) >= -1e-12)
    np.testing.assert_allclose(cached_obj, uncached_obj, atol=1e-10)
    assert compute_objective_for_path(cached, y, ["missing"]).size == 0
    assert compute_objective_for_path(cached, y, []).size == 0
    int_path_obj = compute_objective_for_path(cached, y, [0, 1])
    assert int_path_obj.shape == (2,)
    with pytest.raises(ValueError, match="cache was built from 80 rows"):
        compute_objective_for_path(cached, y[:-1], ["a", "b"])


def test_ebic_penalty_uses_kish_by_default_and_requires_candidates():
    objective = np.array([0.08, 0.12, 0.13])
    weights = np.array([10.0, 1.0, 1.0, 1.0])
    bic_cfg = AutoKConfig(
        k_method="penalized_objective", objective_penalty="bic", min_k=1, max_k=3
    )
    ebic_cfg = AutoKConfig(
        k_method="penalized_objective", objective_penalty="ebic", min_k=0, max_k=3
    )
    _bic_k, bic_diag = select_k_penalized_objective(
        objective,
        bic_cfg,
        objective_scale="n_eff",
        n_samples=len(weights),
        sample_weight=weights,
    )
    assert bic_diag["n_eff_source"].iloc[0] == "selector_weight_sum"
    with pytest.raises(ValueError, match="n_candidates"):
        select_k_penalized_objective(
            objective,
            ebic_cfg,
            objective_scale="n_eff",
            n_samples=len(weights),
            sample_weight=weights,
        )
    _ebic_k, ebic_diag = select_k_penalized_objective(
        objective,
        ebic_cfg,
        objective_scale="n_eff",
        n_samples=len(weights),
        sample_weight=weights,
        n_candidates=10,
    )
    assert ebic_diag["k"].tolist()[0] == 0
    assert ebic_diag["n_eff_source"].iloc[0] == "kish"
    assert ebic_diag["penalty_kind"].iloc[0] == "ebic"
    assert ebic_diag["n_candidates"].iloc[0] == 10
    assert np.isfinite(ebic_diag["ebic_gamma"].iloc[0])


def test_ebic_ric_arithmetic_and_gamma_monotonicity():
    ks = np.arange(0, 6, dtype=np.int64)
    expected = np.array([math.log(math.comb(10, int(k))) for k in ks])
    np.testing.assert_allclose(auto_k_module._log_comb(10, ks), expected)
    auto_cfg = AutoKConfig(
        k_method="penalized_objective", objective_penalty="ebic", ebic_gamma="auto"
    )
    gamma = auto_k_module._resolve_ebic_gamma(auto_cfg, n_eff=50.0, n_candidates=1000)
    assert gamma == pytest.approx(1.0 - np.log(50.0) / (2.0 * np.log(1000.0)))
    assert auto_k_module._resolve_ebic_gamma(auto_cfg, n_eff=1000000.0, n_candidates=10) == 0.0
    objective = np.cumsum(np.array([0.2, 0.16, 0.1, 0.05, 0.025, 0.018, 0.012, 0.009]))
    selected_by_gamma = []
    for gamma_value in (0.0, 0.5, 1.0):
        cfg = AutoKConfig(
            k_method="penalized_objective",
            objective_penalty="ebic",
            ebic_gamma=gamma_value,
            min_k=0,
            max_k=len(objective),
        )
        k_hat, _diag = select_k_penalized_objective(
            objective,
            cfg,
            objective_scale="n_eff",
            n_samples=50,
            sample_weight=np.ones(50),
            n_candidates=100,
            max_k=len(objective),
        )
        selected_by_gamma.append(k_hat)
    assert selected_by_gamma == sorted(selected_by_gamma, reverse=True)
    ric_cfg = AutoKConfig(
        k_method="penalized_objective", objective_penalty="ric", min_k=0, max_k=len(objective)
    )
    ric_k, ric_diag = select_k_penalized_objective(
        objective,
        ric_cfg,
        objective_scale="n_eff",
        n_samples=50,
        sample_weight=np.ones(50),
        n_candidates=100,
        max_k=len(objective),
    )
    assert ric_diag["penalty_kind"].iloc[0] == "ric"
    assert ric_diag["penalty_weight"].iloc[0] == pytest.approx(2.0 * np.log(100.0))
    assert ric_k <= selected_by_gamma[0]


def test_k_posterior_map_matches_ebic_argmax_and_reports_hpd():
    objective = np.array([0.2, 0.35, 0.37, 0.371])
    weights = np.ones(80)
    ebic_cfg = AutoKConfig(
        k_method="penalized_objective", objective_penalty="ebic", min_k=0, max_k=4
    )
    post_cfg = AutoKConfig(k_method="k_posterior", min_k=0, max_k=4, posterior_level=0.9)
    ebic_k, _ebic_diag = select_k_penalized_objective(
        objective,
        ebic_cfg,
        objective_scale="n_eff",
        n_samples=len(weights),
        sample_weight=weights,
        n_candidates=20,
    )
    post_k, post_diag = select_k_posterior(
        objective,
        post_cfg,
        objective_scale="n_eff",
        n_samples=len(weights),
        sample_weight=weights,
        n_candidates=20,
    )
    assert post_k == ebic_k
    np.testing.assert_allclose(post_diag["post"].sum(), 1.0)
    assert post_diag["selected"].sum() == 1
    assert post_diag["in_hpd"].any()
    assert 0.0 <= post_diag["p_zero"].iloc[0] <= 1.0
    floor_cfg = AutoKConfig(k_method="k_posterior", min_k=2, max_k=4)
    floor_k, floor_diag = select_k_posterior(
        objective,
        floor_cfg,
        objective_scale="n_eff",
        n_samples=len(weights),
        sample_weight=weights,
        n_candidates=20,
    )
    assert floor_k >= 2
    assert floor_diag["k"].tolist()[0] == 0
    assert 1 not in floor_diag["k"].tolist()
    assert floor_diag["effective_min_k"].iloc[0] == 2
    assert not bool(floor_diag.loc[floor_diag["k"] == 0, "selected"].iloc[0])
    assert 0.0 <= floor_diag["p_zero"].iloc[0] <= 1.0
    hpd_floor_cfg = AutoKConfig(
        k_method="k_posterior", min_k=2, max_k=4, posterior_pick="smallest_in_hpd"
    )
    hpd_floor_k, hpd_floor_diag = select_k_posterior(
        np.zeros(4),
        hpd_floor_cfg,
        objective_scale="n_eff",
        n_samples=len(weights),
        sample_weight=weights,
        n_candidates=20,
    )
    assert hpd_floor_k >= 2
    assert not bool(hpd_floor_diag.loc[hpd_floor_diag["k"] == 0, "in_hpd"].iloc[0])


def test_path_gain_pvalues_match_f_sidak_formula():
    gain = 0.05
    n_eff = 100.0
    p_candidates = 10
    objective = np.array([gain])
    pvals = path_gain_pvalues(objective, n_eff=n_eff, p_candidates=p_candidates)
    nu = n_eff - 2.0
    F_stat = nu * np.expm1(gain)
    p_single = f.sf(F_stat, 1.0, nu)
    expected = 1.0 - (1.0 - p_single) ** p_candidates
    np.testing.assert_allclose(pvals[0], expected)


def test_path_gain_pvalues_are_uniform_under_exact_single_null():
    rng = np.random.default_rng(123)
    pvals = []
    for _ in range(200):
        Z = rng.normal(size=(500, 1))
        zy = rng.normal(size=500)
        Z = (Z - Z.mean(axis=0)) / Z.std(axis=0)
        zy = (zy - zy.mean()) / zy.std()
        r = np.array([float(np.mean(Z[:, 0] * zy))])
        _path, objective = cefsplus_loop_with_objective(
            np.eye(1), r, 1, gaussian_mi_from_corr(r), shrink=0.0
        )
        pvals.append(path_gain_pvalues(objective, n_eff=500.0, p_candidates=1)[0])
    ks = kstest(np.asarray(pvals), "uniform")
    assert ks.pvalue > 0.01
    assert np.mean(pvals) == pytest.approx(0.5, abs=0.08)


def test_path_gain_pvalues_match_residual_partial_correlation_path():
    rng = np.random.default_rng(44)
    n = 250
    Z = rng.normal(size=(n, 4))
    Z = (Z - Z.mean(axis=0)) / Z.std(axis=0)
    zy = 0.8 * Z[:, 2] + 0.4 * Z[:, 0] + rng.normal(size=n)
    zy = (zy - zy.mean()) / zy.std()
    R = np.corrcoef(Z, rowvar=False)
    r = Z.T @ zy / n
    path, objective = cefsplus_loop_with_objective(
        R, r, 3, gaussian_mi_from_corr(r), shrink=0.0
    )
    gains = np.diff(np.concatenate(([0.0], objective)))
    expected_p = []
    expected_gain = []
    prev: list[int] = []
    for step, feature_idx in enumerate(path, start=1):
        y_resid = zy.copy()
        x_resid = Z[:, int(feature_idx)].copy()
        if prev:
            X_prev = Z[:, prev]
            y_resid = zy - X_prev @ np.linalg.lstsq(X_prev, zy, rcond=None)[0]
            x_resid = (
                Z[:, int(feature_idx)]
                - X_prev @ np.linalg.lstsq(X_prev, Z[:, int(feature_idx)], rcond=None)[0]
            )
        rho = float(np.corrcoef(x_resid, y_resid)[0, 1])
        gain = -np.log1p(-(rho * rho))
        nu = n - step - 1.0
        p_single = f.sf(nu * np.expm1(gain), 1.0, nu)
        m_eff = 4 - step + 1.0
        expected_gain.append(gain)
        expected_p.append(-np.expm1(m_eff * np.log1p(-p_single)))
        prev.append(int(feature_idx))
    np.testing.assert_allclose(gains, expected_gain, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        path_gain_pvalues(objective, n_eff=float(n), p_candidates=4),
        expected_p,
        rtol=1e-10,
        atol=1e-12,
    )


def test_forward_stop_gap_and_changepoint_hand_built_rules():
    n_eff = 120.0
    target_p = np.array([0.01, 0.2, 0.8], dtype=np.float64)
    gains = []
    for step, p_value in enumerate(target_p, start=1):
        nu = n_eff - step - 1.0
        gains.append(float(np.log1p(f.isf(p_value, 1.0, nu) / nu)))
    objective = np.cumsum(gains)
    low_k, low_diag = select_k_forward_stop(
        objective,
        AutoKConfig(k_method="forward_stop", min_k=0, max_k=3, alpha=0.1),
        n_eff=n_eff,
        p_candidates=1,
    )
    high_k, high_diag = select_k_forward_stop(
        objective,
        AutoKConfig(k_method="forward_stop", min_k=0, max_k=3, alpha=0.2),
        n_eff=n_eff,
        p_candidates=1,
    )
    assert low_k == 1
    assert high_k == 2
    np.testing.assert_allclose(low_diag["p_max"], target_p)
    np.testing.assert_allclose(high_diag["p_max"], target_p)
    gap_cfg = AutoKConfig(k_method="perm_gap", min_k=0, max_k=3, gap_rule="tibshirani")
    gap_k, gap_diag = select_k_perm_gap(
        np.array([4.0, 4.0, 4.0]), np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]), gap_cfg
    )
    assert gap_k == 1
    assert gap_diag.loc[gap_diag["selected"], "k"].tolist() == [1]
    with pytest.warns(UserWarning, match="noise floor was not reached"):
        cp_k, cp_diag = select_k_changepoint(
            np.cumsum(np.full(40, 0.1)),
            AutoKConfig(k_method="changepoint", min_k=0, max_k=40, floor_window=10),
            objective_scale=100.0,
            n_eff=200.0,
            p_candidates=100,
        )
    assert cp_k == 40
    assert bool(cp_diag["floor_not_reached"].iloc[0])


def test_changepoint_rejects_greedy_null_above_depleted_tail():
    objective = np.cumsum(np.geomspace(8.0, 0.2, 60) / 4000)
    cfg = AutoKConfig(k_method="changepoint", min_k=0, max_k=60)
    k, diag = select_k_changepoint(
        objective, cfg, objective_scale=4000, n_eff=4000, p_candidates=100
    )
    assert diag["log_scaled_gain"].iloc[0] > diag["threshold"].iloc[0]
    assert not diag["exceeds"].any()
    assert k == 0


def test_changepoint_checks_unsmoothed_gain_at_each_rank():
    # 14 clears the envelope at rank 3 but not rank 1. The median at rank 2
    # is also 14, but the actual gain there is only 8.
    objective = np.cumsum(np.r_[14, 8, 14, np.full(17, 0.1)] / 1000)
    cfg = AutoKConfig(k_method="changepoint", min_k=0, max_k=20)
    k, diag = select_k_changepoint(
        objective, cfg, objective_scale=1000, n_eff=1000, p_candidates=100
    )
    assert diag["exceeds"].iloc[:3].tolist() == [False, False, True]
    assert k == 3


def test_changepoint_applies_min_k_after_last_exceedance():
    objective = np.cumsum(np.r_[0.3, 0.3, np.full(38, 0.0001)])
    cfg = AutoKConfig(k_method="changepoint", min_k=5, max_k=40)
    k, diag = select_k_changepoint(
        objective, cfg, objective_scale=1000, n_eff=1000, p_candidates=100
    )
    assert diag.loc[diag["exceeds"], "k"].tolist() == [1, 2]
    assert k == 5
    assert diag.loc[diag["selected"], "k"].tolist() == [5]


def test_perm_gap_can_select_zero_when_real_curve_stays_under_null():
    objective = np.array([0.1, 0.2])
    nulls = np.array([[0.2, 0.4], [0.3, 0.5]])
    cfg = AutoKConfig(k_method="perm_gap", min_k=0, max_k=2, gap_rule="argmax")
    k_hat, diag = select_k_perm_gap(objective, nulls, cfg)
    assert k_hat == 0
    assert diag["k"].tolist()[0] == 0
    assert diag.loc[diag["selected"], "k"].tolist() == [0]


def test_perm_gap_gain_envelope_handles_single_null_replicate():
    objective = np.array([0.1, 0.2])
    nulls = np.array([[0.2, 0.4]])
    cfg = AutoKConfig(
        k_method="perm_gap",
        min_k=0,
        max_k=2,
        perm_B=1,
        gap_rule="gain_envelope",
        stop_patience=2,
    )
    k_hat, diag = select_k_perm_gap(objective, nulls, cfg)
    assert k_hat == 0
    assert np.isfinite(diag["gap_se"]).all()
    assert diag.loc[diag["selected"], "k"].tolist() == [0]


def test_gaussian_cv_validation_constant_matches_direct_weighted_mse():
    rng = np.random.default_rng(0)
    w = rng.uniform(0.5, 1.5, 500)
    a, b, noise = rng.normal(size=(3, 500))
    b[400:] = 0.0
    y = 0.95 * a + 0.75 * b + noise
    cache = build_cache(np.column_stack([a, b]), sample_weight=w, subsample=None)
    config = AutoKConfig(
        k_method="gaussian_cv", strategy="time_holdout", val_frac=0.2,
        min_k=1, max_k=2, xfit_ridge=0.001, selection_rule="best",
    )
    curves = sift.gaussian_cv_curves(
        cache, y, config=config, time=np.arange(500), top_m=2, corr_prune=None, method="cefsplus",
    )

    # Fit the two-feature ridge model and score its predictions row by row.
    ranks = np.column_stack([cache.Z, auto_k_xfit._cache_target_ranks(cache, y)])
    train = auto_k_xfit.local_standardize(ranks[:400], w[:400])
    val = auto_k_xfit.local_standardize(ranks[400:], w[400:])
    X = train[:, :2]
    XtW = X.T * (w[:400] / w[:400].sum())
    beta = np.linalg.solve(XtW @ X + config.xfit_ridge * np.eye(2), XtW @ train[:, 2])
    mse = np.average((val[:, 2] - val[:, :2] @ beta) ** 2, weights=w[400:])
    assert curves.loc[curves.k == 2, "score_mean"].item() == pytest.approx(mse, abs=1e-6)
    assert sift.select_k_gaussian_cv(curves, config)[0] == 2


def test_xfit_objective_uses_one_se_default_and_null_guard():
    curves = pd.DataFrame(
        {
            "k": [1, 2, 3],
            "score_mean": [2.0, 2.1, 2.2],
            "score_se": [0.5, 0.5, 0.5],
            "score": [2.0, 2.1, 2.2],
            "n_splits": [3, 3, 3],
        }
    )
    cfg = AutoKConfig(k_method="xfit_objective", min_k=1, max_k=3, selection_rule="best")
    k_hat, diag = select_k_xfit_objective(curves, cfg)
    assert k_hat == 1
    assert diag["selection_rule_effective"].iloc[0] == "one_se"
    assert diag["selection_rule_requested"].iloc[0] == "best"
    null_curves = curves.copy()
    null_curves["score_mean"] = [0.01, 0.02, 0.03]
    null_cfg = AutoKConfig(k_method="xfit_objective", min_k=0, max_k=3)
    null_k, null_diag = select_k_xfit_objective(null_curves, null_cfg)
    assert null_k == 0
    assert null_diag["stopped_by"].iloc[0] == "null_guard"
    assert null_diag["null_guard_z"].iloc[0] == 2.5
    assert not null_diag["selected"].any()


def test_xfit_null_debias_matches_digamma_drift():
    rng = np.random.default_rng(789)
    for nu in (30, 100, 400):
        r2 = rng.beta(0.5, nu / 2.0, size=5000)
        null_gains = -np.log1p(-r2)
        expected = digamma((nu + 1.0) / 2.0) - digamma(nu / 2.0)
        assert float(np.mean(null_gains)) == pytest.approx(float(expected), abs=0.002)
    n_eff = 80.0
    ks = np.arange(1, 6, dtype=np.float64)
    nu = n_eff - ks - 1.0
    drift = digamma((nu + 1.0) / 2.0) - digamma(nu / 2.0)
    debiased = auto_k_xfit._xfit_scores(np.cumsum(drift), n_eff_val=n_eff)
    np.testing.assert_allclose(debiased, np.zeros(5), atol=1e-12)


def test_knockoff_path_and_stability_helpers_smoke():
    rng = np.random.default_rng(999)
    X = pd.DataFrame(rng.normal(size=(100, 8)), columns=[f"x{i}" for i in range(8)])
    y = 1.2 * X["x0"].to_numpy() + rng.normal(scale=0.5, size=100)
    cache = build_cache(X, subsample=None, compute_Rxx=True)
    knock_cfg = AutoKConfig(
        k_method="knockoff_path", min_k=0, max_k=4, knockoff_q=0.5, random_state=11
    )
    selected_valid, k_hat, knock_diag = select_k_knockoff_path(cache, y, knock_cfg, top_m=8)
    assert k_hat == len(selected_valid)
    assert {"label", "fdp_hat", "q"} <= set(knock_diag.columns)
    assert "corr_prune_disabled" in knock_diag.columns
    assert bool(knock_diag["corr_prune_disabled"].iloc[0])
    paths = bootstrap_paths(
        cache, y, B=3, max_k=4, boot_mode="bayes", top_m=8, corr_prune="auto", random_state=12
    )
    stab_cfg = AutoKConfig(k_method="stability", min_k=1, max_k=4, boot_B=3)
    stab_k, stab_diag = select_k_stability(paths, len(cache.valid_cols), stab_cfg)
    assert 0 <= stab_k <= 4
    assert {"phi", "mean_jaccard", "boot_B"} <= set(stab_diag.columns)


def test_knockoff_pair_table_seqstep_hand_computation():
    selected, diag = auto_k_knockoff._knockoff_prefix_table(
        np.array([0, 4, 2, 3], dtype=np.int64),
        np.array([0.9, 0.4, 0.3, 0.2], dtype=np.float64),
        np.array([10, 11, 12], dtype=np.int64),
        np.arange(20, dtype=np.int64) + 100,
        q=1.0,
        max_k=3,
    )
    assert selected.tolist() == [10, 12]
    assert diag["label"].tolist() == [1, -1, 1]
    assert diag["fdp_hat"].tolist() == pytest.approx([1.0, 2.0, 1.0])
    assert diag["selected"].tolist() == [True, False, True]
    capped, capped_diag = auto_k_knockoff._knockoff_prefix_table(
        np.array([0, 4, 2], dtype=np.int64),
        np.ones(3, dtype=np.float64),
        np.array([10, 11, 12], dtype=np.int64),
        np.arange(20, dtype=np.int64),
        q=1.0,
        max_k=1,
    )
    assert capped.tolist() == [10]
    assert capped_diag["selected"].tolist() == [True, False, False]


def test_knockoff_path_later_signals_cannot_justify_a_capped_discovery():
    pairs = np.arange(10)
    selected, diag = auto_k_knockoff._knockoff_prefix_table(
        pairs, np.ones(10), pairs, pairs, q=0.1, max_k=1
    )
    assert selected.size == 0
    assert not diag["selected"].any()
    np.testing.assert_allclose(diag["fdp_hat"], 1 / np.arange(1, 11))


def test_knockoff_path_rank_cap_counts_knockoff_wins():
    # Ranks 2 and 5 pass, but the knockoff at rank 3 counts toward the cap.
    selected, diag = auto_k_knockoff._knockoff_prefix_table(
        np.array([0, 1, 7, 3, 4]), np.ones(5), np.arange(5), np.arange(5), q=0.5, max_k=4
    )
    assert selected.tolist() == [0, 1]
    assert diag["selected"].tolist() == [True, True, False, False, False]


def test_stability_pi_threshold_uses_phi_null_guard():
    paths = [
        np.array([0, 1], dtype=np.int64),
        np.array([0, 2], dtype=np.int64),
        np.array([1, 2], dtype=np.int64),
    ]
    cfg = AutoKConfig(
        k_method="stability",
        min_k=1,
        max_k=2,
        stability_rule="pi_threshold",
        stability_pi=0.6,
        boot_B=3,
    )
    k_hat, diag = select_k_stability(paths, 3, cfg)
    assert k_hat == 1
    assert diag["phi"].max() < 0.5
    assert diag["max_phi"].iloc[0] < 0.5
    assert diag["stopped_by"].iloc[0] == "stability_floor"
    assert diag.attrs["stopped_by"] == "stability_floor"
    assert diag.loc[diag["selected"], "k"].tolist() == [1]


def test_nogueira_phi_ground_truth_and_jackknife_sanity():
    assert np.isnan(
        auto_k_resample._stability_phi_from_counts(np.array([3.0, 3.0, 3.0]), B=3, k=3, p=3)
    )
    worked = auto_k_resample._stability_phi_from_counts(
        np.array([3.0, 1.0, 1.0, 1.0]), B=3, k=2, p=4
    )
    assert worked == pytest.approx(0.0)
    identical = auto_k_resample._stability_phi_from_counts(
        np.array([3.0, 3.0, 0.0, 0.0]), B=3, k=2, p=4
    )
    assert identical == pytest.approx(1.0)
    rng = np.random.default_rng(222)
    p = 50
    k = 5
    B = 400
    counts = np.zeros(p, dtype=np.float64)
    for _ in range(B):
        counts[rng.choice(p, size=k, replace=False)] += 1.0
    random_phi = auto_k_resample._stability_phi_from_counts(counts, B=B, k=k, p=p)
    assert random_phi == pytest.approx(0.0, abs=0.08)
    paths = [np.array([0, 1, 2], dtype=np.int64)] * 4
    _k_hat, diag = select_k_stability(
        paths,
        5,
        AutoKConfig(
            k_method="stability", min_k=1, max_k=3, boot_B=4, stability_rule="max_one_se"
        ),
    )
    assert diag["phi"].dropna().min() == pytest.approx(1.0)
    assert diag["phi_se"].fillna(0.0).max() == pytest.approx(0.0)


def test_perm_gap_within_group_negative_control_preserves_group_confound():
    rng = np.random.default_rng(7)
    n_groups = 30
    group_size = 10
    n = n_groups * group_size
    p = 20
    groups = np.repeat(np.arange(n_groups), group_size)
    group_effect = rng.normal(size=n_groups)
    X = rng.normal(scale=0.2, size=(n, p))
    for j in range(5):
        X[:, j] += group_effect[groups] + 0.05 * rng.normal(size=n)
    y = group_effect[groups] + rng.normal(scale=0.2, size=n)
    cache = build_cache(pd.DataFrame(X), subsample=None, compute_Rxx=True)
    _names, _indices, objective = select_cached(
        cache, y, 10, method="cefsplus", top_m=20, return_indices=True, return_objective=True
    )
    global_null = null_objective_paths(
        cache,
        y,
        B=10,
        max_k=10,
        null="permute",
        groups=groups,
        top_m=20,
        corr_prune="auto",
        random_state=7,
    )
    grouped_null = null_objective_paths(
        cache,
        y,
        B=10,
        max_k=10,
        null="within_group",
        groups=groups,
        top_m=20,
        corr_prune="auto",
        random_state=7,
    )
    cfg = AutoKConfig(k_method="perm_gap", min_k=0, max_k=10, perm_B=10)
    global_k, global_diag = select_k_perm_gap(objective, global_null, cfg)
    grouped_k, grouped_diag = select_k_perm_gap(objective, grouped_null, cfg)
    assert global_k >= 2
    assert grouped_k <= 1
    assert global_diag["gap"].max() > grouped_diag["gap"].max() + 1.0


@pytest.mark.parametrize("null,subsample", [("within_group", None), ("circular_shift", 25)])
def test_perm_gap_ignores_zero_weight_targets(null, subsample):
    X, y = _regression_data(80)
    groups = np.repeat(np.arange(8), 10)
    time = np.random.default_rng(7).permutation(len(y))
    keep = np.arange(len(y)) % 10 < 5
    cache = build_cache(X, sample_weight=keep.astype(float), subsample=subsample)
    dropped = build_cache(X[keep], subsample=subsample)
    options = dict(B=3, max_k=3, null=null, top_m=6, corr_prune=None, random_state=7)
    expected = null_objective_paths(
        dropped, y[keep], groups=groups[keep], time=time[keep], **options
    )
    for target in (y, np.where(keep, y, -y)):
        actual = null_objective_paths(cache, target, groups=groups, time=time, **options)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("subsample", [None, 25])
def test_perm_gap_permutes_all_positive_rows_before_subsampling(subsample):
    X, y = _regression_data(80)
    cache = build_cache(X, sample_weight=np.linspace(0.5, 2.0, len(y)), subsample=subsample)
    paths = null_objective_paths(
        cache, y, B=3, max_k=3, null="permute", top_m=6, corr_prune=None, random_state=7
    )
    for path, seed in zip(paths, np.random.SeedSequence(7).spawn(3)):
        permuted = np.random.default_rng(seed).permutation(y)
        _, expected = select_cached(cache, permuted, 3, top_m=6, return_objective=True)
        # select_cached uses float32 target scores where the null path uses float64.
        np.testing.assert_allclose(path, expected, atol=1e-7, rtol=0)


def test_consensus_submethods_get_distinct_deterministic_seeds():
    first = filter_auto_k._consensus_method_seed(123, "perm_gap")
    second = filter_auto_k._consensus_method_seed(123, "stability")
    assert first == filter_auto_k._consensus_method_seed(123, "perm_gap")
    assert first != second
    assert isinstance(filter_auto_k._consensus_method_seed(-1, "perm_gap"), int)


@pytest.fixture
def auto_k_regression():
    rng = np.random.default_rng(1001)
    X = pd.DataFrame(rng.normal(size=(120, 9)), columns=[f"x{i}" for i in range(9)])
    y = 1.5 * X["x0"].to_numpy() - X["x1"].to_numpy() + rng.normal(scale=0.4, size=120)
    return X, y


@pytest.mark.parametrize(
    "cfg",
    [
        AutoKConfig(k_method="perm_gap", min_k=0, max_k=4, perm_B=3, random_state=1),
        AutoKConfig(
            k_method="xfit_objective",
            strategy="kfold",
            selection_rule="best",
            min_k=1,
            max_k=4,
            xfit_folds=3,
            random_state=1,
        ),
        AutoKConfig(
            k_method="gaussian_cv",
            strategy="kfold",
            selection_rule="best",
            min_k=1,
            max_k=4,
            xfit_folds=3,
            random_state=1,
        ),
        AutoKConfig(k_method="stability", min_k=1, max_k=4, boot_B=3, random_state=1),
        AutoKConfig(
            k_method="consensus", min_k=0, max_k=4, consensus_methods=("ebic", "chi2_stop")
        ),
    ],
    ids=lambda cfg: cfg.k_method,
)
def test_cefsplus_reports_the_requested_auto_k_rule(auto_k_regression, cfg):
    X, y = auto_k_regression
    result = select_cefsplus(
        X, y, k="auto", auto_k_config=cfg, return_result=True, verbose=False
    )
    assert result.diagnostics_["auto_k"]["method"] == cfg.k_method
    assert "auto_k_diagnostics" in result.diagnostics_


def test_cefsplus_knockoff_path_reports_approximate_fdr_control(auto_k_regression):
    X, y = auto_k_regression
    knock_cfg = AutoKConfig(
        k_method="knockoff_path", min_k=0, max_k=4, knockoff_q=0.5, random_state=2
    )
    knock = select_cefsplus(
        X, y, k="auto", auto_k_config=knock_cfg, return_result=True, verbose=False
    )
    assert knock.diagnostics_["auto_k"]["method"] == "knockoff_path"
    assert knock.diagnostics_["auto_k"]["corr_prune_disabled"]
    assert knock.diagnostics_["auto_k"]["fdr_control"] == "approximate_plugin"
    assert knock.diagnostics_["auto_k"]["approximate_fdr_control"]
    assert not knock.diagnostics_["auto_k"]["count_only"]


def test_auto_k_auto_router_defaults_cefsplus_to_measured_ebic():
    rng = np.random.default_rng(1100)
    X = pd.DataFrame(rng.normal(size=(160, 12)), columns=[f"x{i}" for i in range(12)])
    y = 1.2 * X["x0"].to_numpy() + rng.normal(scale=0.3, size=160)
    result = select_cefsplus(X, y, k="auto", return_result=True, verbose=False)
    summary = result.diagnostics_["auto_k"]
    assert summary["method"] == "auto"
    assert summary["auto_routing"]["chosen"] == "penalized_objective"
    assert summary["auto_routing"]["objective_penalty"] == "ebic"
    assert summary["auto_routing"]["reason"] == "measured_default_ebic"


def test_auto_k_auto_router_branches_are_reachable():
    rng = np.random.default_rng(1101)
    X_wide = pd.DataFrame(rng.normal(size=(80, 120)), columns=[f"x{i}" for i in range(120)])
    y_wide = 1.0 * X_wide["x0"].to_numpy() + rng.normal(scale=0.4, size=80)
    wide = select_cefsplus(
        X_wide,
        y_wide,
        k="auto",
        auto_k_config=AutoKConfig(k_method="auto", min_k=0, max_k=8),
        top_m=40,
        return_result=True,
        verbose=False,
    )
    assert wide.diagnostics_["auto_k"]["auto_routing"]["reason"] == "p_valid_exceeds_kish_n_eff"
    assert wide.diagnostics_["auto_k"]["auto_routing"]["chosen"] == "perm_gap"
    X = pd.DataFrame(rng.normal(size=(120, 8)), columns=[f"x{i}" for i in range(8)])
    y = X["x0"].to_numpy() + rng.normal(scale=0.4, size=120)
    weights = np.ones(120)
    weights[:8] = 30.0
    weighted = select_cefsplus(
        X,
        y,
        k="auto",
        sample_weight=weights,
        auto_k_config=AutoKConfig(k_method="auto", min_k=0, max_k=4, perm_B=2),
        return_result=True,
        verbose=False,
    )
    assert weighted.diagnostics_["auto_k"]["auto_routing"]["chosen"] == "perm_gap"
    assert weighted.diagnostics_["auto_k"]["auto_routing"]["reason"] == "heavy_weight_skew"
    gaussian = select_mrmr(
        X,
        y,
        k="auto",
        task="regression",
        estimator="gaussian",
        auto_k_config=AutoKConfig(k_method="auto", min_k=1, max_k=4, xfit_folds=3),
        return_result=True,
        verbose=False,
    )
    assert gaussian.diagnostics_["auto_k"]["auto_routing"]["chosen"] == "gaussian_cv"
    assert (
        gaussian.diagnostics_["auto_k"]["auto_routing"]["reason"]
        == "non_cefsplus_gaussian_selector"
    )


def _short_wide_table(signal, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(43, 80)), columns=[f"x{i}" for i in range(80)])
    return X, signal * (X["x0"] - X["x40"]).to_numpy() + rng.normal(size=43)


@pytest.mark.parametrize("as_array", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_auto_k_short_wide_tables_find_signal_and_not_noise(as_array, weighted):
    options = {"k": "auto", "verbose": False}
    if weighted:
        options["sample_weight"] = np.linspace(0.5, 1.5, 43)
    X, noise = _short_wide_table(0.0)
    table = X.to_numpy() if as_array else X
    with pytest.warns(UserWarning, match="selected 0 features"):
        assert select_cefsplus(table, noise, **options) == []

    X, y = _short_wide_table(3.0)
    table = X.to_numpy() if as_array else X
    result = select_cefsplus(table, y, return_result=True, **options)
    assert sorted(result.selected_features) == ["x0", "x40"]
    assert result.diagnostics_["auto_k"]["routed_method"] == "perm_gap"
    assert select_cefsplus(table, y, **options) == result.selected_features
    path = select_cefsplus(table, y, **{**options, "k": 10})
    assert path[:2] == result.selected_features


@pytest.mark.parametrize(
    "options",
    [
        {"groups": np.arange(43)},
        {"include": ["x5"]},
        {"groups": np.arange(43) // 2, "auto_k_config": AutoKConfig(n_eff_mode="cluster")},
        {"groups": np.arange(43) // 2, "auto_k_config": AutoKConfig(greedy_order="cluster")},
    ],
)
def test_auto_k_short_wide_groups_and_conditioning_use_the_chi_square_stop(options):
    X, y = _short_wide_table(3.0)
    result = select_cefsplus(X, y, k="auto", return_result=True, verbose=False, **options)
    route = result.diagnostics_["auto_k"]["auto_routing"]
    assert route["chosen"] == "chi2_stop"
    assert route["reason"] == "p_valid_exceeds_kish_n_eff_groups_or_conditioning"
    assert sorted(set(result.selected_features) - {"x5"}) == ["x0", "x40"]


def test_auto_k_short_wide_blocks_and_two_targets_stay_on_ebic():
    X, y = _short_wide_table(3.0)
    options = {"k": "auto", "auto_k_config": AutoKConfig(min_k=0, max_k=2), "return_result": True, "verbose": False}
    blocks = {f"b{i}": [f"x{2 * i}", f"x{2 * i + 1}"] for i in range(40)}
    for target, extra in ((np.column_stack([y, X["x7"]]), {}), (y, {"feature_blocks": blocks, "include": ["x4", "x5"]})):
        with pytest.warns(UserWarning, match="selected the effective max_k"):
            result = select_cefsplus(X, target, **options, **extra)
        assert result.diagnostics_["auto_k"]["auto_routing"]["objective_penalty"] == "ebic"


def test_auto_k_weight_skew_uses_cluster_ebic_only_when_requested():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(100), 10)
    entities = rng.normal(size=(100, 20))
    X = pd.DataFrame(entities[groups], columns=[f"f{i}" for i in range(20)])
    y = (entities[:, 0] + 0.05 * rng.normal(size=100))[groups]

    def run(**options):
        return select_cefsplus(
            X, y, k="auto", groups=groups, sample_weight=np.tile([1.0, 9.0], 500),
            auto_k_config=AutoKConfig(k_method="auto", **options),
            return_result=True, verbose=False,
        )

    clustered = run(n_eff_mode="cluster")
    route = clustered.diagnostics_["auto_k"]["auto_routing"]
    assert (route["chosen"], route["objective_penalty"]) == ("penalized_objective", "ebic")
    assert clustered.selected_features == ["f0"]
    diag = clustered.diagnostics_["auto_k_diagnostics"]
    assert diag.loc[diag["k"] == 1, "cluster_deff"].item() > 1

    with pytest.warns(UserWarning, match="selected 0 features"):
        default = run()
    assert default.diagnostics_["auto_k"]["auto_routing"]["chosen"] == "perm_gap"
    assert default.selected_features == []


def test_auto_k_router_falls_back_on_degenerate_placeholder_selection(monkeypatch):

    class DummyCache:
        sample_weight = np.ones(20, dtype=np.float64)
        valid_cols = np.arange(5, dtype=np.int64)

    calls = []

    def fake_runner(routed_config, **_kwargs):
        calls.append(routed_config.k_method)
        if len(calls) == 1:
            return (
                ["x0"],
                [0],
                pd.DataFrame(),
                {"selected_k": 1, "stopped_by": "degenerate_folds"},
            )
        return (["x1"], [1], pd.DataFrame(), {"selected_k": 1})

    monkeypatch.setattr(filter_auto_k, "_run_gaussian_routed_path", fake_runner)
    selected, indices, _diag, summary = filter_auto_k.select_gaussian_auto_path(
        cache=DummyCache(),
        y=np.zeros(20),
        method="mrmr_quot",
        max_k=4,
        top_m=10,
        auto_k_config=AutoKConfig(k_method="auto", min_k=1, max_k=4),
        verbose=False,
    )
    assert selected == ["x1"]
    assert indices == [1]
    assert calls == ["gaussian_cv", "penalized_objective"]
    assert summary["auto_routing"]["fallback"]["reason"].endswith("degenerate_folds")


def test_auto_dense_check_config_validation():
    kwargs = {"auto_dense_check": 1}
    with pytest.raises(ValueError, match="auto_dense_check"):
        validate_auto_k_config(AutoKConfig(k_method="auto", **kwargs))


def test_binary_cefsplus_no_config_auto_routes_to_ebic():
    rng = np.random.default_rng(1102)
    X = pd.DataFrame(rng.normal(size=(140, 8)), columns=[f"x{i}" for i in range(8)])
    logits = 1.4 * X["x0"].to_numpy() - 0.8 * X["x1"].to_numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = rng.binomial(1, probs, size=140)
    result = select_cefsplus_binary(X, y, k="auto", return_result=True, verbose=False)
    summary = result.diagnostics_["auto_k"]
    assert summary["method"] == "auto"
    assert summary["auto_routing"]["chosen"] == "penalized_objective"
    assert summary["auto_routing"]["objective_penalty"] == "ebic"


def test_select_k_elbow_accepts_integer_paths_and_excludes_first_flat_gain():
    best_k, diag = select_k_elbow(
        np.array([1, 2, 3, 4, 5, 5, 5, 5]), min_k=1, max_k=8, min_rel_gain=0.02, patience=3
    )
    assert best_k == 5
    assert diag[["objective", "delta", "rel_gain"]].dtypes.eq(np.dtype("float64")).all()


@pytest.mark.parametrize(
    "kwargs,message",
    [
        pytest.param({"min_k": -1}, "min_k", id="kwargs0-min_k"),
        pytest.param({"min_k": 3, "max_k": 2}, "min_k", id="kwargs2-min_k"),
        pytest.param({"patience": 0}, "patience", id="kwargs4-patience"),
    ],
)
def test_select_k_elbow_validates_direct_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        select_k_elbow(np.array([1.0, 2.0, 3.0]), **kwargs)


NESTED_MODE_ERROR = "auto_k_mode='nested'.*not implemented"


def _numeric_auto_k_data():
    rng = np.random.default_rng(123)
    n = 80
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"x{i}" for i in range(6)])
    y = X["x0"].to_numpy() + 0.25 * rng.normal(size=n)
    time = np.arange(n)
    return (X, y, time)


def test_select_k_auto_rejects_duplicate_dataframe_labels():
    X, y, time = _numeric_auto_k_data()
    X = X.copy()
    X.columns = ["dup", "dup", *list(X.columns[2:])]
    cfg = AutoKConfig(strategy="time_holdout", min_k=1, max_k=3, val_frac=0.25)
    with pytest.raises(ValueError, match="unique DataFrame column labels"):
        select_k_auto(X, y, ["dup", "x2", "x3"], cfg, time=time)


def test_choose_k_from_score_curve_plateau_and_best_rules():
    diag = pd.DataFrame(
        {
            "k": [5, 10, 25, 50, 100, 150, 200, 250, 300],
            "score_mean": [8.15, 8.14, 8.13, 8.12, 8.13, 8.119, 8.118, 8.119, 8.122],
            "score_std": np.nan,
            "score_se": np.nan,
            "n_splits": 1,
            "n_finite": 1,
        }
    )
    best_k, best_diag = choose_k_from_score_curve(
        diag, AutoKConfig(selection_rule="best", min_k=5, max_k=300)
    )
    plateau_k, plateau_diag = choose_k_from_score_curve(
        diag,
        AutoKConfig(
            selection_rule="plateau",
            score_rel_tol=0.001,
            plateau_prefer="smallest",
            min_k=5,
            max_k=300,
        ),
    )
    center_k, _ = choose_k_from_score_curve(
        diag,
        AutoKConfig(
            selection_rule="plateau",
            score_rel_tol=0.001,
            plateau_prefer="center",
            min_k=5,
            max_k=300,
        ),
    )
    assert best_k == 200
    assert plateau_k == 150
    assert center_k == 250
    np.testing.assert_allclose(best_diag["score"], best_diag["score_mean"])
    assert plateau_diag.loc[plateau_diag["k"] == 150, "in_selected_plateau"].iloc[0]


def test_choose_k_from_score_curve_one_se_and_ties_choose_smaller_k():
    diag = pd.DataFrame(
        {
            "k": [1, 2, 3],
            "score_mean": [0.99, 0.9, 0.9],
            "score_std": [0.01, 0.2, 0.2],
            "score_se": [0.005, 0.1, 0.1],
            "n_splits": 4,
            "n_finite": 4,
        }
    )
    best_k, _ = choose_k_from_score_curve(
        diag, AutoKConfig(selection_rule="best", min_k=1, max_k=3)
    )
    one_se_k, one_se_diag = choose_k_from_score_curve(
        diag, AutoKConfig(selection_rule="one_se", min_k=1, max_k=3)
    )
    assert best_k == 2
    assert one_se_k == 1
    assert one_se_diag.loc[one_se_diag["k"] == 1, "within_tolerance"].iloc[0]


def test_select_k_auto_one_se_single_holdout_warns_and_falls_back_to_best():
    X, y, time = _numeric_auto_k_data()
    cfg = AutoKConfig(
        selection_rule="one_se", strategy="time_holdout", min_k=1, max_k=4, val_frac=0.25
    )
    with pytest.warns(UserWarning, match="falling back"):
        best_k, selected, diag = select_k_auto(X, y, list(X.columns), cfg, time=time)
    assert best_k == int(diag.loc[diag["selected"], "k"].iloc[0])
    assert len(selected) == best_k
    assert bool(diag["one_se_unavailable"].iloc[0])


def test_select_k_penalized_objective_all_invalid_warns_and_uses_effective_min():
    cfg = AutoKConfig(k_method="penalized_objective", min_k=2, max_k=5)
    with pytest.warns(UserWarning, match="non-finite"):
        selected_k, diag = select_k_penalized_objective(
            np.array([np.nan, -np.inf, np.nan]), cfg, objective_scale="n_eff", n_samples=25
        )
    assert selected_k == 2
    assert bool(diag["all_penalized_scores_invalid"].iloc[0])
    assert diag["n_finite_penalized_score"].iloc[0] == 0
    assert diag.loc[diag["selected"], "k"].tolist() == [2]


def test_public_selectors_reject_nested_auto_k_mode():
    kwargs = {"task": "regression"}
    X, y, time = _numeric_auto_k_data()
    cfg = AutoKConfig(
        auto_k_mode="nested", strategy="time_holdout", min_k=1, max_k=6, val_frac=0.25
    )
    with pytest.raises(NotImplementedError, match=NESTED_MODE_ERROR):
        select_jmi(X, y, k="auto", time=time, auto_k_config=cfg, verbose=False, **kwargs)


@pytest.mark.parametrize(
    "config_kwargs,match",
    [
        pytest.param({"k_method": "bad"}, "k_method", id="config_kwargs0-k_method"),
        pytest.param({"strategy": "bad"}, "strategy", id="config_kwargs1-strategy"),
        pytest.param({"val_frac": 1.0}, "val_frac", id="config_kwargs2-val_frac"),
        pytest.param({"min_k": 5, "max_k": 3}, "min_k", id="config_kwargs4-min_k"),
        pytest.param(
            {"elbow_min_rel_gain": "0.02"},
            "elbow_min_rel_gain",
            id="config_kwargs6-elbow_min_rel_gain",
        ),
        pytest.param(
            {"selection_rule": "bad"}, "selection_rule", id="config_kwargs7-selection_rule"
        ),
        pytest.param(
            {"selection_rule": "plateau"},
            "score_abs_tol or score_rel_tol",
            id="config_kwargs8-score_abs_tol or score_rel_tol",
        ),
        pytest.param(
            {"score_rel_tol": -0.1}, "score_rel_tol", id="config_kwargs10-score_rel_tol"
        ),
        pytest.param(
            {"plateau_prefer": "bad"}, "plateau_prefer", id="config_kwargs11-plateau_prefer"
        ),
        pytest.param(
            {"objective_penalty": "bad"},
            "objective_penalty",
            id="config_kwargs12-objective_penalty",
        ),
        pytest.param(
            {"objective_penalty": "custom"},
            "objective_penalty_weight",
            id="config_kwargs13-objective_penalty_weight",
        ),
        pytest.param(
            {"objective_n_eff": 1.0}, "objective_n_eff", id="config_kwargs15-objective_n_eff"
        ),
        pytest.param(
            {"binary_objective_mode": "bad"},
            "binary_objective_mode",
            id="config_kwargs16-binary_objective_mode",
        ),
    ],
)
def test_public_selectors_validate_auto_k_config(config_kwargs, match):
    X, y, time = _numeric_auto_k_data()
    cfg = AutoKConfig(**config_kwargs)
    with pytest.raises(ValueError, match=match):
        select_mrmr(
            X, y, k="auto", task="regression", time=time, auto_k_config=cfg, verbose=False
        )


def _clustered_null_panel(*, n_groups=80, size=15, p=30, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), size)
    n = groups.size
    X = np.sqrt(0.8) * rng.normal(size=(n_groups, p))[groups] + np.sqrt(0.2) * rng.normal(size=(n, p))
    y = np.sqrt(0.5) * rng.normal(size=n_groups)[groups] + np.sqrt(0.5) * rng.normal(size=n)
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(p)]), y, groups


@pytest.mark.parametrize("select", [select_mrmr, select_jmi, select_jmim])
@pytest.mark.parametrize("container", [pd.DataFrame, np.asarray])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.filterwarnings(  # On some draws shuffled rows keep noise up to max_k.
    "ignore:Auto-K router selected the effective max_k:UserWarning"
)
def test_gaussian_router_holds_out_whole_groups_without_time(monkeypatch, select, container, weighted):
    groups = np.repeat(np.arange(40), 10)
    fold_splits, folds = auto_k_xfit._fold_splits, []

    def record_folds(*args, **kwargs):
        folds[:] = fold_splits(*args, **kwargs)
        return folds

    monkeypatch.setattr(auto_k_xfit, "_fold_splits", record_folds)

    def run(seed, **options):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(rng.normal(size=(40, 40))[groups] + 0.05 * rng.normal(size=(400, 40))).add_prefix("noise")
        y = rng.normal(size=40)[groups] + 0.5 * rng.normal(size=400)
        result = select(
            container(X), y, k="auto", task="regression", estimator="gaussian", groups=groups,
            sample_weight=rng.uniform(0.5, 1.5, 400) if weighted else None,
            auto_k_config=AutoKConfig(max_k=20, **options), return_result=True, verbose=False,
        )
        return result, [len(np.intersect1d(groups[train], groups[held_out])) for train, held_out in folds]

    routed, again = run(0)[0], run(0)[0]
    named = run(0, k_method="gaussian_cv", strategy="group_cv", selection_rule="one_se")[0]
    assert routed.selected_features == again.selected_features == named.selected_features
    pd.testing.assert_frame_equal(
        routed.diagnostics_["auto_k_diagnostics"], named.diagnostics_["auto_k_diagnostics"]
    )

    # scikit-learn 1.8 and 1.9.1 deal groups of equal size into different folds, and one draw can be unlucky.
    kept = {"group_cv": [], "kfold": []}
    for seed in range(5):
        for strategy, options in (("group_cv", {}), ("kfold", {"strategy": "kfold"})):
            result, shared = run(seed, **options)
            assert len(shared) == 5
            assert max(shared) == 0 if strategy == "group_cv" else min(shared) > 0
            assert result.diagnostics_["auto_k"]["auto_routing"]["strategy"] == strategy
            assert result.selector_metadata["auto_k_strategy"] == strategy
            kept[strategy].append(len(result.selected_features))
    assert np.median(kept["group_cv"]) <= 8 < 14 <= np.median(kept["kfold"])


@pytest.mark.parametrize(
    "context, strategy", [((), "kfold"), (("time",), "time_holdout"), (("groups", "time"), "time_holdout")]
)
def test_gaussian_router_keeps_its_other_splits(context, strategy):
    X, y = _regression_data()
    labels = {"groups": np.repeat(np.arange(24), 10), "time": np.arange(240)}
    result = select_mrmr(
        X, y, k="auto", task="regression", estimator="gaussian", auto_k_config=AutoKConfig(min_k=1, max_k=4),
        return_result=True, verbose=False, **{name: labels[name] for name in context},
    )
    assert result.selector_metadata["auto_k_strategy"] == strategy


_DENSE_CHECK = {"auto_dense_check": True, "auto_dense_min_k": 1}
_CONSENSUS = {"k_method": "consensus", "consensus_methods": ("gaussian_cv", "xfit_objective")}


@pytest.mark.filterwarnings(  # Whether the rules agree is not the question here.
    "ignore:consensus auto-k methods disagree:UserWarning", "ignore:Auto-K dense-signal diagnostic:UserWarning"
)
def test_cefsplus_cross_checks_hold_out_whole_groups_without_time():
    X, y = _regression_data()

    def diagnostics(**options):
        return select_cefsplus(
            X, y, k="auto", groups=np.repeat(np.arange(24), 10), return_result=True, verbose=False,
            auto_k_config=AutoKConfig(min_k=1, max_k=4, **options),
        ).diagnostics_

    routing = diagnostics(**_DENSE_CHECK)["auto_k"]["auto_routing"]
    assert routing["strategy"] is None  # EBIC chose the count, without splits
    assert routing["dense_check"]["strategy"] == "group_cv"
    votes = diagnostics(**_CONSENSUS)["auto_k_diagnostics"]
    assert votes["note"].tolist() == ["strategy=group_cv"] * 2


@pytest.mark.parametrize(
    "select, options",
    [
        (select_mrmr, {}),
        (select_jmi, {}),
        (select_jmim, {}),
        (select_cefsplus, _DENSE_CHECK),
        (select_cefsplus, _CONSENSUS),
    ],
)
def test_group_split_without_groups_is_refused_before_the_cache(monkeypatch, select, options):
    X, y = _regression_data()
    monkeypatch.setattr("sift.selection.filter_payloads._cache_for_gaussian", lambda ctx: pytest.fail("cache built"))
    kwargs = {} if select is select_cefsplus else {"task": "regression", "estimator": "gaussian"}
    config = AutoKConfig(strategy="group_cv", min_k=1, max_k=4, **options)
    with pytest.raises(ValueError, match="strategy='group_cv' requires groups"):
        select(X, y, k="auto", time=np.arange(240), auto_k_config=config, verbose=False, **kwargs)


def test_cluster_greedy_order_requires_grouped_scalar_gaussian_path():
    X, y, g = _clustered_null_panel(n_groups=10, size=10, p=6)
    cfg = AutoKConfig(k_method="penalized_objective", min_k=0, max_k=4, greedy_order="cluster")
    blocks = {"a": ["f0", "f1"], "b": ["f2", "f3"], "c": ["f4", "f5"]}
    for target, labels, kwargs, reason in (
        (y, None, {}, "requires groups"),
        (y, np.zeros_like(g), {}, "at least 2 groups"),
        (y, np.where(g == 0, np.nan, g), {}, "missing"),
        (np.column_stack([y, X.f1]), g, {}, "1-D target"),
        (y, g, {"feature_blocks": blocks}, "multi-column"),
    ):
        with pytest.raises(ValueError, match=reason):
            select_cefsplus(X, target, "auto", groups=labels, auto_k_config=cfg, **kwargs)
    with pytest.raises(ValueError, match="binary log-loss"):
        select_cefsplus_binary(X, (y > 0).astype(int), "auto", groups=g, auto_k_config=cfg)
    with pytest.raises(ValueError, match="greedy_order"):
        validate_auto_k_config(dataclasses.replace(cfg, greedy_order="unknown"))
    with pytest.raises(ValueError, match="perm_gap"):
        validate_auto_k_config(dataclasses.replace(cfg, k_method="perm_gap"))


def test_default_greedy_order_matches_raw_cefsplus_with_and_without_groups():
    X, y, groups = _clustered_null_panel()
    cache = build_cache(X)
    cfg = AutoKConfig(k_method="penalized_objective", min_k=8, max_k=8)
    expected = select_cached(cache, y, 8)
    for labels in (None, groups):
        assert select_cefsplus(
            X, y, "auto", groups=labels, cache=cache, auto_k_config=cfg
        ) == expected


def test_cluster_greedy_order_reaches_weak_game_signals():
    rng = np.random.default_rng(720)
    g = np.repeat(np.arange(200), 20)
    X = np.sqrt(.9) * rng.normal(size=(200, 100))[g] + np.sqrt(.1) * rng.normal(size=(4000, 100))
    X[:, :5] = rng.normal(size=(200, 5))[g]
    X[:, 5:10] = rng.normal(size=(4000, 5))
    rng = np.random.default_rng(100000)
    y = np.sqrt(.7) * rng.normal(size=200)[g] + np.sqrt(.3) * rng.normal(size=4000)
    y += .5 * X[:, :5].sum(1) + .1 * X[:, 5:10].sum(1)
    cache = build_cache(X)
    for order, count in (("raw", 5), ("cluster", 10)):
        cfg = dataclasses.replace(AutoKConfig.discovery(), greedy_order=order, max_k=60)
        result = select_cefsplus(X, y, "auto", cache=cache, groups=g, auto_k_config=cfg,
                                 return_result=True)
        assert set(result.selected_indices) == set(range(count))


def test_cluster_greedy_weighted_order_and_single_sandwich_adjustment():
    X, y, groups = _clustered_null_panel(n_groups=20, size=8, p=16, seed=2)
    weights = np.random.default_rng(12).lognormal(size=y.size)
    cache = build_cache(X, sample_weight=weights, subsample=120, compute_Rxx=True)
    cfg = AutoKConfig(k_method="penalized_objective", min_k=8, max_k=8, greedy_order="cluster")
    result = select_cefsplus(
        X, y, "auto", cache=cache, groups=groups, include=["f0"], auto_k_config=cfg,
        return_result=True,
    )

    # Refit every residual directly on the sampled rows, including the forced column.
    g, w = groups[cache.row_idx], cache.sample_weight.astype(float)
    mass = np.bincount(g, weights=w)
    z = np.column_stack((cache.Z, auto_k_xfit._cache_target_ranks(cache, y))).astype(float)
    root = np.sqrt(w[:, None])
    chosen, remaining = [0], list(range(1, X.shape[1]))
    for _ in range(8):
        base, targets = z[:, chosen], z[:, remaining + [-1]]
        q = targets - base @ np.linalg.lstsq(root * base, root * targets, rcond=None)[0]
        sums = np.zeros((len(mass), q.shape[1]))
        np.add.at(sums, g, w[:, None] * q)
        ss, H = (sums**2).sum(0), ((w[:, None] * q)**2).sum(0)
        var = np.average(q**2, axis=0, weights=w)
        rho = np.clip((ss[-1] - H[-1]) / ((mass @ mass - w @ w) * var[-1]), 0, 1)
        cov = np.average(q[:, :-1] * q[:, -1:], axis=0, weights=w)
        gain = -np.log1p(-cov**2 / (var[:-1] * var[-1]))
        score = gain / np.maximum(1, 1 + rho * (ss[:-1] / H[:-1] - 1))
        chosen.append(remaining.pop(np.argmax(score)))
    assert result.selected_indices == chosen
    raw = compute_objective_for_path(cache, y, chosen)
    diag = result.diagnostics_["auto_k_diagnostics"]
    restored = np.diff(diag["objective"], prepend=0.0) * diag["cluster_deff"]
    np.testing.assert_allclose(restored, np.diff(raw), rtol=1e-9)


def test_cluster_design_effects_match_the_sandwich_definition():
    X, y, groups = _clustered_null_panel(n_groups=12, size=10, p=5)
    weights = np.random.default_rng(1).uniform(0.5, 2.0, size=y.size)
    cache = build_cache(X, sample_weight=weights, subsample=None)
    include, path = np.array([4]), np.array([2, 0, 3])
    deff = _cluster_design_effects(cache, y, path, groups, 12, include_valid=include)

    Z, w = cache.Z.astype(float), cache.sample_weight.astype(float)
    zy = auto_k_xfit._cache_target_ranks(cache, y).astype(float)

    def residual(v, cols):
        A = Z[:, cols] * np.sqrt(w)[:, None]
        return v - Z[:, cols] @ np.linalg.lstsq(A, v * np.sqrt(w), rcond=None)[0]

    expected = []
    for t, col in enumerate(path):
        before = [*include, *path[:t]]
        score = w * residual(Z[:, col], before) * residual(zy, [*before, col])
        by_group = pd.Series(score).groupby(groups).sum().to_numpy()
        expected.append(max(1.0, 12 / 11 * np.sum(by_group**2) / np.sum(score**2)))
    assert max(expected) > 1.5
    np.testing.assert_allclose(deff, expected, rtol=1e-6)


@pytest.mark.parametrize("k_method", ["auto", "chi2_stop", "forward_stop", "k_posterior"])
def test_groups_make_auto_k_cluster_robust_unless_opted_out(k_method):
    X, y, groups = _clustered_null_panel()

    def run(mode, **fields):
        config = AutoKConfig(k_method=k_method, min_k=0, max_k=30, n_eff_mode=mode, **fields)
        return select_cefsplus(
            X, y, k="auto", groups=groups, subsample=None, auto_k_config=config,
            return_result=True, verbose=False,
        )

    naive, robust = run("kish"), run("auto")
    assert len(naive.selected_features) >= 5
    assert len(robust.selected_features) <= 1
    assert run("cluster").selected_features == robust.selected_features
    assert run("auto", objective_n_eff=y.size).selected_features == naive.selected_features
    assert "cluster_deff" not in naive.diagnostics_["auto_k_diagnostics"]
    summary = robust.diagnostics_["auto_k"]
    assert (summary["n_eff_mode"], summary["n_clusters"]) == ("cluster", 80)

    diag = robust.diagnostics_["auto_k_diagnostics"].query("k > 0")
    raw = naive.diagnostics_["auto_k_diagnostics"].query("k > 0")
    gains = np.diff(diag["objective"], prepend=0.0)
    np.testing.assert_allclose(
        np.cumsum(gains * diag["cluster_deff"]), raw["objective"], rtol=1e-9
    )


def test_automatic_cluster_gains_fall_back_where_unsupported():
    X, _, groups = _clustered_null_panel(n_groups=10, size=10, p=6)
    y = X["f0"].to_numpy() + np.random.default_rng(2).normal(size=groups.size)
    missing = np.where(groups == 0, np.nan, groups)
    blocks = {"a": ["f0", "f1"], "b": ["f2", "f3"], "c": ["f4", "f5"]}
    for select, target, labels, kwargs in (
        (select_cefsplus, np.column_stack([y, X["f0"]]), groups, {}),
        (select_cefsplus, y, groups, {"feature_blocks": blocks}),
        (select_cefsplus, y, np.zeros(y.size), {}),
        (select_cefsplus, y, missing, {}),
        (select_cefsplus_binary, (y > 0).astype(int), groups, {}),
    ):
        grouped, ungrouped = (
            select(X, target, k="auto", groups=g, return_result=True, verbose=False, **kwargs)
            for g in (labels, None)
        )
        assert grouped.selected_features == ungrouped.selected_features
        pd.testing.assert_frame_equal(
            grouped.diagnostics_["auto_k_diagnostics"], ungrouped.diagnostics_["auto_k_diagnostics"]
        )


def test_cluster_n_eff_mode_rejects_unsupported_inputs():
    X, y, groups = _clustered_null_panel(n_groups=10, size=10, p=6)
    config = AutoKConfig(k_method="penalized_objective", min_k=0, max_k=4, n_eff_mode="cluster")

    def run(y=y, config=config, **kwargs):
        select_cefsplus(X, y, k="auto", auto_k_config=config, verbose=False, **kwargs)

    for cfg in (config, dataclasses.replace(config, k_method="auto")):
        with pytest.raises(ValueError, match="requires groups"):
            run(config=cfg)
    with pytest.raises(ValueError, match="at least 2 groups"):
        run(groups=np.zeros(y.size))
    with pytest.raises(ValueError, match="1-D target"):
        run(y=np.column_stack([y, X["f0"]]), groups=groups)
    with pytest.raises(ValueError, match="one column per path step"):
        run(groups=groups, feature_blocks={"a": ["f0", "f1"], "b": ["f2", "f3"], "c": ["f4", "f5"]})
    with pytest.raises(ValueError, match="only available through select_cefsplus"):
        select_cefsplus_binary(
            X, (y > 0).astype(int), k="auto", groups=groups, auto_k_config=config, verbose=False
        )


@pytest.mark.parametrize("route", ["evaluate", "gaussian_cv", "xfit_objective", "nested"])
def test_group_cv_accepts_mixed_type_labels_and_rejects_missing(route):
    X, y, groups = _clustered_null_panel(n_groups=10, size=12, p=6)
    y = y + X["f0"].to_numpy()
    nested = route == "nested"
    config = AutoKConfig(
        k_method="evaluate" if nested else route,
        auto_k_mode="nested" if nested else "prefix_only",
        strategy="group_cv",
        min_k=1,
        max_k=4,
    )

    def fold_path(train, val, _max_k):
        return NestedAutoKFold(X.to_numpy()[train], X.to_numpy()[val], list(X))

    def run(levels):
        labels = np.array(levels, dtype=object)[groups]
        if nested:
            return select_k_nested(
                X, y, n_features=6, config=config, build_fold_path=fold_path, groups=labels
            ).diagnostics["scores"]
        return select_cefsplus(
            X, y, k="auto", groups=labels, auto_k_config=config, return_result=True, verbose=False
        ).diagnostics_["auto_k_diagnostics"]

    pd.testing.assert_frame_equal(
        run([0, 1, 2, 3, 4, "a", "b", "c", "d", "e"]), run(list(range(10)))
    )
    for missing in (None, np.nan):
        with pytest.raises(ValueError, match="groups without missing values"):
            run([missing, *"bcdefghij"])


@pytest.mark.parametrize("dtype", [int, float, str, object])
def test_group_split_codes_keep_sorted_label_order(dtype):
    labels = np.array([10, 9, 2, 10, 1, 9, 30, 2]).astype(dtype)
    np.testing.assert_array_equal(
        auto_k_module._group_split_codes(labels), np.unique(labels, return_inverse=True)[1]
    )

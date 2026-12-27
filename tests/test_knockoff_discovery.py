"""Knockoff thresholds, e-values, feature groups and discovery error rates."""

from __future__ import annotations

import copy
import pickle
import warnings
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

import sift
from sift import KnockoffSelector, build_cache, sample_knockoffs, select_fdr
from sift.estimators.copula import FeatureCache, weighted_rank_gauss_1d
from sift.estimators.knockoffs import fit_gaussian_knockoffs, sample_gaussian_knockoffs
from sift.selection.knockoff_filter import (
    _KNOCKOFF_STAT_REGISTRY,
    _build_context,
    _direct_target_sampler,
    _draw_knockoff_plus_infeasible,
    _group_knockoff_statistics,
    _knockoff_draw_evalues,
    _lasso_entry_penalties,
    _pair_screen,
    _stat_cefsplus,
    _stat_lsm,
    e_bh_reject,
    e_bh_threshold,
    knockoff_threshold,
)


@dataclass(frozen=True)
class FDRData:
    X: pd.DataFrame
    y: np.ndarray
    sample_weight: np.ndarray


@pytest.fixture(scope="module")
def fdr_data() -> FDRData:
    rng = np.random.default_rng(811)
    n = 160
    values = rng.normal(size=(n, 8))
    y = 3.0 * values[:, 0] - 2.0 * values[:, 2] + 0.2 * rng.normal(size=n)
    X = pd.DataFrame(
        values,
        columns=[
            "strong_a",
            "noise_a",
            "strong_b",
            "noise_b",
            "noise_c",
            "noise_d",
            "noise_e",
            "noise_f",
        ],
    )
    return FDRData(X=X, y=y, sample_weight=np.linspace(0.3, 1.7, n))


def test_select_fdr_draw_method_preserves_default_stream(fdr_data):
    args = dict(
        X=fdr_data.X, y=fdr_data.y, sample_weight=fdr_data.sample_weight,
        q=0.5, n_draws=5, random_state=17,
    )
    default = select_fdr(**args)
    legacy = select_fdr(**args, draw_method="sample_space")
    pd.testing.assert_frame_equal(default.W, legacy.W, check_exact=True)
    assert default.diagnostics_ == legacy.diagnostics_

    direct = select_fdr(**args, draw_method="direct")
    assert direct.selected_features == ["strong_a", "strong_b"]
    assert not direct.W["W_draw_0"].equals(default.W["W_draw_0"])
    with pytest.raises(ValueError, match="draw_method"):
        select_fdr(**args, draw_method="unknown")


def test_direct_target_sampler_matches_conditional_moments(fdr_data):
    cache = build_cache(fdr_data.X, sample_weight=fdr_data.sample_weight, compute_Rxx=True)
    model = fit_gaussian_knockoffs(cache.Rxx)
    w = cache.sample_weight.astype(np.float64)
    v = w * weighted_rank_gauss_1d(fdr_data.y, w) / w.sum()
    r = cache.Z.T @ v
    draw = _direct_target_sampler(model, r, v)
    rng = np.random.default_rng(409)
    draws = np.array([draw(rng) for _ in range(30_000)], dtype=np.float64)

    covariance = (v @ v) * (model.noise_chol @ model.noise_chol.T)
    error = np.cov(draws, rowvar=False) - covariance
    assert np.max(np.abs(draws.mean(axis=0) - model.mean_op.T @ r)) < 0.003
    assert np.linalg.norm(error) / np.linalg.norm(covariance) < 0.03


def test_select_fdr_rejects_misaligned_feature_groups(fdr_data):
    with pytest.raises(ValueError, match="expected exactly 8"):
        sift.select_fdr(fdr_data.X, fdr_data.y, feature_groups=["a", "b"], verbose=False)


def test_e_bh_rejects_nan_and_negative_but_accepts_positive_infinity():
    with pytest.raises(ValueError, match="non-negative.*NaN"):
        e_bh_threshold(np.array([np.nan, 8.0]), 0.2)
    with pytest.raises(ValueError, match="non-negative.*NaN"):
        e_bh_reject(np.array([-1.0, 8.0]), 0.2)
    assert e_bh_threshold(np.array([np.inf]), 0.2) == pytest.approx(5.0)
    np.testing.assert_array_equal(e_bh_reject(np.array([np.inf]), 0.2), [True])


def test_knockoff_plus_boundary_q_one_over_m_is_feasible():
    assert _draw_knockoff_plus_infeasible(0, 0.1) is True
    assert _draw_knockoff_plus_infeasible(49, 1.0 / 49.0) is False
    assert _draw_knockoff_plus_infeasible(49, np.nextafter(1.0 / 49.0, 0.0)) is True


def test_cluster_expansion_does_not_copy_representative_evalues_to_members():
    rng = np.random.default_rng(4)
    n = 180
    z = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "a": z + 0.01 * rng.normal(size=n),
            "a_dup": z + 0.01 * rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.normal(size=n),
        }
    )
    y = 2.0 * z + rng.normal(scale=0.3, size=n)
    result = select_fdr(
        X,
        y,
        q=0.5,
        n_draws=3,
        aggregation="evalues",
        feature_groups="auto",
        group_corr_threshold=0.9,
        random_state=4,
        verbose=False,
    )
    W = result.W
    non_representatives = ~W["is_representative"].to_numpy(dtype=bool)
    assert W.loc[non_representatives, "evalue"].isna().all()
    np.testing.assert_allclose(
        W["representative_evalue"],
        W["evalue"].where(~non_representatives, W["representative_evalue"]),
        equal_nan=True,
    )
    assert set(result.selector_metadata["evalue_universe"]).issubset(
        set(W.loc[W["is_representative"], "selected_index"])
    )
    assert result.selector_metadata["q_calibration_unit"] == "cluster_representative"


def test_supervised_encoding_downgrade_reaches_ordinary_nested_result():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(160, 8)), columns=[f"f{i}" for i in range(8)])
    X["team"] = np.resize(np.array(["a", "b", "c"], dtype=object), len(X))
    y = (X.iloc[:, :4].sum(axis=1) + rng.normal(size=len(X)) > 0).astype(np.int64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = (
            KnockoffSelector(
                q=0.5, n_draws=3, cat_encoding="loo_logit", feature_groups="auto", verbose=False
            )
            .fit(X, y)
            .result_
        )
    assert caught
    assert result.selector_metadata["representative_fdr_control"] == "none"
    assert result.selector_metadata["representative_per_draw_fdr_control"] == "none"
    nested = result.diagnostics_["representative_result"].selector_metadata
    assert nested["fdr_control"] == "none"
    assert nested["per_draw_fdr_control"] == "none"
    assert nested["cat_encoding"] == "loo_logit"
    assert "Model-X exchangeability" in nested["validity_note"]


def _seed_frame():
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.normal(size=(150, 6)), columns=[f"f{i}" for i in range(6)])
    y = pd.Series(2.0 * X["f0"] + X["f1"] + 0.3 * rng.normal(size=len(X)))
    return (X, y)


def test_knockoff_entry_points_reject_a_non_integer_seed_cleanly(contract_data):
    with pytest.raises(ValueError, match="random_state"):
        KnockoffSelector(q=0.5, random_state=None).fit(contract_data.X, contract_data.y)


def _sample_knockoffs_seed_message(value) -> str:
    return f"random_state must be None, a non-negative integer or a sequence of them, or a numpy SeedSequence, BitGenerator or Generator, got {value!r}; pass an int such as random_state=0 for a reproducible draw"


def test_sample_knockoffs_rejects_an_unusable_seed_cleanly():
    message = _sample_knockoffs_seed_message(1.5)
    X, _y = _seed_frame()
    with pytest.raises(ValueError) as excinfo:
        sample_knockoffs(build_cache(X), random_state=1.5)
    assert str(excinfo.value) == message


def _expect_infeasible_knockoff_plus():
    return pytest.warns(UserWarning, match="knockoff\\+ \\(offset=1\\).*m\\*q < 1")


def test_select_fdr_constant_target_and_data_derived_metadata():
    rng = np.random.default_rng(8)
    X = pd.DataFrame(rng.normal(size=(80, 5)), columns=list("abcde"))
    y = np.ones(80)
    result = select_fdr(X, y, include=["a"], include_provenance="prespecified", verbose=False)
    assert result.selector_metadata["tested_state"] == "not_run"
    assert result.selected_features == ["a"]
    assert "conditioning" in result.diagnostics_
    assert result.W.loc[result.W["feature"] == "a", "selected"].iloc[0]
    with _expect_infeasible_knockoff_plus():
        derived = select_fdr(
            X,
            rng.normal(size=80),
            include=["a"],
            include_provenance="data_derived",
            verbose=False,
            q=0.2,
            n_draws=2,
        )
    assert derived.selector_metadata["fdr_control"] == "none"
    assert derived.selector_metadata["exploratory"] is True
    assert derived.selector_metadata["aggregation_preserves_per_draw_fdr"] is False
    with _expect_infeasible_knockoff_plus():
        cand_only = select_fdr(
            X,
            rng.normal(size=80) + X["b"],
            candidates=["b", "c"],
            include_provenance="prespecified",
            verbose=False,
            q=0.2,
        )
    assert set(cand_only.selected_features) <= {"b", "c"}
    with _expect_infeasible_knockoff_plus():
        excl = select_fdr(
            X,
            rng.normal(size=80) + X["b"],
            exclude=["b"],
            include_provenance="prespecified",
            verbose=False,
            q=0.2,
        )
    assert "b" not in excl.selected_features


def test_fdr_constant_target_discovery_roles():
    rng = np.random.default_rng(12)
    X = pd.DataFrame(rng.normal(size=(80, 5)), columns=list("abcde"))
    result = select_fdr(
        X,
        np.ones(80),
        include=["a"],
        candidates=["b", "c"],
        include_provenance="prespecified",
        verbose=False,
    )
    assert result.selector_metadata["tested_state"] == "not_run"
    roles = dict(zip(result.W["feature"].tolist(), result.W["role"].tolist()))
    assert roles["a"] == "include"
    assert roles["b"] == "discovery"
    assert roles["c"] == "discovery"
    assert roles["d"] == "ineligible"
    assert roles["e"] == "ineligible"


def _frame(n=160, p=12, seed=0, n_signal=4):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = X.iloc[:, :n_signal].sum(axis=1).to_numpy() + 0.25 * rng.normal(size=n)
    return (X, y)


def test_min_feasible_q_uses_effective_m_not_raw_width():
    X, y = _frame(p=12)
    X["const"] = 1.0
    result = select_fdr(X, y, q=0.2, offset=1, random_state=0, verbose=False)
    meta = result.selector_metadata
    assert meta["n_features_input"] == 13
    assert meta["n_tested"] == 12
    assert meta["n_tested_unit"] == "feature"
    assert meta["n_eligible"] == 12
    assert meta["tested_state"] == "post_screening"
    assert meta["n_infeasible_draws"] == 0
    assert meta["min_feasible_q"] == pytest.approx(1.0 / 12.0)
    assert meta["n_tested_per_draw"] == [12]
    assert meta["tested_sets_vary"] is False
    assert meta["fdr_control"] == "approximate_plugin"
    assert meta["n_discoveries_offset_0"] >= len(result.selected_features)
    assert "const" not in result.selected_features


def test_knockoff_evalue_and_ebh_literal_arithmetic():
    W = np.array([4.0, 3.0, 2.0, -1.0])
    threshold = knockoff_threshold(W, 0.5, offset=1)
    assert threshold == pytest.approx(2.0)
    tested = np.ones(4, dtype=bool)
    e = _knockoff_draw_evalues(W, threshold=threshold, tested_mask=tested, m=4)
    n_neg = int(np.sum(W <= -threshold))
    expected = np.where(W >= threshold, 4.0 / (1.0 + n_neg), 0.0)
    np.testing.assert_allclose(e, expected)
    screened = np.array([True, True, False, True])
    e_pad = _knockoff_draw_evalues(W, threshold=threshold, tested_mask=screened, m=5)
    assert e_pad[2] == 0.0
    assert e_pad[0] == pytest.approx(5.0 / (1.0 + int(np.sum(screened & (W <= -threshold)))))
    e_avg = np.array([20.0, 15.0, 14.0, 0.0, 0.0])
    assert e_bh_threshold(e_avg, 0.2, m=5) == pytest.approx(25.0 / 3.0)
    np.testing.assert_array_equal(
        e_bh_reject(e_avg, 0.2, m=5), np.array([True, True, True, False, False])
    )


def test_zero_padding_uses_common_universe_m_not_nonzero_count():
    W = np.array([3.0, 0.0, -0.5, 2.0])
    tested = np.array([True, False, True, True])
    threshold = knockoff_threshold(W[tested], 0.5, offset=1)
    e = _knockoff_draw_evalues(W, threshold=threshold, tested_mask=tested, m=4)
    assert e[1] == 0.0
    assert np.count_nonzero(e) < 4
    selected_weight = float(np.max(e))
    n_neg = int(np.sum(tested & (W <= -threshold)))
    assert selected_weight == pytest.approx(4.0 / (1.0 + n_neg))


def test_pair_screen_is_swap_invariant():
    rng = np.random.default_rng(4)
    r = rng.normal(size=8)
    rt = rng.normal(size=8)
    kept = _pair_screen(r, rt, 3)
    swapped = _pair_screen(rt, r, 3)
    np.testing.assert_array_equal(np.sort(kept), np.sort(swapped))


def test_adaptive_cefsplus_sign_flip_fails_on_saturating_path():
    p = 12
    r = np.linspace(0.25, 0.1, p)
    ctx = SimpleNamespace(
        Z=np.zeros((100, p)),
        kept=np.arange(p),
        G=np.eye(2 * p),
        r_aug=np.r_[r, np.zeros(p)],
        options={"path_depth": 10, "_adaptive_path_depth": True, "_q": 0.2, "_offset": 1},
    )
    original = _stat_cefsplus(ctx)
    swapped = copy.deepcopy(ctx)
    swapped.options = {"path_depth": 10, "_adaptive_path_depth": True, "_q": 0.2, "_offset": 1}
    swapped.r_aug[[0, p]] = swapped.r_aug[[p, 0]]
    flipped = _stat_cefsplus(swapped)
    expect = original.copy()
    expect[0] *= -1.0
    assert ctx.options["_path_depth_used"] != swapped.options["_path_depth_used"]
    assert not np.allclose(flipped, expect)


def test_truncated_lsm_equal_pair_is_not_antisymmetric():
    ctx = SimpleNamespace(
        Z=np.zeros((100, 2)),
        kept=np.arange(2),
        G=np.eye(4),
        r_aug=np.array([0.5, 0.3, 0.5, 0.1]),
        options={"max_steps": 1},
        rng=np.random.default_rng(0),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W = _stat_lsm(ctx)
    assert W[0] != 0.0


def test_path_statistics_are_exploratory_in_evalue_mode():
    X, y = _frame(p=8, n_signal=3)
    cefs = select_fdr(
        X,
        y,
        q=0.5,
        n_draws=2,
        aggregation="evalues",
        statistic="cefsplus",
        random_state=0,
        verbose=False,
    )
    assert cefs.selector_metadata["evalue_validated"] is False
    assert (
        "cefsplus_path_not_sign_flip_guaranteed"
        in cefs.selector_metadata["evalue_exploratory_reasons"]
    )
    assert cefs.selector_metadata["fdr_control"] == "none"
    assert cefs.selector_metadata["aggregation_fdr_control"] == "none"
    assert cefs.selector_metadata["per_draw_fdr_control"] == "none"
    lsm = select_fdr(
        X,
        y,
        q=0.5,
        n_draws=2,
        aggregation="evalues",
        statistic="lsm",
        random_state=0,
        verbose=False,
    )
    assert lsm.selector_metadata["evalue_validated"] is False
    assert (
        "lsm_truncated_path_not_sign_flip_guaranteed"
        in lsm.selector_metadata["evalue_exploratory_reasons"]
    )
    assert lsm.selector_metadata["fdr_control"] == "none"
    assert lsm.selector_metadata["per_draw_fdr_control"] == "none"
    assert lsm.selector_metadata["aggregation_fdr_control"] == "none"


def test_constant_target_evalues_are_not_run():
    X, _y = _frame(p=6)
    result = select_fdr(X, y=np.ones(len(X)), n_draws=3, aggregation="evalues", verbose=False)
    meta = result.selector_metadata
    assert meta["tested_state"] == "not_run"
    assert meta["evalue_m"] == 0
    assert meta["evalue_universe"] == []
    assert meta["evalue_validated"] is False
    assert meta["n_tested_per_draw"] == []
    assert meta["aggregation_threshold"] is None
    assert result.W["evalue"].eq(0.0).all()


def test_incompatible_evalue_options_raise():
    X, y = _frame(p=8)
    with pytest.raises(ValueError, match="n_draws > 1"):
        select_fdr(X, y, aggregation="evalues", n_draws=1, verbose=False)
    with pytest.raises(ValueError, match="offset=1"):
        select_fdr(X, y, aggregation="evalues", n_draws=3, offset=0, verbose=False)
    with pytest.raises(ValueError, match="selection_frequency"):
        select_fdr(X, y, aggregation="selection_frequency", n_draws=1, verbose=False)
    with pytest.raises(ValueError, match="aggregation must be"):
        select_fdr(X, y, aggregation="mean", n_draws=3, verbose=False)


def test_cluster_evalues_expand_and_remain_exploratory():
    rng = np.random.default_rng(4)
    n = 180
    z = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "a": z + 0.01 * rng.normal(size=n),
            "a_dup": z + 0.01 * rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.normal(size=n),
        }
    )
    y = 2.0 * z + rng.normal(scale=0.3, size=n)
    result = select_fdr(
        X,
        y,
        q=0.5,
        n_draws=3,
        aggregation="evalues",
        feature_groups="auto",
        group_corr_threshold=0.9,
        random_state=4,
        verbose=False,
    )
    meta = result.selector_metadata
    assert meta["aggregation"] == "evalues_then_cluster_expansion"
    assert meta["fdr_control"] == "none"
    assert meta["evalue_validated"] is False
    assert "grouped_or_representative_heuristic" in meta["evalue_exploratory_reasons"]
    assert "evalue" in result.W.columns
    assert "is_representative" in result.W.columns


def test_evalues_keep_include_out_of_the_tested_universe():
    X, y = _frame(p=10, n_signal=3)
    result = select_fdr(
        X,
        y,
        q=0.2,
        n_draws=3,
        aggregation="evalues",
        include=["f9"],
        include_provenance="prespecified",
        random_state=2,
        verbose=False,
    )
    assert "f9" in result.selected_features
    assert 9 not in result.selector_metadata["evalue_universe"]
    assert result.selector_metadata["evalue_validated"] is True
    assert result.selector_metadata["fdr_control"] == "approximate_plugin"


def test_grouped_evalues_respect_exclude_mask():
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(1200, 12)), columns=[f"f{i}" for i in range(12)])
    y = X.iloc[:, :8].sum(axis=1).to_numpy() + 0.1 * rng.normal(size=1200)
    freq = select_fdr(
        X,
        y,
        q=0.5,
        n_draws=3,
        feature_groups=np.repeat(np.arange(6), 2),
        exclude=["f1"],
        include_provenance="prespecified",
        verbose=False,
    )
    ev = select_fdr(
        X,
        y,
        q=0.5,
        n_draws=3,
        aggregation="evalues",
        feature_groups=np.repeat(np.arange(6), 2),
        exclude=["f1"],
        include_provenance="prespecified",
        verbose=False,
    )
    f1_freq = freq.W.loc[freq.W["feature"] == "f1"].iloc[0]
    f1_ev = ev.W.loc[ev.W["feature"] == "f1"].iloc[0]
    assert bool(f1_freq["selected"]) is False
    assert bool(f1_ev["selected"]) is False
    assert f1_ev["role"] == "ineligible"
    assert float(f1_ev["evalue"]) == 0.0
    assert "f1" not in ev.selected_features


def test_supervised_encoding_downgrades_evalue_validity_fields():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(300, 12)), columns=[f"f{i}" for i in range(12)])
    X["team"] = np.resize(np.array(["a", "b", "c"], dtype=object), 300)
    y = (X.iloc[:, :6].sum(axis=1) + rng.normal(size=300) > 0).astype(np.int64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        selector = KnockoffSelector(
            q=0.2, n_draws=3, aggregation="evalues", cat_encoding="loo_logit", verbose=False
        ).fit(X, y)
    assert all((issubclass(item.category, UserWarning) for item in caught))
    meta = selector.result_.selector_metadata
    assert meta["fdr_control"] == "none"
    assert meta["aggregation_fdr_control"] == "none"
    assert meta["evalue_validated"] is False
    assert "supervised_categorical_encoding" in meta["evalue_exploratory_reasons"]
    assert meta["per_draw_fdr_control"] == "none"


def _ar1_cov(p: int, rho: float = 0.5) -> np.ndarray:
    idx = np.arange(p)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def _reference_design(seed: int, *, n: int = 800, p: int = 40, n_signal: int = 8):
    rng = np.random.default_rng(seed)
    Sigma = _ar1_cov(p, rho=0.5)
    X = rng.multivariate_normal(np.zeros(p), Sigma, size=n)
    beta = np.zeros(p)
    beta[:n_signal] = np.linspace(1.6, 1.0, n_signal)
    y = X @ beta + rng.normal(scale=1.0, size=n)
    return (X, y, set(range(n_signal)))


def _weight_sensitive_design(seed: int, *, n: int = 800, p: int = 40, n_signal: int = 8):
    rng = np.random.default_rng(seed)
    Sigma = _ar1_cov(p, rho=0.3)
    X = rng.multivariate_normal(np.zeros(p), Sigma, size=n)
    beta = np.zeros(p)
    beta[:n_signal] = np.linspace(1.4, 0.9, n_signal)
    half = n // 2
    noise = rng.normal(scale=1.0, size=n)
    y = np.empty(n, dtype=np.float64)
    y[:half] = X[:half] @ beta + noise[:half]
    y[half:] = -(X[half:] @ beta) + noise[half:]
    weights = np.empty(n, dtype=np.float64)
    weights[:half] = 1.0
    weights[half:] = 0.001
    return (X, y, weights, set(range(n_signal)))


def _fdp_power(selected, truth: set[int]) -> tuple[float, float]:
    selected_set = set(selected or [])
    false = len(selected_set - truth)
    true = len(selected_set & truth)
    return (false / max(1, len(selected_set)), true / len(truth))


@pytest.mark.slow
def test_default_relevance_reference_calibration_and_power():
    fdps = []
    powers = []
    for seed in range(30):
        X, y, truth = _reference_design(seed)
        result = select_fdr(
            X, y, q=0.2, statistic="relevance", random_state=seed, verbose=False
        )
        fdp, power = _fdp_power(result.selected_indices, truth)
        fdps.append(fdp)
        powers.append(power)
    assert float(np.mean(fdps)) <= 0.3
    assert float(np.mean(powers)) >= 0.6


@pytest.mark.slow
def test_cefsplus_reference_calibration_and_power():
    fdps = []
    powers = []
    for seed in range(15):
        X, y, truth = _reference_design(seed)
        result = select_fdr(X, y, q=0.2, statistic="cefsplus", random_state=seed, verbose=False)
        fdp, power = _fdp_power(result.selected_indices, truth)
        fdps.append(fdp)
        powers.append(power)
    assert float(np.mean(fdps)) <= 0.3
    assert float(np.mean(powers)) >= 0.8


@pytest.mark.slow
def test_weighted_reference_path_is_weight_sensitive():
    weighted_fdps = []
    weighted_powers = []
    unweighted_powers = []
    for seed in range(10):
        X, y, weights, truth = _weight_sensitive_design(seed)
        weighted = select_fdr(
            X, y, q=0.2, sample_weight=weights, subsample=None, random_state=seed, verbose=False
        )
        unweighted = select_fdr(X, y, q=0.2, subsample=None, random_state=seed, verbose=False)
        fdp, power = _fdp_power(weighted.selected_indices, truth)
        weighted_fdps.append(fdp)
        weighted_powers.append(power)
        _, unweighted_power = _fdp_power(unweighted.selected_indices, truth)
        unweighted_powers.append(unweighted_power)
        assert weighted.selector_metadata["weighted_model"] is True
        assert not np.allclose(weighted.W["W"].to_numpy(), unweighted.W["W"].to_numpy())
    assert float(np.mean(weighted_fdps)) <= 0.3
    assert float(np.mean(weighted_powers)) >= 0.8
    assert float(np.mean(unweighted_powers)) <= 0.2


@pytest.mark.slow
def test_feature_group_global_null_selects_rarely():
    selected_any = 0
    feature_groups = np.repeat(np.arange(10), 4)
    for seed in range(20):
        rng = np.random.default_rng(500 + seed)
        X = rng.multivariate_normal(np.zeros(40), _ar1_cov(40, rho=0.4), size=500)
        y = rng.normal(size=500)
        result = select_fdr(
            X, y, q=0.2, feature_groups=feature_groups, random_state=seed, verbose=False
        )
        selected_any += int(bool(result.selected_indices))
    assert selected_any <= 8


@pytest.mark.slow
def test_global_null_selects_rarely_and_zero_target_selects_nothing():
    selected_any = 0
    for seed in range(30):
        rng = np.random.default_rng(100 + seed)
        X = rng.multivariate_normal(np.zeros(40), _ar1_cov(40, rho=0.5), size=800)
        y = rng.normal(size=800)
        result = select_fdr(X, y, q=0.2, random_state=seed, verbose=False)
        selected_any += int(bool(result.selected_indices))
    assert selected_any <= 12
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal(np.zeros(40), _ar1_cov(40, rho=0.5), size=200)
    zero = select_fdr(X, np.ones(200), q=0.2, random_state=0, verbose=False)
    assert zero.selected_features == []
    assert np.isinf(zero.threshold)


def _signal_frame(n: int = 90, p: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    X[:, 1] = 0.45 * X[:, 0] + rng.normal(scale=0.9, size=n)
    y = 1.8 * X[:, 0] - 1.2 * X[:, 2] + rng.normal(scale=0.6, size=n)
    columns = [f"f{i}" for i in range(p)]
    return (pd.DataFrame(X, columns=columns), y)


def _context_for_cache(cache, y, *, seed: int = 0, screen_pairs=None):
    model = fit_gaussian_knockoffs(cache.Rxx)
    rng = np.random.default_rng(seed)
    Zt = sample_gaussian_knockoffs(cache.Z, model, rng)
    zy = weighted_rank_gauss_1d(np.asarray(y, dtype=np.float32), cache.sample_weight)
    return _build_context(
        cache.Z,
        Zt,
        zy,
        cache.sample_weight,
        model,
        screen_pairs=screen_pairs,
        options={},
        n_jobs=1,
        rng=np.random.default_rng(seed + 1),
    )


def test_knockoff_threshold_arithmetic_and_validation():
    W = np.array([3.0, 2.0, 1.0, -1.0])
    assert knockoff_threshold(W, 0.5, offset=1) == pytest.approx(2.0)
    assert knockoff_threshold(W, 0.5, offset=0) == pytest.approx(1.0)
    assert np.isinf(knockoff_threshold(np.array([1.0, -1.0]), 0.1, offset=1))
    assert np.isinf(knockoff_threshold(np.zeros(3), 0.5, offset=1))
    with pytest.raises(ValueError, match="q"):
        knockoff_threshold(W, True)
    with pytest.raises(ValueError, match="offset"):
        knockoff_threshold(W, 0.5, offset=2)
    with pytest.raises(ValueError, match="finite"):
        knockoff_threshold(np.array([np.nan]), 0.5)


def test_knockoff_threshold_matches_literal_scan_with_duplicates_and_zeros():
    rng = np.random.default_rng(1901)
    W = rng.choice(np.array([-3.0, -1.0, 0.0, 1.0, 2.0, 2.0]), size=500)
    for q in (0.1, 0.25, 0.7):
        for offset in (0, 1):
            expected = np.inf
            for threshold in np.unique(np.abs(W[W != 0.0])):
                ratio = (offset + np.sum(W <= -threshold)) / max(1, np.sum(W >= threshold))
                if ratio <= q:
                    expected = float(threshold)
                    break
            assert knockoff_threshold(W, q, offset=offset) == expected


def test_enabled_statistics_are_antisymmetric_under_multiple_pair_swaps():
    X, y = _signal_frame(n=120, p=12, seed=31)
    cache = build_cache(X, compute_Rxx=True, random_state=0)
    context = _context_for_cache(cache, y, seed=7, screen_pairs=None)
    p = cache.Z.shape[1]
    rng = np.random.default_rng(22)
    for _ in range(10):
        size = int(rng.integers(1, 4))
        swap_pairs = np.sort(rng.choice(p, size=size, replace=False))
        swapped = cache.Z.copy()
        swapped_t = context.Zt.copy()
        for j in swap_pairs:
            swapped[:, j], swapped_t[:, j] = (swapped_t[:, j].copy(), swapped[:, j].copy())
        swapped_context = _build_context(
            swapped,
            swapped_t,
            context.zy,
            context.w,
            context.model,
            screen_pairs=None,
            options={},
            n_jobs=1,
            rng=np.random.default_rng(8),
        )
        g_perm = np.arange(context.G.shape[0])
        for j in swap_pairs:
            g_perm[j] = j + p
            g_perm[j + p] = j
        swapped_context = replace(swapped_context, G=swapped_context.G[np.ix_(g_perm, g_perm)])
        for spec in _KNOCKOFF_STAT_REGISTRY.values():
            if not spec.enabled:
                continue
            W = spec.fn(context)
            W_swapped = spec.fn(swapped_context)
            expected = W.copy()
            expected[swap_pairs] *= -1.0
            np.testing.assert_allclose(W_swapped, expected, atol=1e-10)


def test_lsm_entry_penalties_follow_coefficient_path_after_lasso_drops():
    from sklearn.linear_model import lars_path_gram

    rng = np.random.default_rng(67)
    n, p = (300, 12)
    X = rng.normal(size=(n, p))
    X[:, 1] = 0.95 * X[:, 0] + 0.3122 * rng.normal(size=n)
    X[:, 5] = 0.7 * X[:, 0] + 0.714 * rng.normal(size=n)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    y = X[:, 0] - 0.8 * X[:, 1] + 0.3 * X[:, 5] + rng.normal(scale=0.8, size=n)
    y -= y.mean()
    alphas, active, coefs = lars_path_gram(
        Xy=X.T @ y,
        Gram=X.T @ X,
        n_samples=n,
        method="lasso",
        max_iter=2 * p,
        eps=np.finfo(np.float64).eps,
    )
    assert len(alphas) - 1 > len(active)
    actual = _lasso_entry_penalties(alphas, coefs, active)
    expected = np.zeros(p)
    for col in range(p):
        nonzero = np.flatnonzero(coefs[col] != 0.0)
        if nonzero.size:
            expected[col] = alphas[max(int(nonzero[0]) - 1, 0)]
    for col in active:
        if not np.any(coefs[col] != 0.0):
            expected[col] = alphas[-1]
    old_final_active_mapping = np.zeros(p)
    for step, col in enumerate(active):
        old_final_active_mapping[col] = alphas[step]
    assert not np.allclose(old_final_active_mapping, expected)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)


def test_group_knockoff_statistics_are_sign_flip_safe():
    W = np.array([2.0, -1.0, 0.5, -3.0, 4.0, -4.0])
    codes = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    group_W = _group_knockoff_statistics(W, codes, 3)
    np.testing.assert_allclose(group_W, np.array([2.0, -3.0, 0.0]))
    np.testing.assert_allclose(_group_knockoff_statistics(-W, codes, 3), -group_W)


def test_select_fdr_feature_groups_thresholds_and_expands_selected_groups():
    X, y = _signal_frame(n=80, p=6, seed=14)
    groups = ["ab", "ab", "cd", "cd", "ef", "ef"]
    result = select_fdr(
        X, y, q=0.95, offset=0, feature_groups=groups, random_state=4, verbose=False
    )
    assert result.selector_metadata["feature_groups"] is True
    assert result.selector_metadata["n_feature_groups"] == 3
    assert result.selector_metadata["group_mode"] == "signed_max_heuristic"
    assert result.selector_metadata["group_fdr_control"] == "none"
    assert result.selector_metadata["per_draw_fdr_control"] == "none"
    assert result.selector_metadata["fdr_control"] == "none"
    assert result.selector_metadata["aggregation_preserves_per_draw_fdr"] is False
    assert result.W["feature_group"].tolist() == groups
    assert "feature_group" in result.get_feature_ranking().columns
    assert result.diagnostics_["feature_groups"] == ["ab", "cd", "ef"]
    assert len(result.diagnostics_["group_W_draws"]) == 1
    assert len(result.diagnostics_["group_W_draws"][0]) == 3
    assert result.diagnostics_["group_thresholds"] == result.diagnostics_["thresholds"]
    selected_groups = result.W.loc[result.W["selected"], "feature_group"].unique()
    for group in selected_groups:
        group_rows = result.W["feature_group"] == group
        assert result.W.loc[group_rows, "selected"].all()


def test_select_fdr_feature_groups_zero_target_keeps_group_column():
    X, _ = _signal_frame(n=50, p=4, seed=15)
    groups = ["a", "a", "b", "b"]
    result = select_fdr(X, np.ones(len(X)), n_draws=2, feature_groups=groups, verbose=False)
    assert result.W["feature_group"].tolist() == groups
    assert result.selector_metadata["tested_state"] == "not_run"
    assert result.selector_metadata["n_tested"] == 0
    assert result.selector_metadata["n_eligible"] == 2
    assert result.selector_metadata["feature_groups"] is True
    assert result.selector_metadata["group_fdr_control"] == "none"
    assert result.selector_metadata["per_draw_fdr_control"] == "none"
    assert result.diagnostics_["feature_groups"] == ["a", "b"]
    assert result.diagnostics_["group_W_draws"] == [[0.0, 0.0], [0.0, 0.0]]
    assert result.diagnostics_["group_thresholds"] == [float(np.inf), float(np.inf)]


def test_reserved_statistics_raise_clear_error():
    X, y = _signal_frame(n=50, p=5, seed=4)
    for statistic, spec in _KNOCKOFF_STAT_REGISTRY.items():
        if spec.enabled:
            continue
        with pytest.raises(ValueError, match="not yet enabled"):
            select_fdr(X, y, statistic=statistic, verbose=False)


def test_select_fdr_weighted_inactive_column_and_local_rxx():
    Z = np.array(
        [[-1.0, -0.5, 10.0], [1.0, 0.5, 10.0], [0.0, 1.0, -3.0], [0.0, -1.0, 3.0]],
        dtype=np.float32,
    )
    cache = FeatureCache(
        Z=Z,
        Rxx=None,
        valid_cols=np.array([0, 1, 2]),
        row_idx=np.arange(4),
        sample_weight=np.array([0.5, 0.5, 0.0, 0.0], dtype=np.float32),
        n_rows_original=4,
        feature_names=["a", "b", "zero_weight_only"],
        feature_names_are_synthetic=False,
    )
    with _expect_infeasible_knockoff_plus():
        result = select_fdr(cache=cache, y=np.array([0.0, 1.0, 0.0, 1.0]), verbose=False)
    row = result.W.loc[result.W["feature"] == "zero_weight_only"].iloc[0]
    assert row["W"] == pytest.approx(0.0)
    assert not bool(row["selected"])
    assert result.selector_metadata["n_zero_weight_variance_features"] == 1
    assert result.selector_metadata["weighted_model"] is True
    assert cache.Rxx is None


def test_select_fdr_validation_errors():
    X, y = _signal_frame(n=40, p=5, seed=8)
    cache = build_cache(X, compute_Rxx=True, random_state=0)
    with pytest.raises(ValueError, match="Exactly one"):
        select_fdr(y=y)
    with pytest.raises(ValueError, match="Exactly one"):
        select_fdr(X, y, cache=cache)
    with pytest.raises(ValueError, match="sample_weight"):
        select_fdr(cache=cache, y=y, sample_weight=np.ones(len(y)))
    with pytest.raises(ValueError, match="subsample"):
        select_fdr(cache=cache, y=y, subsample=10)
    with pytest.raises(ValueError, match="subsample"):
        select_fdr(cache=cache, y=y, subsample=50000)
    with pytest.raises(ValueError, match="rows"):
        select_fdr(X, y[:-1])
    bad_y = y.copy()
    bad_y[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        select_fdr(X, bad_y)
    with pytest.raises(ValueError, match="offset"):
        select_fdr(X, y, offset=0.5)
    with pytest.raises(ValueError, match="n_draws"):
        select_fdr(X, y, n_draws=1.9)
    with pytest.raises(ValueError, match="screen_pairs"):
        select_fdr(X, y, screen_pairs=1.2)
    with pytest.raises(ValueError, match="Duplicate"):
        select_fdr(pd.DataFrame(X.to_numpy(), columns=["a", "a", "b", "c", "d"]), y)
    bad_shape = FeatureCache(
        Z=cache.Z,
        Rxx=np.eye(2, dtype=np.float32),
        valid_cols=cache.valid_cols,
        row_idx=cache.row_idx,
        sample_weight=cache.sample_weight,
        n_rows_original=cache.n_rows_original,
        feature_names=cache.feature_names,
        feature_names_are_synthetic=cache.feature_names_are_synthetic,
    )
    with pytest.raises(ValueError, match="shape"):
        select_fdr(cache=bad_shape, y=y)
    bad_sym = FeatureCache(
        Z=cache.Z,
        Rxx=cache.Rxx.copy(),
        valid_cols=cache.valid_cols,
        row_idx=cache.row_idx,
        sample_weight=cache.sample_weight,
        n_rows_original=cache.n_rows_original,
        feature_names=cache.feature_names,
        feature_names_are_synthetic=cache.feature_names_are_synthetic,
    )
    bad_sym.Rxx[0, 1] = 0.25
    bad_sym.Rxx[1, 0] = -0.25
    with pytest.raises(ValueError, match="symmetric"):
        select_fdr(cache=bad_sym, y=y)


def test_sample_knockoffs_convenience_shape_and_determinism():
    X, _ = _signal_frame(n=45, p=5, seed=9)
    cache = build_cache(X, compute_Rxx=True, random_state=0)
    Zt1 = sample_knockoffs(cache, random_state=123)
    Zt2 = sample_knockoffs(cache, random_state=123)
    assert Zt1.shape == cache.Z.shape
    assert Zt1.dtype == np.float32
    # Same seed, same interpreter: bit-identical. This is the determinism the
    # library actually promises, so it stays an exact comparison.
    np.testing.assert_array_equal(Zt1, Zt2)
    np.testing.assert_allclose(
        Zt1[:2, :4],
        np.array(
            [
                [-0.38233775, 0.27777314, 0.23124033, 1.3764987],
                [-0.19207978, 0.07742535, -0.44679824, 0.5254327],
            ],
            dtype=np.float32,
        ),
        rtol=1e-06,
        atol=0.0,
    )


def test_knockoff_selector_fit_transform_support_clone_and_failed_refit_clears_result():
    X, y = _signal_frame(n=55, p=6, seed=10)
    selector = KnockoffSelector(q=0.4, offset=0, random_state=12, verbose=False)
    cloned = clone(selector)
    assert isinstance(cloned, KnockoffSelector)
    selector.fit(X, y)
    transformed = selector.transform(X)
    support = selector.get_support()
    assert hasattr(selector, "result_")
    assert transformed.shape[0] == X.shape[0]
    assert transformed.shape[1] == len(selector.selected_indices_)
    assert support.dtype == bool
    assert support.shape == (X.shape[1],)
    bad = pd.DataFrame(X.to_numpy(), columns=["dup", "dup", "c", "d", "e", "f"])
    with pytest.raises(ValueError, match="Duplicate"):
        selector.fit(bad, y)
    assert not hasattr(selector, "result_")


def test_knockoff_selector_cache_subsample_auto_survives_clone_and_pickle():
    X, y = _signal_frame(n=50, p=5, seed=36)
    cache = build_cache(X, compute_Rxx=True, random_state=0)
    selector = KnockoffSelector(q=0.4, offset=0, verbose=False, cache=cache)
    cloned = clone(selector)
    restored = pickle.loads(pickle.dumps(selector))
    assert selector.subsample == "auto"
    assert cloned.subsample == "auto"
    assert restored.subsample == "auto"
    cloned.fit(X, y)
    restored.fit(X, y)
    KnockoffSelector(q=0.4, offset=0, verbose=False, cache=cache).fit(X, y, subsample="auto")
    with pytest.raises(ValueError, match="subsample"):
        KnockoffSelector(q=0.4, verbose=False, cache=cache, subsample=50000).fit(X, y)
    with pytest.raises(ValueError, match="subsample"):
        KnockoffSelector(q=0.4, verbose=False, cache=cache, subsample=None).fit(X, y)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda cache: setattr(cache, "valid_cols", np.array([-1, 0, 1, 2, 3])),
        lambda cache: setattr(cache, "valid_cols", np.array([0, 0, 1, 2, 3])),
        lambda cache: setattr(cache, "valid_cols", np.array([0.0, 1.0, 2.0, 3.0, 4.0])),
        lambda cache: setattr(cache, "valid_cols", np.array([[0, 1, 2, 3, 4]])),
        lambda cache: setattr(cache, "row_idx", np.array([0, 1, 2])),
        lambda cache: setattr(cache, "row_idx", np.arange(50, dtype=np.float64)),
        lambda cache: setattr(cache, "row_idx", np.r_[0, 0, np.arange(2, 50)]),
        lambda cache: setattr(cache, "sample_weight", np.ones((50, 1))),
        lambda cache: setattr(cache, "Rxx", np.eye(4, dtype=np.float32)),
        lambda cache: setattr(cache, "Z", cache.Z.astype(object)),
        lambda cache: setattr(cache, "feature_names_are_synthetic", "false"),
        lambda cache: setattr(cache, "feature_names", "x0x1x2x3x4"),
        lambda cache: setattr(cache, "feature_names", None),
        lambda cache: (
            setattr(cache, "feature_names_are_synthetic", True),
            setattr(cache, "feature_names", ["a", "b", "c", "d", "e"]),
        ),
    ],
)
def test_select_fdr_rejects_malformed_prebuilt_cache(mutate):
    X, y = _signal_frame(n=50, p=5, seed=39)
    cache = build_cache(X, compute_Rxx=True, random_state=0)
    mutate(cache)
    with pytest.raises(ValueError):
        select_fdr(cache=cache, y=y, verbose=False)


def _ar1_design(n: int, p: int, rho: float, k_true: int, amp: float, seed: int):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, p))
    X = np.empty_like(Z)
    X[:, 0] = Z[:, 0]
    for j in range(1, p):
        X[:, j] = rho * X[:, j - 1] + np.sqrt(1.0 - rho**2) * Z[:, j]
    beta = np.zeros(p)
    idx = rng.choice(p, size=k_true, replace=False)
    beta[idx] = amp * rng.choice([-1.0, 1.0], size=k_true) / np.sqrt(n)
    y = X @ beta + rng.normal(size=n)
    truth = np.zeros(p, dtype=bool)
    truth[idx] = True
    return (X, y, truth)


@pytest.mark.parametrize("statistic", ["lsm", "ridge"])
def test_lsm_and_ridge_statistics_control_fdr_and_have_power(statistic):
    fdps = []
    powers = []
    for seed in range(4):
        X, y, truth = _ar1_design(n=1500, p=120, rho=0.5, k_true=12, amp=6.0, seed=seed)
        result = select_fdr(X, y, q=0.2, statistic=statistic, random_state=seed, verbose=False)
        selected = np.asarray(result.selected_indices, dtype=int)
        fdps.append((~truth[selected]).sum() / max(1, selected.size))
        powers.append(truth[selected].sum() / truth.sum())
        assert result.selector_metadata["statistic"] == statistic
        assert np.isfinite(result.W["W"]).all()
    assert np.mean(fdps) <= 0.3
    assert np.mean(powers) >= 0.4


def test_lsm_and_ridge_options_are_validated():
    X, y = _signal_frame(n=80, p=6, seed=5)
    with pytest.raises(ValueError, match="Unknown statistic_options"):
        select_fdr(
            X, y, statistic="lsm", statistic_options={"ridge_lambda": 0.1}, verbose=False
        )
    with pytest.raises(ValueError, match="max_steps"):
        select_fdr(X, y, statistic="lsm", statistic_options={"max_steps": 0}, verbose=False)
    with pytest.raises(ValueError, match="ridge_lambda"):
        select_fdr(
            X, y, statistic="ridge", statistic_options={"ridge_lambda": 0.0}, verbose=False
        )
    with _expect_infeasible_knockoff_plus():
        out = select_fdr(
            X, y, statistic="ridge", statistic_options={"ridge_lambda": 0.25}, verbose=False
        )
    assert out.selector_metadata["statistic"] == "ridge"
    with _expect_infeasible_knockoff_plus():
        out = select_fdr(
            X, y, statistic="lsm", statistic_options={"max_steps": 4}, verbose=False
        )
    assert out.selector_metadata["statistic"] == "lsm"


def test_select_fdr_warns_when_knockoffs_have_no_power_and_reports_s_diagnostics():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(300, 4))
    # Near-duplicate columns force the equicorrelated s towards zero.
    X = np.column_stack([base, base + 0.001 * rng.normal(size=base.shape)])
    y = base[:, 0] + rng.normal(size=300)
    with pytest.warns(UserWarning) as record:
        result = select_fdr(X, y, q=0.2, verbose=False)
    assert any(("very little power" in str(w.message) for w in record))
    assert result.selector_metadata["s_median"] < 0.05
    assert result.selector_metadata["n_low_power_features"] == 8
    X_ok, y_ok = _signal_frame(n=200, p=6, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ok = select_fdr(X_ok, y_ok, q=0.2, verbose=False)
    assert ok.selector_metadata["s_median"] > 0.05
    assert ok.selector_metadata["n_low_power_features"] == 0


def test_cluster_feature_groups_medoids_and_labels():
    from sift.selection.knockoff_filter import cluster_feature_groups

    R = np.array(
        [
            [1.0, 0.95, 0.1, 0.0],
            [0.95, 1.0, 0.1, 0.0],
            [0.1, 0.1, 1.0, 0.05],
            [0.0, 0.0, 0.05, 1.0],
        ]
    )
    labels, reps = cluster_feature_groups(R, corr_threshold=0.7)
    assert labels[0] == labels[1]
    assert len({labels[0], labels[2], labels[3]}) == 3
    assert reps.shape[0] == 3
    assert set(reps.tolist()) >= {2, 3}
    with pytest.raises(ValueError, match="group_corr_threshold"):
        cluster_feature_groups(R, corr_threshold=1.0)


def test_select_fdr_preserves_large_offset_float64_target_ordering():
    X, y = _signal_frame(n=200, p=8, seed=205)
    base = select_fdr(X, y, q=0.5, offset=0, random_state=3, verbose=False)
    shifted = select_fdr(X, y + 10000000000.0, q=0.5, offset=0, random_state=3, verbose=False)
    assert np.unique((y + 10000000000.0).astype(np.float32)).size == 1
    assert shifted.diagnostics_.get("reason") != "zero_target_variance"
    assert shifted.selected_features == base.selected_features
    np.testing.assert_allclose(shifted.W["W"], base.W["W"], rtol=0, atol=0)


def test_zero_weight_rows_do_not_change_seeded_knockoffs():
    rng = np.random.default_rng(7)
    n, p = (160, 8)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = 1.5 * X["f0"].to_numpy() - X["f1"].to_numpy() + rng.normal(size=n)
    zero_X = pd.DataFrame(rng.normal(size=(19, p)), columns=X.columns)
    X_augmented = pd.concat([zero_X.iloc[:8], X, zero_X.iloc[8:]], ignore_index=True)
    y_augmented = np.concatenate([rng.normal(size=8), y, rng.normal(size=11)])
    weights = np.concatenate([np.zeros(8), np.ones(n), np.zeros(11)])
    base = select_fdr(
        X,
        y,
        q=0.5,
        offset=0,
        statistic="ridge",
        sample_weight=np.ones(n),
        subsample=None,
        random_state=17,
        verbose=False,
    )
    augmented = select_fdr(
        X_augmented,
        y_augmented,
        q=0.5,
        offset=0,
        statistic="ridge",
        sample_weight=weights,
        subsample=None,
        random_state=17,
        verbose=False,
    )
    assert base.selected_features == augmented.selected_features
    np.testing.assert_array_equal(base.W["W"], augmented.W["W"])
    assert augmented.selector_metadata["n_rows_used"] == n

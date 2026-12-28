"""Independent ranking calculations for mRMR, JMI and JMIM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist
from scipy.special import digamma, ndtri

import sift
from sift import (
    BorutaSelector,
    StabilitySelector,
    build_cache,
    select_cached,
    select_cefsplus,
    select_jmi,
    select_jmim,
    select_mrmr,
)
from sift._preprocess import ensure_weights, validate_inputs
from sift.estimators import joint_mi as jmi
from sift.estimators.copula import (
    greedy_corr_prune,
    weighted_corr_with_vector,
    weighted_rank_gauss_1d,
)
from sift.estimators.joint_mi import (
    _quantile_bin,
    _weighted_percentile,
    binned_joint_mi,
    binned_joint_mi_indexed,
    binned_joint_mi_indexed_prebinned,
    ksg_joint_mi,
    quantile_bin_matrix,
)
from sift.estimators.relevance import (
    CLASSIFICATION_BLOCK_SIZE,
    f_classif,
    f_regression,
    ks_classif,
)
from sift.selection.loops import (
    _mrmr_loop_blas,
    _mrmr_loop_serial_conditioned,
    _standardize_columns_weighted,
    distinct_first_candidates,
)
from sift.selection import auto_k_xfit, panel as panel_module
from sift.selection.panel import (
    DistinctFirst,
    build_candidate_panel,
    local_corr_panel,
    resolve_cefsplus_screen,
)


@dataclass(frozen=True)
class WeightedContractData:
    """A regime-shift fixture whose preferred feature is weight-dependent."""

    X: pd.DataFrame
    y: np.ndarray
    sample_weight: np.ndarray


@pytest.fixture(scope="module")
def weighted_regression_data() -> WeightedContractData:
    """Favor ``major`` by row count and ``minor`` by total sample weight."""
    n_major, n_minor = (12, 6)
    major_target = np.linspace(-2.0, 2.0, n_major)
    minor_target = np.linspace(-2.0, 2.0, n_minor)
    y = np.concatenate((major_target, minor_target))
    X = pd.DataFrame(
        {
            "major": np.concatenate(
                (
                    major_target + 0.03 * np.sin(np.arange(n_major)),
                    np.sin(2.3 * np.arange(n_minor)),
                )
            ),
            "minor": np.concatenate(
                (
                    np.cos(1.7 * np.arange(n_major)),
                    minor_target + 0.03 * np.cos(np.arange(n_minor)),
                )
            ),
            "noise": np.sin(0.91 * np.arange(n_major + n_minor)),
        }
    )
    sample_weight = np.concatenate((np.ones(n_major), np.full(n_minor, 8.0)))
    return WeightedContractData(X=X, y=y, sample_weight=sample_weight)


@pytest.fixture(scope="module")
def weighted_binary_data() -> WeightedContractData:
    """Binary counterpart of the deterministic regime-shift fixture."""
    n_major, n_minor = (12, 6)
    n_samples = n_major + n_minor
    y = np.resize(np.array([0, 1], dtype=np.int64), n_samples)
    X = pd.DataFrame(
        {
            "major": np.concatenate(
                (
                    y[:n_major] + 0.08 * np.sin(1.7 * np.arange(n_major)),
                    0.5 + 0.7 * np.sin(2.1 * np.arange(n_minor)),
                )
            ),
            "minor": np.concatenate(
                (
                    0.5 + 0.7 * np.cos(1.3 * np.arange(n_major)),
                    y[n_major:] + 0.08 * np.cos(1.7 * np.arange(n_minor)),
                )
            ),
            "noise": np.sin(0.91 * np.arange(n_samples)),
        }
    )
    sample_weight = np.concatenate((np.ones(n_major), np.full(n_minor, 12.0)))
    return WeightedContractData(X=X, y=y, sample_weight=sample_weight)


@pytest.mark.parametrize(
    "selector,settings,binary",
    [
        (sift.select_mrmr, {"task": "regression", "estimator": "classic"}, False),
        (sift.select_jmi, {"task": "regression", "estimator": "r2"}, False),
        (sift.select_jmim, {"task": "regression", "estimator": "r2"}, False),
        (sift.select_cefsplus, {}, False),
        (sift.select_cefsplus_binary, {}, True),
    ],
)
def test_fixed_k_sample_weight_changes_selected_feature(
    selector, settings, binary, weighted_regression_data, weighted_binary_data
):
    data = weighted_binary_data if binary else weighted_regression_data
    opts = dict(k=1, subsample=None, random_state=0, verbose=False, **settings)
    assert (
        selector(data.X, data.y, **opts)
        == selector(data.X, data.y, sample_weight=np.ones(len(data.X)), **opts)
        == ["major"]
    )
    assert selector(data.X, data.y, sample_weight=data.sample_weight, **opts) == ["minor"]


def test_quantile_bin_matrix_indexed_matches_full():
    rng = np.random.default_rng(1)
    n, p = (128, 12)
    X_full = rng.normal(size=(n, p)).astype(np.float64)
    cand_idx = np.array([0, 3, 5, 9])
    full = jmi.quantile_bin_matrix(X_full, 7)[:, cand_idx]
    indexed = jmi.quantile_bin_matrix_indexed(X_full, cand_idx, 7)
    np.testing.assert_array_equal(indexed, full)


def test_binned_jmi_discrete_sparse_integer_labels_are_compacted():
    rng = np.random.default_rng(2)
    n = 120
    selected = rng.normal(size=n)
    candidates = rng.normal(size=(n, 3))
    y_sparse = np.where(np.arange(n) % 3 == 0, 100, np.where(np.arange(n) % 3 == 1, 5, 0))
    y_compact = np.unique(y_sparse, return_inverse=True)[1]
    w = np.ones(n, dtype=np.float64)
    sparse_scores = jmi.binned_joint_mi(
        selected, candidates, y_sparse, w, n_bins=5, y_kind="discrete"
    )
    compact_scores = jmi.binned_joint_mi(
        selected, candidates, y_compact, w, n_bins=5, y_kind="discrete"
    )
    np.testing.assert_allclose(sparse_scores, compact_scores)


def test_classic_r2_selectors_are_invariant_to_tiny_feature_scale():
    rng = np.random.default_rng(912)
    signal = rng.normal(size=160)
    noise = rng.normal(size=(160, 5))
    X = pd.DataFrame(
        np.column_stack([signal, noise]), columns=["signal", "n1", "n2", "n3", "n4", "n5"]
    )
    X_tiny = X.copy()
    X_tiny["signal"] *= 1e-07
    y = signal + rng.normal(scale=0.05, size=len(signal))
    for selector in (select_mrmr, select_jmi, select_jmim):
        kwargs = {"task": "regression", "estimator": "classic"}
        if selector is not select_mrmr:
            kwargs["estimator"] = "r2"
        expected = selector(X, y, k=3, verbose=False, **kwargs)
        actual = selector(X_tiny, y, k=3, verbose=False, **kwargs)
        assert actual == expected


def _duplicate_signal_cache():
    rng = np.random.default_rng(123)
    n = 80
    signal = rng.normal(size=n)
    X = pd.DataFrame({f"s{i}": signal for i in range(6)})
    y = signal + rng.normal(size=n) * 0.01
    return (X, y, build_cache(X, subsample=None, compute_Rxx=True))


def test_cached_gaussian_methods_can_opt_into_corr_prune():
    _, y, cache = _duplicate_signal_cache()
    selected = select_cached(cache, y, k=4, method="jmi", top_m=6, corr_prune=0.95)
    assert len(selected) == 1


def _sequential_prune(R, r, threshold, top_m, pool):
    kept: list[int] = []
    for col in pool[np.argsort(-np.abs(r[pool]), kind="stable")]:
        if len(kept) == top_m:
            break
        if not np.any(np.abs(R[col, kept]) >= threshold):
            kept.append(int(col))
    return np.asarray(kept, dtype=np.int64)


@pytest.mark.parametrize("compute_Rxx", [True, False])
def test_corr_prune_refills_the_panel_past_collinear_families(compute_Rxx):
    rng = np.random.default_rng(5)
    n, families, windows, top_m = (600, 12, 6, 8)
    p = families * windows
    base = rng.normal(size=(n, families))
    # Signal families are near-duplicates (|corr| > 0.9); the noisier tail
    # straddles the threshold so several windows of one family can survive.
    spread = np.repeat(np.linspace(0.15, 0.5, families), windows)
    X = pd.DataFrame(
        np.repeat(base, windows, axis=1) + spread * rng.normal(size=(n, p)),
        columns=[f"f{j}" for j in range(p)],
    )
    y = base[:, :6] @ np.linspace(1.0, 0.5, 6) + 0.5 * rng.normal(size=n)
    w = rng.lognormal(sigma=0.5, size=n)
    cache = build_cache(X, sample_weight=w, subsample=None, compute_Rxx=compute_Rxx)
    full = build_candidate_panel(cache, y, 6, top_m=p)
    include = np.array([40])
    for protect, pool in ((None, np.arange(p)), (include, np.delete(np.arange(p), include))):
        panel = build_candidate_panel(
            cache,
            y,
            6,
            top_m=top_m,
            corr_prune=0.9,
            protect_valid=protect,
            pool_valid=None if protect is None else pool,
        )
        n_protect = 0 if protect is None else protect.size
        np.testing.assert_array_equal(panel.cand[:n_protect], include[:n_protect])
        np.testing.assert_array_equal(
            panel.cand[n_protect:], _sequential_prune(full.R, full.r, 0.9, top_m, pool)
        )
        assert panel.cand.size == n_protect + top_m

    zy = weighted_rank_gauss_1d(y, cache.sample_weight)
    local_full = local_corr_panel(cache.Z, zy, w, top_m=p, corr_prune=None, method="cefsplus")
    local = local_corr_panel(cache.Z, zy, w, top_m=top_m, corr_prune=0.9, method="cefsplus")
    np.testing.assert_array_equal(
        local.cand, _sequential_prune(local_full.R, local_full.r, 0.9, top_m, np.arange(p))
    )

    selected = select_cached(cache, y, k=6, top_m=top_m, corr_prune=0.9)
    assert sorted(int(name[1:]) // windows for name in selected) == list(range(6))


def _distinct_first_reference(R, r, width, pool, protect=()):
    kept, distinct, copies = [int(i) for i in protect], [], []
    for col in pool[np.argsort(-np.abs(r[pool]), kind="stable")]:
        if np.any(np.abs(R[col, kept]) >= 0.98):
            copies.append(int(col))
        else:
            distinct.append(int(col))
            kept.append(int(col))
    return np.asarray((distinct + copies)[:width], dtype=np.int64)


def _near_copy_data(n=500, families=12, windows=6, seed=5):
    """Families 0-5 carry signal; the low-noise ones are near-copies."""
    rng = np.random.default_rng(seed)
    p = families * windows
    base = rng.normal(size=(n, families))
    spread = np.repeat(np.linspace(0.03, 0.4, families), windows)
    values = np.repeat(base, windows, axis=1) + spread * rng.normal(size=(n, p))
    values[:, 9] = values[:, 7]  # an exact tie in relevance
    X = pd.DataFrame(values, columns=[f"f{j}" for j in range(p)])
    y = base[:, :6] @ np.linspace(1.0, 0.3, 6) + 0.5 * rng.normal(size=n)
    return X, y, rng.lognormal(sigma=0.5, size=n)


@pytest.mark.parametrize("width", [20, 60])  # fewer and more slots than distinct columns
@pytest.mark.parametrize("compute_Rxx", [True, False])
def test_automatic_screen_takes_distinct_columns_then_best_near_copies(
    monkeypatch, compute_Rxx, width
):
    monkeypatch.setattr(panel_module, "_AUTO_SCREEN_CHUNK", 7)
    X, y, w = _near_copy_data()
    p = X.shape[1]
    cache = build_cache(X, sample_weight=w, subsample=None, compute_Rxx=compute_Rxx)
    full = build_candidate_panel(cache, y, 6, top_m=p)
    screen = DistinctFirst(min_units=6)
    n_distinct = _sequential_prune(full.R, full.r, 0.98, p, np.arange(p)).size
    assert 20 < n_distinct < 60

    include = np.array([1])
    for protect, pool in ((None, np.arange(p)), (include, np.delete(np.arange(p), include))):
        panel = build_candidate_panel(
            cache,
            y,
            6,
            top_m=width,
            corr_prune=screen,
            protect_valid=protect,
            pool_valid=None if protect is None else pool,
        )
        forced = [] if protect is None else protect.tolist()
        expected = _distinct_first_reference(full.R, full.r, width, pool, forced)
        np.testing.assert_array_equal(panel.cand, np.concatenate([forced, expected]))
        np.testing.assert_allclose(panel.R, full.R[np.ix_(panel.cand, panel.cand)], atol=1e-6)

    zy = weighted_rank_gauss_1d(y, cache.sample_weight)
    local_full = local_corr_panel(cache.Z, zy, w, top_m=p, corr_prune=None, method="cefsplus")
    local = local_corr_panel(cache.Z, zy, w, top_m=width, corr_prune=screen, method="cefsplus")
    np.testing.assert_array_equal(
        local.cand, _distinct_first_reference(local_full.R, local_full.r, width, np.arange(p))
    )


def test_automatic_screen_keeps_blocks_whole_and_at_least_k_of_them():
    X, y, _ = _near_copy_data()
    cache = build_cache(X, subsample=None)
    blocks = [np.arange(start, start + 3) for start in range(0, X.shape[1], 3)]
    for min_units, n_blocks in ((2, 4), (6, 6)):
        panel = build_candidate_panel(
            cache,
            y,
            min_units,
            top_m=10,
            corr_prune=DistinctFirst(min_units=min_units),
            block_members=blocks,
        )
        assert panel.cand.size == 3 * n_blocks
        assert np.unique(panel.cand // 3, return_counts=True)[1].tolist() == [3] * n_blocks


def test_float_corr_prune_with_blocks_keeps_the_block_budget():
    X, y, _ = _near_copy_data()
    blocks = {"pair": ["f0", "f1"]}
    for kwargs, width in (({}, 2000), ({"corr_prune": 0.9}, 250)):
        result = select_cefsplus(X, y, k=3, feature_blocks=blocks, return_result=True, **kwargs)
        assert result.selector_metadata["top_m"] == width


def test_cefsplus_screen_defaults_and_overrides():
    auto = DistinctFirst(min_units=40)
    assert resolve_cefsplus_screen(None, None, 40) == (2000, auto)
    assert resolve_cefsplus_screen(None, "auto", 40) == (2000, auto)
    assert resolve_cefsplus_screen(None, None, 2500) == (2500, DistinctFirst(min_units=2500))
    assert resolve_cefsplus_screen(None, 0.9, 40) == (2000, 0.9)
    assert resolve_cefsplus_screen(300, None, 40) == (300, None)
    assert resolve_cefsplus_screen(300, 0.9, 40) == (300, 0.9)
    assert resolve_cefsplus_screen(10, None, 40) == (40, None)


def test_cefsplus_considers_every_column_up_to_2000():
    # 300 near-copies of one signal fill the old 250-column cut.
    rng = np.random.default_rng(8)
    n = 400
    base = rng.normal(size=(n, 2))
    X = pd.DataFrame(
        np.column_stack([base[:, [0]] + 0.05 * rng.normal(size=(n, 300)), base[:, 1]]),
        columns=[f"copy{j}" for j in range(300)] + ["weak"],
    )
    y = base[:, 0] + 0.5 * base[:, 1] + 0.1 * rng.normal(size=n)

    default = select_cefsplus(X, y, k=5, return_result=True)
    assert "weak" in default.selected_features
    assert default.selector_metadata["top_m"] == 2000
    assert default.selected_features == select_cefsplus(X, y, k=5, top_m=X.shape[1])
    assert "weak" not in select_cefsplus(X, y, k=5, top_m=250)
    pruned = select_cefsplus(X, y, k=5, corr_prune=0.9)
    assert len(pruned) == 2 and "weak" in pruned

    # Classic mRMR shares the default; the other selectors keep max(5 * k, 250).
    kwargs = {"task": "regression", "return_result": True}
    mrmr = select_mrmr(X, y, k=5, **kwargs)
    assert "weak" in mrmr.selected_features
    assert mrmr.selector_metadata["top_m"] == 2000
    assert mrmr.selected_features == select_mrmr(X, y, k=5, task="regression", top_m=X.shape[1])
    assert "weak" not in select_mrmr(X, y, k=5, task="regression", top_m=250)
    for selector, estimators in (
        (select_mrmr, ("gaussian",)),
        (select_jmi, ("gaussian", "r2", "binned", "ksg")),
        (select_jmim, ("gaussian", "r2", "binned", "ksg")),
    ):
        for estimator in estimators:
            result = selector(X, y, k=5, estimator=estimator, **kwargs)
            assert result.selector_metadata["top_m"] == 250
            assert "weak" not in result.selected_features


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("task", ["regression", "classification"])
@pytest.mark.parametrize("formula", ["quotient", "difference"])
def test_classic_mrmr_wide_screen_takes_distinct_columns_first(
    monkeypatch, formula, task, weighted
):
    monkeypatch.setattr(panel_module, "AUTO_SCREEN_WIDTH", 20)
    monkeypatch.setattr(panel_module, "_AUTO_SCREEN_CHUNK", 7)
    X, y, w = _near_copy_data()
    X["constant"] = 1.0  # no relevance, so it never takes a slot
    if not weighted:
        w = np.ones(len(y))
    if task == "classification":
        y = (y > np.median(y)).astype(int)
    relevance = (f_classif if task == "classification" else f_regression)(X.to_numpy(), y, w)
    cov = np.cov(X.to_numpy()[:, :-1], rowvar=False, aweights=w)
    R = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    options = {"task": task, "formula": formula, "sample_weight": w if weighted else None}
    names = np.asarray(X.columns)
    config = sift.AutoKConfig(
        k_method="evaluate", strategy="time_holdout", max_k=8, min_k=1
    )
    auto = {"k": "auto", "time": np.arange(len(y)), "auto_k_config": config}

    for include, dropped in (([], []), ([1], []), ([1], [0, 7, 30])):
        pool = np.setdiff1d(np.arange(X.shape[1] - 1), include + dropped)
        screened = _distinct_first_reference(R, relevance, 20, pool, include)
        assert set(screened) != set(pool[np.argsort(-relevance[pool], kind="stable")][:20])
        forced = {"include": list(names[include])} if include else {}
        limited = {"candidates": list(names[pool])} if dropped else {}
        for k in ({"k": 8}, auto):
            assert select_mrmr(X, y, **k, **options, **forced, **limited) == select_mrmr(
                X, y, **k, **options, **forced, candidates=list(names[screened]), top_m=99
            )


def test_classic_mrmr_wide_screen_keeps_blocks_whole_and_at_least_k_of_them(monkeypatch):
    monkeypatch.setattr(panel_module, "AUTO_SCREEN_WIDTH", 10)
    X, y, _ = _near_copy_data()
    w = np.ones(len(y))
    relevance = f_regression(X.to_numpy(), y, w)
    blocks = [np.arange(start, start + 3) for start in range(0, X.shape[1], 3)]
    for min_units, n_blocks in ((2, 4), (6, 6)):
        kept = distinct_first_candidates(
            X.to_numpy(), relevance, w, width=10, min_units=min_units,
            include_idx=np.arange(3), candidate_idx=np.arange(3, 60), blocks=blocks,
        )
        assert kept.min() >= 3 and kept.max() < 60
        assert np.unique(kept // 3, return_counts=True)[1].tolist() == [3] * n_blocks

    named = {f"b{i}": list(X.columns[block]) for i, block in enumerate(blocks)}
    result = select_mrmr(
        X, y, k=6, task="regression", feature_blocks=named, include=["f0", "f1", "f2"],
        return_result=True,
    )
    assert result.selector_metadata["n_blocks_selected"] == 6
    assert len(result.selected_features) == 21


def _grouped_columns(p, seed=11):
    """Groups of 20 near-copies; every signal group beats every noise group."""
    rng = np.random.default_rng(seed)
    n, groups = 500, p // 20
    base = rng.normal(size=(n, groups))
    X = pd.DataFrame(
        np.repeat(base, 20, axis=1) + 0.08 * rng.normal(size=(n, p)),
        columns=[f"g{j // 20}_{j % 20}" for j in range(p)],
    )
    signals = min(20, groups)
    y = base[:, :signals] @ np.linspace(1.0, 0.7, signals) + 0.3 * rng.normal(size=n)
    return X, y, rng.lognormal(sigma=0.5, size=n), signals


@pytest.mark.parametrize("compute_Rxx", [True, False])
@pytest.mark.parametrize("p", [200, 600, 2400])
def test_select_cached_cefsplus_matches_select_cefsplus(p, compute_Rxx):
    X, y, w, signals = _grouped_columns(p)
    blocks = {"pair": ["g0_0", "g1_0"]}
    for weight in (None, w) if p == 600 else (w,):
        cache = build_cache(X, sample_weight=weight, subsample=None, compute_Rxx=compute_Rxx)
        for options in (
            {},
            {"include": ["g3_1", "g7_2"]},
            {"corr_prune": 0.9},
            {"top_m": 100},
            {"top_m": 300, "corr_prune": 0.9},
            {"feature_blocks": blocks},
            {"feature_blocks": blocks, "corr_prune": 0.9},
        ):
            view = select_cached(cache, y, k=signals, return_result=True, **options)
            reused = select_cefsplus(X, y, k=signals, cache=cache, return_result=True, **options)
            assert view.indices == reused.selected_indices
            np.testing.assert_array_equal(
                view.diagnostics["objective"], reused.diagnostics_["objective_path"]
            )
            direct = select_cefsplus(
                X, y, k=signals, sample_weight=weight, subsample=None, **options
            )
            assert select_cached(cache, y, k=signals, **options) == direct

        view = select_cached(cache, y, k=signals, return_result=True)
        assert len(view.diagnostics["candidate_indices"]) == min(p, 2000)
        assert {name.split("_")[0] for name in view.features} == {f"g{i}" for i in range(signals)}
        if p > 250:
            legacy = select_cached(cache, y, k=signals, top_m=250)
            assert len({name.split("_")[0] for name in legacy}) < signals


@pytest.mark.parametrize("method", ["jmi", "jmim", "mrmr_quot", "mrmr_diff"])
def test_other_cached_methods_keep_the_250_column_default(method):
    X, y, w, _ = _grouped_columns(600)
    cache = build_cache(X, sample_weight=w, subsample=None)
    for k, width in ((10, 250), (60, 300)):
        for corr_prune in ("auto", 0.9):
            default, explicit = (
                select_cached(
                    cache,
                    y,
                    k,
                    method=method,
                    corr_prune=corr_prune,
                    warn_noise_floor=False,
                    return_result=True,
                    **kwargs,
                )
                for kwargs in ({}, {"top_m": width})
            )
            assert default.indices == explicit.indices
            for key in ("objective", "candidate_indices"):
                np.testing.assert_array_equal(default.diagnostics[key], explicit.diagnostics[key])
            if corr_prune == "auto":
                assert len(default.diagnostics["candidate_indices"]) == width


def test_cefsplus_above_2000_columns_prefers_distinct_columns():
    # 2,100 near-copies of one signal outrank the weak one.
    rng = np.random.default_rng(9)
    n = 300
    base = rng.normal(size=(n, 2))
    copies = base[:, [0]] + 0.05 * rng.normal(size=(n, 2100))
    X = np.column_stack([copies, base[:, 1]])
    y = base[:, 0] + 0.5 * base[:, 1] + 0.1 * rng.normal(size=n)
    cache = build_cache(X, subsample=None)

    assert "x2100" in select_cefsplus(X, y, k=5, cache=cache)
    assert "x2100" not in select_cefsplus(X, y, k=5, cache=cache, top_m=2000)
    y_mrmr = y + 0.3 * base[:, 1]  # still outranked, but clear of its redundancy
    assert "x2100" in select_mrmr(X, y_mrmr, k=5, task="regression")
    assert "x2100" not in select_mrmr(X, y_mrmr, k=5, task="regression", top_m=2000)
    # Stored proxies come from the same 2,000-column panel.
    result = select_cefsplus(X, y, k=5, cache=cache, return_result=True, store_proxies=True)
    proxies = sift.as_result(result).proxies_at(result.selected_indices[0], r_min=0.0)
    assert len(proxies) == 2000 - len(result.selected_features)


def test_cefsplus_auto_k_folds_use_the_automatic_screen(monkeypatch):
    monkeypatch.setattr(panel_module, "AUTO_SCREEN_WIDTH", 20)
    calls = []
    original = auto_k_xfit.local_corr_panel

    def spy(*args, **kwargs):
        panel = original(*args, **kwargs)
        calls.append((kwargs["corr_prune"], panel.cand.size))
        return panel

    monkeypatch.setattr(auto_k_xfit, "local_corr_panel", spy)
    X, y, _ = _near_copy_data()
    config = sift.AutoKConfig(k_method="gaussian_cv", strategy="kfold", max_k=8, xfit_folds=3)
    select_cefsplus(X, y, k="auto", auto_k_config=config)
    assert calls == [(DistinctFirst(min_units=8), 20)] * 3


def _weighted_rank_gauss_1d_reference(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    mask = np.isfinite(x)
    m = mask.sum()
    if m <= 1:
        return np.zeros_like(x, dtype=np.float32)
    x_valid = x[mask]
    w_valid = w[mask]
    order = np.argsort(x_valid, kind="mergesort")
    x_sorted = x_valid[order]
    w_sorted = w_valid[order]
    total = float(w_sorted.sum())
    if not np.isfinite(total) or total <= 0.0:
        return np.zeros_like(x, dtype=np.float32)
    ranks = np.empty_like(w_sorted, dtype=np.float64)
    cum_weight = 0.0
    start = 0
    while start < m:
        stop = start + 1
        while stop < m and x_sorted[stop] == x_sorted[start]:
            stop += 1
        block_weight = float(w_sorted[start:stop].sum())
        ranks[start:stop] = cum_weight + 0.5 * block_weight
        cum_weight += block_weight
        start = stop
    u = np.clip(ranks / total, 1e-06, 1 - 1e-06)
    z = ndtri(u)
    z_mean = np.dot(w_sorted, z) / total
    z_centered = z - z_mean
    z_var = np.dot(w_sorted, z_centered**2) / total
    z_std = np.sqrt(z_var) if z_var > 1e-12 else 1.0
    inv_order = np.argsort(order)
    out = np.zeros_like(x, dtype=np.float32)
    out[mask] = (z_centered / z_std)[inv_order].astype(np.float32)
    return out


def test_weighted_rank_gauss_matches_scalar_reference_for_continuous_and_ties():
    rng = np.random.default_rng(123)
    continuous = rng.normal(size=512)
    tied = rng.choice(np.array([-2.0, -1.0, 0.0, 1.0, 3.0]), size=512)
    tied[::23] = np.nan
    weights = rng.lognormal(mean=0.0, sigma=0.6, size=512)
    for x in (continuous, tied):
        np.testing.assert_array_equal(
            weighted_rank_gauss_1d(x, weights), _weighted_rank_gauss_1d_reference(x, weights)
        )


def test_weighted_rank_gauss_weighted_ties_are_row_order_invariant():
    x = np.array([3, 1, 1, 2, 2, 2, 1, 3, 4, 4, 4, 2], dtype=np.float64)
    w = np.array(
        [1.0, 0.25, 3.0, 1.5, 0.5, 2.25, 4.0, 2.0, 0.75, 5.0, 1.25, 3.5], dtype=np.float64
    )
    row_id = np.arange(x.shape[0])
    perm = np.array([10, 6, 3, 1, 7, 5, 0, 11, 2, 8, 4, 9])
    baseline_by_row = weighted_rank_gauss_1d(x, w)
    shuffled = weighted_rank_gauss_1d(x[perm], w[perm])
    shuffled_by_row = np.empty_like(shuffled)
    shuffled_by_row[row_id[perm]] = shuffled
    np.testing.assert_allclose(shuffled_by_row, baseline_by_row)


def test_weighted_corr_with_vector_blas_matches_numba_backend():
    rng = np.random.default_rng(321)
    Z = rng.normal(size=(512, 37)).astype(np.float32)
    zy = rng.normal(size=512).astype(np.float32)
    w = rng.lognormal(mean=0.0, sigma=0.4, size=512).astype(np.float32)
    blas = weighted_corr_with_vector(Z, zy, w, backend="blas", batch_size=127)
    numba = weighted_corr_with_vector(Z, zy, w, backend="numba")
    np.testing.assert_allclose(blas, numba, atol=1e-05)


def test_greedy_corr_prune_ties_keep_lowest_candidate_index():
    candidates = np.arange(50, dtype=np.int64)
    scores = np.ones(50, dtype=np.float64)
    Rxx = np.eye(50, dtype=np.float64)
    Rxx[0, :] = 1.0
    Rxx[:, 0] = 1.0
    keep = greedy_corr_prune(candidates, Rxx, scores, threshold=0.95)
    np.testing.assert_array_equal(keep, np.array([0], dtype=np.int64))


def test_ksg_jmi_allows_unweighted_selection():
    rng = np.random.default_rng(321)
    n, p = (35, 5)
    X = rng.normal(size=(n, p))
    y = X[:, 0] + rng.normal(size=n) * 0.1
    selected = select_jmi(X, y, k=2, task="regression", estimator="ksg", top_m=4, verbose=False)
    assert len(selected) <= 2


@pytest.mark.parametrize("selector", [select_jmi, select_jmim])
def test_ksg_public_selectors_reject_sample_weight(selector):
    rng = np.random.default_rng(654)
    n, p = (30, 5)
    X = rng.normal(size=(n, p))
    y = X[:, 0] + rng.normal(size=n) * 0.1
    with pytest.raises(ValueError, match="ksg.*sample_weight"):
        selector(
            X,
            y,
            k=2,
            task="regression",
            estimator="ksg",
            sample_weight=np.ones(n),
            verbose=False,
        )


def test_weighted_quantile_edges_ignore_zero_weight_rows_and_degenerate_values():
    values = np.array([0.0, 1.0, 2.0, 1000000000000.0])
    weights = np.array([1.0, 1.0, 1.0, 0.0])
    percentiles = np.array([0.0, 25.0, 50.0, 75.0, 100.0])
    expected = np.percentile(values[:3], percentiles)
    np.testing.assert_allclose(_weighted_percentile(values, percentiles, weights), expected)
    np.testing.assert_array_equal(
        _quantile_bin(values, 3, weights)[weights > 0], _quantile_bin(values[:3], 3)
    )
    np.testing.assert_array_equal(
        _quantile_bin(np.array([1.0, 1.0, 999.0]), 4, np.array([2.0, 0.0, 0.0])),
        np.zeros(3, dtype=np.int32),
    )


def test_weighted_percentile_is_scale_invariant_with_extreme_dynamic_range():
    values = np.array(
        [
            0.64028182,
            -0.61251719,
            -0.21743198,
            -1.09199879,
            -0.53796814,
            2.22423771,
            0.84660054,
            0.44437179,
        ]
    )
    weights = np.array(
        [
            123839.336,
            450.646384,
            28738998900.0,
            1022301.14,
            6.95627844,
            3.3385885e-06,
            4.42515896,
            355075.782,
        ]
    )
    percentiles = np.linspace(0.0, 100.0, 21)
    expected = _weighted_percentile(values, percentiles, weights)
    actual = _weighted_percentile(values, percentiles, 1e-09 * weights)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    assert actual[0] == np.min(values)
    assert actual[-1] == np.max(values)


def test_weighted_percentile_avoids_integer_rank_overflow():
    values = np.array([0.0, 1.0])
    percentiles = np.array([0.0, 50.0, 100.0])
    weights = np.array([float(2**63), 1.0])
    result = _weighted_percentile(values, percentiles, weights)
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result, np.array([0.0, 0.0, 1.0]))


def test_weighted_percentile_is_tie_safe_and_preserves_query_order():
    values = np.array([2.0, 2.0, -2.0])
    weights = np.array([1.0, 6.0, 6.0])
    percentiles = np.array([75.0, 0.0, 50.0, 100.0, 25.0])
    result = _weighted_percentile(values, percentiles, weights)
    expected = np.percentile(np.repeat(values, weights.astype(np.int64)), percentiles)
    np.testing.assert_allclose(result, expected, atol=1e-12, rtol=1e-12)
    ordered = _weighted_percentile(values, np.sort(percentiles), weights)
    assert np.all(np.diff(ordered) >= 0.0)


def test_low_level_binned_jmi_scores_are_scale_invariant():
    rng = np.random.default_rng(91)
    X = rng.normal(size=(40, 6))
    selected = X[:, 0]
    y = rng.normal(size=40)
    weights = 10.0 ** rng.uniform(-10.0, 10.0, size=40)
    cand_idx = np.array([1, 3, 5])
    direct = binned_joint_mi(selected, X[:, cand_idx], y, weights)
    direct_scaled = binned_joint_mi(selected, X[:, cand_idx], y, 1e-09 * weights)
    indexed = binned_joint_mi_indexed(X, cand_idx, selected, y, weights)
    indexed_scaled = binned_joint_mi_indexed(X, cand_idx, selected, y, 1e-09 * weights)
    X_binned = quantile_bin_matrix(X, 10, weights=weights)
    s_binned = _quantile_bin(selected, 10, weights=weights)
    y_binned = _quantile_bin(y, 10, weights=weights)
    prebinned = binned_joint_mi_indexed_prebinned(
        X_binned, cand_idx, s_binned, y_binned, weights, n_bins=10, n_y_bins=10
    )
    prebinned_scaled = binned_joint_mi_indexed_prebinned(
        X_binned, cand_idx, s_binned, y_binned, 1e-09 * weights, n_bins=10, n_y_bins=10
    )
    for expected, actual in (
        (direct, direct_scaled),
        (indexed, indexed_scaled),
        (prebinned, prebinned_scaled),
    ):
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0.0)


def test_binned_jmi_rounded_weights_use_kish_correction_at_any_scale():
    # The four cells have uniform margins. The decimal grid implies 550
    # primitive counts, but the Kish size is only about 2.3.
    candidate = np.array([0, 0, 1, 1])
    y = np.array([0, 1, 0, 1])
    weights = np.array([2.56, 0.19, 0.19, 2.56])
    p = weights / weights.sum()
    kish = 1.0 / (p @ p)
    expected = p @ np.log(4 * p) - 1.0 / (2 * kish)
    for scale in (1.0, 0.37, 100.0):
        score = binned_joint_mi(
            np.zeros(4), candidate[:, None], y, scale * weights, n_bins=2, y_kind="discrete"
        )
        np.testing.assert_allclose(score, [expected], atol=1e-14, rtol=0.0)


def test_binned_jmi_kernel_is_bit_identical_to_bincount_entropies():
    rng = np.random.default_rng(17)
    n, n_bins, n_y = 400, 6, 3
    codes = rng.integers(0, n_bins, size=(n, 5)).astype(np.int32)
    s, y = codes[:, 0], rng.integers(0, n_y, size=n)
    # Column 4 has a code past n_bins, which the kernel leaves to bincount.
    codes[0, 4] = n_bins
    weights = rng.uniform(0.0, 2.5, size=n) * (rng.random(n) > 0.2)
    _, w, w_sum, n_eff = jmi._canonical_binned_weights(weights, n)

    def stats(c):
        return jmi._weighted_entropy_from_codes(c, w, w_sum=w_sum)

    expected = [
        jmi._miller_madow_mi(
            stats(f * n_bins + s), stats(y), stats((f * n_bins + s) * n_y + y), n_eff
        )
        for f in codes.T
    ]
    actual = binned_joint_mi_indexed_prebinned(
        codes, np.arange(5), s, y, weights, n_bins=n_bins, n_y_bins=n_y
    )
    np.testing.assert_array_equal(actual, expected)
    # A mismatched selected column must raise, not be indexed by the kernel.
    with pytest.raises(ValueError):
        binned_joint_mi(rng.normal(size=9), codes, y, np.ones(n), y_kind="discrete")


@pytest.mark.parametrize("selector", [select_jmi, select_jmim])
def test_public_binned_jmi_row_replication_adversarial_tie(selector):
    X = np.array(
        [
            [2, 4, 3],
            [5, 5, 2],
            [5, 3, 1],
            [0, 2, 4],
            [6, 7, 6],
            [3, 6, 0],
            [6, 1, 3],
            [2, 1, 4],
        ],
        dtype=np.float64,
    )
    y = np.array([6, 7, 4, 6, 6, 7, 2, 1], dtype=np.float64)
    weights = np.array([1, 2, 1, 0, 3, 3, 2, 0])
    row_idx = np.repeat(np.arange(len(X)), weights)
    weighted = selector(
        X,
        y,
        k=3,
        task="regression",
        estimator="binned",
        sample_weight=weights,
        subsample=None,
        verbose=False,
    )
    replicated = selector(
        X[row_idx],
        y[row_idx],
        k=3,
        task="regression",
        estimator="binned",
        subsample=None,
        verbose=False,
    )
    assert weighted == replicated


def test_ks_classif_uses_weights():
    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=n)
    y = np.zeros(n, dtype=int)
    y[:100] = 1
    X = x.reshape(-1, 1)
    w = np.ones(n, dtype=np.float64)
    w[:10] = 100.0
    X[:10, 0] = 5.0
    s_unw = ks_classif(X, y, w=None)[0]
    s_w = ks_classif(X, y, w=w)[0]
    assert s_w > s_unw


@pytest.mark.parametrize(
    ("weights", "error_message"),
    [(np.array([1.0, -1.0, 1.0]), "non-negative"), (np.array([1.0, np.nan, 1.0]), "finite")],
)
def test_ks_classif_invalid_weight_values(weights, error_message):
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 1, 0])
    with pytest.raises(ValueError, match=error_message):
        ks_classif(X, y, w=weights)


def _regression_data(n: int = 160, p: int = 12):
    rng = np.random.default_rng(123)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = (
        3.0 * X["f0"].to_numpy()
        - 2.0 * X["f1"].to_numpy()
        + 1.25 * X["f2"].to_numpy()
        + 0.5 * X["f3"].to_numpy()
        + rng.normal(scale=0.05, size=n)
    )
    return (X, y)


@pytest.mark.parametrize("formula", ["quotient", "difference"])
def test_classic_mrmr_backends_match_serial(formula):
    X, y = _regression_data()
    serial = select_mrmr(
        X, y, k=5, task="regression", formula=formula, mrmr_backend="serial", verbose=False
    )
    blas = select_mrmr(
        X, y, k=5, task="regression", formula=formula, mrmr_backend="blas", verbose=False
    )
    processes = select_mrmr(
        X,
        y,
        k=5,
        task="regression",
        formula=formula,
        n_jobs=2,
        mrmr_backend="processes",
        verbose=False,
    )
    assert blas == serial
    assert processes == serial


def test_classic_mrmr_weighted_process_and_blas_match_serial():
    X, y = _regression_data()
    sample_weight = np.linspace(0.5, 2.0, len(y))
    kwargs = dict(k=5, task="regression", sample_weight=sample_weight, top_m=10, verbose=False)
    serial = select_mrmr(X, y, mrmr_backend="serial", **kwargs)
    blas = select_mrmr(X, y, mrmr_backend="blas", **kwargs)
    processes = select_mrmr(X, y, n_jobs=2, mrmr_backend="processes", **kwargs)
    assert blas == serial
    assert processes == serial


@pytest.mark.parametrize("formula", ["quotient", "difference"])
def test_classic_mrmr_weighted_gram_matches_conditioned_serial(formula):
    rng = np.random.default_rng(41)
    w = np.linspace(0.25, 1.75, 512)
    Z = _standardize_columns_weighted(rng.normal(size=(len(w), 96)), w)
    relevance = rng.random(Z.shape[1])
    include = np.array([7, 2])
    args = (Z, relevance, 80, formula == "quotient", w)
    expected = _mrmr_loop_serial_conditioned(*args, preselected=include, eligible=None)

    for array in (Z, relevance, w, include):
        array.flags.writeable = False
    actual = _mrmr_loop_blas(*args, preselected=include)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.filterwarnings("ignore:Gaussian mRMR:UserWarning")
def test_gaussian_mrmr_process_rank_transform_matches_serial():
    X, y = _regression_data(n=120, p=10)
    serial = select_mrmr(
        X,
        y,
        k=4,
        task="regression",
        estimator="gaussian",
        subsample=None,
        top_m=8,
        mrmr_backend="serial",
        verbose=False,
    )
    processes = select_mrmr(
        X,
        y,
        k=4,
        task="regression",
        estimator="gaussian",
        subsample=None,
        top_m=8,
        n_jobs=2,
        mrmr_backend="processes",
        verbose=False,
    )
    assert processes == serial


def test_mrmr_parallel_validation_errors():
    X, y = _regression_data(n=40, p=5)
    with pytest.raises(ValueError, match="n_jobs"):
        select_mrmr(X, y, k=2, task="regression", n_jobs=0, verbose=False)
    with pytest.raises(ValueError, match="mrmr_backend"):
        select_mrmr(X, y, k=2, task="regression", mrmr_backend="bad", verbose=False)


@pytest.mark.catboost
def test_process_mrmr_after_catboost_import_smoke():
    pytest.importorskip("catboost")
    X, y = _regression_data(n=80, p=8)
    selected = select_mrmr(
        X, y, k=3, task="regression", n_jobs=2, mrmr_backend="processes", verbose=False
    )
    assert len(selected) == 3


def test_arrow_duration_feature_columns_are_rejected_everywhere():
    pytest.importorskip("pyarrow")
    duration = pd.Series(
        pd.to_timedelta(np.arange(4), unit="ns"), dtype=f"duration[{'ns'}][pyarrow]"
    )
    X = pd.DataFrame(
        {"temporal": duration, "legitimate_numeric": np.arange(4, dtype=np.float64)}
    )
    y = np.arange(4, dtype=np.float64)
    for call in (
        lambda: validate_inputs(X, y, task="regression"),
        lambda: build_cache(X, subsample=None),
        lambda: BorutaSelector(max_iter=1, verbose=False).fit(X, y),
        lambda: StabilitySelector(n_bootstrap=1, alpha=0.1, n_jobs=1, verbose=False).fit(X, y),
    ):
        with pytest.raises(ValueError, match="Datetime or timedelta"):
            call()


def test_greedy_corr_prune_matches_scalar_nan_semantics():
    from sift.estimators.copula import greedy_corr_prune

    R = np.array(
        [
            [1.0, 0.96, np.nan, 0.2],
            [0.96, 1.0, 0.1, 0.2],
            [np.nan, 0.1, 1.0, 0.97],
            [0.2, 0.2, 0.97, 1.0],
        ]
    )
    kept = greedy_corr_prune(np.arange(4), R, np.array([4.0, 3.0, 2.0, 1.0]), 0.95)
    np.testing.assert_array_equal(kept, np.array([0, 2]))


def test_build_cache_does_not_mutate_input():
    from sift.estimators.copula import build_cache

    X = np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float64)
    X_orig = X.copy()
    _ = build_cache(X, subsample=None)
    np.testing.assert_array_equal(X, X_orig)


def test_cefsplus_loop_matches_dense_objective_and_is_blas_free():
    """The partial-Cholesky CEFS+ loop reproduces the exact greedy log-det objective."""
    from sift.selection.cefsplus import cefsplus_loop_with_objective

    rng = np.random.default_rng(11)
    n, m = (3000, 25)
    X = rng.normal(size=(n, m))
    X[:, 5] = 0.9 * X[:, 0] + 0.1 * X[:, 5]
    y = X[:, 0] - X[:, 3] + rng.normal(size=n)
    R = np.corrcoef(X.T)
    r = np.array([np.corrcoef(X[:, j], y)[0, 1] for j in range(m)])
    rel = -0.5 * np.log(1.0 - r**2)
    selected, objective = cefsplus_loop_with_objective(R, r, 10, rel)
    assert len(selected) == 10 and len(set(selected.tolist())) == 10
    shrink = 1e-06
    Rs = (1.0 - shrink) * R
    np.fill_diagonal(Rs, 1.0)
    rs = (1.0 - shrink) * r
    for t in range(1, 11):
        S = selected[:t]
        A = Rs[np.ix_(S, S)]
        Ay = np.block([[np.array([[1.0]]), rs[S][None, :]], [rs[S][:, None], A]])
        dense = np.linalg.slogdet(A)[1] - np.linalg.slogdet(Ay)[1]
        assert abs(dense - objective[t - 1]) < 1e-09
    for t in range(1, 4):
        S = list(selected[:t])
        best = None
        for j in range(m):
            if j in S:
                continue
            Sj = S + [j]
            A = Rs[np.ix_(Sj, Sj)]
            Ay = np.block([[np.array([[1.0]]), rs[Sj][None, :]], [rs[Sj][:, None], A]])
            val = np.linalg.slogdet(A)[1] - np.linalg.slogdet(Ay)[1]
            if best is None or val > best[0] + 1e-12:
                best = (val, j)
        assert best[1] == selected[t]


def test_ensure_weights_is_stable_for_representative_constant_rescalings():
    rng = np.random.default_rng(1)
    w = rng.uniform(0.5, 2.0, size=500)
    base = ensure_weights(w, 500)
    np.testing.assert_allclose(base.mean(), 1.0, rtol=0, atol=1e-15)
    for scale in (10.0, 3.0, 0.001, 1234.5):
        np.testing.assert_array_equal(ensure_weights(w * scale, 500), base)


def _scalar_anova(X, y, w):
    p = X.shape[1]
    n_classes = int(y.max()) + 1
    expected = np.empty(p)
    class_weights = np.array([w[y == cls].sum() for cls in range(n_classes)])
    w_sum = float(w.sum())
    for j in range(p):
        x_mean = float(np.dot(w, X[:, j]) / w_sum)
        ss_between = 0.0
        ss_within = 0.0
        for cls in range(n_classes):
            mask = y == cls
            mean_cls = float(np.dot(w[mask], X[mask, j]) / class_weights[cls])
            ss_between += class_weights[cls] * (mean_cls - x_mean) ** 2
            centered = X[mask, j] - mean_cls
            ss_within += float(np.dot(w[mask], centered * centered))
        expected[j] = ss_between / (n_classes - 1) / (ss_within / (w_sum - n_classes))
    return expected


def test_f_classif_bounded_blocks_match_scalar_reference():
    rng = np.random.default_rng(4321)
    n = 90
    p = CLASSIFICATION_BLOCK_SIZE + 19
    n_classes = 7
    X = rng.normal(size=(n, p))
    y = rng.integers(0, n_classes, size=n).astype(np.float64)
    y[:n_classes] = np.arange(n_classes)
    w = rng.uniform(0.2, 2.0, size=n)
    expected = _scalar_anova(X, y, w)
    actual = f_classif(X, y, w)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("cached", [False, True])
def test_f_classif_ignores_zero_weight_class(cached):
    X = np.arange(5.0)[:, None]
    y = np.array([0, 0, 1, 1, -1])
    w = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    options = {"sample_weight": w, "subsample": None}
    if cached:
        options = {"cache": sift.build_classic_cache(X, **options)}
    result = select_mrmr(
        X, y, k=1, task="classification", estimator="classic", verbose=False,
        return_result=True, **options,
    )
    assert result.get_feature_ranking()["relevance"].item() == 8.0


@pytest.mark.parametrize("offset,weighted", [(1.7e9, False), (1e8, True)])
def test_f_classif_large_offset_noise_does_not_outrank_signal(offset, weighted):
    rng = np.random.default_rng(9)
    n = 2000
    y = rng.integers(0, 2, size=n)
    X = rng.normal(size=(n, 4))
    X[:, 3] += 2 * y
    X[:, 0] += offset
    sample_weight = rng.uniform(0.5, 1.5, size=n) if weighted else None
    w = ensure_weights(sample_weight, n)
    expected = _scalar_anova(X - X.mean(axis=0), y, w)
    np.testing.assert_allclose(f_classif(X, y, w), expected, rtol=1e-6)
    selected = select_mrmr(
        X,
        y,
        k=1,
        task="classification",
        estimator="classic",
        sample_weight=sample_weight,
        subsample=None,
        verbose=False,
    )
    assert selected == ["x3"]


def test_f_classif_weighted_perfect_separator_and_constant_with_offset():
    y = np.tile([0, 1], 100)
    w = np.random.default_rng(9).uniform(0.5, 1.5, size=len(y))
    X = np.column_stack([1.7e9 + 3.25 * y, np.full(len(y), 1.7e9)])
    np.testing.assert_array_equal(f_classif(X, y, w), [1.0 / np.finfo(float).eps, 0.0])


def test_cefsplus_callback_bridge_matches_compiled_core(contract_data):
    opts = dict(k=3, return_objective=True, warn_noise_floor=False)
    reference, objective = sift.select_cached(contract_data.cache, contract_data.y, **opts)
    steps = []
    names, measured = sift.select_cached(
        contract_data.cache,
        contract_data.y,
        callback=lambda step, total, info: steps.append((step, total)),
        **opts,
    )
    assert names == reference and steps == [(1, 3), (2, 3), (3, 3)]
    np.testing.assert_array_equal(measured, objective)


def test_serial_mrmr_callback_bridge_matches_compiled_core(contract_data):
    opts = dict(k=3, task="regression", formula="difference", mrmr_backend="serial")
    reference = sift.select_mrmr(contract_data.X, contract_data.y, **opts)
    steps = []
    result = sift.select_mrmr(
        contract_data.X,
        contract_data.y,
        callback=lambda step, total, info: steps.append((step, total)),
        **opts,
    )
    assert result == reference
    assert steps == [(1, 3), (2, 3), (3, 3)]


def test_perfect_class_separator_does_not_truncate_mrmr_path():
    rng = np.random.default_rng(8)
    y = np.repeat([0, 1], 80)
    X = pd.DataFrame(
        {
            "perfect": y.astype(float),
            "signal": y + 0.2 * rng.normal(size=len(y)),
            "noise": rng.normal(size=len(y)),
        }
    )
    selected = select_mrmr(
        X, y, k=2, task="classification", estimator="classic", subsample=None, verbose=False
    )
    assert selected[0] == "perfect"
    assert len(selected) == 2


def test_cefsplus_default_keeps_suppressor_pair_eligible():
    rng = np.random.default_rng(200)
    n, p = (1500, 5)
    rho = 0.99
    x0 = rng.normal(size=n)
    x1 = rho * x0 + np.sqrt(1.0 - rho**2) * rng.normal(size=n)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    X["f0"] = x0
    X["f1"] = x1
    y = (x1 - x0) / np.sqrt(2.0 * (1.0 - rho))
    y += 0.1 * rng.normal(size=n)
    default = select_cefsplus(X, y, k=2, subsample=None, verbose=False)
    pruned = select_cefsplus(X, y, k=2, corr_prune=0.95, subsample=None, verbose=False)
    assert set(default) == {"f0", "f1"}
    assert len({"f0", "f1"} & set(pruned)) == 1


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_public_mrmr_rf_relevance_is_large_offset_invariant(task):
    rng = np.random.default_rng(12)
    X = rng.normal(size=(240, 5))
    y = 1.5 * X[:, 0] + 0.2 * X[:, 1] + rng.normal(size=len(X)) * 0.1
    if task == "classification":
        y = (y > np.median(y)).astype(np.int64)
    shifted = X.copy()
    shifted[:, 0] += 10000000000.0
    kwargs = dict(
        k=2, task=task, estimator="classic", relevance="rf", subsample=None, verbose=False
    )
    assert select_mrmr(X, y, **kwargs) == select_mrmr(shifted, y, **kwargs)


def test_sample_weight_length_mismatch_raises():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 4))
    y = X[:, 0] + rng.normal(size=30) * 0.1
    w_bad = np.ones(29)
    try:
        select_mrmr(
            X,
            y,
            k=2,
            task="regression",
            sample_weight=w_bad,
            relevance="f",
            estimator="classic",
            verbose=False,
        )
    except ValueError as exc:
        assert "sample_weight" in str(exc)
    else:
        raise AssertionError("Expected ValueError for mismatched sample_weight length.")


def test_filter_selectors_reject_invalid_k():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 5))
    y = X[:, 0] + rng.normal(size=40) * 0.1
    with pytest.raises(ValueError, match="k must be >= 1"):
        select_mrmr(X, y, k=0, task="regression", estimator="classic", verbose=False)
    with pytest.raises(ValueError, match="k must be >= 1"):
        select_jmi(X, y, k=-1, task="regression", estimator="r2", verbose=False)
    with pytest.raises(ValueError, match="k must be >= 1"):
        select_jmim(X, y, k=0, task="regression", estimator="r2", verbose=False)
    with pytest.raises(ValueError, match="k must be >= 1"):
        select_cefsplus(X, y, k=0, verbose=False)


def test_binned_information_xor_and_redundant_bit():
    a, b = np.tile(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), (8, 1)).T
    target = a ^ b
    score = binned_joint_mi(
        a, np.column_stack([b, a]), target, np.ones(len(a)), n_bins=2, y_kind="discrete"
    )
    np.testing.assert_allclose(score, [np.log(2), 0], atol=1e-14)


@pytest.mark.parametrize("selector", [select_jmi, select_jmim])
def test_binned_jmi_ranks_weak_binary_signal_above_continuous_noise(selector):
    rng = np.random.default_rng(0)
    n = 5000
    signal = rng.normal(size=n)
    binary = rng.integers(0, 2, size=n)
    noise = rng.normal(size=(n, 50))
    logit = signal + 0.3 * (2 * binary - 1)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    X = pd.DataFrame(np.column_stack([signal, binary, noise])).add_prefix("f")
    assert selector(X, y, k=2, task="classification", verbose=False) == ["f0", "f1"]


def test_ksg_information_matches_exhaustive_neighbor_counts():
    rng = np.random.default_rng(123)
    pair = rng.normal(size=(35, 2))
    y = pair[:, 1] + 0.1 * rng.normal(size=35)
    data = np.column_stack([pair, y])
    z = (data - data.mean(axis=0)) / data.std(axis=0)
    dp = cdist(z[:, :2], z[:, :2], metric="chebyshev")
    dy = cdist(z[:, 2:], z[:, 2:], metric="chebyshev")
    radius = np.sort(np.maximum(dp, dy), axis=1)[:, 3:4]
    counts = digamma((dp < radius).sum(axis=1)) + digamma((dy < radius).sum(axis=1))
    expected = digamma(3) + digamma(len(z)) - counts.mean()
    assert expected > 0.3
    actual = ksg_joint_mi(pair[:, 0], pair[:, 1:2], y, k=3)
    np.testing.assert_allclose(actual, [expected], atol=1e-12)


@pytest.mark.parametrize("selector,aggregate", [(select_jmi, sum), (select_jmim, min)])
def test_weighted_joint_information_path_against_pairwise_least_squares(selector, aggregate):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(70, 8))
    y = X @ rng.normal(size=8) + rng.normal(size=len(X))
    weight = np.linspace(0.3, 2.0, len(X))
    total = np.dot(weight, (y - np.average(y, weights=weight)) ** 2)

    def information(columns):
        design = np.column_stack([np.ones(len(X)), X[:, columns]])
        coef = np.linalg.lstsq(
            design * np.sqrt(weight[:, None]), y * np.sqrt(weight), rcond=None
        )[0]
        return -0.5 * np.log(np.dot(weight, (y - design @ coef) ** 2) / total)

    candidates = list(range(X.shape[1]))
    selected = [max(candidates, key=lambda j: information([j]))]
    while len(selected) < 5:
        remaining = [j for j in candidates if j not in selected]
        selected.append(
            max(remaining, key=lambda j: aggregate((information([i, j]) for i in selected)))
        )
    actual = selector(X, y, k=5, estimator="r2", task="regression", sample_weight=weight)
    assert actual == [f"x{j}" for j in selected]


@pytest.mark.parametrize("formula", ["difference", "quotient"])
def test_classic_mrmr_matches_scalar_weighted_redundancy_path(formula):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 8))
    y = X @ rng.normal(size=X.shape[1]) + rng.normal(size=len(X))
    w = np.linspace(0.3, 1.7, len(X))
    cov = np.cov(np.column_stack([X, y]).T, aweights=w, ddof=0)
    corr = cov / np.sqrt(np.outer(cov.diagonal(), cov.diagonal()))
    r2 = corr[:-1, -1] ** 2
    relevance = (len(y) - 2) * r2 / (1 - r2)
    selected = [int(np.argmax(relevance))]
    while len(selected) < 5:

        def criterion(j):
            redundancy = np.abs(corr[j, selected]).mean()
            return (
                relevance[j] / redundancy
                if formula == "quotient"
                else relevance[j] - redundancy
            )

        selected.append(max((j for j in range(X.shape[1]) if j not in selected), key=criterion))
    actual = select_mrmr(
        X,
        y,
        k=5,
        estimator="classic",
        task="regression",
        sample_weight=w,
        formula=formula,
        mrmr_backend="serial",
    )
    assert actual == [f"x{j}" for j in selected]


@pytest.mark.parametrize("backend", ["threads", "processes"])
def test_copula_rank_backends_agree_with_serial_on_weighted_ties(backend):
    from sift import build_cache

    rng = np.random.default_rng(204)
    X = rng.integers(0, 12, size=(140, 9)).astype(float)
    weight = np.linspace(0.3, 1.9, len(X))
    opts = dict(sample_weight=weight, compute_Rxx=True, subsample=None)
    serial = build_cache(X, rank_backend="serial", n_jobs=1, **opts)
    other = build_cache(X, rank_backend=backend, n_jobs=2, **opts)
    np.testing.assert_array_equal(other.valid_cols, serial.valid_cols)
    np.testing.assert_allclose(other.Z, serial.Z, rtol=0, atol=0)
    np.testing.assert_allclose(other.Rxx, serial.Rxx, rtol=1e-06, atol=1e-07)

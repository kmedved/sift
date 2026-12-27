"""Within-entity and within-period residuals on training and held-out panels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import sift
import sift.selection.within as within_mod
from sift.selection.auto_k import AutoKConfig
from sift.selection.within import (
    TWO_WAY_MAX_ITERATIONS,
    TWO_WAY_TOLERANCE,
    fit_within_transform,
    require_seen_within_validation_levels,
)


def test_within_validation_guard_preserves_direct_unseen_level_fallback():
    X = np.array([[0.0], [2.0]])
    y = np.array([0.0, 2.0])
    groups = np.array([0, 0])
    fitted = fit_within_transform("groups", X, y, groups, None, np.ones(2))
    with pytest.raises(ValueError, match="no validation entity can be demeaned"):
        require_seen_within_validation_levels(fitted, np.array([1, 1]))
    transformed, _ = fitted.transform(np.array([[100.0]]), np.array([100.0]), np.array([1]))
    np.testing.assert_allclose(transformed, [[99.0]])


def _weighted_level_means(values, codes, n_levels, weights):
    """Weighted mean of every column per level, written from scratch."""
    out = np.zeros((n_levels, values.shape[1]), dtype=np.float64)
    for level in range(n_levels):
        mask = codes == level
        mass = float(weights[mask].sum())
        if mass <= 0.0:
            continue
        out[level] = weights[mask] @ values[mask] / mass
    return out


def _converged_two_way(X, y, groups, time, w, *, time_first=False, tol=1e-13):
    """Alternate entity/time demeaning to convergence in plain numpy."""
    _, g_codes = np.unique(np.asarray(groups), return_inverse=True)
    _, t_codes = np.unique(np.asarray(time), return_inverse=True)
    n_g = int(g_codes.max()) + 1
    n_t = int(t_codes.max()) + 1
    Xw = np.array(X, dtype=np.float64, copy=True)
    if Xw.ndim == 1:
        Xw = Xw.reshape(-1, 1)
    yw = np.array(y, dtype=np.float64, copy=True).reshape(-1, 1)
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    order = [(t_codes, n_t), (g_codes, n_g)] if time_first else [(g_codes, n_g), (t_codes, n_t)]
    for _ in range(200000):
        step = 0.0
        for codes, n_levels in order:
            mX = _weighted_level_means(Xw, codes, n_levels, w)
            mY = _weighted_level_means(yw, codes, n_levels, w)
            Xw -= mX[codes]
            yw -= mY[codes]
            step = max(step, float(np.abs(mX).max()), float(np.abs(mY).max()))
        if step < tol:
            break
    return (Xw, yw.reshape(-1))


def _unbalanced_panel(seed=7, weighted=True):
    rng = np.random.default_rng(seed)
    rows = []
    for entity in range(12):
        start = entity % 9
        stop = min(18, start + 5 + entity % 6)
        rows.extend(((entity, period) for period in range(start, stop)))
    g = np.asarray([r[0] for r in rows])
    t = np.asarray([r[1] for r in rows])
    n = g.size
    X = np.column_stack(
        [
            rng.normal(size=n) + 2.0 * rng.normal(size=12)[g] + 1.5 * rng.normal(size=18)[t],
            rng.normal(size=n) + rng.normal(size=12)[g],
        ]
    )
    y = rng.normal(size=n) + rng.normal(size=18)[t]
    w = rng.uniform(0.2, 5.0, n) if weighted else np.ones(n)
    return (X, y, g, t, w)


def test_two_way_balanced_panel_matches_closed_form():
    rng = np.random.default_rng(3)
    n_g, n_t = (9, 7)
    g = np.repeat(np.arange(n_g), n_t)
    t = np.tile(np.arange(n_t), n_g)
    n = g.size
    col = rng.normal(size=n) + 2.0 * rng.normal(size=n_g)[g] + 1.5 * rng.normal(size=n_t)[t]
    X = col.reshape(-1, 1)
    y = rng.normal(size=n)
    w = np.ones(n)
    fitted = fit_within_transform("two_way", X, y, g, t, w)
    X_out, _y_out = fitted.transform(X, y, g, t)
    closed = (
        col
        - np.asarray([col[g == i].mean() for i in range(n_g)])[g]
        - np.asarray([col[t == j].mean() for j in range(n_t)])[t]
        + col.mean()
    )
    assert X_out[:, 0] == pytest.approx(closed, abs=1e-12)
    assert fitted.converged is True
    assert fitted.n_iterations <= 4
    assert fitted.max_residual < TWO_WAY_TOLERANCE


def test_two_way_unbalanced_weighted_matches_converged_oracle():
    X, y, g, t, w = _unbalanced_panel(weighted=True)
    fitted = fit_within_transform("two_way", X, y, g, t, w)
    X_out, y_out = fitted.transform(X, y, g, t)
    X_ref, y_ref = _converged_two_way(X, y, g, t, w)
    assert X_out == pytest.approx(X_ref, abs=1e-08)
    assert y_out == pytest.approx(y_ref, abs=1e-08)
    assert fitted.converged is True
    assert fitted.n_iterations <= TWO_WAY_MAX_ITERATIONS


def test_two_way_absorbed_features_and_target_are_zero_only_on_training_rows():
    rng = np.random.default_rng(0)
    g, t = np.where(rng.random((50, 30)) < 0.6)
    w = rng.uniform(0.5, 2.0, g.size)
    X = np.column_stack([t, g + t])
    y = 2 * t + 3
    X_out, y_out, fitted = within_mod.fit_transform_within("two_way", X, y, g, t, w)
    assert not np.any(X_out)
    assert not np.any(y_out)
    with pytest.raises(ValueError, match="no within-entity signal remains"):
        sift.select_cefsplus(
            X, y, k=1, groups=g, time=t, sample_weight=w, within="two_way", verbose=False,
        )

    # New observations at known levels can still have real deviations.
    X_new, y_new = fitted.transform(X[:2] + 1, y[:2] - 2, g[:2], t[:2])
    np.testing.assert_allclose(X_new, 1.0)
    np.testing.assert_allclose(y_new, -2.0)


def test_two_way_preserves_unit_residuals_at_large_offset():
    g, t = np.indices((6, 6)).reshape(2, -1)
    y = (-1.0) ** (g + t)
    X = (1e15 + y)[:, None]
    X_out, y_out, _ = within_mod.fit_transform_within("two_way", X, y, g, t, np.ones_like(y))
    np.testing.assert_array_equal(X_out[:, 0], y)
    np.testing.assert_array_equal(y_out, y)


def test_two_way_preserves_rescaled_and_nearly_absorbed_signals():
    X, y, g, t, w = _unbalanced_panel()
    z = X[:, 0]
    for signal in (z, 1e-9 * z, 1e9 * z, g + t + 1e-6 * z):
        data = pd.DataFrame({"noise": X[:, 1], "time": t, "signal": signal})
        selected = sift.select_cefsplus(
            data, z + 0.05 * y, k=1, groups=g, time=t, sample_weight=w,
            within="two_way", verbose=False,
        )
        assert selected == ["signal"]


def test_two_way_transform_reproduces_fitted_effects_on_held_out_rows():
    X, y, g, t, w = _unbalanced_panel(seed=13, weighted=True)
    train = np.arange(X.shape[0]) % 4 != 0
    fitted = fit_within_transform("two_way", X[train], y[train], g[train], t[train], w[train])
    X_va, y_va = fitted.transform(X[~train], y[~train], g[~train], t[~train])
    # Held-out rows must get exactly the accumulated fitted effects, not a
    # re-fit on the validation rows.
    g_codes = fitted.group_index.get_indexer(g[~train])
    t_codes = fitted.time_index.get_indexer(t[~train])
    assert np.all(g_codes >= 0) and np.all(t_codes >= 0)
    expected_X = X[~train] - fitted.group_effects_X[g_codes] - fitted.time_effects_X[t_codes]
    expected_y = y[~train] - fitted.group_effects_y[g_codes] - fitted.time_effects_y[t_codes]
    assert X_va == pytest.approx(expected_X, abs=1e-12)
    assert y_va == pytest.approx(expected_y, abs=1e-12)


def _staggered_entry_panel():
    """12 always-present entities plus 8 that enter only in the last periods."""
    rows = [(e, p) for e in range(12) for p in range(20)]
    rows += [(e, p) for e in range(12, 20) for p in (18, 19)]
    g = np.asarray([r[0] for r in rows])
    t = np.asarray([r[1] for r in rows])
    n = g.size
    rng = np.random.default_rng(5)
    entity = 4.0 * rng.normal(size=20)[g]
    within = rng.normal(size=n)
    X = pd.DataFrame(
        {"between_only": entity, "within_signal": within, "noise": rng.normal(size=n)}
    )
    y = entity + 1.5 * within + 0.05 * rng.normal(size=n)
    return (X, y, g, t)


def test_partially_unseen_validation_entities_warn_once_with_counts():
    X, y, g, t = _staggered_entry_panel()
    config = AutoKConfig(
        k_method="evaluate",
        strategy="time_holdout",
        val_frac=0.3,
        min_k=1,
        max_k=2,
        selection_rule="best",
    )
    with pytest.warns(UserWarning, match="fell back to the training grand mean") as rec:
        sift.select_cefsplus(
            X,
            y,
            k="auto",
            groups=g,
            time=t,
            within="groups",
            auto_k_config=config,
            verbose=False,
            subsample=None,
        )
    fallback = [w for w in rec if "fell back to the training grand mean" in str(w.message)]
    assert len(fallback) == 1
    message = str(fallback[0].message)
    # Independent oracle: reproduce the split and count the unseen rows.
    from sift.selection.auto_k_core import time_holdout_split

    train_idx, val_idx = time_holdout_split(t, 0.3)
    seen = set(np.unique(g[train_idx]).tolist())
    unseen = int(sum((1 for value in g[val_idx] if value not in seen)))
    assert unseen > 0
    assert f"{unseen} of {len(val_idx)} validation rows" in message
    assert f"{unseen / len(val_idx):.1%}" in message
    assert "entity" in message
    assert "late-entering" in message
    # The remedy must not send the user back to the holdout that warned.
    assert "strategy='time_holdout'" not in message


def test_impossible_within_splits_name_a_working_route():
    X, y, g, t = _staggered_entry_panel()
    config = AutoKConfig(
        k_method="gaussian_cv",
        strategy="time_holdout",
        n_splits=3,
        xfit_folds=3,
        val_frac=0.3,
        min_k=1,
        max_k=2,
        selection_rule="best",
    )
    with pytest.raises(ValueError) as excinfo:
        sift.select_cefsplus(
            X,
            y,
            k="auto",
            groups=g,
            time=t,
            within="two_way",
            auto_k_config=config,
            verbose=False,
            subsample=None,
        )
    message = str(excinfo.value)
    assert "cannot be validated" in message
    assert "strategy='kfold'" in message
    assert "gaussian_cv" in message and "xfit_objective" in message
    assert "keeps entity and time levels on both sides" in message


def test_gaussian_within_nonfinite_error_says_what_to_do():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(6), 8)
    n = g.size
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    X.loc[3, "a"] = np.nan
    y = rng.normal(size=n)
    with pytest.raises(ValueError) as excinfo:
        sift.select_cefsplus(
            X, y, k=1, groups=g, within="groups", verbose=False, subsample=None
        )
    message = str(excinfo.value)
    assert "X contains NaN or infinite values" in message
    assert "Impute or drop the non-finite rows" in message
    assert "classic" in message


def test_between_relevance_is_nan_with_two_or_fewer_entities():
    rng = np.random.default_rng(3)
    n_time = 12
    groups = np.repeat(np.arange(1), n_time)
    n = groups.size
    entity = 4.0 * rng.normal(size=1)[groups]
    X = pd.DataFrame(
        {
            "between_only": entity,
            "within_signal": rng.normal(size=n),
            "noise": rng.normal(size=n),
        }
    )
    y = entity + 0.8 * X["within_signal"].to_numpy() + 0.05 * rng.normal(size=n)
    result = sift.select_mrmr(
        X,
        y,
        k=1,
        task="regression",
        estimator="classic",
        groups=groups,
        within="groups",
        subsample=None,
        verbose=False,
        return_result=True,
    )
    between = result.ranking_["between_relevance"].to_numpy(dtype=float)
    assert np.isnan(between).all()


def test_two_way_metadata_reports_convergence_of_the_path_fit():
    X, y, g, t, w = _unbalanced_panel(seed=7, weighted=False)
    result = sift.select_cefsplus(
        X,
        y,
        k=1,
        within="two_way",
        groups=g,
        time=t,
        return_result=True,
        subsample=None,
        verbose=False,
    )
    fitted = fit_within_transform("two_way", X, y, g, t, w)
    meta = result.selector_metadata
    assert meta["within_two_way_iterations"] == fitted.n_iterations
    assert meta["within_two_way_converged"] is True
    assert meta["within_two_way_max_residual"] == fitted.max_residual
    assert meta["within_two_way_max_residual"] < TWO_WAY_TOLERANCE
    view_meta = sift.as_result(result).metadata
    assert view_meta["within_two_way_converged"] is True
    assert view_meta["within_two_way_max_residual"] == fitted.max_residual


def _staircase_panel(n_entities=12, width=3):
    """Entity i is observed only in periods i .. i + width - 1."""
    g = np.repeat(np.arange(n_entities), width)
    t = (np.arange(n_entities)[:, None] + np.arange(width)[None, :]).reshape(-1)
    rng = np.random.default_rng(0)
    n = g.size
    signal = rng.normal(size=n)
    X = pd.DataFrame({"signal": signal, "noise": rng.normal(size=n)})
    y = signal + 0.1 * rng.normal(size=n)
    return (X, y, g, t)


def _two_way_least_squares_residual(values, groups, time):
    """Exact unweighted two-way residual: OLS on entity and time dummies."""
    entity_dummies = pd.get_dummies(groups).to_numpy(dtype=float)
    time_dummies = pd.get_dummies(time).to_numpy(dtype=float)
    design = np.column_stack([entity_dummies, time_dummies])
    coef, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ coef


def test_two_way_iteration_cap_warns_and_reports_non_convergence(monkeypatch):
    X, y, g, t = _staircase_panel()
    exact = _two_way_least_squares_residual(X.to_numpy(), g, t)
    solved = fit_within_transform("two_way", X.to_numpy(), y, g, t, np.ones(g.size))
    X_solved, _ = solved.transform(X.to_numpy(), y, g, t)
    assert solved.converged is True
    assert X_solved == pytest.approx(exact, abs=1e-10)
    # Without the direct solve the same panel runs into the pass cap.
    monkeypatch.setattr(within_mod, "TWO_WAY_DIRECT_MAX_LEVELS", 0)
    with pytest.warns(UserWarning) as rec:
        result = sift.select_cefsplus(
            X,
            y,
            k=1,
            within="two_way",
            groups=g,
            time=t,
            return_result=True,
            subsample=None,
            verbose=False,
        )
    capped = [w for w in rec if "pass cap" in str(w.message)]
    assert len(capped) == 1
    meta = result.selector_metadata
    assert meta["within_two_way_iterations"] == TWO_WAY_MAX_ITERATIONS
    assert meta["within_two_way_converged"] is False
    residual = meta["within_two_way_max_residual"]
    assert residual > TWO_WAY_TOLERANCE
    # Independent check that the cap really cut the projection short: the
    # capped transform is measurably away from the exact least-squares
    # two-way residual.
    with pytest.warns(UserWarning, match="pass cap"):
        fitted = fit_within_transform("two_way", X.to_numpy(), y, g, t, np.ones(g.size))
    X_capped, _ = fitted.transform(X.to_numpy(), y, g, t)
    assert np.abs(X_capped - exact).max() > 1e-06
    assert fitted.max_residual == residual


def _panel(n_groups=8, n_time=6, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), n_time)
    time = np.tile(np.arange(n_time), n_groups)
    n = groups.shape[0]
    within_noise = rng.normal(size=n)
    entity = 3.0 * rng.normal(size=n_groups)[groups]
    X = pd.DataFrame(
        {"between_only": entity, "within_signal": within_noise, "noise": rng.normal(size=n)}
    )
    y = entity + 0.4 * within_noise + 0.05 * rng.normal(size=n)
    return (X, y, groups, time)


def test_within_groups_public_selectors_recover_within_signal():
    def selector(**kw):
        return sift.select_mrmr(task="regression", estimator="classic", **kw)

    X, y, groups, _time = _panel()
    selected = selector(X=X, y=y, k=1, groups=groups, within="groups", verbose=False)
    assert selected == ["within_signal"]


def test_unsupported_combinations_raise():
    X, y, groups, time = _panel()
    cache = sift.build_cache(X, subsample=None)
    with pytest.raises(ValueError, match="prebuilt cache"):
        sift.select_cefsplus(
            X, y, k=1, cache=cache, groups=groups, within="groups", verbose=False
        )
    with pytest.raises(ValueError, match="task='regression'"):
        sift.select_mrmr(
            X,
            (np.asarray(y) > np.median(y)).astype(int),
            k=1,
            task="classification",
            groups=groups,
            within="groups",
            verbose=False,
        )
    with pytest.raises(ValueError, match="requires groups"):
        sift.select_mrmr(X, y, k=1, task="regression", within="groups", verbose=False)
    with pytest.raises(ValueError, match="requires groups and time"):
        sift.select_mrmr(
            X, y, k=1, task="regression", groups=groups, within="two_way", verbose=False
        )
    with pytest.raises(ValueError, match="evaluate"):
        sift.select_cefsplus(
            X,
            y,
            k="auto",
            groups=groups,
            within="groups",
            auto_k_config=AutoKConfig(k_method="elbow", min_k=1, max_k=2),
            verbose=False,
        )
    with pytest.raises(ValueError, match="must be None, 'groups', or 'two_way'"):
        sift.select_mrmr(
            X, y, k=1, task="regression", groups=groups, within="entity", verbose=False
        )


def test_group_constant_large_offset_is_not_a_within_signal():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 7)
    weights = rng.uniform(0.2, 2.0, len(groups))
    x = (100000000.0 + rng.normal(size=20))[groups]
    X = pd.DataFrame({"entity_only": x})
    y = 2.0 * x
    time = np.tile(np.arange(7), 20)
    for estimator, extra in (
        ("classic", {"within": "groups"}),
        ("gaussian", {"within": "groups"}),
        ("classic", {"within": "two_way", "time": time}),
        ("gaussian", {"within": "two_way", "time": time}),
    ):
        with pytest.raises(ValueError, match="no within-entity signal remains"):
            sift.select_mrmr(
                X,
                y,
                k=1,
                task="regression",
                estimator=estimator,
                groups=groups,
                sample_weight=weights,
                subsample=None,
                verbose=False,
                return_result=True,
                **extra,
            )

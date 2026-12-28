"""Penalized stability selection, resampling and fitted feature frequencies."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.metrics import get_scorer, mean_squared_error
from sklearn.preprocessing import StandardScaler

import sift
import sift.stability as stability_module
from sift import StabilitySelector
from sift.sampling.stability import (
    _circular_block_sample,
    _group_subsample_indices,
    _moving_block_sample,
    _stationary_block_sample,
)
from sift.stability import _block_bootstrap_indices


@pytest.fixture
def b2_data():
    rng = np.random.default_rng(20260901)
    n_rows = 72
    signal = rng.normal(size=n_rows)
    weak = rng.normal(size=n_rows)
    noise = rng.normal(size=n_rows)
    y = 2.0 * signal - 0.3 * weak + rng.normal(scale=0.15, size=n_rows)
    groups = np.repeat(np.arange(8), 9)
    time = np.tile(np.arange(9), 8)
    weights = np.linspace(0.5, 1.5, n_rows)
    X = pd.DataFrame(
        {"signal": signal, "weak": weak, "noise": noise, "group": groups, "time": time}
    )
    return (X, y, groups, time, weights)


def test_stability_fit_and_threshold_tuning_accept_column_sugar_and_scorer(b2_data):
    X, y, groups, _time, _weights = b2_data
    features = X[["signal", "weak", "noise", "time"]]
    options = dict(
        n_bootstrap=4, alpha=0.2, threshold=0.4, n_jobs=1, random_state=0, verbose=False
    )
    from_column = sift.StabilitySelector(**options).fit(X, y, groups="group")
    from_array = sift.StabilitySelector(**options).fit(features, y, groups=groups)
    np.testing.assert_array_equal(
        from_column.selection_frequencies_, from_array.selection_frequencies_
    )
    assert list(from_column.feature_names_in_) == list(features.columns)
    threshold, diagnostics = from_column.tune_threshold(
        X, y, thresholds=(0.4, 0.6), cv=3, scoring=get_scorer("r2"), groups="group"
    )
    assert threshold in {0.4, 0.6}
    assert diagnostics["n_finite"].min() == 3


def test_stability_selector_block_bootstrap_runs():
    rng = np.random.default_rng(0)
    n, p = (120, 8)
    X = rng.normal(size=(n, p))
    y = X[:, 0] + rng.normal(size=n) * 0.2
    groups = np.repeat(np.arange(6), 20)
    time = np.tile(np.arange(20), 6)
    selector = StabilitySelector(
        n_bootstrap=5,
        threshold=0.1,
        alpha=0.01,
        random_state=0,
        n_jobs=1,
        verbose=False,
        block_size=5,
        block_method="moving",
    )
    selector.fit(X, y, groups=groups, time=time)
    assert selector.n_features_selected_ > 0


def test_group_subsample_draws_whole_groups_reproducibly():
    groups = np.repeat(np.arange(10), [3, 7, 1, 5, 4, 6, 2, 8, 9, 5])
    draws = list(_group_subsample_indices(groups, 20, 0.35, 0))
    assert len(draws) == 20
    for train, val in draws:
        drawn = np.unique(groups[train])
        assert len(drawn) == 3  # floor(0.35 * 10)
        np.testing.assert_array_equal(train, np.flatnonzero(np.isin(groups, drawn)))
        np.testing.assert_array_equal(val, np.flatnonzero(~np.isin(groups, drawn)))
    assert len({tuple(np.unique(groups[train])) for train, _ in draws}) > 1
    for (train, _), (again, _) in zip(draws, _group_subsample_indices(groups, 20, 0.35, 0)):
        np.testing.assert_array_equal(train, again)

    with pytest.raises(ValueError, match="at least two distinct groups"):
        next(_group_subsample_indices(np.zeros(6), 1, 0.5, 0))
    with pytest.raises(ValueError, match="draws no whole group out of 10"):
        next(_group_subsample_indices(groups, 1, 0.05, 0))


def test_group_subsample_keeps_every_class_in_classification_draws():
    # The positive class lives in 3 of 12 groups, so about one unconstrained
    # half-draw in ten misses it.
    groups = np.repeat(np.arange(12), 4)
    y = (groups < 3).astype(int)
    unconstrained = list(_group_subsample_indices(groups, 200, 0.5, 0))
    assert any(len(np.unique(y[train])) == 1 for train, _ in unconstrained)
    for train, _ in _group_subsample_indices(
        groups, 200, 0.5, 0, y=y, task="classification"
    ):
        assert set(y[train]) == {0, 1}
        assert len(np.unique(groups[train])) == 6

    one_group_class = (groups == 0).astype(int)
    with pytest.raises(ValueError, match="containing every class"):
        list(
            _group_subsample_indices(
                groups, 200, 0.1, 0, y=one_group_class, task="classification"
            )
        )


def test_stability_selector_group_resampling_draws_whole_groups(monkeypatch):
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(12), 10)
    X = rng.normal(size=(120, 5))
    y = X[:, 0] + rng.normal(size=120) * 0.2
    options = dict(n_bootstrap=6, alpha=0.05, random_state=0, n_jobs=1, verbose=False)

    drawn = []
    original = StabilitySelector._fit_single_stability_run

    def spy(self, X_scaled, y, sample_weight, train_idx, seed):
        drawn.append(np.asarray(train_idx))
        return original(self, X_scaled, y, sample_weight, train_idx, seed)

    monkeypatch.setattr(StabilitySelector, "_fit_single_stability_run", spy)
    selector = StabilitySelector(resample="groups", sample_frac=0.25, **options)
    selector.fit(X, y, groups=groups)
    assert len(drawn) == 6
    for train in drawn:
        kept = np.unique(groups[train])
        assert len(kept) == 3
        np.testing.assert_array_equal(train, np.flatnonzero(np.isin(groups, kept)))
    assert 0 in selector.selected_features_
    configured = selector.result_view_.reproducibility_()["configuration"]["configured"]
    assert configured["resample"] == "groups"

    with pytest.raises(ValueError, match="resample='groups' requires groups"):
        StabilitySelector(resample="groups", **options).fit(X, y)
    with pytest.raises(ValueError, match="resample must be 'auto' or 'groups'"):
        StabilitySelector(resample="blocks", **options).fit(X, y, groups=groups)

    # The default is the row draw it always was, with or without groups.
    default = StabilitySelector(**options).fit(X, y, groups=groups)
    explicit = StabilitySelector(resample="auto", **options).fit(X, y)
    np.testing.assert_array_equal(
        default.selection_frequencies_, explicit.selection_frequencies_
    )
    assert not np.array_equal(default.coef_bootstrap_, selector.coef_bootstrap_)


def test_stationary_block_sample_wraps_right_edge():

    class FakeRng:
        def integers(self, low, high=None):
            return 4

        def geometric(self, p):
            return 3

    sample = _stationary_block_sample(np.arange(5), mean_block_size=2, n=5, rng=FakeRng())
    assert sample[:3] == [4, 0, 1]


def test_block_bootstrap_matches_groupwise_draws_in_time_order():
    rng = np.random.default_rng(84)
    groups = rng.permutation(np.repeat([0, 1, 2], [5, 7, 4]))
    time = rng.permutation(len(groups))
    ordered_groups = np.split(np.lexsort((time, groups)), [5, 12])
    for method, sample in (
        ("moving", _moving_block_sample),
        ("circular", _circular_block_sample),
        ("stationary", _stationary_block_sample),
    ):
        rng = np.random.default_rng(188)
        draws = _block_bootstrap_indices(
            len(groups),
            2,
            groups,
            time,
            block_method=method,
            random_state=188,
            sample_frac=0.5,
            min_oob=0,
        )
        for _ in range(2):
            train, val = next(draws)
            # The first group wins the tied half-row remainder.
            parts = [
                sample(idx, 2, size, rng) for idx, size in zip(ordered_groups, [3, 3, 2])
            ]
            oob = [
                np.setdiff1d(idx, np.unique(part), assume_unique=True)
                for idx, part in zip(ordered_groups, parts)
            ]
            np.testing.assert_array_equal(train, np.concatenate(parts), strict=True)
            np.testing.assert_array_equal(val, np.concatenate(oob), strict=True)


def test_block_bootstrap_sample_frac_sets_rounded_panel_draw_budget():
    groups = np.repeat(np.arange(3), [5, 11, 20])
    time = np.concatenate([np.arange(size) for size in [5, 11, 20]])
    half = list(
        _block_bootstrap_indices(
            len(groups),
            2,
            groups,
            time,
            block_size=3,
            random_state=17,
            min_oob=0,
            sample_frac=0.5,
        )
    )
    full = list(
        _block_bootstrap_indices(
            len(groups),
            2,
            groups,
            time,
            block_size=3,
            random_state=17,
            min_oob=0,
            sample_frac=1.0,
        )
    )
    assert all((len(train) == 18 for train, _ in half))
    assert all((len(train) == 36 for train, _ in full))
    for train, val in half + full:
        assert np.intersect1d(np.unique(train), val).size == 0
        assert np.all((train >= 0) & (train < len(groups)))
        assert np.all((val >= 0) & (val < len(groups)))
    repeat = list(
        _block_bootstrap_indices(
            len(groups),
            2,
            groups,
            time,
            block_size=3,
            random_state=17,
            min_oob=0,
            sample_frac=0.5,
        )
    )
    assert all(
        (
            np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
            for a, b in zip(half, repeat)
        )
    )


def _single_column_problem(task):
    rng = np.random.default_rng(9)
    X = pd.DataFrame(rng.normal(size=(80, 4)), columns=["a", "b", "c", "d"])
    signal = X["a"].to_numpy() + 0.5 * X["b"].to_numpy() + 0.3 * rng.normal(size=80)
    if task == "classification":
        y = np.where(signal > 0.0, "up", "down")
    else:
        y = signal
    return (X, y)


def _as_single_column(y, shape):
    if shape == "frame":
        return pd.DataFrame({"target": y})
    return np.asarray(y).reshape(-1, 1)


def test_stability_single_column_2d_target_fits_exactly_like_1d():
    X, y = _single_column_problem("classification")
    kwargs = dict(
        task="classification",
        n_bootstrap=6,
        random_state=0,
        n_jobs=1,
        verbose=False,
        threshold=0.5,
        use_smart_sampler=True,
        sampler_config=sift.SmartSamplerConfig(size=0.8, method="residual"),
    )
    flat = sift.StabilitySelector(**kwargs).fit(X, y)
    column = sift.StabilitySelector(**kwargs).fit(X, _as_single_column(y, "column"))
    np.testing.assert_array_equal(column.selection_frequencies_, flat.selection_frequencies_)
    np.testing.assert_array_equal(column.mean_abs_coef_, flat.mean_abs_coef_)
    np.testing.assert_array_equal(column.selected_features_, flat.selected_features_)
    assert column.alpha_ == flat.alpha_
    assert column.selected_feature_names_ == flat.selected_feature_names_
    assert flat.selected_feature_names_[0] == "a"
    np.testing.assert_array_equal(column.classes_, ["down", "up"])


def test_stability_threshold_tuning_is_target_scale_invariant():
    rng = np.random.default_rng(10)
    X = pd.DataFrame(rng.normal(size=(120, 5)), columns=[f"f{i}" for i in range(5)])
    y = 1.2 * X["f0"].to_numpy() - 0.5 * X["f1"].to_numpy() + rng.normal(scale=0.5, size=len(X))
    options = dict(
        n_bootstrap=6,
        sample_frac=0.7,
        threshold=0.5,
        alpha=None,
        n_jobs=1,
        random_state=11,
        verbose=False,
        store_coefs=False,
    )
    baseline = StabilitySelector(**options).fit(X, y)
    scaled = StabilitySelector(**options).fit(X, y * 100.0)
    best, results = baseline.tune_threshold(X, y, thresholds=(0.4, 0.6, 0.8), cv=3)
    best_scaled, results_scaled = scaled.tune_threshold(
        X, y * 100.0, thresholds=(0.4, 0.6, 0.8), cv=3
    )
    assert best == best_scaled
    np.testing.assert_allclose(
        results[["mean_score", "n_features"]],
        results_scaled[["mean_score", "n_features"]],
        rtol=1e-10,
        atol=1e-12,
    )


def test_stability_smart_sampler_rejects_explicit_nonnumeric_feature_names():
    rng = np.random.default_rng(32)
    X = pd.DataFrame({"a": rng.normal(size=120), "category": np.resize(["left", "right"], 120)})
    y = X["a"].to_numpy() + 0.05 * rng.normal(size=len(X))
    selector = StabilitySelector(
        n_bootstrap=2,
        alpha=0.1,
        use_smart_sampler=True,
        n_jobs=1,
        random_state=0,
        verbose=False,
    )
    with pytest.raises(ValueError, match="must reference numeric.*non-numeric"):
        selector.fit(X, y, feature_names=["a", "category"])


def test_stability_accepts_ordered_one_dimensional_feature_name_containers():
    feature_names = pd.Index(["a", "c"])
    expected = ["a", "c"]
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(100, 3)), columns=["a", "b", "c"])
    y = X["a"].to_numpy() + 0.05 * rng.normal(size=len(X))
    selector = StabilitySelector(
        n_bootstrap=2, threshold=0.0, alpha=0.1, n_jobs=1, random_state=0, verbose=False
    ).fit(X, y, feature_names=feature_names)
    assert list(selector.feature_names_in_) == expected
    assert selector.get_feature_names_out(feature_names).shape == (2,)


def test_stability_rejects_duplicate_and_empty_feature_names():
    from sift import StabilitySelector

    rng = np.random.default_rng(29)
    X = pd.DataFrame(rng.normal(size=(120, 3)), columns=["a", "b", "c"])
    y = X["a"].to_numpy() + 0.1 * rng.normal(size=len(X))
    options = dict(n_bootstrap=4, alpha=0.3, n_jobs=1, verbose=False, random_state=0)
    X_dup = pd.concat([X[["a"]], X], axis=1)
    with pytest.raises(ValueError, match="Duplicate DataFrame column labels"):
        StabilitySelector(**options).fit(X_dup, y)
    fitted = StabilitySelector(**options).fit(X, y)
    with pytest.raises(ValueError, match="Duplicate DataFrame column labels"):
        fitted.transform(X_dup)
    with pytest.raises(ValueError, match="feature_names must be unique"):
        StabilitySelector(**options).fit(X.to_numpy(), y, feature_names=["a", "a", "b"])
    with pytest.raises(ValueError, match="non-empty"):
        StabilitySelector(**options).fit(X.to_numpy(), y, feature_names=[])
    with pytest.raises(ValueError, match="non-empty"):
        StabilitySelector(**options).fit(X, y, feature_names=[])
    with pytest.raises(ValueError, match="feature_names must be unique"):
        StabilitySelector(**options).fit(
            X.to_numpy(), y, feature_names=[float("nan"), float("nan"), "b"]
        )
    # Explicit names must reference existing DataFrame columns.
    with pytest.raises(ValueError, match="missing"):
        StabilitySelector(**options).fit(X, y, feature_names=["a", "zzz"])


def test_stability_selector_default_classification_alpha_stays_sparse():
    rng = np.random.default_rng(1)
    n, p = (600, 30)
    X = rng.normal(size=(n, p))
    y = (
        2.0 * X[:, 0] - 1.7 * X[:, 1] + 1.4 * X[:, 2] + 1.1 * X[:, 3] + rng.normal(size=n) > 0.0
    ).astype(int)
    selector = StabilitySelector(
        n_bootstrap=30,
        threshold=0.6,
        task="classification",
        alpha=None,
        random_state=1,
        n_jobs=1,
        verbose=False,
    ).fit(X, y)
    assert set(range(4)) <= set(selector.selected_features_.tolist())
    assert selector.n_features_selected_ <= 8
    assert float(np.max(selector.selection_frequencies_[4:])) < selector.threshold


def test_plot_coef_distributions_matches_equivalent_nan_feature_name():
    plt = pytest.importorskip("matplotlib.pyplot")
    selector = StabilitySelector(verbose=False)
    selector.coef_bootstrap_ = np.array([[0.2, 0.0], [0.3, 0.1]])
    selector.feature_names_in_ = [float("nan"), "b"]
    selector.selection_frequencies_ = np.array([1.0, 0.5])
    fig, _axes = selector.plot_coef_distributions(features=[float("nan")])
    plt.close(fig)


def test_stability_classif_wrapper():
    from sift import stability_classif

    np.random.seed(42)
    n, p = (200, 20)
    X = pd.DataFrame(np.random.randn(n, p), columns=[f"f{i}" for i in range(p)])
    y = (X["f0"] + X["f1"] > 0).astype(int)
    selected = stability_classif(
        X,
        y,
        k=10,
        n_bootstrap=10,
        threshold=0.1,
        alpha=0.1,
        random_state=0,
        n_jobs=1,
        verbose=False,
    )
    assert isinstance(selected, list)
    assert len(selected) == 10
    assert all((isinstance(f, str) for f in selected))


def test_stability_selector_validates_sample_weight():
    rng = np.random.default_rng(123)
    n, p = (40, 5)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = X["f0"] + rng.normal(size=n) * 0.1
    bad_weights = [
        np.ones(n - 1),
        np.r_[np.ones(n - 1), -1.0],
        np.r_[np.ones(n - 1), np.nan],
        np.zeros(n),
    ]
    for weights in bad_weights:
        selector = StabilitySelector(
            n_bootstrap=2, threshold=0.1, alpha=0.1, n_jobs=1, verbose=False, random_state=0
        )
        with pytest.raises(ValueError, match="sample_weight"):
            selector.fit(X, y, sample_weight=weights)


@pytest.mark.parametrize(
    "selector_kwargs,match",
    [
        pytest.param({"task": "bad"}, "task must be", id="selector_kwargs0-task must be"),
        pytest.param(
            {"block_method": "bad"},
            "block_method must be",
            id="selector_kwargs1-block_method must be",
        ),
        pytest.param(
            {"parallel_backend": "bad"},
            "parallel_backend must be",
            id="selector_kwargs2-parallel_backend must be",
        ),
        pytest.param(
            {"sample_frac": 0}, "sample_frac must be", id="selector_kwargs3-sample_frac must be"
        ),
        pytest.param(
            {"n_bootstrap": 0}, "n_bootstrap must be", id="selector_kwargs5-n_bootstrap must be"
        ),
        pytest.param(
            {"threshold": -0.1}, "threshold must be", id="selector_kwargs6-threshold must be"
        ),
    ],
)
def test_stability_selector_validates_runtime_options(selector_kwargs, match):
    rng = np.random.default_rng(321)
    X = pd.DataFrame(rng.normal(size=(20, 4)), columns=[f"f{i}" for i in range(4)])
    y = X["f0"] + rng.normal(size=20) * 0.1
    selector = StabilitySelector(n_jobs=1, verbose=False, **selector_kwargs)
    with pytest.raises(ValueError, match=match):
        selector.fit(X, y)


def test_tune_threshold_refits_selection_inside_each_outer_fold(monkeypatch):
    X = np.arange(18, dtype=float).reshape(9, 2)
    X[1, 0] = np.nan
    y = np.arange(9, dtype=float)
    fit_sizes = []
    downstream_sizes = []

    class FoldSelector:
        def set_params(self, **kwargs):
            return self

        def fit(self, X_fit, y_fit):
            fit_sizes.append((len(X_fit), len(y_fit), bool(np.isnan(X_fit).any())))
            self.selection_frequencies_ = np.array([1.0, 0.0])
            return self

    class Downstream:
        def fit(self, X_fit, y_fit):
            downstream_sizes.append((len(X_fit), len(y_fit)))
            return self

    monkeypatch.setattr(stability_module, "clone", lambda selector: FoldSelector())
    monkeypatch.setattr(stability_module, "make_pipeline", lambda *steps: Downstream())
    monkeypatch.setattr(
        stability_module,
        "get_scorer",
        lambda scoring: lambda model, X_val, y_val: float(len(X_val)),
    )
    selector = StabilitySelector(alpha=0.1, n_jobs=1, random_state=0, verbose=False)
    selector.selection_frequencies_ = np.array([1.0, 0.0])
    selector.feature_names_in_ = ["x0", "x1"]
    selector.n_features_in_ = 2
    best_threshold, results = selector.tune_threshold(X, y, thresholds=[0.5], cv=3)
    assert best_threshold == 0.5
    assert [(n_x, n_y) for n_x, n_y, _ in fit_sizes] == [(6, 6)] * 3
    assert sorted((has_nan for _, _, has_nan in fit_sizes)) == [False, True, True]
    assert downstream_sizes == [(6, 6), (6, 6), (6, 6)]
    assert results.loc[0, "n_features"] == 1.0
    assert results.loc[0, "n_finite"] == 3


@pytest.mark.parametrize("ratio", [1.0, 0.5])
def test_alpha_path_matches_weighted_fold_local_fits(ratio):
    rng = np.random.default_rng(21)
    X = rng.normal(size=(120, 5))
    y = 2.0 * X[:, 0] - X[:, 1] + rng.normal(size=len(X))
    weights = rng.lognormal(size=len(X))
    X[::5, 0] = np.nan
    train, val = X[:80], X[80:]
    means = np.ma.average(np.ma.masked_invalid(train), axis=0, weights=weights[:80])
    train = np.where(np.isnan(train), means, train)
    val = np.where(np.isnan(val), means, val)
    scaler = StandardScaler().fit(train, sample_weight=weights[:80])
    alphas = np.array([0.01, 0.1, 0.5])
    expected = []
    for alpha in alphas:
        model = (
            Lasso(alpha=alpha, tol=1e-10) if ratio == 1.0
            else ElasticNet(alpha=alpha, l1_ratio=ratio, tol=1e-10)
        )
        model.fit(scaler.transform(train), y[:80], sample_weight=weights[:80])
        pred = model.predict(scaler.transform(val))
        expected.append(mean_squared_error(y[80:], pred, sample_weight=weights[80:]))

    scores = StabilitySelector(l1_ratio=ratio)._alpha_fold_scores(
        X[:80], y[:80], weights[:80], X[80:], y[80:], weights[80:], alphas
    )
    np.testing.assert_allclose(-scores, expected, rtol=1e-7)


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_alpha_search_scores_the_high_weight_signal(task):
    rng = np.random.default_rng(34)
    X = rng.normal(size=(600, 4))
    positive = np.arange(len(X)) % 5 == 0
    y = np.where(positive, X[:, 0], -X[:, 0]) + rng.normal(scale=0.15, size=len(X))
    weights = np.where(positive, 16.0, 1.0)
    target = y if task == "regression" else y > 0
    fit = StabilitySelector(task=task, n_bootstrap=20).fit(X, target, sample_weight=weights)
    assert fit.selection_frequencies_[0] == 1.0
    if task == "regression":
        # Independent three-fold fits choose grid point 23 on the weighted scale.
        scale = np.sqrt(np.average((y - np.average(y, weights=weights))**2, weights=weights))
        assert fit.alpha_ == pytest.approx(scale * np.logspace(-4, 0, 30)[23])


@pytest.mark.parametrize("alpha, ratio", [(None, 1.0), (0.1, 0.5)])
def test_zero_weight_outliers_match_dropping_rows(alpha, ratio):
    rng = np.random.default_rng(8)
    X = rng.normal(size=(500, 8))
    y = 1.5 * X[:, 0] + 0.3 * rng.normal(size=len(X))
    weights = np.ones(len(X))
    weights[-50:] = 0
    X[-50:, 0] = y[-50:] = 1000
    options = dict(n_bootstrap=15, alpha=alpha, l1_ratio=ratio)
    dropped = StabilitySelector(**options).fit(X[:-50], y[:-50])
    weighted = StabilitySelector(**options).fit(X, y, sample_weight=weights)
    assert weighted.alpha_ == dropped.alpha_
    assert weighted.selection_frequencies_[0] == 1.0
    np.testing.assert_array_equal(weighted.coef_bootstrap_, dropped.coef_bootstrap_)


def test_unit_weights_match_unweighted_with_single_class_first_time_fold():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 5))
    time = np.arange(len(X))
    y = time > 51
    options = dict(task="classification", n_bootstrap=3)
    plain = StabilitySelector(**options).fit(X, y, time=time)
    weighted = StabilitySelector(**options).fit(X, y, sample_weight=np.ones(len(X)), time=time)
    assert weighted.alpha_ == plain.alpha_
    np.testing.assert_array_equal(weighted.coef_bootstrap_, plain.coef_bootstrap_)


def test_one_se_alpha_rule_prefers_stronger_regularization():
    alphas = np.array([0.05, 0.1, 0.2, 0.4])
    scores = np.array([[-1.02, -0.92, -1.015, -1.2], [-1.02, -1.08, -1.015, -1.2]])
    assert StabilitySelector()._select_alpha(alphas, scores) == 0.2
    assert StabilitySelector(alpha_rule="best")._select_alpha(alphas, scores) == 0.1


def test_stability_regression_wrapper_returns_up_to_k_without_padding():
    from sift import StabilitySelector, stability_regression

    rng = np.random.default_rng(123)
    n, p = (160, 12)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = X["f0"] + 0.2 * X["f1"] + rng.normal(size=n) * 0.8
    options = dict(n_bootstrap=8, alpha=0.05, n_jobs=1, random_state=5, verbose=False)
    selected = stability_regression(X, y, k=6, threshold=0.999, **options)
    # k caps the count; threshold gates membership. Never-selected features
    # must not be used as padding, so an unattainable threshold yields fewer
    # than k features (possibly zero).
    reference = StabilitySelector(threshold=0.999, max_features=6, **options).fit(X, y)
    assert selected == reference.selected_feature_names_
    assert len(selected) <= 6
    frequencies = np.asarray(reference.selection_frequencies_)
    name_to_idx = {name: i for i, name in enumerate(X.columns)}
    assert all((frequencies[name_to_idx[name]] >= 0.999 for name in selected))
    capped = stability_regression(X, y, k=1, threshold=0.3, **options)
    assert len(capped) <= 1


def test_stability_alpha_cv_uses_group_splits_without_group_overlap():
    selector = StabilitySelector(alpha=None, task="regression", verbose=False)
    idx = np.arange(12)
    groups = np.repeat(np.arange(4), 3)
    cv = selector._alpha_cv(idx, np.zeros(12), groups=groups, time=None)
    assert isinstance(cv, list)
    for train_idx, val_idx in cv:
        train_groups = set(groups[train_idx].tolist())
        val_groups = set(groups[val_idx].tolist())
        assert train_groups.isdisjoint(val_groups)


def test_stability_bootstrap_duplicate_rows_sum_weights(monkeypatch):
    captured = {}

    class FakeLasso:
        def __init__(self, *, alpha, max_iter):
            self.alpha = alpha
            self.max_iter = max_iter

        def fit(self, X, y, sample_weight):
            captured["X"] = np.asarray(X)
            captured["y"] = np.asarray(y)
            captured["sample_weight"] = np.asarray(sample_weight)
            self.coef_ = np.array([1.0, 0.0])
            return self

    monkeypatch.setattr(stability_module, "Lasso", FakeLasso)
    selector = StabilitySelector(alpha=0.1, task="regression", verbose=False)
    selector.alpha_ = 0.1
    X = np.arange(8, dtype=float).reshape(4, 2)
    y = np.arange(4, dtype=float)
    sample_weight = np.array([1.0, 3.0, 2.0, 5.0])
    selector._fit_single_stability_run(
        X, y, sample_weight, train_idx=np.array([2, 0, 2, 1]), seed=0
    )
    np.testing.assert_array_equal(captured["X"], X[[0, 1, 2]])
    np.testing.assert_array_equal(captured["y"], y[[0, 1, 2]])
    np.testing.assert_allclose(captured["sample_weight"], [1.0, 3.0, 4.0])


def test_stability_refit_without_stored_coefs_clears_old_coef_matrix():
    rng = np.random.default_rng(50)
    X = pd.DataFrame(rng.normal(size=(120, 5)), columns=[f"f{i}" for i in range(5)])
    y = X["f0"] + rng.normal(size=120) * 0.1
    selector = StabilitySelector(
        n_bootstrap=5,
        threshold=0.1,
        alpha=0.05,
        store_coefs=True,
        n_jobs=1,
        random_state=0,
        verbose=False,
    ).fit(X, y)
    assert hasattr(selector, "coef_bootstrap_")
    selector.store_coefs = False
    selector.fit(X, y)
    assert not hasattr(selector, "coef_bootstrap_")
    with pytest.raises(ValueError, match="store_coefs=True"):
        selector.get_coef_stability()


def test_stability_failed_refit_clears_partial_and_old_state(monkeypatch):
    rng = np.random.default_rng(51)
    X = pd.DataFrame(rng.normal(size=(100, 4)), columns=[f"f{i}" for i in range(4)])
    y = X["f0"] + rng.normal(size=100) * 0.1
    selector = StabilitySelector(
        n_bootstrap=5, threshold=0.1, alpha=0.05, n_jobs=1, random_state=0, verbose=False
    ).fit(X, y)
    assert hasattr(selector, "selection_frequencies_")
    X_new = X.rename(columns={col: f"new_{col}" for col in X.columns})

    def fail_run(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(selector, "_run_stability_chunks", fail_run)
    with pytest.raises(RuntimeError, match="boom"):
        selector.fit(X_new, y)
    with pytest.raises(NotFittedError):
        selector.get_feature_info()
    with pytest.raises(NotFittedError):
        selector.transform(X_new)


def test_get_coef_stability_is_warning_free_for_never_selected_features():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 6)), columns=[f"f{i}" for i in range(6)])
    y = 2.0 * X["f0"].to_numpy() + rng.normal(scale=0.1, size=120)
    selector = StabilitySelector(
        task="regression",
        n_bootstrap=8,
        threshold=0.6,
        store_coefs=True,
        random_state=0,
        verbose=False,
    )
    selector.fit(X, y)
    selector.coef_bootstrap_[:, 5] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = selector.get_coef_stability()
    row = table.set_index("feature").loc["f5"]
    assert row["coef_mean"] == 0.0 and row["coef_std"] == 0.0
    assert np.isinf(row["coef_cv"])
    assert np.isfinite(table.set_index("feature").loc["f0", "coef_cv"])


def test_reports_mark_only_supported_features_under_max_features():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 6)), columns=list("abcdef"))
    y = X[list("abcd")].sum(axis=1) + rng.normal(scale=0.1, size=120)
    selector = StabilitySelector(
        alpha=0.05, n_bootstrap=8, threshold=0.5, max_features=2, store_coefs=True,
        random_state=0, verbose=False,
    ).fit(X, y)
    assert (selector.selection_frequencies_ >= selector.threshold).sum() > 2
    for threshold in (0.5, 0.6):
        selector.set_threshold(threshold)
        expected = set(X.columns[selector.get_support()])
        assert len(expected) == 2
        for report in (selector.get_feature_info(), selector.get_coef_stability()):
            assert set(report.loc[report["selected"], "feature"]) == expected


def _nullable_problem(dtype):
    """Return a frame with pd.NA in a nullable column, its float64 twin, and y."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 4)), columns=list("abcd"))
    y = 3.0 * X["a"] + X["b"] + rng.normal(scale=0.1, size=120)
    values = X["a"] > 0 if dtype == "boolean" else (3.0 * X["a"]).round()
    X["a"] = values.astype(dtype)
    X.loc[[3, 40, 77], "a"] = pd.NA
    plain = X.assign(a=X["a"].to_numpy(dtype=float, na_value=np.nan))
    return X, plain, y


@pytest.mark.parametrize("dtype", ["Int64", "Float64", "boolean"])
def test_nullable_columns_with_na_match_float_nan(dtype):
    X, plain, y = _nullable_problem(dtype)
    options = dict(alpha=0.05, n_bootstrap=6, n_jobs=1, random_state=0, verbose=False)
    fitted = StabilitySelector(**options).fit(X, y)
    reference = StabilitySelector(**options).fit(plain, y)
    np.testing.assert_array_equal(
        fitted.selection_frequencies_, reference.selection_frequencies_
    )
    assert "a" in fitted.selected_feature_names_
    transformed = fitted.transform(X)
    assert transformed.dtype == np.float64
    np.testing.assert_array_equal(transformed, reference.transform(plain))

    threshold, diagnostics = fitted.tune_threshold(X, y, thresholds=(0.5, 0.7))
    expected_threshold, expected = reference.tune_threshold(
        plain, y, thresholds=(0.5, 0.7)
    )
    assert threshold == expected_threshold
    assert diagnostics["n_finite"].min() == 3
    pd.testing.assert_frame_equal(diagnostics, expected)


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
def test_smart_sampler_nullable_columns_with_na_match_float_nan(dtype):
    X, plain, y = _nullable_problem(dtype)
    options = dict(
        alpha=0.05, n_bootstrap=6, n_jobs=1, random_state=0, verbose=False,
        use_smart_sampler=True, sampler_config=sift.SmartSamplerConfig(size=1.0),
    )
    np.testing.assert_array_equal(
        StabilitySelector(**options).fit(X, y).selection_frequencies_,
        StabilitySelector(**options).fit(plain, y).selection_frequencies_,
    )

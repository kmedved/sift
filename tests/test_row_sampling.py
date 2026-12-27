"""Sampling probabilities, chronological coverage and grouped row selection."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

import sift
from sift import RowSample, panel_config, sample_rows, smart_sample
from sift.sampling import chronological_sample
from sift.sampling.anchors import first_per_group
from sift.sampling.smart import _capped_pi, _class_gradient, _ordered_draw


def _frame(n=1200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    f0, f1 = (rng.normal(size=n), rng.normal(size=n))
    return pd.DataFrame(
        {
            "group": np.repeat(["b", "a", "c"], n // 3),
            "time": np.tile(np.arange(n // 3), 3),
            "f0": f0,
            "f1": f1,
            "y": f0 + 0.2 * f1 + rng.standard_t(3, size=n),
            "label": np.arange(n).astype(str),
        },
        index=np.arange(10000, 10000 + n),
    )


def test_removed_1x_fields_fail_with_a_migration_hint():
    with pytest.raises(TypeError, match=f"{'sample_frac'}:"):
        sift.smart_sample(_frame(), ["f0", "f1"], "y", **{"sample_frac": 1})
    with pytest.raises(TypeError):
        sift.SmartSamplerConfig(**{"sample_frac": 1})


def test_full_size_keeps_every_row_in_order_with_unit_weights():
    source = _frame(n=30)
    out = sift.smart_sample(source.copy(), ["f0", "f1"], "y", size=1.0)
    pd.testing.assert_frame_equal(out.drop(columns="sample_weight"), source)
    np.testing.assert_array_equal(out["sample_weight"].to_numpy(), np.ones(30))


def test_config_validates_on_construction_replace_and_use():
    with pytest.raises(ValueError, match="size"):
        sift.SmartSamplerConfig(size=1.5)
    with pytest.raises(ValueError, match="uniform_mix"):
        replace(sift.SmartSamplerConfig(), uniform_mix=2.0)
    config = sift.SmartSamplerConfig()
    config.task = "ranking"
    with pytest.raises(ValueError, match="task must be one of"):
        sift.smart_sample(_frame(), ["f0", "f1"], "y", config)
    with pytest.raises(TypeError, match="group_col"):
        sift.SmartSamplerConfig(group_col=3)
    with pytest.raises(ValueError, match="method must be one of"):
        sift.SmartSamplerConfig(method="smart")
    with pytest.raises(ValueError, match="shape only method='chronological'"):
        sift.SmartSamplerConfig(group_col="group")
    with pytest.raises(ValueError, match="strata_col applies only"):
        sift.SmartSamplerConfig(strata_col="season", method="uniform")
    with pytest.raises(ValueError, match="needs group_col or time_col"):
        sift.SmartSamplerConfig(method="chronological")
    with pytest.raises(ValueError, match="strata_col needs group_col or time_col"):
        sift.SmartSamplerConfig(method="residual", strata_col="season")
    assert sift.SmartSamplerConfig(method="residual", group_col="group").group_col == "group"
    with pytest.raises(ValueError, match="needs a pilot"):
        sift.SmartSamplerConfig(method="residual", pilot=None)
    with pytest.raises(ValueError, match="apply only to method='residual'"):
        sift.SmartSamplerConfig(pilot=None)
    with pytest.raises(TypeError, match="anchor_fn"):
        sift.SmartSamplerConfig(anchor_fn="first")
    with pytest.raises(TypeError, match="verbose"):
        sift.SmartSamplerConfig(verbose="yes")
    assert sift.SmartSamplerConfig(verbose=np.bool_(True)).verbose
    with pytest.raises(TypeError, match="SmartSamplerConfig or None"):
        sift.smart_sample(_frame(), ["f0", "f1"], "y", {"size": 0.1})


def test_rejects_input_weight_column_instead_of_overwriting_it():
    source = _frame()
    source["sample_weight"] = 1.0
    with pytest.raises(ValueError, match="input already has one.*Rename or drop that column"):
        sift.smart_sample(source, ["f0", "f1"], "y")


def test_smart_sample_rejects_target_in_pilot_features():
    with pytest.raises(ValueError, match="y_col='y'.*feature_cols"):
        smart_sample(_frame(), ["f0", "y"], "y", method="residual")


@pytest.mark.parametrize("task, target", [("regression", "_y"), ("classification", "_y_enc")])
def test_smart_sampling_rejects_stability_target_collision(task, target):
    rng = np.random.default_rng(8)
    X = pd.DataFrame(rng.normal(size=(240, 2)), columns=["noise", "x"])
    y = rng.normal(size=len(X)) if task == "regression" else rng.integers(2, size=len(X))
    selector = sift.StabilitySelector(
        task=task, use_smart_sampler=True, n_bootstrap=2, alpha=0.1, random_state=8
    )
    with pytest.raises(ValueError, match=f"y_col='{target}'.*feature_cols"):
        selector.fit(X.rename(columns={"noise": target}), y)
    selector.fit(X, y)
    assert list(selector.feature_names_in_) == list(X.columns)


def test_default_pilot_rejects_non_numeric_features_and_non_frames():
    with pytest.raises(TypeError, match="non-numeric: \\['label'\\]"):
        sift.smart_sample(_frame(), ["f0", "label"], "y", method="residual")
    assert len(sift.smart_sample(_frame(), ["f0", "label"], "y", size=0.1)) == 120
    with pytest.raises(TypeError, match="requires a pandas DataFrame"):
        sift.smart_sample(_frame().to_numpy(), ["f0"], "y")
    with pytest.raises(ValueError, match="at least one column"):
        sift.smart_sample(_frame(), [], "y", method="residual")


def test_residual_config_draws_along_the_timeline_like_sample_rows():
    source = _frame()
    source["season"] = np.where(source["time"] < source["time"].max() / 2, 2023, 2024)
    options = dict(size=0.25, method="residual", random_state=5)
    config = replace(sift.panel_config("group", "time", strata_col="season"), **options)
    out = sift.smart_sample(source, ["f0", "f1"], "y", config)
    direct = sift.sample_rows(
        source[["f0", "f1"]],
        source["y"],
        groups=source["group"],
        time=source["time"],
        strata=source["season"],
        **options,
    )
    np.testing.assert_array_equal(out.index.to_numpy(), source.index.to_numpy()[direct.indices])
    np.testing.assert_allclose(out["sample_weight"].to_numpy(), direct.weights)
    assert len(out) == 300 and out["sample_weight"].nunique() > 1
    random_order = sift.smart_sample(source, ["f0", "f1"], "y", **options)
    assert set(out.index) != set(random_order.index)
    even = sift.smart_sample(source, ["f0", "f1"], "y", config, uniform_mix=1.0)
    share = source.groupby(["season", "group"]).size() * 0.25
    kept = even.groupby(["season", "group"]).size().reindex(share.index, fill_value=0)
    assert (kept - share).abs().max() <= 2


def test_classification_target_uses_the_class_gradient():
    source = _frame()
    source["cls"] = np.where(source["y"] > 0, "pos", "neg")
    out = sift.smart_sample(
        source, ["f0", "f1"], "cls", size=0.25, method="residual", random_state=0
    )
    assert len(out) == 300
    assert set(out["cls"]) == {"pos", "neg"}


def test_circular_time_blocks_bound_gaps():
    frame = pd.DataFrame({"player": 1, "time": np.arange(50)}).sample(frac=1, random_state=7)
    positions = chronological_sample(
        frame, 10, group_col="player", time_col="time", random_state=4
    )
    times = np.sort(frame.iloc[positions]["time"].to_numpy())
    gaps = np.diff(np.r_[times, times[0] + len(frame)])
    assert gaps.max() <= 9


def test_many_small_groups_and_missing_ids():
    frame = pd.DataFrame({"player": [None, None, "a", "b", "c", "d"], "time": range(6)})
    kwargs = {"group_col": "player", "time_col": "time", "random_state": 4}
    assert chronological_sample(frame, 0, **kwargs).size == 0
    np.testing.assert_array_equal(chronological_sample(frame, 6, **kwargs), np.arange(6))
    first = chronological_sample(frame, 2, **kwargs)
    np.testing.assert_array_equal(first, chronological_sample(frame, 2, **kwargs))
    assert len(np.unique(first)) == 2
    with pytest.raises(ValueError, match="number of rows"):
        chronological_sample(frame, 7, **kwargs)
    with pytest.raises(ValueError, match="missing"):
        chronological_sample(frame.assign(time=np.nan), 2, **kwargs)


def test_panel_config_with_first_per_group_anchor_keeps_every_entity():
    rng = np.random.default_rng(0)
    n_groups, per_group = (30, 40)
    df = pd.DataFrame(
        {
            "g": np.repeat(np.arange(n_groups), per_group),
            "t": np.tile(np.arange(per_group), n_groups),
            "x1": rng.normal(size=n_groups * per_group),
            "y": rng.normal(size=n_groups * per_group),
        }
    )
    cfg = panel_config("g", "t", size=0.2)
    cfg.anchor_fn = first_per_group
    out = smart_sample(df, ["x1"], "y", config=cfg)
    assert len(out) == int(0.2 * len(df))
    assert out["g"].nunique() == n_groups
    for _g, grp in out.groupby("g"):
        assert grp["t"].min() == 0


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = X[:, 0] - 0.5 * X[:, 1] + rng.standard_t(3, size=n) * (0.3 + np.abs(X[:, 2]))
    return (X, y)


def test_fraction_and_count_draw_exact_sorted_unique_rows():
    X, y = _data()
    for size, expected in ((0.2, 600), (0.05, 150), (777, 777)):
        s = sample_rows(X, y, size, pilot=X[:, 0], random_state=0, method="residual")
        assert isinstance(s, RowSample)
        assert len(s) == expected
        assert s.n_rows == len(y)
        assert np.all(np.diff(s.indices) > 0)
        assert s.indices.dtype == np.int64
        assert s.weights.mean() == pytest.approx(1.0)
        assert np.all((s.inclusion_prob > 0) & (s.inclusion_prob <= 1))
        np.testing.assert_allclose(
            s.weights * s.inclusion_prob, (s.weights * s.inclusion_prob)[0]
        )
        assert s.fraction == pytest.approx(expected / len(y))


def test_take_handles_arrays_frames_and_series():
    X, y = _data(n=500)
    df = pd.DataFrame(X, columns=list("abc"), index=np.arange(1000, 1500))
    s = sample_rows(
        df,
        pd.Series(y, index=df.index),
        0.1,
        pilot=LinearRegression(),
        random_state=1,
        method="residual",
    )
    np.testing.assert_array_equal(s.take(X), X[s.indices])
    assert s.take(df).index.tolist() == (1000 + s.indices).tolist()
    assert s.take(pd.Series(y)).tolist() == y[s.indices].tolist()
    assert s.take(list(y)).tolist() == y[s.indices].tolist()


@pytest.mark.parametrize(
    "method", ["residual", "residual_timeline", "uniform", "chronological"]
)
def test_raw_inverse_probability_totals_are_unbiased(method):
    # Horvitz-Thompson: sum(y / inclusion_prob) over the sample estimates sum(y),
    # including forced rows (probability 1).
    X, y = _data(n=4000, seed=1)
    forced = np.zeros(len(y), bool)
    forced[np.argsort(y)[-5:]] = True
    groups = np.repeat(np.arange(40), 100)
    kwargs = {
        "residual": {"pilot": X[:, 0]},
        "uniform": {},
        "residual_timeline": {"pilot": X[:, 0], "groups": groups, "method": "residual"},
        "chronological": {"groups": groups},
    }[method]
    kwargs.setdefault("method", method)
    totals = []
    for r in range(300):
        s = sample_rows(X, y, 0.1, always_include=forced, random_state=r, **kwargs)
        totals.append(np.sum(y[s.indices] / s.inclusion_prob))
    se = np.std(totals) / np.sqrt(len(totals))
    assert abs(np.mean(totals) - y.sum()) < 4 * se


def _mixed_pi(score, k, uniform_mix):
    return (1 - uniform_mix) * _capped_pi(score, k) + uniform_mix * k / score.size


def test_ordered_draw_is_exact_and_matches_inclusion_probability():
    # A small uniform_mix puts the capped rows' probability at or next to 1,
    # where a row can fill a whole unit of cumulative probability.
    rng = np.random.default_rng(11)
    n, k, draws = (400, 60, 20000)
    score = np.abs(rng.standard_t(2, size=n))
    score[rng.choice(n, 8, replace=False)] = 10000.0
    pi = _mixed_pi(score, k, 0.02)
    assert pi.max() > 0.98 - 0.5 * (0.02 == 0.5)
    order = rng.permutation(n)
    counts = np.zeros(n)
    for _ in range(draws):
        drawn = _ordered_draw(order, pi, k, rng)
        assert drawn.size == k and np.unique(drawn).size == k
        counts[drawn] += 1
    se = np.sqrt(pi * (1 - pi) / draws) + 0.0001
    assert np.max(np.abs(counts / draws - pi) / se) < 5.0


def test_ordered_draw_keeps_every_prefix_within_one_row_of_its_probability():
    # One row per unit of cumulative probability: along the order, the rows
    # drawn so far never differ from the probability so far by more than one.
    rng = np.random.default_rng(5)
    n, k = (3000, 450)
    pi = _mixed_pi(np.abs(rng.standard_t(3, size=n)), k, 0.5)
    order = rng.permutation(n)
    for _ in range(50):
        taken = np.zeros(n)
        taken[_ordered_draw(order, pi, k, rng)] = 1
        assert np.abs(np.cumsum(taken[order]) - np.cumsum(pi[order])).max() <= 1 + 1e-09


def test_residual_timeline_draw_does_not_lock_onto_a_repeating_series():
    # The same repeating series as above, now drawn in time order, where one
    # shared start would keep all the ones or none of them.
    n = 5000
    y = (np.arange(n) % 5 == 4).astype(float)
    means = []
    for seed in range(100):
        s = sample_rows(
            None,
            y,
            0.2,
            pilot=np.zeros(n),
            time=np.arange(n),
            random_state=seed,
            method="residual",
        )
        assert len(s) == 1000 and np.unique(s.indices).size == 1000
        means.append(np.average(y[s.indices], weights=s.weights))
    assert 0.15 < min(means) and max(means) < 0.25
    # Equal probabilities and a period of exactly 1 / fraction rows.
    weekday = np.arange(n) % 5
    for seed in range(20):
        s = sample_rows(
            None,
            y,
            0.2,
            pilot=np.zeros(n),
            time=np.arange(n),
            uniform_mix=1.0,
            random_state=seed,
            method="residual",
        )
        np.testing.assert_allclose(s.weights, 1.0)
        assert np.all(np.abs(np.bincount(weekday[s.indices], minlength=5) / 1000 - 0.2) < 0.06)


def test_uniform_share_bounds_weights_even_with_outliers():
    X, y = _data(n=5000)
    y = y.copy()
    y[:5] = 1000000.0
    s = sample_rows(X, y, 0.2, pilot=LinearRegression(), random_state=0, method="residual")
    # Every row keeps at least uniform_mix * k / n = 0.1, so raw 1/pi <= 10; a capped
    # row has pi = 0.5 * 1 + 0.5 * 0.2 = 0.6.
    raw = 1.0 / s.inclusion_prob
    assert raw.max() <= 10.0 + 1e-09
    assert raw.min() == pytest.approx(1 / 0.6)
    outliers = np.isin(s.indices, np.arange(5))
    np.testing.assert_allclose(s.inclusion_prob[outliers], 0.6)


def test_rows_the_pilot_fits_exactly_stay_drawable():
    rng = np.random.default_rng(0)
    y = rng.normal(size=2000)
    pred = np.where(np.arange(2000) < 1000, y, 0.0)
    seen = np.zeros(2000, dtype=bool)
    for seed in range(20):
        s = sample_rows(None, y, 0.2, pilot=pred, random_state=seed, method="residual")
        assert s.inclusion_prob.min() >= 0.5 * 0.2 - 1e-12
        seen[s.indices] = True
    assert seen[:1000].mean() > 0.5


def test_chronological_method_spreads_along_each_timeline():
    groups = np.repeat(np.arange(10), 100)
    time = np.tile(np.arange(100), 10)[::-1].copy()
    s = sample_rows(size=100, method="chronological", groups=groups, time=time, random_state=2)
    for g in range(10):
        t = np.sort(time[s.indices][groups[s.indices] == g])
        assert len(t) == 10
        gaps = np.r_[np.diff(t), t[0] + 100 - t[-1]]
        assert gaps.max() < 20
    single = sample_rows(size=0.2, method="chronological", time=np.arange(5000), random_state=0)
    weekday = np.arange(5000) % 5
    assert np.all(np.abs(np.bincount(weekday[single.indices], minlength=5) / 1000 - 0.2) < 0.05)


def test_structure_arguments_do_not_apply_to_the_uniform_method():
    X, y = _data(n=500)
    for kwargs in (
        {"groups": np.zeros(500)},
        {"time": np.arange(500)},
        {"strata": np.zeros(500)},
    ):
        with pytest.raises(ValueError, match="method='uniform' draws rows in random order"):
            sample_rows(size=0.1, method="uniform", **kwargs)
    with pytest.raises(ValueError, match="needs groups or time"):
        sample_rows(X, y, 0.1, method="chronological")
    with pytest.raises(ValueError, match="strata needs groups or time"):
        sample_rows(X, y, 0.1, method="residual", strata=np.zeros(500))
    with pytest.raises(ValueError, match="time must not contain missing values"):
        sample_rows(X, y, 0.1, method="residual", time=np.r_[np.nan, np.arange(499.0)])
    with pytest.raises(ValueError, match="needs a pilot"):
        sample_rows(X, y, 0.1, pilot=None, method="residual")
    with pytest.raises(ValueError, match="method must be one of"):
        sample_rows(X, y, 0.1, method="smart")


def test_class_gradient_is_norm_of_logloss_gradient():
    classes = np.array([0, 1, 2])
    y = np.array([0, 2, 1])
    proba = np.array([[0.7, 0.2, 0.1], [0.3, 0.3, 0.4], [0.1, 0.1, 0.8]])
    onehot = np.eye(3)[y]
    np.testing.assert_allclose(
        _class_gradient(y, proba, classes), np.linalg.norm(onehot - proba, axis=1)
    )
    binary = _class_gradient(np.array([0, 1]), np.array([0.25, 0.25]), np.array([0, 1]))
    np.testing.assert_allclose(binary, np.sqrt(2) * np.array([0.25, 0.75]))


def test_pilot_slice_with_one_class_scores_the_other_class_highest():
    rng = np.random.default_rng(0)
    n = 6000
    X = rng.normal(size=(n, 4))
    y = np.full(n, 1 - 0)
    y[1234] = 0
    with pytest.warns(RuntimeWarning, match="single class"):
        s = sample_rows(
            X, y, 0.2, task="classification", pilot="auto", random_state=0, method="residual"
        )
    assert len(s) == 1200
    common = s.indices != 1234
    np.testing.assert_allclose(s.inclusion_prob[common], 0.5 * 1199 / 5999 + 0.5 * 0.2)
    assert s.inclusion_prob[~common] == pytest.approx([0.5 + 0.5 * 0.2] * (~common).sum())


def test_classification_pilot_without_predict_proba_is_rejected():
    X, y = _data()
    with pytest.raises(TypeError, match="predict_proba"):
        sample_rows(X, (y > 0).astype(int), 0.1, pilot=LinearRegression(), method="residual")


def test_perfect_pilot_falls_back_to_equal_probability_with_warning():
    _, y = _data()
    with pytest.warns(RuntimeWarning, match="pilot fits every row exactly"):
        s = sample_rows(None, y, 0.1, pilot=y, method="residual")
    np.testing.assert_allclose(s.weights, 1.0)


def test_auto_pilot_column_rule_covers_arrays():
    n = 200
    y = np.random.default_rng(0).normal(size=n)
    assert (
        len(sample_rows(np.c_[np.arange(n) % 2 == 0, np.arange(n)], y, 0.2, method="residual"))
        == 40
    )
    stamps = np.array(pd.date_range("2020-01-01", periods=n)).reshape(-1, 1)
    for X in (stamps, np.array([["x"]] * n)):
        with pytest.raises(TypeError, match="non-numeric: \\['<array>'\\]"):
            sample_rows(X, y, 0.2, method="residual")
    assert len(sample_rows(None, y, 0.2, method="residual", pilot=np.zeros(n))) == 40


@pytest.mark.parametrize(
    "kwargs,error,match",
    [
        pytest.param(
            {"size": 0}, ValueError, "row count >= 1", id="kwargs0-ValueError-row count >= 1"
        ),
        pytest.param(
            {"size": float("nan")},
            ValueError,
            "fraction in \\(0, 1\\]",
            id="kwargs3-ValueError-fraction in \\\\(0, 1\\\\]",
        ),
        pytest.param(
            {"size": True},
            TypeError,
            "int row count or a float",
            id="kwargs4-TypeError-int row count or a float",
        ),
        pytest.param(
            {"pilot_size": -3}, ValueError, "pilot_size", id="kwargs6-ValueError-pilot_size"
        ),
        pytest.param(
            {"uniform_mix": 1.5}, ValueError, "uniform_mix", id="kwargs7-ValueError-uniform_mix"
        ),
        pytest.param(
            {"uniform_mix": 0.0},
            ValueError,
            "uniform_mix must be in \\(0, 1\\]",
            id="kwargs8-ValueError-uniform_mix must be in \\\\(0, 1\\\\]",
        ),
        pytest.param(
            {"task": "ranking"},
            ValueError,
            "task must be one of",
            id="kwargs10-ValueError-task must be one of",
        ),
        pytest.param(
            {"pilot": 3}, TypeError, "pilot must be", id="kwargs11-TypeError-pilot must be"
        ),
        pytest.param(
            {"random_state": 1.5},
            TypeError,
            "random_state",
            id="kwargs12-TypeError-random_state",
        ),
    ],
)
def test_invalid_arguments_are_rejected(kwargs, error, match):
    X, y = _data(n=100)
    with pytest.raises(error, match=match):
        sample_rows(X, y, method="residual", **{"size": 0.1, **kwargs})


def test_target_and_shape_validation():
    X, y = _data(n=100)
    with pytest.raises(ValueError, match="y is required"):
        sample_rows(X, None, 0.1, method="residual")
    with pytest.raises(ValueError, match="needs at least one of"):
        sample_rows(None, None, 0.1, pilot=None, method="residual")
    bad = y.copy()
    bad[0] = np.inf
    with pytest.raises(ValueError, match="finite for regression"):
        sample_rows(X, bad, 0.1, method="residual")
    labels = np.array(["a", None] * 50, dtype=object)
    with pytest.raises(ValueError, match="missing labels"):
        sample_rows(X, labels, 0.1, task="classification", method="residual")
    with pytest.raises(ValueError, match="groups must be 1-D"):
        sample_rows(X, y, 0.1, groups=np.zeros(99), method="residual")
    with pytest.raises(ValueError, match="numeric"):
        sample_rows(
            X, np.array(["a"] * 100, dtype=object), 0.1, task="regression", method="residual"
        )


def test_default_method_is_a_uniform_draw_without_a_pilot():
    X, y = _data(n=1000)
    s = sample_rows(X, y, 0.1, random_state=0)
    assert s.method == "uniform" and s.task is None
    assert len(s) == 100 and np.all(s.weights == 1.0)
    np.testing.assert_array_equal(
        s.indices,
        sample_rows(
            size=0.1, method="uniform", always_include=np.zeros(1000, bool), random_state=0
        ).indices,
    )
    assert sift.SmartSamplerConfig().method == "uniform"


def test_periodic_anchors_respects_time_order():
    from sift.sampling.anchors import periodic_anchors

    df = pd.DataFrame(
        {
            "group": ["A", "A", "A", "A"],
            "month": [1, 1, 2, 2],
            "time": [2, 1, 2, 1],
            "value": [20, 10, 20, 10],
        }
    )
    anchor_fn = periodic_anchors("month")
    mask = anchor_fn(df, "group", "time")
    # For month 1: time 1 (row 1) is first
    # For month 2: time 1 (row 3) is first
    expected = np.array([False, True, False, True])
    np.testing.assert_array_equal(mask, expected)

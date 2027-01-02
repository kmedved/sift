"""Categorical transformations and their integration with selector fitting."""

from __future__ import annotations

import importlib.util
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import sift
from sift import (
    AutoKConfig,
    CEFSPlusBinarySelector,
    CEFSPlusSelector,
    KnockoffSelector,
    MRMRSelector,
    as_result,
    select_cefsplus,
    select_cefsplus_binary,
    select_mrmr,
)
from sift._preprocess import OneHotBlockEncoder, _onehot_level_identity
from sift._unsupervised_cat import UnsupervisedCatEncoder


def _binary_categorical_data():
    rng = np.random.default_rng(120)
    n = 72
    team = np.where(np.arange(n) % 3 == 0, "red", "blue")
    target = np.where(team == "red", "yes", "no")
    X = pd.DataFrame(
        {"team": pd.Categorical(team), "noise": rng.normal(size=n), "weak": rng.normal(size=n)}
    )
    sample_weight = np.linspace(0.5, 1.5, n)
    return (X, target, sample_weight)


def test_missing_category_encoders_has_clean_dependency_error():
    if importlib.util.find_spec("category_encoders") is not None:
        pytest.skip("category_encoders is installed; positive cells cover this path")
    X, y_binary, _ = _binary_categorical_data()
    y = (y_binary == "yes").astype(float)
    with pytest.raises(ImportError, match="category_encoders.*pip install"):
        sift.select_cefsplus(
            X,
            y,
            k=1,
            cat_features=["team"],
            cat_encoding="target",
            allow_full_data_target_encoding=True,
            subsample=None,
            verbose=False,
        )


@pytest.mark.categorical
def test_category_encoder_backed_function_and_selector_routes():
    pytest.importorskip("category_encoders")
    X, y, _ = _binary_categorical_data()
    y = (y == "yes").astype(float)
    opts = dict(
        k=1,
        task="regression",
        estimator="classic",
        cat_features=["team"],
        cat_encoding="target",
    )
    features = sift.select_mrmr(X, y, allow_full_data_target_encoding=True, **opts)
    selector = sift.MRMRSelector(**opts).fit(X, y)
    assert features == list(selector.get_feature_names_out()) == ["team"]
    assert np.isfinite(np.asarray(selector.transform(X))).all()


def test_duplicate_labels_rejected_when_encoding():
    rng = np.random.default_rng(9)
    n = 80
    lev = rng.integers(0, 4, n)
    frame = pd.DataFrame(
        np.column_stack([rng.normal(size=n), rng.normal(size=n)]), columns=["a", "a"]
    )
    frame["c"] = [f"L{v}" for v in lev]
    y = pd.Series(rng.normal(size=n) + lev * 0.5)
    numeric = frame.drop(columns=["c"])
    ok = MRMRSelector(k=1).fit(numeric, y)
    assert len(ok.get_feature_names_out()) == 1
    with pytest.raises(ValueError, match="unique DataFrame column names"):
        MRMRSelector(k=2, cat_features=["c"], cat_encoding="ordinal").fit(frame, y)


def _codes(values, *, col="c", weights=None):
    """Ordinal codes for a raw column, as a plain list of floats."""
    frame = pd.DataFrame({col: values})
    enc = UnsupervisedCatEncoder([col], method="ordinal").fit(frame, sample_weight=weights)
    return enc.transform(frame)[col].to_numpy().tolist()


def _exact_order_key(value):
    """Independent oracle: (0, instant) or (1, duration) in exact nanoseconds."""
    ns_per = {
        unit: int(np.timedelta64(1, unit).astype("timedelta64[ns]").astype(np.int64))
        for unit in ("W", "D", "h", "m", "s", "ms", "us", "ns")
    }
    micro = timedelta(microseconds=1)
    if isinstance(value, pd.Timestamp):
        return (0, _exact_order_key(value.to_pydatetime(warn=False))[1] + value.nanosecond)
    if isinstance(value, pd.Timedelta):
        unit, _ = np.datetime_data(value.asm8.dtype)
        return (1, int(value.asm8.astype(np.int64)) * ns_per[unit])
    if isinstance(value, datetime):
        offset = value.utcoffset() or timedelta(0)
        since_year_one = (value.replace(tzinfo=None) - datetime(1, 1, 1)) // micro
        epoch = (datetime(1970, 1, 1) - datetime(1, 1, 1)) // micro
        return (0, (since_year_one - epoch - offset // micro) * 1000)
    if isinstance(value, date):
        return (0, (value - date(1970, 1, 1)).days * ns_per["D"])
    if isinstance(value, timedelta):
        return (1, value // micro * 1000)
    unit, count = np.datetime_data(value.dtype)
    ticks = int(value.astype(np.int64)) * count
    if isinstance(value, np.timedelta64):
        if unit in ("Y", "M"):
            return (1, int(value.astype("timedelta64[s]").astype(np.int64)) * ns_per["s"])
        return (1, ticks * ns_per[unit])
    if unit in ("Y", "M"):
        return (0, int(value.astype("datetime64[D]").astype(np.int64)) * ns_per["D"])
    return (0, ticks * ns_per[unit])


def _random_datetime_like(rng):
    kind = int(rng.integers(9))
    if kind == 0:
        stamp = datetime(int(rng.integers(1, 10000)), int(rng.integers(1, 13)), 1)
        return stamp + timedelta(
            days=int(rng.integers(28)), microseconds=int(rng.integers(86400 * 10**6))
        )
    if kind == 1:
        base = datetime(1, 1, 1, 12) if rng.random() < 0.3 else datetime(9999, 12, 31, 12)
        if rng.random() < 0.4:
            base = datetime(int(rng.integers(1, 10000)), 6, 1)
        minutes = int(rng.integers(-1439, 1440))
        moved = base + timedelta(minutes=int(rng.integers(-600, 600)))
        return moved.replace(tzinfo=timezone(timedelta(minutes=minutes)))
    if kind == 2:
        return date(
            int(rng.integers(1, 10000)), int(rng.integers(1, 13)), int(rng.integers(1, 29))
        )
    if kind == 3:
        return timedelta(
            days=int(rng.integers(-999999999, 1000000000)),
            microseconds=int(rng.integers(86400 * 10**6)),
        )
    if kind == 4:
        unit = ["s", "ms", "us", "ns"][int(rng.integers(4))]
        if unit == "ns":
            ns = int(rng.integers(pd.Timestamp.min.value, pd.Timestamp.max.value))
            return pd.Timestamp(ns, tz="UTC" if rng.random() < 0.5 else None)
        naive = datetime(int(rng.integers(1, 10000)), int(rng.integers(1, 13)), 1, 7, 8, 9)
        return pd.Timestamp(np.datetime64(naive, unit))
    if kind == 5:
        unit = ["s", "ms", "us", "ns"][int(rng.integers(4))]
        return pd.Timedelta(np.timedelta64(int(rng.integers(-(2**63) + 1, 2**63)), unit))
    if kind == 6:
        unit = ["W", "D", "h", "m", "s", "ms", "us", "ns"][int(rng.integers(8))]
        return np.datetime64(int(rng.integers(-(2**63) + 1, 2**63)), unit)
    if kind == 7:
        unit = ["Y", "M"][int(rng.integers(2))]
        return np.datetime64(int(rng.integers(-(10**12), 10**12)), unit)
    unit = ["Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns"][int(rng.integers(10))]
    bound = 10**9 if unit in ("Y", "M") else 2**63
    return np.timedelta64(int(rng.integers(-bound + 1, bound)), unit)


def test_datetime_like_order_matches_an_exact_oracle_on_random_mixes():
    rng = np.random.default_rng(20260927)
    for _ in range(300):
        values = [_random_datetime_like(rng) for _ in range(int(rng.integers(2, 8)))]
        codes = _codes(pd.Series(values + ["x"], dtype=object))
        assert codes[-1] == max(codes)
        keys = [_exact_order_key(value) for value in values]
        for key_a, code_a, a in zip(keys, codes, values):
            for key_b, code_b, b in zip(keys, codes, values):
                if key_a < key_b:
                    assert code_a < code_b, (a, b)


def test_decimal_and_fraction_levels_order_as_numbers():
    assert _codes([Decimal(10), Decimal(2), 3]) == [2.0, 0.0, 1.0]
    assert _codes([Fraction(1, 2), Fraction(1, 3), 1]) == [1.0, 0.0, 2.0]
    assert _codes([Fraction(7, 3), Decimal("2.5"), 2, 2.4]) == [1.0, 3.0, 0.0, 2.0]
    assert _codes(["x", Decimal(5), 1, "a"]) == [3.0, 1.0, 0.0, 2.0]
    assert _codes([Fraction(1), Decimal(1), 1.0, 1]) == [3.0, 2.0, 1.0, 0.0]
    assert _codes([Decimal("Infinity"), Decimal(1), 10**400]) == [2.0, 0.0, 1.0]
    assert _codes([Decimal("NaN"), Decimal(1), "a"]) == [2.0, 0.0, 1.0]


def _encodings(values):
    """Ordinal codes, frequencies and one-hot column names of a raw object column."""
    frame = pd.DataFrame({"c": pd.Series(values, dtype=object)})
    ordinal = UnsupervisedCatEncoder(["c"], method="ordinal").fit_transform(frame)
    frequency = UnsupervisedCatEncoder(["c"], method="frequency").fit_transform(frame)
    onehot = OneHotBlockEncoder(["c"]).fit(frame).transform(frame)
    return (ordinal["c"].tolist(), frequency["c"].tolist(), list(onehot.columns))


def _scalar(count, dtype):
    """A numpy scalar with a count multiplier, e.g. one tick of ``m8[3D]``."""
    return np.array([count], dtype=dtype)[0]


def test_numpy_durations_are_one_level_per_exact_length():
    td = np.timedelta64
    assert _encodings([_scalar(1, "m8[3D]"), td(1, "D"), td(3, "D"), td(2, "D")]) == (
        [2.0, 0.0, 2.0, 1.0],
        [0.5, 0.25, 0.5, 0.25],
        ["c__3 days 00:00:00", "c__1 days 00:00:00", "c__2 days 00:00:00"],
    )
    assert _codes(
        pd.Series([_scalar(3, "m8[15m]"), td(3, "m"), td(45, "m")], dtype=object)
    ) == [1.0, 0.0, 1.0]
    assert _codes(pd.Series([_scalar(1, "m8[2Y]"), td(24, "M"), td(1, "Y")], dtype=object)) == [
        1.0,
        1.0,
        0.0,
    ]
    assert _encodings([td(5000, "ps"), td(5, "ns")]) == (
        [0.0, 0.0],
        [1.0, 1.0],
        ["c__0 days 00:00:00.000000005"],
    )
    assert _encodings([td(1, "ns"), td(1000, "ps"), td(1001, "ps")]) == (
        [0.0, 0.0, 1.0],
        [2 / 3, 2 / 3, 1 / 3],
        ["c__0 days 00:00:00.000000001", "c__1001 picoseconds"],
    )
    assert _encodings([td(2, "ps"), td(2000, "fs")]) == (
        [0.0, 0.0],
        [1.0, 1.0],
        ["c__2 picoseconds"],
    )
    assert _encodings([td(2**47, "D"), td(2**47 * 24, "h"), td(2**47 * 24 + 1, "h")]) == (
        [0.0, 0.0, 1.0],
        [2 / 3, 2 / 3, 1 / 3],
        ["c__140737488355328 days", "c__3377699720527873 hours"],
    )
    assert _encodings([td(12, "fs"), td(1, "Y"), td(12, "M")]) == (
        [0.0, 1.0, 1.0],
        [1 / 3, 2 / 3, 2 / 3],
        ["c__12 months", "c__12 femtoseconds"],
    )
    assert _encodings([td(60, "as"), td(5, "Y"), _scalar(1, "m8[5Y]")]) == (
        [0.0, 1.0, 1.0],
        [1 / 3, 2 / 3, 2 / 3],
        ["c__60 months", "c__60 attoseconds"],
    )


def test_repeated_wall_clock_hour_is_two_levels_in_any_row_order():
    from zoneinfo import ZoneInfo

    new_york = ZoneInfo("America/New_York")
    first = datetime(2021, 11, 7, 1, 30, tzinfo=new_york)
    second = first.replace(fold=1)
    between = datetime(2021, 11, 7, 6, tzinfo=timezone.utc)
    assert first == second
    names = [
        "c__2021-11-07 01:30:00-05:00",
        "c__2021-11-07 01:30:00-04:00",
        "c__2021-11-07 06:00:00+00:00",
    ]
    assert _encodings([first, between, second]) == ([0.0, 1.0, 2.0], [1 / 3] * 3, names)
    assert _encodings([second, between, first]) == ([2.0, 1.0, 0.0], [1 / 3] * 3, names)
    # Across zones the levels are as in 1.0: a reading inside the fold never
    # equals another zone's value (PEP 495), an unambiguous one merges with
    # the same instant elsewhere.
    same_instant = datetime(2021, 11, 7, 5, 30, tzinfo=timezone.utc)
    assert _encodings([first, same_instant]) == (
        [0.0, 1.0],
        [0.5, 0.5],
        ["c__2021-11-07 01:30:00-04:00", "c__2021-11-07 05:30:00+00:00"],
    )
    summer = datetime(2021, 6, 1, 8, tzinfo=new_york)
    assert _encodings([summer, summer.astimezone(timezone.utc)]) == (
        [0.0, 0.0],
        [1.0, 1.0],
        ["c__2021-06-01 08:00:00-04:00"],
    )


_SAME_DAYS = ("2020-01-01", "2020-06-01", "2021-03-04")


def _mixed_datetime_column(n: int, seed: int) -> pd.Series:
    """Equal instants as numpy (three units), pandas and Python objects, plus dates."""
    makers = (
        lambda d: np.datetime64(d, "D"),
        lambda d: np.datetime64(d + "T00:00:00", "s"),
        lambda d: np.datetime64(d + "T00:00:00", "ns"),
        lambda d: pd.Timestamp(d),
        lambda d: datetime.fromisoformat(d),
        lambda d: date.fromisoformat(d),
    )
    rng = np.random.default_rng(seed)
    return pd.Series(
        [
            makers[rng.integers(len(makers))](_SAME_DAYS[rng.integers(len(_SAME_DAYS))])
            for _ in range(n)
        ],
        dtype=object,
    )


def test_supervised_encoders_merge_numpy_datetimes_with_the_instants_they_equal():
    from sift._preprocess import LeaveOneOutLogitEncoder, TargetCVEncoder

    n = 150
    for seed in range(8):
        raw = _mixed_datetime_column(n, seed)
        canonical = pd.Series(
            [pd.Timestamp(v) if isinstance(v, np.datetime64) else v for v in raw], dtype=object
        )
        rng = np.random.default_rng(100 + seed)
        x = rng.normal(size=n)
        y = x + rng.normal(size=n)
        y_binary = (y > np.median(y)).astype(int)
        frame = pd.DataFrame({"t": raw, "x": x})
        expected = pd.DataFrame({"t": canonical, "x": x})
        pd.testing.assert_frame_equal(
            TargetCVEncoder(["t"], cv=3).fit_transform(frame, y),
            TargetCVEncoder(["t"], cv=3).fit_transform(expected, y),
        )
        fitted = TargetCVEncoder(["t"], cv=3).fit(frame, y)
        pd.testing.assert_frame_equal(fitted.transform(frame), fitted.transform(expected))
        pd.testing.assert_frame_equal(
            LeaveOneOutLogitEncoder(["t"]).fit_transform(frame, y_binary),
            LeaveOneOutLogitEncoder(["t"]).fit_transform(expected, y_binary),
        )
        assert select_cefsplus(
            frame.assign(z=rng.normal(size=n)),
            y,
            2,
            cat_features=["t"],
            cat_encoding="target_cv",
            verbose=False,
        )


def test_loo_logit_zero_weight_rows_match_dropping_them():
    from sift._preprocess import LeaveOneOutLogitEncoder

    # The leading zero-weight row shows the other label first, and "c" has no
    # positive-weight row.
    X = pd.DataFrame({"team": ["b", "a", "a", "b", "a", None, "b", "c", None]})
    y = np.array(["yes", "no", "yes", "no", "no", "yes", "yes", "yes", "no"], dtype=object)
    weight = np.array([0.0, 1.0, 2.0, 0.5, 1.5, 3.0, 1.0, 0.0, 0.0])
    active = weight > 0.0
    probe = pd.DataFrame({"team": ["a", "b", "c", None, "unseen"]})
    padded, dropped = (LeaveOneOutLogitEncoder(["team"], smoothing=2.0) for _ in range(2))

    pd.testing.assert_frame_equal(
        padded.fit_transform(X, y, sample_weight=weight)[active],
        dropped.fit_transform(X[active], y[active], sample_weight=weight[active]),
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        padded.transform(probe), dropped.transform(probe), check_exact=True
    )
    pd.testing.assert_frame_equal(
        padded.fit(X, y, sample_weight=weight).transform(probe),
        dropped.fit(X[active], y[active], sample_weight=weight[active]).transform(probe),
        check_exact=True,
    )


def test_ordered_categorical_uses_declared_order():
    ordered = pd.Categorical(
        ["mid", "low", "high", "mid"], categories=["low", "mid", "high"], ordered=True
    )
    assert _codes(ordered) == [1.0, 0.0, 2.0, 1.0]
    unordered = pd.Categorical(
        ["mid", "low", "high", "mid"], categories=["low", "mid", "high"], ordered=False
    )
    assert _codes(unordered) == [2.0, 1.0, 0.0, 2.0]
    numeric = pd.Categorical([1, 10, 2], categories=[10, 2, 1, 7], ordered=True)
    assert _codes(numeric) == [2.0, 0.0, 1.0]


def test_level_order_is_independent_of_row_order():
    values = [7, "b", True, 2.5, None, b"x", "a", 7, datetime(2000, 1, 1)]
    baseline = _codes(values)
    rng = np.random.default_rng(0)
    for _ in range(3):
        order = rng.permutation(len(values))
        permuted = [values[i] for i in order]
        assert _codes(permuted) == [baseline[i] for i in order]


def _cross_dtype_frames():
    train_float = pd.DataFrame({"g": [1.0, 2.0, 1.0, np.nan, 2.0, 1.0] * 4})
    score_int = pd.DataFrame({"g": [1, 2, 1, 2] * 2})
    return (train_float, score_int)


def test_encoder_fitted_on_floats_recognises_an_integer_batch():
    train_float, score_int = _cross_dtype_frames()
    enc = UnsupervisedCatEncoder(["g"], method="ordinal").fit(train_float)
    got = enc.transform(score_int)["g"].to_numpy()
    matched = enc.transform(score_int.astype(float))["g"].to_numpy()
    np.testing.assert_allclose(got, matched)
    expected = {"ordinal": [0.0, 1.0], "frequency": [3 / 6, 2 / 6]}["ordinal"]
    np.testing.assert_allclose(got, expected * (len(score_int) // 2))
    assert enc.vocabulary_["g"]["identities"] == (("float", 1.0), ("float", 2.0), ("missing",))


def test_encoder_fitted_on_integers_recognises_a_float_batch():
    train_int = pd.DataFrame({"g": [1, 2, 1, 2, 1, 3]})
    score_float = pd.DataFrame({"g": [1.0, 3.0, 2.0]})
    enc = UnsupervisedCatEncoder(["g"], method="ordinal").fit(train_int)
    got = enc.transform(score_float)["g"].to_numpy()
    matched = enc.transform(pd.DataFrame({"g": [1, 3, 2]}))["g"].to_numpy()
    np.testing.assert_allclose(got, matched)
    expected = {"ordinal": [0.0, 2.0, 1.0], "frequency": [3 / 6, 1 / 6, 2 / 6]}["ordinal"]
    np.testing.assert_allclose(got, expected)
    assert enc.vocabulary_["g"]["identities"] == (("int", 1), ("int", 2), ("int", 3))


def _onehot_frame(n=80, seed=3):
    rng = np.random.default_rng(seed)
    city = np.array(["NY", "LA", "CHI", "NY", "LA"] * (n // 5 + 1))[:n]
    X = pd.DataFrame({"city": city, "x0": rng.normal(size=n), "x1": rng.normal(size=n)})
    y = X["city"].eq("NY").astype(float) * 2.2 + 0.4 * X["x0"] + 0.15 * rng.normal(size=n)
    return (X, y)


def test_onehot_cap_pools_remainder_deterministically():
    rng = np.random.default_rng(1)
    n = 60
    levels = np.array([f"c{i}" for i in range(10)])
    city = rng.choice(levels, size=n, p=np.linspace(3, 1, 10) / np.linspace(3, 1, 10).sum())
    X = pd.DataFrame({"city": city, "x0": rng.normal(size=n)})
    rng.normal(size=n)
    encoder = OneHotBlockEncoder(["city"], max_levels=3)
    encoder.fit(X)
    spec = encoder.vocabulary_["city"]
    assert len(spec["retained"]) == 3
    assert spec["other_name"] == "city__other"
    assert spec["pooled"]
    Xt = encoder.transform(X)
    dummy_cols = [c for c in Xt.columns if str(c).startswith("city__")]
    assert dummy_cols[-1] == "city__other"
    assert Xt[dummy_cols].sum(axis=1).max() == pytest.approx(1.0)


def test_onehot_missing_unknown_and_zero_weight_cap():
    X = pd.DataFrame(
        {"city": ["NY", "LA", "NY", None, "CHI", "SEA"], "x0": np.arange(6, dtype=float)}
    )
    w = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    encoder = OneHotBlockEncoder(["city"], max_levels=8)
    encoder.fit(X, sample_weight=w)
    retained = encoder.vocabulary_["city"]["retained"]
    dummy_names = encoder.vocabulary_["city"]["dummy_names"]
    assert ("str", "CHI") not in retained
    assert ("str", "SEA") not in retained
    assert ("missing",) in retained
    assert "city__missing" in dummy_names
    Xt = encoder.transform(pd.DataFrame({"city": ["BOS", None, "NY"], "x0": [0.0, 1.0, 2.0]}))
    assert "city__other" in Xt.columns or "city__missing" in Xt.columns
    if "city__other" in Xt.columns:
        assert float(Xt.loc[0, "city__other"]) == 1.0
    assert float(Xt.loc[1, "city__missing"]) == 1.0


def test_onehot_string_and_mixed_columns_agree():
    values = ["b", "a", "a\0b", None, "", "é", np.nan, "a", "b"]
    weights = [1, 2, 1, 1, 2, 1, 1, 0, 1, 0]
    strings = pd.DataFrame({"c": values + ["unused"]}, dtype=object)
    mixed = pd.DataFrame({"c": values + [1]}, dtype=object)
    scored = pd.DataFrame({"c": ["new", "unused", None, "é", "b"]}, dtype=object)
    for max_levels in (3, 32):
        fast = OneHotBlockEncoder(["c"], max_levels=max_levels).fit(strings, sample_weight=weights)
        slow = OneHotBlockEncoder(["c"], max_levels=max_levels).fit(mixed, sample_weight=weights)
        spec = fast.vocabulary_["c"]
        assert spec == slow.vocabulary_["c"]
        assert list(spec["mass"]) == list(slow.vocabulary_["c"]["mass"])
        assert spec["retained"][:3] == (("missing",), ("str", ""), ("str", "a"))
        fitted = [enc.transform(X).iloc[:-1] for enc, X in ((fast, strings), (slow, mixed))]
        pd.testing.assert_frame_equal(*fitted)
        rows = pd.concat([scored, pd.DataFrame({"c": [1]}, dtype=object)])
        pd.testing.assert_frame_equal(fast.transform(scored), slow.transform(rows).iloc[:-1])


def test_onehot_name_collision_raises():
    X = pd.DataFrame({"city": ["NY", "LA"], "city__NY": [0.0, 1.0]})
    y = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="collides"):
        select_mrmr(
            X, y, k=1, task="regression", cat_encoding="onehot", subsample=None, verbose=False
        )


def test_onehot_include_is_atomic_and_wrapper_transform_matches_encoded_width():
    X, y = _onehot_frame()
    result = select_cefsplus(
        X,
        y,
        k=1,
        include=["city"],
        cat_encoding="onehot",
        subsample=None,
        verbose=False,
        return_result=True,
    )
    assert "city" in result.selected_features
    md = result.selector_metadata
    assert md["k"] == md["n_blocks_selected"]
    selector = CEFSPlusSelector(k=1, cat_encoding="onehot", subsample=None, verbose=False)
    Xt = selector.fit_transform(X, y)
    names = selector.get_feature_names_out()
    assert Xt.shape[1] == len(names)
    assert set(selector.selected_features_) <= set(X.columns)
    assert len(selector.get_support()) == X.shape[1]
    assert selector.get_support().sum() == len(selector.selected_features_)
    assert all(("__" in str(name) or name in X.columns for name in names))


def test_onehot_nested_evaluate_fits_vocab_on_train_folds():
    rng = np.random.default_rng(8)
    n = 96
    groups = np.repeat(np.arange(8), n // 8)
    city = np.array(["NY", "LA", "CHI"] * (n // 3 + 1), dtype=object)[:n]
    city = city.copy()
    city[groups == 7] = "ONLYFOLD"
    assert "ONLYFOLD" in set(city)
    X = pd.DataFrame({"city": city, "x0": rng.normal(size=n)})
    y = X["x0"] + rng.normal(size=n) * 0.1
    cfg = AutoKConfig(
        k_method="evaluate",
        auto_k_mode="nested",
        strategy="group_cv",
        n_splits=4,
        min_k=1,
        max_k=2,
        selection_rule="best",
    )
    selector = CEFSPlusSelector(
        k="auto", auto_k_config=cfg, cat_encoding="onehot", subsample=None, verbose=False
    )
    selector.fit(X, y, groups=groups)
    names = list(selector.get_feature_names_out())
    assert selector.k_ in {1, 2}
    Xt = selector.transform(X)
    assert Xt.shape[1] == len(names)
    assert Xt.shape[1] >= len(selector.selected_features_)


def test_onehot_view_exposes_encoded_identity():
    X, y = _onehot_frame()
    result = select_cefsplus(
        X, y, k=1, cat_encoding="onehot", subsample=None, verbose=False, return_result=True
    )
    view = as_result(result, input_features=list(X.columns))
    assert view.encoded_features
    assert view.encoded_indices
    assert view.encoded_support_ is not None
    assert view.encoded_output is not None
    assert view.encoded_table is not None
    assert view.encoded_output["n_features"] == len(view.encoded_features)
    assert view.encoded_support_.sum() == len(view.encoded_indices)
    assert len(view.encoded_indices) >= len(view.features)
    assert "raw_feature" in view.encoded_table.columns
    assert "block_id" in view.encoded_table.columns
    assert len(view.encoded_table) == len(view.encoded_features)
    assert set(view.encoded_table["raw_feature"]) == set(X.columns)


def _spy_onehot_fits(monkeypatch):
    fits = []
    retained = []
    orig_fit = OneHotBlockEncoder.fit

    def spy(self, X_fit, y=None, sample_weight=None):
        out = orig_fit(self, X_fit, y=y, sample_weight=sample_weight)
        fits.append(len(X_fit))
        seen = {}
        for col, spec in getattr(self, "vocabulary_", {}).items():
            values = (
                X_fit[col].to_numpy(dtype=object, copy=False) if col in X_fit.columns else []
            )
            seen[col] = {
                "retained": tuple(spec["retained"]),
                "pooled": tuple(spec["pooled"]),
                "fit_ids": tuple(
                    dict.fromkeys((_onehot_level_identity(value) for value in values))
                ),
            }
        retained.append(seen)
        return out

    monkeypatch.setattr(OneHotBlockEncoder, "fit", spy)
    return (fits, retained)


def test_onehot_evaluate_and_gaussian_cv_are_fold_local(monkeypatch):
    rng = np.random.default_rng(12)
    n = 90
    groups = np.repeat(np.arange(3), n // 3)
    cat = np.array(["a", "b"] * (n // 2), dtype=object)
    cat = cat.copy()
    cat[groups == 2] = "fold_only"
    assert "fold_only" in set(cat)
    X = pd.DataFrame({"cat": cat, "noise": rng.normal(size=n)})
    y = 0.3 * (X["cat"] == "a").astype(float) + X["noise"]
    fits, retained = _spy_onehot_fits(monkeypatch)
    result = select_cefsplus(
        X,
        y,
        k="auto",
        cat_encoding="onehot",
        onehot_max_levels=1,
        auto_k_config=AutoKConfig(
            k_method="evaluate",
            strategy="group_cv",
            n_splits=3,
            min_k=1,
            max_k=2,
            selection_rule="best",
        ),
        groups=groups,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    assert result.selected_features
    fold_vocabs = [
        vocab["cat"] for n_rows, vocab in zip(fits, retained) if n_rows < n and "cat" in vocab
    ]
    assert fold_vocabs
    holdout = ("str", "fold_only")
    for spec in fold_vocabs:
        known = set(spec["retained"]) | set(spec["pooled"])
        saw = holdout in spec["fit_ids"]
        assert (holdout in known) == saw
    assert any((holdout not in spec["fit_ids"] for spec in fold_vocabs))
    fits.clear()
    retained.clear()
    cv = select_mrmr(
        X,
        y,
        k="auto",
        task="regression",
        estimator="gaussian",
        cat_encoding="onehot",
        onehot_max_levels=1,
        auto_k_config=AutoKConfig(
            k_method="gaussian_cv", strategy="group_cv", xfit_folds=3, min_k=1, max_k=2
        ),
        groups=groups,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    assert cv.selected_features
    fold_vocabs = [
        vocab["cat"] for n_rows, vocab in zip(fits, retained) if n_rows < n and "cat" in vocab
    ]
    assert fold_vocabs
    for spec in fold_vocabs:
        known = set(spec["retained"]) | set(spec["pooled"])
        saw = holdout in spec["fit_ids"]
        assert (holdout in known) == saw
    assert any((holdout not in spec["fit_ids"] for spec in fold_vocabs))


def test_onehot_compound_blocks_stay_atomic_under_evaluate():
    rng = np.random.default_rng(123)
    n = 200
    X = pd.DataFrame(
        {
            "cat": np.array(["a", "b"] * 100, dtype=object),
            "num": rng.normal(size=n),
            "noise": rng.normal(size=n),
        }
    )
    y = 3.0 * (X["cat"] == "a").astype(float) + 0.01 * rng.normal(size=n)
    cfg = AutoKConfig(
        k_method="evaluate", strategy="time_holdout", min_k=1, max_k=1, selection_rule="best"
    )
    blocks = {"bundle": ["cat", "num"]}
    common = dict(
        k="auto",
        auto_k_config=cfg,
        feature_blocks=blocks,
        cat_encoding="onehot",
        time=np.arange(n),
        subsample=None,
        verbose=False,
        return_result=True,
    )
    gauss = select_cefsplus(X, y, **common)
    assert gauss.selected_features == ["cat", "num"]
    assert gauss.selector_metadata["selected_blocks"] == ["bundle"]
    classic = select_mrmr(X, y, estimator="classic", task="regression", **common)
    assert classic.selected_features == ["cat", "num"]
    yb = (y > np.median(y)).astype(int)
    binary = select_cefsplus_binary(X, yb, **common)
    assert binary.selected_features == ["cat", "num"]
    nested_cfg = AutoKConfig(
        k_method="evaluate",
        auto_k_mode="nested",
        strategy="group_cv",
        n_splits=4,
        min_k=1,
        max_k=2,
        selection_rule="best",
    )
    selector = CEFSPlusSelector(
        k="auto",
        auto_k_config=nested_cfg,
        feature_blocks=blocks,
        cat_encoding="onehot",
        subsample=None,
        verbose=False,
    )
    selector.fit(X, y, groups=np.repeat(np.arange(4), n // 4))
    rows = selector.nested_auto_k_diagnostics_["folds"]
    k1 = tuple(rows.loc[rows["k"] == 1, "path"].iloc[0])
    assert set(k1) == {"cat", "num"}


def _frame(n=40, seed=3):
    rng = np.random.default_rng(seed)
    city = np.array(["NY", "LA", "CHI", "NY"] * (n // 4 + 1), dtype=object)[:n]
    X = pd.DataFrame({"city": city, "x0": rng.normal(size=n)})
    y = X["city"].eq("NY").astype(float) * 1.8 + 0.4 * X["x0"] + 0.1 * rng.normal(size=n)
    return (X, y)


def test_known_ordinal_and_frequency_mappings():
    X = pd.DataFrame({"city": ["LA", "NY", "CHI", "NY"], "x0": [0.0, 1.0, 2.0, 3.0]})
    w = np.array([1.0, 2.0, 1.0, 1.0])
    ordinal = UnsupervisedCatEncoder(["city"], method="ordinal").fit(
        X, y=np.arange(4), sample_weight=w
    )
    identities = ordinal.vocabulary_["city"]["identities"]
    assert identities == (("str", "CHI"), ("str", "LA"), ("str", "NY"))
    Xt = ordinal.transform(X)
    assert Xt["city"].to_numpy().tolist() == [1.0, 2.0, 0.0, 2.0]
    assert Xt["city"].dtype == np.float64
    assert list(Xt.columns) == ["city", "x0"]
    freq = UnsupervisedCatEncoder(["city"], method="frequency").fit(X, sample_weight=w)
    total = 5.0
    mapping = freq.vocabulary_["city"]["mapping"]
    assert mapping["str", "NY"] == pytest.approx(3.0 / total)
    assert mapping["str", "LA"] == pytest.approx(1.0 / total)
    assert mapping["str", "CHI"] == pytest.approx(1.0 / total)
    assert freq.transform(X)["city"].to_numpy()[1] == pytest.approx(3.0 / total)


def test_string_and_mixed_columns_agree_on_tied_positive_mass():
    values = ["a", "a\0b", None, "a", np.nan]
    X = pd.DataFrame({"strings": values + ["unused"], "mixed": values + [1]}, dtype=object)
    for method in ("ordinal", "frequency"):
        enc = UnsupervisedCatEncoder(list(X), method=method)
        out = enc.fit_transform(X, sample_weight=[0, 2, 1, 2, 1, 0])
        spec = enc.vocabulary_["strings"]
        assert spec == enc.vocabulary_["mixed"]
        assert list(spec["mass"]) == [("str", "a\0b"), ("missing",), ("str", "a")]
        np.testing.assert_array_equal(out["strings"], out["mixed"])
        scored = enc.transform(X.dropna())
        np.testing.assert_array_equal(scored["strings"], scored["mixed"])


def test_zero_weight_rescaling_and_replication_equivalence():
    X = pd.DataFrame({"city": ["NY", "LA", "CHI", "NY"], "x0": [1.0, 2.0, 3.0, 4.0]})
    w = np.array([2.0, 0.0, 1.0, 1.0])
    freq = UnsupervisedCatEncoder(["city"], method="frequency").fit(X, sample_weight=w)
    assert ("str", "LA") not in freq.vocabulary_["city"]["mapping"]
    Xt = freq.transform(X)
    assert float(Xt.loc[1, "city"]) == 0.0
    scaled = UnsupervisedCatEncoder(["city"], method="frequency").fit(X, sample_weight=w * 3.0)
    assert freq.transform(X)["city"].to_numpy() == pytest.approx(
        scaled.transform(X)["city"].to_numpy()
    )
    repeated_rows = pd.concat(
        [X.iloc[[0]], X.iloc[[0]], X.iloc[[2]], X.iloc[[3]]], ignore_index=True
    )
    unit = np.ones(len(repeated_rows))
    replicated = UnsupervisedCatEncoder(["city"], method="frequency").fit(
        repeated_rows, sample_weight=unit
    )
    orig = freq.transform(X.iloc[[0, 2, 3]]).reset_index(drop=True)
    got = replicated.transform(repeated_rows.iloc[[0, 2, 3]]).reset_index(drop=True)
    assert orig["city"].to_numpy() == pytest.approx(got["city"].to_numpy())
    with pytest.raises(ValueError, match="positive"):
        UnsupervisedCatEncoder(["city"], method="ordinal").fit(
            X, sample_weight=np.zeros(len(X))
        )


def test_unseen_missing_and_transform_does_not_refit():
    X = pd.DataFrame({"city": ["NY", "LA", None], "x0": [0.0, 1.0, 2.0]})
    enc_o = UnsupervisedCatEncoder(["city"], method="ordinal").fit(X)
    enc_f = UnsupervisedCatEncoder(["city"], method="frequency").fit(X)
    assert ("missing",) in enc_o.vocabulary_["city"]["mapping"]
    Xt = enc_o.transform(pd.DataFrame({"city": ["BOS", None, "NY"], "x0": [0.0, 1.0, 2.0]}))
    assert float(Xt.loc[0, "city"]) == -1.0
    assert float(Xt.loc[1, "city"]) == enc_o.vocabulary_["city"]["mapping"]["missing",]
    Xf = enc_f.transform(pd.DataFrame({"city": ["BOS", None], "x0": [0.0, 1.0]}))
    assert float(Xf.loc[0, "city"]) == 0.0
    train = pd.DataFrame({"city": ["NY", "LA"], "x0": [0.0, 1.0]})
    enc = UnsupervisedCatEncoder(["city"], method="frequency").fit(train)
    only_missing = UnsupervisedCatEncoder(["city"], method="frequency").fit(train)
    new = pd.DataFrame({"city": [None, "SEA"], "x0": [0.0, 1.0]})
    out = enc.transform(new)
    assert out["city"].to_numpy().tolist() == [0.0, 0.0]
    assert ("missing",) not in only_missing.vocabulary_["city"]["mapping"]


def test_knockoff_accepts_without_fdr_upgrade():
    rng = np.random.default_rng(5)
    n = 120
    X = pd.DataFrame(
        {
            "city": np.array(["NY", "LA", "CHI"] * (n // 3), dtype=object),
            "x0": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
        }
    )
    y = 2.0 * X["x0"] + 0.1 * rng.normal(size=n)
    sel = KnockoffSelector(q=0.5, cat_encoding="ordinal", subsample=None, verbose=False)
    sel.fit(X, y)
    md = dict(sel.selector_metadata_ or {})
    assert "validity_note" not in md


def _spy_unsupervised_fits(monkeypatch):
    fits = []
    orig = UnsupervisedCatEncoder.fit

    def spy(self, X_fit, y=None, sample_weight=None):
        out = orig(self, X_fit, y=y, sample_weight=sample_weight)
        col = self.cols[0] if self.cols else None
        spec = self.vocabulary_.get(col, {}) if col is not None else {}
        fits.append(
            {
                "n": len(X_fit),
                "ids": tuple(spec.get("identities", ())),
                "mapping": dict(spec.get("mapping", {})),
                "method": self.method,
                "rows": np.asarray(X_fit.index),
                "weight": None
                if sample_weight is None
                else np.asarray(sample_weight, dtype=float).copy(),
            }
        )
        return out

    monkeypatch.setattr(UnsupervisedCatEncoder, "fit", spy)
    return fits


def test_time_holdout_path_map_is_train_only(monkeypatch):
    rng = np.random.default_rng(8)
    n = 40
    time = np.arange(n)
    cat = np.array(["a", "b"] * (n // 2), dtype=object)
    cat = cat.copy()
    cat[-10:] = "future"
    X = pd.DataFrame({"cat": cat, "noise": rng.normal(size=n)})
    y = X["noise"].to_numpy()
    cfg = AutoKConfig(
        k_method="evaluate",
        strategy="time_holdout",
        val_frac=0.25,
        min_k=1,
        max_k=2,
        selection_rule="best",
    )
    fits = _spy_unsupervised_fits(monkeypatch)
    select_mrmr(
        X,
        y,
        k="auto",
        task="regression",
        cat_encoding="frequency",
        auto_k_config=cfg,
        time=time,
        subsample=None,
        verbose=False,
    )
    future = ("str", "future")
    assert fits
    assert all((future not in row["ids"] for row in fits))
    train_maps = [row["mapping"]["str", "a"] for row in fits if ("str", "a") in row["mapping"]]
    assert train_maps
    baseline_a = train_maps[0]
    mutated = X.copy()
    mutated.loc[time >= n * 0.75, "cat"] = "mutated_future"
    fits.clear()
    select_mrmr(
        mutated,
        y,
        k="auto",
        task="regression",
        cat_encoding="frequency",
        auto_k_config=cfg,
        time=time,
        subsample=None,
        verbose=False,
    )
    mutated_id = ("str", "mutated_future")
    assert fits
    assert all((mutated_id not in row["ids"] for row in fits))
    assert all(
        (
            row["mapping"]["str", "a"] == pytest.approx(baseline_a)
            for row in fits
            if ("str", "a") in row["mapping"]
        )
    )


def test_wrapper_nested_evaluate_and_inference_map_fixed():
    rng = np.random.default_rng(9)
    n = 60
    groups = np.repeat(np.arange(3), n // 3)
    cat = np.array(["a", "b", "c"] * (n // 3), dtype=object)
    X = pd.DataFrame({"cat": cat, "noise": rng.normal(size=n)})
    y = 2.0 * (X["cat"] == "a").astype(float) + 0.1 * X["noise"]
    cfg = AutoKConfig(
        k_method="evaluate",
        auto_k_mode="nested",
        strategy="group_cv",
        n_splits=3,
        min_k=1,
        max_k=2,
        selection_rule="best",
    )
    selector = CEFSPlusSelector(
        k="auto", auto_k_config=cfg, cat_encoding="ordinal", subsample=None, verbose=False
    )
    selector.fit(X, y, groups=groups)
    Xt = selector.transform(X)
    assert Xt.shape[1] == len(selector.selected_features_)
    future = X.copy()
    future["cat"] = "brand_new"
    Xf = selector.transform(future)
    assert Xf.shape == Xt.shape
    assert selector.categorical_encoder_ is not None


def test_deferred_auto_k_wrapper_inference_is_numeric_and_fixed():
    rng = np.random.default_rng(14)
    n = 90
    X = pd.DataFrame(
        {"cat": np.array(["a"] * 60 + ["b"] * 20 + ["c"] * 10), "noise": rng.normal(size=n)}
    )
    yr = (X["cat"] == "c").astype(float) * 4 + 0.05 * X["noise"]
    yb = (X["cat"] == "c").astype(int).to_numpy()
    groups = np.arange(n) % 3
    cfg = AutoKConfig(
        k_method="evaluate",
        strategy="group_cv",
        n_splits=3,
        min_k=1,
        max_k=2,
        selection_rule="best",
    )
    for cls, y in ((CEFSPlusSelector, yr), (CEFSPlusBinarySelector, yb)):
        selector = cls(
            k="auto", cat_encoding="ordinal", auto_k_config=cfg, subsample=None, verbose=False
        )
        selector.fit(X, y, groups=groups)
        assert isinstance(selector.categorical_encoder_, UnsupervisedCatEncoder)
        trained = selector.fit_transform(X, y, groups=groups)
        inferred = selector.transform(X)
        np.testing.assert_allclose(
            np.asarray(trained, dtype=np.float64), np.asarray(inferred, dtype=np.float64)
        )
        unseen = X.copy()
        unseen["cat"] = "UNSEEN"
        uout = selector.transform(unseen)
        if "cat" in list(selector.selected_features_):
            col = list(selector.get_feature_names_out()).index("cat")
            np.testing.assert_array_equal(
                np.asarray(uout, dtype=np.float64)[:, col], np.full(len(X), -1.0)
            )
    late = CEFSPlusSelector(k="auto", cat_encoding="ordinal", subsample=None, verbose=False)
    late.fit(X, yr, groups=groups, auto_k_config=cfg)
    assert isinstance(late.categorical_encoder_, UnsupervisedCatEncoder)
    np.testing.assert_allclose(
        np.asarray(
            late.fit_transform(X, yr, groups=groups, auto_k_config=cfg), dtype=np.float64
        ),
        np.asarray(late.transform(X), dtype=np.float64),
    )


def test_gaussian_cv_composes_within_on_original_target(monkeypatch):
    import sift.selection.within as within_mod

    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(8), 12)
    X = pd.DataFrame(
        {
            "between": groups.astype(float),
            "signal": rng.normal(size=96),
            "cat": np.array(["a", "b", "c"] * 32),
        }
    )
    y = groups * 10 + X["signal"].to_numpy()
    cfg = AutoKConfig(
        k_method="gaussian_cv",
        strategy="kfold",
        xfit_folds=3,
        min_k=1,
        max_k=2,
        selection_rule="best",
    )
    orig = within_mod.fit_within_transform
    calls = []

    def spy(*args, **kwargs):
        calls.append(len(args[1]))
        return orig(*args, **kwargs)

    monkeypatch.setattr(within_mod, "fit_within_transform", spy)
    result = select_cefsplus(
        X,
        y,
        k="auto",
        groups=groups,
        within="groups",
        cat_encoding="ordinal",
        auto_k_config=cfg,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    assert result.selected_features
    assert len(calls) >= 4
    assert 96 in calls
    assert any((size < 96 for size in calls))


def test_gaussian_cv_block_alignment_drops_constant_before_joint_block(monkeypatch):
    import sift.selection.auto_k_xfit as xfit

    rng = np.random.default_rng(2)
    n = 90
    X = pd.DataFrame(
        {
            "constant": np.ones(n),
            "cat": ["a", "b", "c"] * 30,
            "signal": rng.normal(size=n),
            "noise": rng.normal(size=n),
        }
    )
    y = X["signal"].to_numpy() + np.tile([0.0, 1.0, 2.0], 30)
    cfg = AutoKConfig(
        k_method="gaussian_cv",
        strategy="kfold",
        xfit_folds=3,
        min_k=1,
        max_k=2,
        selection_rule="best",
    )
    orig = xfit.local_corr_panel
    seen = []

    def spy(Z, *args, **kwargs):
        seen.append(
            {
                "shape": tuple(np.asarray(Z).shape),
                "std": np.std(np.asarray(Z), axis=0),
                "block_members": kwargs.get("block_members"),
            }
        )
        return orig(Z, *args, **kwargs)

    monkeypatch.setattr(xfit, "local_corr_panel", spy)
    result = select_cefsplus(
        X,
        y,
        k="auto",
        cat_encoding="ordinal",
        feature_blocks={"joint": ["cat", "signal"]},
        auto_k_config=cfg,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    assert result.selected_features
    fold_seen = [row for row in seen if row["shape"][0] < n]
    assert fold_seen
    for row in fold_seen:
        assert row["shape"][1] == 3
        assert np.all(row["std"] > 1e-12)
        members = [np.asarray(m).tolist() for m in row["block_members"] or []]
        assert [0, 1] in members
        assert [2] in members


def test_frequency_survives_large_finite_weights():
    X, y = _frame(n=90, seed=3)
    ones = select_mrmr(
        X,
        y,
        k=1,
        task="regression",
        cat_encoding="frequency",
        sample_weight=np.ones(len(X)),
        subsample=None,
        verbose=False,
    )
    huge = select_mrmr(
        X,
        y,
        k=1,
        task="regression",
        cat_encoding="frequency",
        sample_weight=np.full(len(X), 1e308),
        subsample=None,
        verbose=False,
    )
    assert ones == huge
    enc = UnsupervisedCatEncoder(["city"], method="frequency").fit(
        X, sample_weight=np.full(len(X), 1e308)
    )
    assert sum(enc.vocabulary_["city"]["mapping"].values()) == pytest.approx(1.0)

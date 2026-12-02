"""Embargoed validation windows and group-aware chronological splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sift import GroupPurgedTimeSeriesSplit, PurgedTimeSeriesSplit
from sift.selection.auto_k_core import time_holdout_split


def test_purged_max_train_size_caps_after_purge():
    t = np.arange(40)
    X = np.zeros((40, 1))
    folds = list(
        PurgedTimeSeriesSplit(n_splits=3, max_train_size=5).split(X, time=t, event_end=t + 5)
    )
    assert len(folds) == 3
    for train, val in folds:
        assert train.size > 0
        assert val.size > 0
        assert len(np.unique(t[train])) <= 5
        assert np.max(t[train]) < np.min(t[val])


def test_time_holdout_split_keeps_equal_timestamps_together():
    time = np.array([3, 1, 2, 1, 3, 2, 4])
    train, val = time_holdout_split(time, val_frac=0.35)
    assert np.all(time[train][:-1] <= time[train][1:])
    assert np.all(time[val][:-1] <= time[val][1:])
    assert set(time[train]).isdisjoint(set(time[val]))
    assert max(time[train]) < min(time[val])


def test_time_holdout_split_rejects_missing_timestamp_values():
    time_vals = np.array([0.0, np.nan, 1.0])
    with pytest.raises(ValueError, match="time values.*missing"):
        time_holdout_split(time_vals, val_frac=0.2)


def _oracle_folds(
    time, event_end, *, n_splits, test_size, embargo, mode, max_train_size=None, groups=None
):
    """Recompute the folds from the documented rules, independently."""
    start = [float(v) for v in np.asarray(time)]
    end = start if event_end is None else [float(v) for v in np.asarray(event_end)]
    n = len(start)
    uniq = sorted(set(start))
    position = {value: index for index, value in enumerate(uniq)}
    tid = [position[value] for value in start]
    n_unique = len(uniq)
    if mode == "forward":
        width = test_size if test_size is not None else n_unique // (n_splits + 1)
        if width < 1 or n_unique - width * n_splits <= 0:
            return None
        blocks = [(n_unique - (n_splits - i) * width, width) for i in range(n_splits)]
    else:
        if n_unique < n_splits:
            return None
        if test_size is None:
            base, extra = divmod(n_unique, n_splits)
            if base < 1:
                return None
            blocks = []
            cursor = 0
            for i in range(n_splits):
                width = base + (1 if i < extra else 0)
                if cursor == 0 and width == n_unique:
                    return None
                blocks.append((cursor, width))
                cursor += width
        else:
            if test_size * n_splits > n_unique:
                return None
            blocks = [(i * test_size, test_size) for i in range(n_splits)]
    folds = []
    for block_start, block_width in blocks:
        val_ids = set(range(block_start, block_start + block_width))
        val = [i for i in range(n) if tid[i] in val_ids]
        if not val:
            return None
        if mode == "forward":
            candidate_ids = set(range(block_start))
        else:
            candidate_ids = set(range(n_unique)) - val_ids
        keep = [
            i
            for i in range(n)
            if tid[i] in candidate_ids
            and all((not (start[i] <= end[v] and start[v] <= end[i]) for v in val))
        ]
        if embargo:
            val_start_min = min((start[v] for v in val))
            val_end_max = max((end[v] for v in val))
            before = {i for i in keep if end[i] < val_start_min - embargo}
            if mode == "forward":
                keep = sorted(before)
            else:
                after = {i for i in keep if start[i] > val_end_max + embargo}
                keep = sorted(before | after)
        if groups is not None:
            held_out = {groups[v] for v in val}
            keep = [i for i in keep if groups[i] not in held_out]
        if not keep:
            return None
        if max_train_size is not None:
            remaining = sorted({tid[i] for i in keep})
            if len(remaining) > max_train_size:
                if mode == "forward":
                    kept_ids = set(remaining[-max_train_size:])
                else:
                    low = block_start
                    high = block_start + block_width - 1
                    ordered = sorted(
                        remaining, key=lambda j: (min(abs(j - low), abs(j - high)), j)
                    )
                    kept_ids = set(ordered[:max_train_size])
                # Tied timestamps are one unit: every row at a kept time id
                # stays, the cap counts distinct times.
                keep = [i for i in keep if tid[i] in kept_ids]
            if not keep:
                return None
        if max((start[i] for i in keep)) >= min((start[v] for v in val)) and mode == "forward":
            return None
        folds.append((np.asarray(keep, dtype=np.int64), np.asarray(val, dtype=np.int64)))
    return folds


def _random_timeline(rng, n, kind):
    if kind == "dense":
        base = np.arange(n)
    elif kind == "tied":
        base = np.sort(rng.integers(0, max(3, n // 3), size=n))
    else:
        base = np.cumsum(rng.integers(1, 5, size=n))
    return base


@pytest.mark.parametrize("mode", ["forward", "purged_kfold"])
def test_purged_folds_match_brute_force_overlap_oracle_on_mixed_dtypes(mode):
    """Embargo rules follow ``time``'s dtype, not ``event_end``'s (item 9)."""
    rng = np.random.default_rng(20260919)
    compared = 0
    horizon_cases = 0
    float_time_int_end = 0
    rejected = 0
    for _ in range(180):
        n = int(rng.integers(18, 55))
        base = _random_timeline(rng, n, rng.choice(["dense", "tied", "gapped"]))
        time_is_float = bool(rng.random() < 0.5)
        end_is_float = bool(rng.random() < 0.5)
        time = base.astype(np.float64) if time_is_float else base.astype(np.int64)
        horizon = int(rng.integers(0, 6))
        if horizon:
            raw_end = base + horizon + (0.5 if end_is_float else 0)
            event_end = raw_end.astype(np.float64) if end_is_float else raw_end.astype(np.int64)
            horizon_cases += 1
            if time_is_float and (not end_is_float):
                float_time_int_end += 1
        else:
            event_end = None
        if time_is_float:
            embargo = float(rng.integers(0, 5)) + (0.5 if rng.random() < 0.5 else 0.0)
        else:
            embargo = int(rng.integers(0, 5))
        n_splits = int(rng.integers(2, 5))
        test_size = None if rng.random() < 0.6 else int(rng.integers(1, 4))
        cap = None if rng.random() < 0.5 else int(rng.integers(1, 9))
        splitter = PurgedTimeSeriesSplit(
            n_splits=n_splits,
            test_size=test_size,
            embargo=embargo,
            mode=mode,
            max_train_size=cap,
        )
        expected = _oracle_folds(
            time,
            event_end,
            n_splits=n_splits,
            test_size=test_size,
            embargo=embargo,
            mode=mode,
            max_train_size=cap,
        )
        X = np.zeros((n, 1))
        if expected is None:
            with pytest.raises(ValueError):
                list(splitter.split(X, time=time, event_end=event_end))
            rejected += 1
            continue
        produced = list(splitter.split(X, time=time, event_end=event_end))
        assert len(produced) == len(expected)
        for (train, val), (exp_train, exp_val) in zip(produced, expected):
            assert np.array_equal(np.sort(train), exp_train)
            assert np.array_equal(np.sort(val), exp_val)
        compared += 1
    assert compared >= 80
    assert horizon_cases >= 40
    assert float_time_int_end >= 10
    assert rejected >= 1


def test_grouped_purged_cap_matches_oracle_on_staggered_panels():
    """``max_train_size`` after purge/embargo/group exclusion (item 13)."""
    rng = np.random.default_rng(4242)
    compared = 0
    for _ in range(60):
        periods = int(rng.integers(10, 20))
        # Each entity spans two neighboring periods; later validation groups
        # do not erase the entire earlier training history.
        time = np.repeat(np.arange(periods, dtype=np.int64), 2)
        groups = np.repeat(np.arange(periods) // 2, 2)
        n = groups.size
        cap = int(rng.integers(1, 7))
        embargo = int(rng.integers(0, 3))
        n_splits = int(rng.integers(2, 4))
        splitter = GroupPurgedTimeSeriesSplit(
            n_splits=n_splits, embargo=embargo, max_train_size=cap
        )
        expected = _oracle_folds(
            time,
            None,
            n_splits=n_splits,
            test_size=None,
            embargo=embargo,
            mode="forward",
            max_train_size=cap,
            groups=list(groups),
        )
        X = np.zeros((n, 1))
        if expected is None:
            with pytest.raises(ValueError):
                list(splitter.split(X, groups=groups, time=time))
            continue
        produced = list(splitter.split(X, groups=groups, time=time))
        assert len(produced) == len(expected)
        for (train, val), (exp_train, exp_val) in zip(produced, expected):
            assert np.array_equal(np.sort(train), exp_train)
            assert np.array_equal(np.sort(val), exp_val)
        compared += 1
    assert compared >= 20


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(
            np.array([f"2024-01-{i % 28 + 1:02d}" for i in range(12)], dtype=object),
            id="values0",
        ),
        pytest.param(
            pd.Categorical([f"p{i // 3}" for i in range(12)], ordered=True), id="values5"
        ),
    ],
)
def test_unsupported_time_dtypes_are_rejected_by_name(values):
    with pytest.raises(ValueError, match="^time must be integer, unsigned integer"):
        list(PurgedTimeSeriesSplit(n_splits=2).split(np.zeros((12, 1)), time=values))


def _fold_lists(splitter, **kwargs):
    return [
        (train.tolist(), val.tolist())
        for train, val in splitter.split(np.zeros((24, 1)), **kwargs)
    ]


_PERIOD_ROW_ORDER = np.random.default_rng(5).permutation(24)


@pytest.mark.parametrize(
    "wrap,mode,freq",
    [
        pytest.param(lambda p: p, "forward", "M", id="M-forward-PeriodIndex"),
        pytest.param(lambda p: p.array, "purged_kfold", "D", id="D-purged_kfold-PeriodArray"),
    ],
)
def test_period_time_splits_exactly_like_its_ordinals(wrap, mode, freq):
    periods = pd.period_range("2020-01-01", periods=12, freq=freq).repeat(2)
    periods = periods[_PERIOD_ROW_ORDER]
    ordinals = np.asarray(periods.asi8)
    # The oracle's folds follow the shuffled rows, not sorted time.
    assert not np.all(np.diff(ordinals) >= 0)
    splitter = PurgedTimeSeriesSplit(n_splits=3, embargo=1, mode=mode)
    expected = _fold_lists(splitter, time=ordinals, event_end=np.asarray((periods + 1).asi8))
    assert _fold_lists(splitter, time=wrap(periods), event_end=wrap(periods + 1)) == expected
    grouped = GroupPurgedTimeSeriesSplit(n_splits=2, test_size=2, mode=mode)
    groups = np.repeat(np.arange(12), 2)[_PERIOD_ROW_ORDER]
    assert _fold_lists(grouped, groups=groups, time=wrap(periods)) == _fold_lists(
        grouped, groups=groups, time=ordinals
    )


def test_closed_interval_purge_drops_exact_boundary_and_horizon():
    start = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    end = start + 2
    X = np.zeros((8, 1))
    cv = PurgedTimeSeriesSplit(n_splits=2, test_size=2)
    train, val = list(cv.split(X, time=start, event_end=end))[0]
    assert val.tolist() == [4, 5]
    # val intervals [4,6] and [5,7]; train 3 has [3,5] overlapping 4.
    assert 3 not in train
    assert 2 not in train
    assert set(train.tolist()) <= {0, 1}


def test_embargo_is_past_side_duration_not_sample_gap():
    start = np.arange(10)
    X = np.zeros((10, 1))
    base = PurgedTimeSeriesSplit(n_splits=2, test_size=2, embargo=0)
    embargoed = PurgedTimeSeriesSplit(n_splits=2, test_size=2, embargo=2)
    tr0, va0 = list(base.split(X, time=start))[0]
    tr1, va1 = list(embargoed.split(X, time=start))[0]
    assert va0.tolist() == va1.tolist() == [6, 7]
    assert tr0.tolist() == [0, 1, 2, 3, 4, 5]
    assert tr1.tolist() == [0, 1, 2, 3]
    assert set(tr1).issubset(set(tr0))


def test_datetime_and_integer_precision_and_timedelta_embargo():
    time = np.arange("2020-01-01", "2020-01-13", dtype="datetime64[D]").astype("datetime64[ns]")
    X = np.zeros((12, 1))
    cv = PurgedTimeSeriesSplit(n_splits=3, embargo=np.timedelta64(1, "D"))
    folds = list(cv.split(X, time=time))
    assert len(folds) == 3
    for train, val in folds:
        assert np.max(time[train]) < np.min(time[val])
    big = np.array(
        [10**15, 10**15 + 1, 10**15 + 2, 10**15 + 3, 10**15 + 4, 10**15 + 5], dtype=np.int64
    )
    cv_i = PurgedTimeSeriesSplit(n_splits=2, test_size=2, embargo=1)
    tr, va = list(cv_i.split(np.zeros((6, 1)), time=big))[0]
    assert big[va].dtype == np.int64
    assert np.max(big[tr]) < np.min(big[va])
    t32 = np.arange(12, dtype=np.float32)
    t64 = np.arange(12, dtype=np.float64)
    a = list(PurgedTimeSeriesSplit(n_splits=3).split(np.zeros((12, 1)), time=t32))
    b = list(PurgedTimeSeriesSplit(n_splits=3).split(np.zeros((12, 1)), time=t64))
    for (tr_a, va_a), (tr_b, va_b) in zip(a, b):
        np.testing.assert_array_equal(tr_a, tr_b)
        np.testing.assert_array_equal(va_a, va_b)


def test_misaligned_missing_and_inverted_event_end_raise():
    X = np.zeros((6, 1))
    cv = PurgedTimeSeriesSplit(n_splits=2, test_size=2)
    with pytest.raises(ValueError, match="time has 5 rows"):
        list(cv.split(X, time=np.arange(5)))
    with pytest.raises(ValueError, match="missing"):
        list(cv.split(X, time=np.array([0, 1, np.nan, 3, 4, 5])))
    with pytest.raises(ValueError, match="event_end must be at or after time"):
        list(cv.split(X, time=np.arange(6), event_end=np.array([0, 1, 1, 2, 3, 2])))
    with pytest.raises(ValueError, match="n_splits must be at least 2"):
        PurgedTimeSeriesSplit(n_splits=1)


def test_group_variant_keeps_identities_disjoint_without_ordering_groups():
    time = np.arange(8)
    groups = np.array([3, 3, 1, 1, 2, 2, 0, 0])
    X = np.zeros((8, 1))
    cv = GroupPurgedTimeSeriesSplit(n_splits=2, test_size=2)
    folds = list(cv.split(X, groups=groups, time=time))
    assert [(tr.tolist(), va.tolist()) for tr, va in folds] == [
        ([0, 1, 2, 3], [4, 5]),
        ([0, 1, 2, 3, 4, 5], [6, 7]),
    ]
    for train, val in folds:
        assert set(groups[train]).isdisjoint(set(groups[val]))
        assert np.max(time[train]) < np.min(time[val])
    with pytest.raises(ValueError, match="requires groups"):
        list(cv.split(X, time=time))
    shuffled_groups = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    tr, va = list(cv.split(X, groups=shuffled_groups, time=time))[0]
    assert set(shuffled_groups[tr]).isdisjoint(set(shuffled_groups[va]))
    assert GroupPurgedTimeSeriesSplit(n_splits=2, test_size=2).get_n_splits() == 2
    g32 = np.arange(8, dtype=np.float32)
    tr32, va32 = list(cv.split(X, groups=g32, time=time))[0]
    assert set(g32[tr32]).isdisjoint(set(g32[va32]))


def test_purged_kfold_embargo_keeps_both_sides():
    t = np.arange(12)
    X = np.zeros((12, 1))
    folds = list(
        PurgedTimeSeriesSplit(n_splits=3, mode="purged_kfold", embargo=1).split(X, time=t)
    )
    assert len(folds) == 3
    tr, va = folds[1]
    assert t[tr].min() < t[va].min() and t[tr].max() > t[va].max()
    lo, hi = (t[va].min() - 1, t[va].max() + 1)
    assert not ((t[tr] >= lo) & (t[tr] <= hi)).any()
    first_tr, first_va = folds[0]
    last_tr, last_va = folds[-1]
    assert t[first_tr].min() > t[first_va].max()
    assert t[last_tr].max() < t[last_va].min()
    days = np.arange("2020-01-01", "2020-01-13", dtype="datetime64[D]")
    dt_folds = list(
        PurgedTimeSeriesSplit(
            n_splits=3, mode="purged_kfold", embargo=np.timedelta64(1, "D")
        ).split(X, time=days)
    )
    tr_d, va_d = dt_folds[1]
    assert days[tr_d].min() < days[va_d].min()
    assert days[tr_d].max() > days[va_d].max()


@pytest.mark.parametrize(
    "dtype", [pytest.param(np.uint64, id="uint64"), pytest.param(np.int8, id="int8")]
)
def test_integer_embargo_cutoffs_do_not_wrap(dtype):
    t = np.arange(9, dtype=dtype)
    X = np.zeros((9, 1))
    cv = PurgedTimeSeriesSplit(n_splits=3, test_size=2, embargo=4)
    with pytest.raises(ValueError, match="training fold"):
        list(cv.split(X, time=t))
    wide = np.arange(10, dtype=dtype)
    cv_ok = PurgedTimeSeriesSplit(n_splits=2, test_size=1, embargo=1)
    tr, va = list(cv_ok.split(np.zeros((10, 1)), time=wide))[0]
    assert np.max(wide[tr].astype(np.int64)) < int(wide[va].min()) - 1

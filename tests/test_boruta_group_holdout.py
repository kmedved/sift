"""Exact ordering checks for Boruta's grouped temporal holdout."""

import numpy as np
import pandas as pd
import pytest

from sift.boruta_helpers import _group_time_holdout_split


def _reference_split(groups, time, test_size):
    groups = np.asarray(groups)
    missing = pd.isna(groups)
    blocks = [np.flatnonzero(groups == g) for g in pd.unique(groups[~missing])]
    if missing.any():
        blocks.append(np.flatnonzero(missing))

    train, test = [], []
    for rows in blocks:
        rows = rows[np.argsort(time[rows], kind="mergesort")]
        n_test = min(max(1, int(np.ceil(len(rows) * test_size))), len(rows) - 1)
        cut = len(rows) - n_test
        train.extend(rows[:cut])
        test.extend(rows[cut:])
    return train, test


@pytest.mark.parametrize("test_size", [0.1, 0.5, 0.9])
@pytest.mark.parametrize(
    "groups",
    [
        [9, 3, 7, 3, 9, 3, 1, 9, 3],
        [np.nan, 3, 7, 3, np.nan, 3, 1, np.nan, 3],
        ["z", "a", "b", "a", "z", "a", "c", "z", "a"],
        pd.Categorical([None, "z", "b", "z", "a", "z", "a", None, "z"]),
    ],
)
def test_group_time_holdout_order(groups, test_size):
    time = np.array([4, 3, 1, 2, 1, 3, 2, 4, 3])
    expected = _reference_split(groups, time, test_size)
    actual = _group_time_holdout_split(groups, time, test_size)
    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result, reference)


def test_group_time_holdout_compares_object_times_only_within_groups():
    time = np.array(["late", 1, "early", 0], dtype=object)
    train, test = _group_time_holdout_split([2, 1, 2, 1], time, 0.5)
    np.testing.assert_array_equal(train, [2, 3])
    np.testing.assert_array_equal(test, [0, 1])

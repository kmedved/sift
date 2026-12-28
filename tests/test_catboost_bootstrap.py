"""Seeded grouped bootstrap splits must retain the original group and row order."""

import numpy as np
import pandas as pd
import pytest

from sift.catboost_algorithms import _bootstrap_indices


@pytest.mark.parametrize("labels", [[9, -1, 4], ["z", "a", "m"], [np.nan, -1, 4]])
@pytest.mark.parametrize("task, draws", [("regression", 12), ("classification", 60)])
def test_grouped_bootstrap_order(labels, task, draws):
    groups = np.tile(labels, 6)
    y = pd.Series(np.tile([0, 1, 0, 1, 0, 1], 3))
    y.iloc[0] = 2  # Reject draws that leave the rare class out of training.
    actual = list(_bootstrap_indices(len(groups), draws, groups, y, task, 42, min_oob=1))
    assert len(actual) == draws

    # Reference the original sampler by assembling each group separately.
    _, codes = np.unique(groups, return_inverse=True)
    rows = [np.flatnonzero(codes == i) for i in range(3)]
    rng = np.random.default_rng(42)
    for train, val in actual:
        while True:
            bag = np.unique(rng.integers(0, 3, size=3))
            held_out = np.setdiff1d(np.arange(3), bag)
            if not len(held_out):
                perm = rng.permutation(3)
                held_out, bag = perm[:1], perm[1:]
            expected = np.concatenate([rows[i] for i in bag])
            if task == "regression" or 0 in expected:
                break
        np.testing.assert_array_equal(train, expected)
        np.testing.assert_array_equal(val, np.concatenate([rows[i] for i in held_out]))

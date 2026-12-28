"""Seeded positions from the original per-group sampler."""

import numpy as np
import pandas as pd
import pytest

from sift.sampling import chronological_sample


@pytest.mark.parametrize(
    "stratum_col, expected",
    [
        (None, [2, 4, 8]),
        (None, [1, 2, 3, 7, 8, 10]),
        ("season", [0, 4, 6]),
        ("season", [3, 4, 5, 6, 10, 11]),
        ("season", [0, 1, 2, 3, 4, 5, 6, 7, 9, 11]),
    ],
)
def test_seeded_positions_with_missing_labels_and_singletons(stratum_col, expected):
    frame = pd.DataFrame(
        {
            "group": [1, np.nan, 1, 3, np.nan, 1, 4, np.nan, 1, np.nan, 1, 1],
            "season": [np.nan, 1, np.nan, 1, 1, 1, np.nan, np.nan, 1, 1, np.nan, np.nan],
            "time": [4, 3, 1, 5, 1, 3, 2, 1, 3, 2, 2, 1],
        }
    )
    positions = chronological_sample(
        frame,
        len(expected),
        group_col="group",
        time_col="time",
        stratum_col=stratum_col,
        random_state=7,
    )
    np.testing.assert_array_equal(positions, expected)

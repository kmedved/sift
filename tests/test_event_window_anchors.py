import numpy as np
import pandas as pd
import pytest

from sift.sampling.anchors import event_window_anchors


def reference_mask(df, time_col, window):
    mask = np.zeros(len(df), dtype=bool)
    for idx in df.groupby("group", sort=False).indices.values():
        if time_col:
            idx = idx[np.argsort(df[time_col].iloc[idx].values)]
        for event in np.flatnonzero(df["event"].iloc[idx].values == 1):
            mask[idx[max(0, event - window):min(len(idx), event + window + 1)]] = True
    return mask


@pytest.mark.parametrize("time_col", [None, "time"])
@pytest.mark.parametrize("window", [-2, 0, 1, 20])
def test_grouped_event_windows(time_col, window):
    df = pd.DataFrame({
        "group": [2, 1, 2, np.nan, 3, 1, 2, 4, 2, 2],
        "time":  [3, 2, 1, 0, 1, 1, 4, 1, 2, 4],
        "event": [1, 0, 1, 1, 1, 0, 0, 0, 0, 0],
    }, index=range(10, 20))
    actual = event_window_anchors("event", window)(df, "group", time_col)
    assert actual.dtype == bool
    np.testing.assert_array_equal(actual, reference_mask(df, time_col, window))


@pytest.mark.parametrize("groups", [[], [1, 2, 1], [np.nan, np.nan]])
def test_no_grouped_events(groups):
    df = pd.DataFrame({"group": groups, "event": 0})
    np.testing.assert_array_equal(
        event_window_anchors("event")(df, "group", None), np.zeros(len(df), dtype=bool)
    )

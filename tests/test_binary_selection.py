"""Row-weight resolution shared by the binary CEFS+ routes."""

import numpy as np
import pandas as pd
import pytest

from sift import CEFSPlusBinarySelector
from sift.selection.cefsplus_binary_common import resolve_binary_weights


@pytest.mark.parametrize("class_weight", [None, "balanced", {0: 1.0, 1: 3.0}])
def test_zero_weight_rows_do_not_rescale_binary_weights(class_weight):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=80)
    weight = np.where(np.arange(80) % 2, rng.uniform(0.5, 2.0, size=80), 0.0)
    active = weight > 0.0

    padded, _ = resolve_binary_weights(
        y.astype(float), y, sample_weight=weight, class_weight=class_weight
    )
    dropped, _ = resolve_binary_weights(
        y[active].astype(float),
        y[active],
        sample_weight=weight[active],
        class_weight=class_weight,
    )

    np.testing.assert_array_equal(padded[active], dropped)
    np.testing.assert_array_equal(padded[~active], 0.0)


@pytest.mark.parametrize("class_weight", [None, {0: 1.0, 1: 3.0}])
def test_binary_selector_target_cv_zero_weight_rows_match_dropping_them(class_weight):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 2)), columns=["a", "b"])
    X["team"] = rng.choice(list("pqrst"), size=200)
    y = (X["a"] + X["team"].eq("p") + rng.normal(size=200) > 0.3).astype(int).to_numpy()
    weight = np.where(np.arange(200) % 2, rng.uniform(0.5, 2.0, size=200), 0.0)
    active = weight > 0.0
    padded, dropped = (
        CEFSPlusBinarySelector(
            k=3, cat_features=["team"], cat_encoding="target_cv", class_weight=class_weight
        )
        for _ in range(2)
    )

    training = padded.fit_transform(X, y, sample_weight=weight)
    expected = dropped.fit_transform(X[active], y[active], sample_weight=weight[active])

    np.testing.assert_array_equal(np.asarray(training)[active], np.asarray(expected))
    np.testing.assert_array_equal(
        np.asarray(padded.transform(X)), np.asarray(dropped.transform(X))
    )

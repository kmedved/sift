"""Numeric auto-k scores depend only on training support and evaluated columns."""

import numpy as np
import pandas as pd

from sift import AutoKConfig, select_k_auto


def test_zero_weight_training_rows_match_deletion():
    rng = np.random.default_rng(123)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "signal"])
    y = (X["signal"].to_numpy() + rng.normal(scale=0.1, size=300) >= 0).astype(int)
    weights = np.ones(300)
    weights[:30] = 0

    def evaluate(frame, target, weight):
        # Keep the same final 60 validation rows after deleting training rows.
        config = AutoKConfig(min_k=1, max_k=3, val_frac=60 / len(frame))
        return select_k_auto(
            frame,
            target,
            list(frame.columns),
            config,
            time=np.arange(len(frame)),
            sample_weight=weight,
            task="classification",
        )

    expected_k, _, expected = evaluate(X.iloc[30:], y[30:], weights[30:])
    for value in (0.0, 1000.0):
        X.iloc[:30, 2] = value
        k, _, diag = evaluate(X, y, weights)
        assert k == expected_k == 3
        np.testing.assert_allclose(diag["score"], expected["score"], rtol=0, atol=1e-10)


def test_appending_blocks_beyond_max_k_preserves_ridge_scores():
    rng = np.random.default_rng(9)
    X = pd.DataFrame(rng.normal(size=(120, 500)), columns=[str(i) for i in range(500)])
    y = (X["0"] + 0.25 * X["2"] + rng.normal(scale=0.5, size=len(X))).to_numpy()
    config = AutoKConfig(min_k=1, max_k=2)

    def evaluate(width):
        return select_k_auto(
            X,
            y,
            list(X.columns[:width]),
            config,
            time=np.arange(len(X)),
            prefix_sizes=range(2, width + 1, 2),
        )

    expected_k, _, expected = evaluate(4)
    k, selected, diag = evaluate(500)
    assert k == expected_k == 2
    assert selected == list(X.columns[:4])
    np.testing.assert_allclose(diag["score"], expected["score"], rtol=0, atol=1e-10)

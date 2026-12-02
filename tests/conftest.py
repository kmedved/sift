from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sift import build_cache


@pytest.fixture
def contract_data():
    rng = np.random.default_rng(907)
    signal = np.linspace(-2.0, 2.0, 96)
    frame = pd.DataFrame(
        dict(
            signal=signal,
            proxy=signal + rng.normal(0, 0.08, 96),
            weak=rng.normal(size=96),
            noise=rng.normal(size=96),
        )
    )
    target = 2 * signal + 0.25 * frame.weak.to_numpy() + rng.normal(0, 0.1, 96)
    return SimpleNamespace(X=frame, y=target, cache=build_cache(frame, subsample=None))

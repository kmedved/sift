"""CatBoost counts must compete on the same validation folds."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from sift import catboost as cb


@pytest.mark.catboost
@pytest.mark.parametrize("algorithm", ["forward", "shap", "forward_greedy"])
def test_fold_local_prefilter_requires_complete_coverage(algorithm):
    pytest.importorskip("catboost")
    rng = np.random.default_rng(123)
    X = pd.DataFrame(
        {
            "num": rng.normal(size=600),
            "junk": rng.normal(size=600),
            "cat": rng.choice(list("ABC"), size=600),
        }
    )
    # The protected category wins the prefilter in one training half. In the
    # other half, the numeric signal wins and the category is also retained.
    cat = X["cat"].map({"A": -1.0, "B": 0.0, "C": 1.0}).to_numpy()
    y = np.r_[10 * X["num"][:300], cat[300:]] + rng.normal(scale=0.1, size=600)
    options = dict(
        algorithm=algorithm,
        cv=KFold(2),
        prefilter_k=1,
        n_estimators=30,
        max_depth=3,
        steps=1,
        tolerance=0,
    )

    result = cb.catboost_select(X, y, feature_counts=[1, 2], **options)
    assert result.best_k == 1
    assert result.all_scores.keys() == result.scores_by_k.keys() == {1}
    assert result.scores_std_by_k.keys() == result.features_by_k.keys() == {1}
    assert len(result.all_scores[1]) == 2
    assert result.selected_features == result.features_by_k[1]
    assert list(result.feature_importances.index) == result.selected_features

    with pytest.raises(ValueError, match="finite score on every validation fold"):
        cb.catboost_select(X, y, feature_counts=[2], **options)


def test_incomplete_and_nonfinite_scores_cannot_compete():
    scores = {1: [4.0, 5.0], 2: [1.0], 3: [1.0, np.nan], 4: [np.inf, 1.0]}
    assert cb._complete_catboost_scores(scores, n_splits=2) == {1: [4.0, 5.0]}


@pytest.mark.catboost
@pytest.mark.parametrize("grid", [{"feature_counts": [5, 4]}, {"min_features": 4}])
def test_counts_above_the_prefilter_clip_to_the_shared_pool(grid):
    pytest.importorskip("catboost")
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 6)), columns=[f"f{i}" for i in range(6)])
    y = X["f0"] + 0.1 * rng.normal(size=200)
    result = cb.catboost_select(
        X, y, prefilter_k=3, algorithm="forward", n_splits=2, n_estimators=10, **grid
    )
    assert result.best_k == 3
    assert result.scores_by_k.keys() == {3}

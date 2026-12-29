# models: compare selectors honestly, and let a model of yours do the selecting

Filters look at the data. The functions here look at a model: `compare` scores whole recipes, `ModelSelector` and `catboost_select` choose by
a model's importance and held-out error, `permutation_importance` explains a model that is already fitted.

```python
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sift import CEFSPlusSelector, KnockoffSelector, ModelSelector, MRMRSelector, compare, permutation_importance

rng, n = np.random.default_rng(0), 500
X = pd.DataFrame(rng.normal(size=(n, 10)), columns=[f"x{i}" for i in range(10)])
y = 2 * X["x0"] + X["x1"] ** 2 + 0.5 * X["x2"] + 0.5 * rng.normal(size=n)  # x1 is not monotone
forest = RandomForestRegressor(30, random_state=0)

recipes = {
    "cefs": lambda: CEFSPlusSelector(k=3),
    "mrmr_rf": lambda: MRMRSelector(k=3, relevance="rf"),
    "fdr": lambda: KnockoffSelector(q=0.1),
}
table = compare(recipes, X, y, estimator=forest)
print(table.summary[["selector", "score_mean", "score_std", "mean_k", "n_empty"]])
print(table.selection_frequency.query("frequency > 0"))  # what was chosen in how many folds
```

## compare: does the selection help?

**Never select on all rows and then cross-validate the model on the chosen columns.** With many noise columns that shows skill where there
is none. `compare` builds a new selector in every training fold, fits the model there, and scores the untouched fold.

- A recipe is a function that returns an unfitted selector or a scikit-learn pipeline that ends in one. For a baseline with all columns
  use `CEFSPlusSelector(k=X.shape[1])`, and for today's list `CEFSPlusSelector(k=len(today), candidates=today)`.
- Use the model and metric of production: `estimator=` (Ridge or logistic regression otherwise), `scoring=` (`"r2"`, `"accuracy"`),
  `cv=`. Default folds are shuffled, `GroupKFold` with `groups=`, and **not ordered by time even if you pass `time=`**: give a splitter
  (`panels`).
- An empty selection is scored as an intercept, not as an error. `n_empty` counts those folds.
- `score_std` is the spread **over folds**, not the error of a difference. All recipes share the folds, so compare fold by fold with
  `table.scores`. The best of many recipes flatters itself; confirm it on rows that no recipe has seen.
- `table.overlap` is the mean Jaccard overlap between recipes. Different sets with equal scores are normal among correlated columns.
- Nothing is imputed or encoded for you. Put that into the pipeline or the selector.
- **A pipeline with a `ColumnTransformer` raises when you pass `sample_weight=`**, unless scikit-learn's metadata routing is on and the steps
  that take weights ask for them, as below. Its output columns must also keep the names they have in `X`, so no dummies. The `cat_encoding=`
  of the selector avoids all of this.
- `mode="in_sample_path"` shows prefixes of a path chosen on all rows. It is labelled in-sample, and is a picture, not evidence.

```python
folds = table.scores.pivot(index="split_id", columns="selector", values="score")
gain = folds["mrmr_rf"] - folds["cefs"]
print(gain.mean(), gain.std(ddof=1) / len(gain) ** 0.5)

def coded():
    codes = ColumnTransformer([("codes", OrdinalEncoder(), ["role"])], remainder="passthrough", verbose_feature_names_out=False)
    return make_pipeline(codes, CEFSPlusSelector(k=3).set_fit_request(sample_weight=True))

with config_context(enable_metadata_routing=True):  # build the recipe in here as well
    weighted = compare({"coded": coded}, X.assign(role=np.tile(["g", "f"], n // 2)), y, sample_weight=np.linspace(0.5, 1.5, n))
```

## ModelSelector: importance from any scikit-learn model

```python
fixed = ModelSelector(forest, n_features_to_select=3).fit(X, y)                    # recursive elimination
searched = ModelSelector(forest, n_features_to_select=[1, 2, 3, 5, 8], cv=3, parsimony_tolerance=0.01).fit(X, y)
print(fixed.selected_features_, searched.selected_features_, searched.scores_by_k_)
```

| `method` | Does | Cost |
| --- | --- | --- |
| `"rfe"` (default) | Drops the least important column again and again (`step` at a time) | columns x folds fits |
| `"forward"` | Adds the column that improves the training score most | columns x k x folds fits |
| `"stability"` | Repeats the search on `n_resamples` halves and keeps what passes `threshold` | `n_resamples` searches |

- Screen first. Beyond 100 to 200 columns run a filter with a generous `k` in front. In a pipeline both steps refit per fold.
- `importance="auto"` reads `coef_` or `feature_importances_`. Coefficients need scaled columns: wrap
  `make_pipeline(StandardScaler(), Ridge())`. Models without either (`HistGradientBoosting...`) need `importance="permutation"`, which is
  much slower. PCA or one-hot steps inside the pipeline need it as well.
- `n_features_to_select=None` searches every count. `parsimony_tolerance=0.01` takes the smallest count within 1% of the best.
- `scores_by_k_` chose the count, so it is optimistic. `nested=True` reruns everything in outer folds and reports `nested_scores_`:

```python
linear = make_pipeline(StandardScaler(), Ridge())
nested = ModelSelector(linear, nested=True, cv=KFold(5, shuffle=True, random_state=0)).fit(X, y)
print(nested.selected_features_, nested.nested_scores_.mean())
```

- With a fixed count `groups` and `time` are refused; a searched count uses them for folds. With both, see the trap in `panels`.

## CatBoost

`pip install catboost`. Takes text columns as they are, missing values too. Needs a DataFrame and a Series.

```python
# requires: catboost
import sift

report = sift.catboost_select(X, y, k=None, min_features=2, n_estimators=50, algorithm="forward", tolerance=0.01)
print(report.selected_features, report.best_k, report.scores_by_k)
```

- `k=None` searches counts and returns the smallest within `tolerance` of the best score. With a number, that count is used.
- `algorithm`: `"forward"` ranks once and tests prefixes, fast, for exploring. `"shap"` (default), `"permutation"` and `"prediction"` are
  CatBoost's recursive elimination, best to fastest. `"forward_greedy"` tries every column at every step, for up to 200 columns.
- `prefilter_k=200` screens inside each split. `None` turns it off.
- Default splits are random. For dates pass `cv=TimeSeriesSplit(...)` *and* `time=`; for entities `cv=GroupKFold(...)` *and* `groups=`.
- Cost is `n_estimators` x splits x counts. Start with 50 to 100 trees.
- `catboost_regression` and `catboost_classif` return names only. `use_stability=True` keeps columns by frequency over bootstrap samples.
- `catboost_params` wins over SIFT's arguments and warns on a conflict.
- Counts, quantiles, survival: set the loss **and** the metric, which otherwise stays RMSE: `loss_function="Poisson", eval_metric="Poisson",
  higher_is_better=False`, and the same with `"Quantile:alpha=0.9"`. **`"Cox"` needs `higher_is_better=True`**, or the worst count wins;
  its `y` is the time, negative if censored.

## permutation_importance: explain a fitted model

```python
fitted = RandomForestRegressor(30, random_state=0).fit(X[:350], y[:350])
drops = permutation_importance(fitted, X[350:], y[350:], scoring="neg_rmse", n_repeats=10)
print(drops.head(4))  # drop of the score when a column is shuffled, with its spread over repeats
```

- **Use rows that the model has not seen.** On training rows it measures what was memorized.
- It says what the *model* uses. Of two near-copies each may look useless, because the other fills in; that is no reason to drop both.
- `scoring` has names that are all higher-is-better (`"neg_rmse"`, `"r2"`, `"neg_logloss"`, `"accuracy"`), a scikit-learn scorer, or
  `f(y, prediction, weight)`; for a loss add `higher_is_better=False`.
- `importance_std` is the spread over shuffles, not over data sets. A mean of two of them is weak evidence.
- Ordered or grouped rows: `panels`. Text columns are passed on as they are.
- `return_result=True` gives every repeat and a view (`results`). There is no cut-off, on purpose: choose with a selector.

## Which one

Filters for speed and for any later model. `ModelSelector` when the later model is known, nonlinear, and quick to fit. `catboost_select` when it is
CatBoost. `permutation_importance` for reports, not for selecting. And `compare` in every case, with the plain filter as the recipe
to beat: a wrapper that costs 100 times as much has to show it on held-out rows.

```names
sift: compare CompareResult ModelSelector permutation_importance catboost_select catboost_regression catboost_classif
sift.importance: ImportanceResult
sift.scoring: ScoringSpec
```

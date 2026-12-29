# stability: which columns keep coming back, and which carry anything at all

Two questions that a single ranking cannot answer:

- **Would another sample choose the same columns?** `StabilitySelector` (lasso or logistic regression) or `Stabilized` (any selector).
- **Which columns carry any information, redundant ones included?** Boruta: every column against shuffled copies of the columns.

Neither controls a false discovery rate (`knockoffs`) nor looks for the best predicting set (`auto-k`, `models`).

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sift import BorutaSelector, CEFSPlusSelector, Stabilized, StabilitySelector, select_boruta, stability_classif, stability_regression

rng, n = np.random.default_rng(0), 400
X = pd.DataFrame(rng.normal(size=(n, 10)), columns=[f"x{i}" for i in range(10)])
X["copy"] = X["x0"] + 0.05 * rng.normal(size=n)
y = 2.0 * X["x0"] - X["x1"] + 0.5 * X["x2"] + rng.normal(size=n)

selector = StabilitySelector(threshold=0.6).fit(X, y)
print(selector.get_feature_info().head())            # frequency and size of the coefficient, all columns
print(select_boruta(X, y))                           # x0, x1, x2, also the copy, and here one noise column
```

| | Keeps a near-copy | Sees nonlinear effects | Answers with | Cost for 400 x 11 |
| --- | --- | --- | --- | --- |
| `StabilitySelector` | splits the votes | no, linear | frequencies | 0.01 s |
| `Stabilized(selector)` | as the wrapped selector does | as the wrapped selector does | frequencies | 30 fits of it |
| Boruta | yes, both | yes, random forest | accepted, tentative, rejected | 0.5 s |

**Near-copies split the vote.** If two columns replace each other from draw to draw, each may stay under the threshold although one of them
is always there. Look at the frequencies before you drop both; with `store_proxies=True` the clusters of the view (`results`) report how
often *any* member was chosen.

## StabilitySelector

It fits a lasso (or an elastic net with `l1_ratio < 1`, or an L1 logistic regression with `task="classification"`) to 50 random halves of
the rows and keeps what has a nonzero coefficient in at least `threshold` of them.

- `threshold` 0.6 is a usual start; 0.8 to 0.9 for a short, defensible list. Set it before you look. `set_threshold(0.8)` applies another
  one without refitting, and `tune_threshold(X, y)` chooses by held-out error (pass the same weights, groups and time as to `fit`).
- `max_features` is a cap, not a count. The result can be shorter, or empty on noise.
- `alpha=None` chooses the penalty by cross-validation with the one-standard-error rule. That is the largest influence on how many columns
  pass. Fix `alpha` when you compare runs.
- `n_bootstrap=50` gives frequencies in steps of 0.02 with a standard error up to 0.07. Use 200 if you decide near the threshold.
- `stability_regression(X, y, k=10)` and `stability_classif` return the names only. There `k` is the same cap.

```python
print(stability_regression(X, y, k=2), stability_classif(X, (y > 0).astype(int), k=2))
always_five = selector.get_feature_info()["feature"].head(5).tolist()  # a fixed number: rank by frequency yourself
short = selector.set_threshold(0.9)
```

Rows that are not independent (`panels`):

| Data | Pass | A draw is |
| --- | --- | --- |
| Independent rows | nothing | half of the rows |
| Several rows per entity, new entities expected | `resample="groups"`, `fit(groups=)` | half of the entities, all their rows |
| Serial dependence within entities | `fit(groups=, time=)` | blocks of consecutive rows of every entity |

For very wide tables `store_coefs=False` saves memory and drops the coefficient diagnostics. For very long ones `use_smart_sampler=True`
draws one sample first (`sampling`), without your weights; its effect on quality was never measured.

## Stabilized: the same for any selector

Wrap what you would use anyway and see how much of its answer survives:

```python
wrapped = Stabilized(CEFSPlusSelector(k=4), n_resamples=30, threshold=0.6).fit(X, y)
print(wrapped.selected_features_)
print(dict(zip(X.columns, wrapped.selection_frequencies_.round(2))))
```

- **A fixed `k` fills its places in every draw.** With three real columns and `k=4` the fourth place wanders over the noise; that is what
  the frequencies show. A slot with a frequency of 0.3 is not a feature.
- `resample="half"` (default), `"bootstrap"`, `"groups"` (needs `groups`), `"blocks"` (needs `groups` and `time`).
- It wraps a selector that has `get_support()` or `selected_indices_` once fitted: those of SIFT, `ModelSelector` included, and of
  scikit-learn. Weights, groups and time are passed only if the wrapped selector uses them, otherwise refused.
- Around a `KnockoffSelector` use `aggregation="evalues"`, which averages e-values over draws of knockoffs on all rows and keeps the claim
  of `q`. A vote does not. It is the same as `select_fdr(aggregation="evalues")`.
- **It does not wrap a scikit-learn `Pipeline`**, which has neither, not even one that ends in a selector: that raises a `TypeError`. Put
  `Stabilized` into the pipeline instead. The steps before it are then fitted once, not per draw:

```python
scale = StandardScaler().set_output(transform="pandas")  # keeps the column names
model = make_pipeline(scale, Stabilized(CEFSPlusSelector(k=4)), Ridge()).fit(X, y)
print(model[1].selected_features_)
```

## Boruta

Each round fits a random forest on the columns and a shuffled "shadow" of each, and counts how often a column beats the best shadow. A
binomial test accepts or rejects. It is **all-relevant**: redundant columns stay, and now and then a noise column. Use it to throw away
most of the noise before you think, not to get a small set.

```python
result = select_boruta(X, y, max_iter=30, return_result=True)
print(result.get_feature_ranking().head(5))          # importance, hits, status
unsure = [name for name, open_ in zip(result.feature_names, result.tentative_mask) if open_]
trimmed = BorutaSelector(max_iter=30, max_features=3).fit(X, y).transform(X)
```

- `resolve_tentative=True` decides open cases at the end by their importance. Set it to `False` to see who is really open.
- `perc=100` compares with the best shadow. With few rows or very many columns, 90 to 95 is more lenient.
- `importance="shap"` or `select_boruta_shap` need CatBoost, or `shap` with a tree model of yours as `estimator=`. SHAP values do not
  prefer columns with many distinct values as forest importances do.
- Importances are read on training rows. `importance_data="test"` uses held-out rows, only with SHAP.
- With `groups` or `time` the shadows are shuffled within entities or rotated in time, so autocorrelated columns face a fair opponent.
  An entity-constant column is then its own shadow, and its verdict is a coin flip: leave out `groups` for those (`panels`).
- `cat_encoding="target_cv"`, `"ordinal"` and `"frequency"` work; `onehot` does not.
- Cost: `max_iter` forests on twice the columns. Screen thousands of columns first.

## Combine answers instead of averaging them

A sensible order for a new table: Boruta or a filter with large `k` to remove noise; CEFS+ with `k="auto"` for a compact set; `Stabilized`
around exactly that call to see what is firm; `compare` to learn whether the firm part predicts as well as the whole. Columns that all
of them keep need no further defense. Columns that only one keeps are where to look at proxies and plots.

Voting over methods is not a guarantee of anything: they see the same rows and make the same mistakes.

```names
sift: StabilitySelector StabilitySelector.get_feature_info StabilitySelector.set_threshold StabilitySelector.tune_threshold
sift: StabilitySelector.get_coef_stability stability_regression stability_classif Stabilized
sift: select_boruta BorutaSelector BorutaResult BorutaResult.get_feature_ranking select_boruta_shap
```

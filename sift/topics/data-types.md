# data-types: categories, missing values, weights, targets, and what is refused

SIFT never guesses an encoding. A call either runs on what you gave it or raises and says what to convert. The table in the map
(`python -m sift`) shows which selector takes what; this card is about how to get your data there without a leak.

```python
import numpy as np
import pandas as pd
from sift import AutoKConfig, CEFSPlusSelector, select_cefsplus, select_cefsplus_binary, select_mrmr

rng, n = np.random.default_rng(0), 600
X = pd.DataFrame(rng.normal(size=(n, 8)), columns=[f"x{i}" for i in range(8)])
X["league"] = rng.choice(["nba", "wnba", "gleague"], size=n)
X["scout"] = rng.choice(list("abcdefghij"), size=n)  # noise
y = X["league"].map({"nba": 2.0, "wnba": 0.0, "gleague": -2.0}) + 1.5 * X["x0"] + 0.3 * rng.normal(size=n)

print(select_cefsplus(X, y, k=2, cat_encoding="target_cv"))  # league and x0
```

## Pick an encoding

`cat_encoding=` is an argument of all filters, their classes, Boruta and `KnockoffSelector`. The text and category columns of a DataFrame
are found by themselves. `cat_features=[...]` replaces that list: to add integer codes, name the text columns too. Its entries are column
labels, not positions. They match exactly, in `select_cefsplus_binary` as elsewhere: strings for string labels, integers for integer
labels. Most calls skip a label that `X` lacks without a warning.

| `cat_encoding` | A category becomes | Sees `y` | Unknown level | Use it when |
| --- | --- | --- | --- | --- |
| `"target_cv"` | One column: mean outcome of the level, fitted on other folds, minus the prior | yes, out of fold | 0 | **Default choice** for regression and two classes |
| `"onehot"` | One block of dummies, chosen or dropped as a whole | no | `other`, else zeros | Few levels; multiclass; you want dummies downstream |
| `"ordinal"` | Codes 0 to C-1 in sorted or declared order | no | -1 | Levels have an order |
| `"frequency"` | Share of the rows (by weight) | no | 0 | Popularity itself may matter |
| `"loo"`, `"target"`, `"james_stein"` | As `category_encoders` does | yes, **all rows** | theirs | Only to reproduce old work |
| `"loo_logit"` | Leave-one-out log odds, two classes | yes, **all rows** | prior | Only to reproduce old work |
| `"none"` | Nothing; text raises | | | Columns are numbers already |

The last supervised ones fit on the whole table. A tree can invert leave-one-out values into the outcome itself. So functions and Boruta
refuse them until `allow_full_data_target_encoding=True`. They need `pip install category_encoders`, except `loo_logit`.

What `target_cv` does not take: more than two classes (use `onehot`), `KnockoffSelector`, and a prebuilt cache. `onehot` keeps the 32
heaviest levels and pools the rest (`onehot_max_levels`); not for Boruta, knockoffs or `within=`.

```python
selector = CEFSPlusSelector(k=2, cat_encoding="onehot").fit(X, y)
print(selector.selected_features_)            # names of the original columns
print(selector.get_feature_names_out())       # league__nba, ... as transform returns them
```

## Near-unique identifiers

`target_cv` gives 0 to a level that is absent from the other folds, so a truly unique ID carries nothing and is never preferred. **An ID
with two or more rows is different**: with 300 IDs of two rows each and a latent effect per ID, the encoded ID correlated 0.88 with `y`
and mRMR chose it first. That is real information about these IDs and none about new ones. Drop such columns, or let whole groups stay
together, which turns them to zero:

```python
ids = np.repeat(np.arange(300), 2)
Z = pd.DataFrame(rng.normal(size=(600, 3)), columns=["a", "b", "c"]).assign(id=ids.astype(str))
outcome = 2 * rng.normal(size=300)[ids] + Z["a"] + 0.3 * rng.normal(size=600)
by_id = AutoKConfig(k_method="evaluate", strategy="group_cv", min_k=1, max_k=3)
print(select_mrmr(Z, outcome, k=2, task="regression", cat_encoding="target_cv"))  # ['id', 'a']
print(select_mrmr(Z, outcome, k="auto", task="regression", cat_encoding="target_cv", groups=ids, auto_k_config=by_id))
```

With `time=` in such a call the encoder uses strictly earlier dates. The first dates have no history: they get weight zero
(`warmup_policy`), unless you give a `target_prior` that you knew beforehand. `groups` and `time` reach the encoder only with
`k="auto"` and `k_method="evaluate"`. The strength of shrinkage is estimated (`target_cv_smoothing="auto"`), with weights counted as rows.

In a pipeline `fit_transform` returns the out-of-fold values and `transform` those of the full training table, as in scikit-learn's
`TargetEncoder`. A fitted selector with a target encoding cannot `inverse_transform`.

Prefer native handling for a tree model? `catboost_select` (`models`) takes text columns as they are.

## Missing and odd values

- **Features**: missing and infinite values are replaced by the column mean in filters, knockoffs, stability selection and Boruta.
  Missingness itself is then invisible. If *being missing* tells something, add the indicator: `X.assign(x0_missing=X["x0"].isna())`.
- `ModelSelector`, `compare` and `permutation_importance` **do not impute**; the model or its pipeline has to.
- **Target**: missing or infinite values raise, but not in `permutation_importance`, whose scores they make missing or wrong. Drop those rows.
- Nullable `Int64`, `Float64` and `boolean` columns work. Duplicate column names are refused.
- Dates and durations are refused as features. Decide what they mean: age in days, month, days since the last game.
- Sparse matrices are refused everywhere. Use `X.toarray()` if it fits, or screen blocks of columns.
- Skewed columns need no log: CEFS+, Gaussian mRMR and JMI, and knockoffs work on ranks. Classic mRMR and `r2` JMI use raw values,
  where outliers matter.

## Targets

| Target | Works with |
| --- | --- |
| Numbers | everything except `select_cefsplus_binary` |
| Two classes, any labels | `select_cefsplus_binary`; `task="classification"` elsewhere; as 0/1 numbers also CEFS+ and knockoffs |
| Three or more classes | mRMR, JMI, JMIM, Boruta, `StabilitySelector`, `ModelSelector`, CatBoost, with `task="classification"`; CEFS+ on dummies (`filters`) |
| Several numeric targets | `select_cefsplus` jointly; one cache and a loop otherwise (`caches`) |
| Counts, rates with exposure | the rate as target, exposure as `sample_weight` |

Integer classes given to CEFS+ or `select_fdr` are treated as numbers. That is a mistake for unordered classes.

## Weights

```python
decay = 0.5 ** ((n - 1 - np.arange(n)) / 200)  # recent rows count more
print(select_cefsplus(X, y, k=2, cat_encoding="target_cv", sample_weight=decay))
```

- Weights are finite, not negative, and not all zero. Their scale does not matter. A zero-weight row influences nothing.
- They change the question, not only the noise: with time decay you select for recent rows. Use the weights of the final model.
- Uneven weights leave fewer effective rows, `sum(w)**2 / sum(w**2)`. EBIC and the stops count with that number.
- With a cache, weights belong to `build_cache(X, sample_weight=w)`, not to the call.
- Refused: `estimator="ksg"`, and models or scorers that take no weights. `class_weight="balanced"` exists for
  `select_cefsplus_binary` only.
- `StabilitySelector(use_smart_sampler=True)` makes its own weights and refuses yours.

Two classes with weights:

```python
won = (y > 0).astype(int)
print(select_cefsplus_binary(X, won, k=2, cat_encoding="target_cv", sample_weight=decay, class_weight="balanced"))
```

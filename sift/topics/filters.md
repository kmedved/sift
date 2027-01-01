# filters: rank features and keep the best k, without fitting the final model

Five functions, one contract: features in, up to `k` names out, in the order they were chosen. They cost milliseconds to seconds, so
use every eligible row and every candidate column first, and tune the model afterwards.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sift import CEFSPlusSelector, select_cefsplus, select_cefsplus_binary, select_jmi, select_jmim, select_mrmr

rng, n = np.random.default_rng(0), 600
X = pd.DataFrame(rng.normal(size=(n, 12)), columns=[f"x{i}" for i in range(12)])
X["x3"] = X["x0"] + 0.3 * rng.normal(size=n)  # nearly a copy of a real signal
y = 2.0 * X["x0"] - 1.5 * X["x1"] + X["x2"] + 0.3 * rng.normal(size=n)

print(select_cefsplus(X, y, k=3))  # ['x0', 'x1', 'x2']
print(select_mrmr(X, y, k=3, task="regression"))
print(select_jmi(X, y, k=3, task="regression"), select_jmim(X, y, k=3, task="regression"))
print(select_cefsplus_binary(X, (y > 0).astype(int), k=3))
```

## Which one

| Function | Asks of the next column | Target | Use it for |
| --- | --- | --- | --- |
| `select_cefsplus` | How much information about `y` is left, given all chosen columns? | Numbers; 2-D `y` for joint selection | **The default for regression.** Compact sets, many near-copies, suppressors |
| `select_mrmr` | Relevance divided by (or minus) mean redundancy, pair by pair | Numbers or classes | The fastest baseline; multiclass; very wide screens |
| `select_jmi` | Sum over chosen columns of joint information about `y` | Numbers or classes | Pairs that say more together; tolerant of overlap |
| `select_jmim` | The same with a minimum: worth something beside *every* chosen column | Numbers or classes | Smaller, more varied sets |
| `select_cefsplus_binary` | Gain in Bernoulli deviance, given all chosen columns (logistic score test) | Exactly two classes | Yes/no outcomes; honors `class_weight` |

- `task=` is required by mRMR, JMI and JMIM. CEFS+ is regression only.
- CEFS+ works on ranks turned into normal scores, so a monotone transform of a column changes nothing. It sees monotone dependence: a
  symmetric U-shape is all but invisible to it and to `relevance="f"`. Add the squared column, use `estimator="binned"` or `"ksg"` in
  JMI, `relevance="rf"` in mRMR, or a model-backed selector (`models`).
- Greedy paths are not globally optimal, and interchangeable columns come in arbitrary order. Do not read rank 3 against rank 4.
- The selected set is chosen on all rows you pass. Score it inside folds with `compare` (`models`), not on the same rows.

**Estimators.** `select_mrmr(estimator="classic")` uses F statistics (`relevance="f"`, `"rf"`, and `"ks"` for classes) with Pearson
redundancy. `estimator="gaussian"` uses the ranks of CEFS+, is regression only, takes a `FeatureCache`, and ignores `relevance`. In JMI and
JMIM `"auto"` is `"r2"` for numbers and `"binned"` for classes; `"ksg"` is nonlinear, slow and unweighted.

**Gaussian mRMR can pick noise.** Once the good columns overlap, a noise column with little redundancy wins the quotient. SIFT warns when
picks are below the noise floor. CEFS+, JMI and JMIM condition on what is chosen and do not have this problem.

## The contract of k

- `k` is **an upper bound**. Constant columns, columns without relevance, and `corr_prune` can leave fewer.
- At a fixed `k`, `groups=` and `time=` are refused: they would change nothing. They belong to `k="auto"` (`auto-k`) and `within=`
  (`panels`).
- `k="auto"` sizes the path; it does not change its order. Both CEFS+ functions need nothing else; the
  others need a validation scheme.
- Rows are capped at `subsample=50_000`, thinned uniformly with their weights. `subsample=None` uses all. Binary CEFS+ has no cap.

## Force, forbid, restrict

`include=` is a real conditioning set, not a union afterwards: the path starts from those columns and asks what is left. They come first
in the result and **do not count toward `k`**. `exclude=` and `candidates=` say who may be discovered.

```python
kept = select_cefsplus(X, y, k=2, include=["x3"], exclude=["x11"])
assert kept[0] == "x3" and len(kept) == 3  # x3 is given, two are discovered beside it
```

Use it for "what adds to the model that I have": `include=current_features, k=10`.

## Columns that belong together

`feature_blocks=` makes families atomic: splines, lags, dummies, a player's splits. `k` then counts blocks, and a chosen block brings all
of its columns. Columns that no block lists stand alone. `"auto"` groups the names `{block}__{level}`.

```python
blocks = {"shape": ["x0", "x4"], "role": ["x1", "x5"]}
print(select_cefsplus(X, y, k=2, feature_blocks=blocks))  # four columns, two blocks
```

CEFS+ scores the joint gain of a whole block; mRMR, JMI and JMIM take the best member's score. Automatic `k` works with `auto`,
`evaluate`, `elbow`, `penalized_objective`, `gaussian_cv` and `xfit_objective`; calibrated stops raise, because their null has no block
form. For a category as one block, `cat_encoding="onehot"` does this for you (`data-types`).

## Wide tables and near-copies

`top_m` limits who enters the greedy path. Leave it unset:

- **CEFS+ and classic mRMR** let all columns compete up to 2,000. Above that they keep 2,000: distinct columns first, by relevance,
  skipping any whose correlation with a kept one is 0.98 or more. Measured on collinear tables with 30 signal groups and `k=40`, against
  the old screen by relevance alone (`max(5*k, 250)`): CEFS+ found all 30 instead of 4 to 15 (2,000 to 10,000 columns), classic mRMR 23
  to 28 instead of 1 to 4 (2,000 and 5,000 columns). `formula="difference"` gained nothing and stayed at 1 to 3.
- **JMI, JMIM and Gaussian mRMR** still use `max(5*k, 250)`. A larger `top_m` helps Gaussian mRMR on a wide collinear table. Do not widen
  JMI and JMIM: they found no or hardly any more groups for up to several times the CPU. Take CEFS+ or classic mRMR there.
- **Binary CEFS+** considers every column. Pass `top_m` if thousands of columns are slow.

`corr_prune=0.95` drops near-copies of better columns before the path. It is off because it also drops suppressors: a column that is
useless alone and valuable beside its near-twin. CEFS+ already gives a copy almost no gain, so prune for tidiness, not for accuracy. To see
who could stand in for a chosen column, store proxies (`results`).

## Several targets at once

A 2-D numeric `y` gives CEFS+ one set for all targets, accounting for their covariance. The order is free of units, but `evaluate`
averages errors in raw units, so standardize targets there. Targets that are nearly combinations of each other are refused; drop one. For
a separate set per target, build one cache (`caches`).

```python
both = np.column_stack([y, X["x5"] + X["x6"] + 0.3 * rng.normal(size=n)])
print(select_cefsplus(X, both, k=5))
```

## Binary targets

`select_cefsplus_binary` refits its logistic null after every step. `refit_every=5` is an approximate speed mode for long paths.
`loss="brier"` hands a 0/1 target to Gaussian CEFS+, with that function's options. More than two classes are refused: use mRMR or JMI
with `task="classification"`, one target per class, or, for one conditional path over all classes, their dummies but one as 2-D `y` of
`select_cefsplus`. With a fixed `k` or plain `k="auto"` it does not matter which class is dropped; with
`AutoKConfig(k_method="evaluate")` the count can change. This treats the dummies as numbers; it is not a multinomial likelihood.

```python
label = np.where(y > 1, "high", np.where(y < -1, "low", "middle"))
print(select_cefsplus(X, pd.get_dummies(label, drop_first=True, dtype=float), k=3))  # x0, x1, x2 in some order
```

`class_weight` changes the question from "what predicts" to "what separates balanced classes". Combine it with `sample_weight` only if
the product is the weighting you mean.

## In a scikit-learn pipeline

`MRMRSelector`, `JMISelector`, `JMIMSelector`, `CEFSPlusSelector` and `CEFSPlusBinarySelector` have the same arguments and refit in every
fold, so cross-validating the pipeline is honest.

```python
model = make_pipeline(CEFSPlusSelector(k=3), Ridge()).fit(X, y)
print(model[0].selected_features_, model[0].transform(X).shape)
```

- `transform` keeps the **input order** of columns. `output_order="legacy"` gives path order.
- They store `selected_features_` and `selected_indices_`, no result object. Diagnostics come from the functions with
  `return_result=True`.
- To pass weights or groups through `cross_validate`, turn on scikit-learn's metadata routing and call `set_fit_request`.
- `sample_weight` goes through a pipeline as `cefsplusselector__sample_weight=`.

## Cost

One thread, median, `k=10`: (rows x columns)

| | 2,000 x 100 | 20,000 x 100 | 2,000 x 500 |
| --- | ---: | ---: | ---: |
| classic mRMR | 0.9 ms | 7 ms | 4.5 ms |
| JMI, JMIM (`r2`) | 3 ms | 16 ms | 7 ms |
| CEFS+ | 10 ms | 115 ms | 47 ms |
| binary CEFS+ | 16 ms | 129 ms | 54 ms |

The first calls after an install compile for some seconds; later processes read that from disk. Choosing 50 of 294 columns on about
770,000 rows took CEFS+ 18 s.

```names
sift: select_cefsplus select_mrmr select_jmi select_jmim select_cefsplus_binary
sift: CEFSPlusSelector MRMRSelector JMISelector JMIMSelector CEFSPlusBinarySelector
```

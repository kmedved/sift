# caches: many targets on one table, speed, and parts for loops of your own

Most of the time of CEFS+ goes into ranking the columns, and that does not depend on the target. A `FeatureCache` keeps it.

```python
import numpy as np
import pandas as pd
from sift import (AutoKConfig, bootstrap_paths, build_cache, build_classic_cache, compute_objective_for_path, gaussian_cv_curves,
                  null_objective_paths, path_gain_pvalues, select_cached, select_cefsplus, select_fdr, select_k_auto,
                  select_k_chi2_stop, select_k_elbow, select_k_gaussian_cv, select_k_penalized_objective, select_k_perm_gap,
                  select_k_stability, select_mrmr)

rng, n = np.random.default_rng(0), 1000
X = pd.DataFrame(rng.normal(size=(n, 40)), columns=[f"x{i}" for i in range(40)])
targets = {name: X.iloc[:, rng.choice(40, 5, replace=False)].sum(axis=1) + rng.normal(size=n) for name in ("points", "rebounds", "assists")}

cache = build_cache(X, compute_Rxx=True)
print({name: select_cached(cache, y, k=5) for name, y in targets.items()})
```

20,000 rows, 200 columns, ten targets, `k=20`: 1.5 s with ten calls of `select_cefsplus`, 0.15 s with one cache, the same columns.

## Which cache

| | `build_cache` | `build_classic_cache` |
| --- | --- | --- |
| Holds | Normal scores of the ranks, with `compute_Rxx=True` also their correlations | The checked numeric table and its moments |
| Serves | `select_cached`, `select_cefsplus`, `select_fdr`, mRMR, JMI and JMIM with `estimator="gaussian"` | classic `select_mrmr`; JMI and JMIM with `"r2"`, `"binned"`, `"ksg"` |
| Worth it from | two calls | many calls; gains are small, because those paths are fast anyway |

```python
y = targets["points"]
print(select_cached(cache, y, k=5, method="jmi"), select_cached(cache, y, k=5, method="mrmr_quot"))
print(select_cefsplus(X, y, k="auto", cache=cache))                          # automatic k needs the function, not select_cached
print(select_fdr(cache=cache, y=y, q=0.25, random_state=1).selected_features)  # the seed is for the knockoffs
print(select_mrmr(X, y, k=5, task="regression", cache=build_classic_cache(X)))
```

- **A cache belongs to its rows, their order, their weights, and its columns.** Another fold, another weight, another column: build it again.
  Never build it on all rows and use it inside folds, since the ranks have seen the held-out rows. (The leak is without `y`, so it
  is mild, but `compare` avoids it for free.)
- Weights go into `build_cache(X, sample_weight=w)`. `sample_weight`, `subsample` and, except for knockoffs, `random_state` are refused later.
- `subsample=50_000` thins long tables. Use `subsample=None` for all rows.
- Text columns must be encoded before. A target encoding depends on the target, so it cannot be shared.
- `compute_Rxx=True` costs columns squared numbers of memory: 10,000 columns take 0.8 GB. Without it only what is needed is computed.
- Missing values in *one target* need a table of the rows that have it, so a cache per pattern of missing targets.
- One set for all targets together is a different thing: a 2-D `y` in `select_cefsplus` or `select_cached` (`filters`).

## Speed, in the order that pays

1. Call the filter once with a large `k`, and take prefixes. A path for `k=50` contains those for all smaller `k`.
2. Build a cache if the table is used twice.
3. Run different targets in parallel processes, not one selection on many threads: `OMP_NUM_THREADS=1` each. `n_jobs` helps cache building,
   resampling and permutations, not a single path.
4. Lower `max_k` for automatic `k`; choose `"penalized_objective"` or a stop, which are free, over `gaussian_cv` (about 10 paths) and
   `perm_gap` (20).
5. Drop rows only then (`sampling`). The filters are not the slow part of most jobs.

The first use after an install compiles for some seconds. `python -c "import sift"` takes 20 ms; numba and scikit-learn load with
the first selector.

## Parts for loops of your own

Before you write a new selector: every step of the built-in ones is a function. Paths come from a cache, criteria take a path.

```python
path, objective = select_cached(cache, y, k=12, return_objective=True)  # information about y after 1, 2, ... columns
config = AutoKConfig(k_method="penalized_objective", objective_penalty="ebic", min_k=0, max_k=12)
best_k, table = select_k_penalized_objective(objective, config, objective_scale="n_eff", n_samples=n, n_candidates=40)
print(best_k, path[:best_k])

strict = AutoKConfig(k_method="chi2_stop", min_k=0, max_k=12)
print(select_k_chi2_stop(objective, strict, n_eff=n, p_candidates=40)[0], path_gain_pvalues(objective, n_eff=n, p_candidates=40)[:7].round(4))
print(select_k_elbow(objective, min_k=1, max_k=12)[0])
mine = compute_objective_for_path(cache, y, ["x3", "x1", "x7"])  # the same objective for a list from anywhere
```

`objective[k - 1]` is minus the log of the unexplained share of variance on ranks, `-log(1 - R2)`, so it compares lists of equal
length without fitting anything.

| Part | Gives |
| --- | --- |
| `select_cached(return_objective=True, return_indices=True)` | a path, its positions and its objective |
| `compute_objective_for_path` | the objective of a list that you bring |
| `select_k_penalized_objective`, `select_k_posterior`, `select_k_elbow`, `select_k_changepoint` | a `k` and a table from an objective |
| `path_gain_pvalues`, `select_k_chi2_stop`, `select_k_forward_stop` | tests of each step against the best of many null columns |
| `null_objective_paths`, `select_k_perm_gap` | objectives on shuffled targets; `k` where the real path leaves them |
| `bootstrap_paths`, `select_k_stability` | paths on reweighted rows; how far they agree |
| `gaussian_cv_curves`, `select_k_gaussian_cv`; `xfit_objective_curves`, `select_k_xfit_objective` | held-out risk of every prefix; a `k` by rule |
| `select_k_knockoff_path` | originals that enter before their knockoffs |
| `select_k_auto` | held-out scores of the prefixes of a path with a simple model |

```python
shared = dict(top_m=40, corr_prune=None)
nulls = null_objective_paths(cache, y, B=20, max_k=12, null="permute", random_state=0, **shared)
print(select_k_perm_gap(objective, nulls, AutoKConfig(k_method="perm_gap", min_k=0, max_k=12))[0])
folds = AutoKConfig(k_method="gaussian_cv", strategy="kfold", min_k=1, max_k=12)
print(select_k_gaussian_cv(gaussian_cv_curves(cache, y, config=folds, method="cefsplus", **shared), folds)[0])
draws = bootstrap_paths(cache, y, B=20, max_k=12, boot_mode="bayes", random_state=0, **shared)
print(select_k_stability(draws, 40, AutoKConfig(k_method="stability", min_k=1, max_k=12))[0])
held_out = AutoKConfig(k_method="evaluate", strategy="group_cv", min_k=1, max_k=12)
print(select_k_auto(X, y.to_numpy(), path, held_out, groups=np.arange(n) // 20)[0])
```

Pass the number of columns that *competed* as `p_candidates` and `n_candidates`, not the length of the path. That number pays for the search.

Lower still, on plain arrays without checks: `mrmr_select` and `jmi_select` (greedy loops with a relevance of your own), and the estimators:

```python
from sift.estimators import copula, relevance
from sift.selection import jmi_select, mrmr_select

values, target, w = X.to_numpy(), y.to_numpy(), np.ones(n)
score = relevance.f_regression(values, target, w)            # or any score of yours, one per column
print(mrmr_select(values, score, k=5), jmi_select(values, target, 5, score, mi_estimator="r2"))
normal = copula.weighted_rank_gauss_2d(values, w)            # what a FeatureCache holds
print(copula.weighted_correlation_matrix(normal, w).shape)
```

A new relevance score therefore needs no new engine: compute it and hand it to `mrmr_select`.

```names
sift: FeatureCache build_cache ClassicFeatureCache build_classic_cache select_cached compute_objective_for_path
sift: select_k_auto select_k_elbow select_k_penalized_objective select_k_posterior select_k_changepoint path_gain_pvalues
sift: select_k_chi2_stop select_k_forward_stop null_objective_paths select_k_perm_gap bootstrap_paths select_k_stability
sift: gaussian_cv_curves select_k_gaussian_cv xfit_objective_curves select_k_xfit_objective select_k_knockoff_path
sift.selection: mrmr_select jmi_select
sift.estimators.relevance: f_regression f_classif ks_classif rf_regression rf_classif
sift.estimators.copula: weighted_rank_gauss_2d weighted_rank_gauss_1d weighted_correlation_matrix weighted_corr_with_vector
sift.estimators.copula: gaussian_mi_from_corr greedy_corr_prune
sift.estimators.joint_mi: r2_joint_mi binned_joint_mi ksg_joint_mi quantile_bin_matrix
sift.selection.objective: objective_from_corr_path
```

# sift: what it does, and which piece to use

Feature selection for tables: fast filters that respect redundancy, automatic feature counts, knockoffs at a false discovery rate, stability,
Boruta, model-backed search, honest comparison, and row samples of large panels. Regression and classification, weights, groups, dates.

`python -m sift` prints this map, `python -m sift <topic>` a card with live signatures, `--api <name>` one name with its docstring,
`--search <text>` looks through names, signatures, docstrings and cards. Read the card before you write code.

```python
import numpy as np
import pandas as pd
from sift import select_cefsplus

X = pd.DataFrame(np.random.default_rng(0).normal(size=(500, 20))).add_prefix("x")
y = 2 * X["x0"] - 1.5 * X["x1"] + X["x2"] + np.random.default_rng(1).normal(size=500)
print(select_cefsplus(X, y, k="auto"))  # ['x0', 'x1', 'x2']
```

## Before proposing a new engine

**Most "missing" selectors are compositions of what is here.** Check this table and `--search` first; say which row fails before you specify
anything new.

| It sounds like | It already exists as |
| --- | --- |
| Conditional mutual information, partial correlation, forward selection by explained information | `select_cefsplus` |
| "What adds to the features I have?", control variables | `include=` conditions the path on them |
| Group lasso; splines, lags or dummies chosen together | `feature_blocks=`, `cat_encoding="onehot"` |
| One set for several outcomes | 2-D `y` in `select_cefsplus` |
| A relevance score of your own (SHAP, distance correlation, a prior) | `mrmr_select(values, score, k)` (`caches`) |
| BIC, elbow, permutation gap, changepoint, posterior over the count | `AutoKConfig(k_method=...)` |
| RFECV, sequential or nested selection with any estimator | `ModelSelector(nested=True)` |
| Bootstrap votes around any selector | `Stabilized(selector)` |
| Null importances, shuffled columns as a noise floor | Boruta |
| Derandomized knockoffs, e-values | `select_fdr(n_draws=11, aggregation="evalues")` |
| Fixed effects, demeaning per player and date | `within="groups"`, `"two_way"` |
| Walk-forward or purged validation, embargo, label horizons | `PurgedTimeSeriesSplit` in `compare` |
| Recent rows count more | `sample_weight=` |
| Substitutes, redundant families, pruning by correlation | `store_proxies=True`, `proxy_clusters`, `corr_prune=` |
| Leak-free target encoding | `cat_encoding="target_cv"` |
| Coresets, hard-example sampling, thinning a panel | `sample_rows` |

**Real gaps**: conditional (CEFS+) paths for three or more classes; searching or building interactions; survival, count or quantile
targets; feature-level FDR inside groups, for panels, or exact Model-X; costs per feature; sparse or out-of-core tables; GPU outside CatBoost.

## Task to primitive

| Task (also called) | Use | Topic |
| --- | --- | --- |
| Short list for regression (feature screening, dimension reduction) | `select_cefsplus` | `filters` |
| Fast baseline, multiclass, very wide | `select_mrmr`, `select_jmi`, `select_jmim` | `filters` |
| Yes/no target | `select_cefsplus_binary` | `filters` |
| How many features (k, model size, stopping rule) | `k="auto"`, `AutoKConfig` | `auto-k` |
| Discoveries at a false discovery rate (significance, trust) | `select_fdr` | `knockoffs` |
| Players over time (panel, longitudinal, backtest) | `groups=`, `time=`, `within=` | `panels` |
| Categories, missing values, weights | `cat_encoding=`, `sample_weight=` | `data-types` |
| Reproducible or all-relevant set (robustness, noise removal) | `StabilitySelector`, `Stabilized`, `select_boruta` | `stability` |
| Which recipe predicts best (ablation, benchmark) | `compare` | `models` |
| Selection by a given model; explain a fitted model | `ModelSelector`, `catboost_select`, `permutation_importance` | `models` |
| Too many rows to train on (downsampling) | `sample_rows` | `sampling` |
| Why was this chosen, what replaces it, keep a record | `as_result`, `return_result=True` | `results` |
| Many targets, speed, loops of your own | `build_cache`, `select_cached` | `caches` |

## What each selector can take

| | text columns | missing in `X` | weights | `groups`, `time` | 3+ classes | 2-D `y` |
| --- | --- | --- | --- | --- | --- | --- |
| `select_mrmr`, `select_jmi`, `select_jmim` | encoded | yes | yes | auto k | yes | no |
| `select_cefsplus` | encoded | yes | yes | auto k | no | yes |
| `select_cefsplus_binary` | encoded | yes | yes | auto k | no | no |
| `select_cached` | no | yes | in cache | no | no | yes |
| `select_fdr` | no | yes | yes | no | no | no |
| `StabilitySelector` | no | yes | yes | yes | yes | no |
| `select_boruta` | encoded | yes | yes | yes | yes | no |
| `ModelSelector` | model | model | yes | searched count | yes | no |
| `catboost_select` | yes | yes | yes | yes | yes | no |
| `permutation_importance` | model | model | yes | yes | yes | no |

`encoded`: with a `cat_encoding`. `auto k`: refused at a fixed `k`, except for `within=`. `in cache`: given to `build_cache`. `model`: if the
estimator can. `searched count`: refused at a fixed count. The classes (`CEFSPlusSelector`, ...) take what their functions take. Missing
values in `y`, sparse matrices and, except for `permutation_importance`, date columns are refused everywhere. CatBoost needs a DataFrame.

## Refusals and traps

1. **Do not select on all rows and then cross-validate on the chosen columns.** Put the selector into the pipeline or use `compare`.
2. **An empty selection is an answer**, not a failure: EBIC, stops, knockoffs and stability return nothing on noise.
3. Knockoffs need about `1/q` true columns to return any: ten at `q=0.1`. Do not try other seeds until something comes out.
4. **On panels pass `groups=` to `k="auto"`.** Otherwise traits that are constant per player look significant by chance.
5. `k="auto"` is routed only for CEFS+; other filters need `groups`, `time` or a config. `AutoKConfig()` is a time holdout, not the router.
6. `k` is an upper bound, `include=` comes on top of it, and with blocks it counts blocks.
7. With many weak signals EBIC counts what is detectable, not what predicts best: `AutoKConfig.predictive("kfold")`.
8. One near-duplicate pair takes all power from default knockoffs: `s_method="mvr"`, or `feature_groups="auto"`.
9. CEFS+ sees monotone effects. For U-shapes add a transform or use `relevance="rf"`, Boruta or `ModelSelector`.
10. An ID with several rows survives `target_cv`. Drop it or pass its groups.
11. `GroupPurgedTimeSeriesSplit` fails when entities persist over time. Use `PurgedTimeSeriesSplit`.
12. Select on all rows; sample them for the final fit, not for the selection. The filters are rarely the slow part.

## Topics

- `filters`: mRMR, JMI, JMIM, CEFS+, binary CEFS+, conditioning, blocks, wide tables, pipelines, cost
- `auto-k`: rules for the number of features, which path takes which, measurements, nested scoring
- `knockoffs`: what the guarantee says, empty results, statistics, correlated columns, e-values
- `panels`: groups, time, within effects, purged splits, traits of entities
- `data-types`: encodings, near-unique IDs, missing values, targets, weights
- `stability`: selection frequencies, wrapping any selector, Boruta
- `models`: `compare`, `ModelSelector`, CatBoost, permutation importance
- `sampling`: rows for the final fit, methods, how many, what did not work
- `results`: views, curves, stand-ins, manifests, logging, messages
- `caches`: many targets, speed, the steps as functions for loops of your own

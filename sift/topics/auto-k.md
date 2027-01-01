# auto-k: how many features to keep

`k="auto"` sizes a filter path. It never changes the order of the path. Decide first which question you ask, because the answers differ:

- **How many columns carry signal that this data can detect?** An information criterion or a calibrated stop on the path. Milliseconds.
- **How many columns make the best prediction?** A held-out curve over `k`. Prefer this for production models with many weak signals.
- **Which discoveries can I defend at a false discovery rate q?** Not auto-k. See `knockoffs`.

```python
from dataclasses import replace

import numpy as np
import pandas as pd
from sift import AutoKConfig, CEFSPlusSelector, as_result, evaluate_feature_path, select_cefsplus, select_mrmr

rng = np.random.default_rng(0)
X = pd.DataFrame(rng.normal(size=(600, 20)), columns=[f"x{i}" for i in range(20)])
y = 2.0 * X["x0"] - 1.5 * X["x1"] + X["x2"] + 0.5 * rng.normal(size=600)
player, day = np.repeat(np.arange(60), 10), np.tile(np.arange(10), 60)

found = select_cefsplus(X, y, k="auto", return_result=True)
print(found.selected_features)
print(found.diagnostics_["auto_k"]["auto_routing"])  # which rule ran, and why
print(as_result(found).curve.head())                 # k, criterion, criterion_se, selected
```

## Start here

| Situation | Call |
| --- | --- |
| Regression, no wishes | `select_cefsplus(X, y, k="auto")`: EBIC, the measured default, or a calibrated stop when columns outnumber rows |
| Rows repeat per entity | the same with `groups=`; the criterion becomes robust to clusters |
| Prediction decides, many weak signals | `auto_k_config=AutoKConfig.predictive("kfold")`, or `"group_cv"` with `groups=`, `"time_holdout"` with `time=` |
| Must be able to say "nothing here" | `AutoKConfig.discovery(alpha=0.05)`, a chi-square stop |
| Weights or serial structure make formulas doubtful | `AutoKConfig(k_method="perm_gap", min_k=0)` with `groups=` or `time=` |
| mRMR, JMI, JMIM, or your own metric | `AutoKConfig.downstream("group_cv", "rmse", "best")`, or just `time=` or `groups=` |
| An honest estimate of the whole procedure | a selector class with `auto_k_mode="nested"` |

A bare `k="auto"` is routed: EBIC for binary CEFS+, and for CEFS+ EBIC, or `perm_gap` when weights are so uneven that the effective number of rows is below 80% of
the rows (strong time decay does that). When the columns outnumber the effective rows it is `perm_gap` too, or `chi2_stop` if the call has
`groups`, `include`, `exclude` or `candidates`. Passing `groups` or `time` does not switch to held-out scoring, and neither does a config:
**`AutoKConfig(max_k=60)` is the same router with a cap**, and only `k_method` picks another rule. A `strategy` or `metric` that the router
does not read raises a warning. Up to 2.4.0 a config without `k_method` meant `evaluate`: name it to keep that.

## Which rule works on which path

| `k_method` | classic mRMR, JMI, JMIM | Gaussian mRMR, JMI, JMIM | CEFS+ | binary CEFS+ |
| --- | --- | --- | --- | --- |
| `auto` | as `evaluate` | yes | yes | yes |
| `evaluate` | yes | yes | yes | yes |
| `elbow` | no | yes | yes | yes |
| `penalized_objective` | no | no | yes | yes |
| `k_posterior` | no | no | yes | yes |
| `chi2_stop` | no | no | yes | no |
| `forward_stop` | no | no | yes | no |
| `perm_gap` | no | no | yes | no |
| `gaussian_cv` | no | yes | yes | no |
| `xfit_objective` | no | yes | yes | no |
| `knockoff_path` | no | no | yes | no |
| `stability` | no | yes | yes | no |
| `changepoint` | no | no | yes | yes |
| `consensus` | no | no | yes | no |

Classic paths, nested mode and `select_k_auto` know no other rule than `evaluate`, so `auto` means it there. On Gaussian mRMR, JMI and
JMIM `auto` is `gaussian_cv`: a time holdout with `time=`, folds of whole entities with only `groups=`, shuffled rows with neither.
`strategy="kfold"` always shuffles rows, and `"group_cv"` without `groups` is refused. `auto_routing["strategy"]` says which one ran.

What else a call to CEFS+ may ask for, by rule:

| `k_method` | `include`, `exclude`, `candidates` | `feature_blocks`, `onehot` | 2-D `y` | `target_cv` with `groups` or `time` |
| --- | --- | --- | --- | --- |
| `evaluate` | yes | yes | yes | yes |
| `auto`, `elbow`, `penalized_objective` | yes | yes | yes | no |
| `chi2_stop`, `forward_stop`, `k_posterior`, `changepoint` | yes | no | no | no |
| `gaussian_cv`, `xfit_objective` | no | yes | no | no |
| `perm_gap`, `knockoff_path`, `stability`, `consensus` | no | no | no | no |

Unsupported pairs fail before anything is computed. A field that the chosen rule does not read raises a `UserWarning`. All 50 fields are
explained by `python -m sift --api AutoKConfig`.

## What was measured

Synthetic data, 30 seeds per design. Regret is against the best `k` in hindsight, over four designs with signal; "Noise" is the share of
pure-noise data sets where more than 3 columns were kept. Smaller is better:

| Rule | Mean regret | Noise | Verdict |
| --- | ---: | ---: | --- |
| `penalized_objective`, `"ebic"` | 0.0017 | 0 | **Default.** Free once the path exists |
| `chi2_stop` | 0.0016 | 0 | Calibrated stop |
| `forward_stop` | 0.0013 | 0 | Calibrated stop; mind `min_k` below |
| `perm_gap` | 0.0016 | 0 | Calibrated, honors structure; reruns the path 20 times |
| `gaussian_cv`, `"best"` | 0.0010 | 0 | Best risk; costs about 10 path builds |
| `gaussian_cv`, `"one_se"` | 0.0037 | 0 | Sparser; cuts too far when signals are many and weak |
| `k_posterior`, `consensus` | 0.0017, 0.0016 | 0 | A spread of plausible `k`; disagreement between rules |
| `stability`, `xfit_objective`, `knockoff_path` | 0.20, 0.04, 0.25 | 0, 0.13, 0.07 | **Failed as sizing rules.** Diagnostics only |
| `changepoint` | 0.0019 | 0 | Recalibrated in 2.3.0 and replayed, see below. Experimental |

**`changepoint` no longer finds structure in noise.** Up to 2.2.0 it failed here (regret 0.030, noise 1.0, a median of 74 noise columns),
because it judged the large first gains of a greedy path by its flat tail. Now a gain must also pass a bound for its rank. The row is a
replay of the same seeds, where EBIC had 0.0021; with `min_k=1` it kept that one column on all 30 noise sets. On 300 others with `min_k=0`
it kept 0.027 on average. It has no error guarantee and misses some weak signals, so EBIC stays the default.

**Many weak signals are the exception to EBIC.** With 90,000 grouped rows and 700 columns `gaussian_cv` with `"best"` and `group_cv` kept
213 columns (regret 0.005), EBIC 200 (0.019), in 6.7 s against 2 ms. Read EBIC there as a count of detectable columns, and size
by prediction. `AutoKConfig(k_method="auto", auto_dense_check=True)` warns when the two disagree by a factor of two.

**More columns than rows break EBIC.** A path that gets as long as the table has rows fits any target, noise included. On 390 pure-noise
tables of 25 to 100 rows and 80 to 500 columns, the mean number of columns kept:

| Rule | Noise kept, mean | Most | Three strong columns found at 25, 43, 60 and 100 rows |
| --- | ---: | ---: | --- |
| `perm_gap`, what the router takes | 0.20 | 3 | 45%, 98%, 100%, 100% |
| `chi2_stop` | 0.06 | 2 | 48%, 97%, 100%, 100% |
| `"ebic"`, the router up to 2.4.0 | 43.7 | 93 | 76%, 100%, 100%, 100%, with 18 to 81 false ones beside them |

With eight true columns or weak ones, fewer than 60 rows show only a part: 4% to 41% of eight, 16% to 82% of three weak ones. No rule here
finds more without the noise.

## Held-out sizing

```python
by_folds = replace(AutoKConfig.predictive("group_cv"), min_k=1)  # Gaussian risk, all k at once; the preset keeps min_k=5
print(select_cefsplus(X, y, k="auto", groups=player, auto_k_config=by_folds))

by_model = AutoKConfig(k_method="evaluate", strategy="time_holdout", val_frac=0.2, metric="rmse",
                       selection_rule="tolerance", score_rel_tol=0.01, min_k=1, max_k=15)
print(select_mrmr(X, y, k="auto", task="regression", time=day, auto_k_config=by_model))
```

- `evaluate` fits a simple model on each prefix; `gaussian_cv` computes the risk of all prefixes from correlations and rebuilds the path
  inside each fold, so it is both cheaper per `k` and less optimistic.
- Strategies: `time_holdout` needs `time` and cuts between timestamps, near the last `val_frac` of rows; `group_cv` needs `groups`;
  `kfold` works for `gaussian_cv` and `xfit_objective` only.
- Rules: `best`; `one_se`, which needs at least two folds; `plateau` and `tolerance`, which need `score_abs_tol` or `score_rel_tol` and
  take a smaller `k` that is practically as good.
- **`evaluate` on a fixed path is optimistic**: the path has seen the held-out rows. It compares values of `k`; it does not estimate
  the error of the pipeline. **On noise it keeps columns**: with 120 collinear noise columns and 1,000 rows, a median of 15 and up to 60
  (20 seeds, `max_k=60`), where the router keeps 0 or 1. A path from the training rows alone still kept 5 to 60, so do not size
  discoveries this way. Nested mode refits the path in every fold, for selector classes and `evaluate`:

```python
nested = AutoKConfig(k_method="evaluate", strategy="group_cv", auto_k_mode="nested", selection_rule="one_se", min_k=1, max_k=10)
selector = CEFSPlusSelector(k="auto", auto_k_config=nested).fit(X, y, groups=player)
print(selector.k_, selector.selected_features_)  # k_ exists only after a nested fit
```

- `n_splits` is the number of folds of `evaluate`, `xfit_folds` that of `gaussian_cv`.
- With several targets `evaluate` averages errors in raw units. Standardize them.

To score a path that you already have with your own model, metric or splitter:

```python
path = select_cefsplus(X, y, k=12)
scored = evaluate_feature_path(X, y, path, k_grid=[1, 2, 3, 6, 12], groups=player)
print(scored.best_k, scored.scores)  # lower is better
```

## Traps

- **An empty set is an answer.** EBIC, the calibrated stops and `perm_gap` return nothing on noise; the router then warns. For a floor
  use a rule that has one: `AutoKConfig(k_method="chi2_stop", min_k=1)`.
- **`min_k` is not always a floor.** `forward_stop` only refuses shorter prefixes, so the default 5 turns a three-column discovery into
  an empty one: use `min_k=0`. The router's EBIC, `consensus` and `knockoff_path`
  ignore it.
- `chi2_stop`, `penalized_objective`, `perm_gap` and `gaussian_cv` with the default `min_k=5` return at least five columns, even on noise.
- **Grouped rows are not independent.** Pass `groups` to EBIC and the stops, otherwise repeated rows count as evidence. This holds for a
  1-D target and single columns; `n_eff_mode="kish"` turns it off.
- **Short tables where EBIC still runs keep noise.** The router has no calibrated rule for blocks, `onehot` or a 2-D `y`, nor for binary
  CEFS+ with `loss="logloss"`: with more columns than rows give a fixed `k`. Below about 120 rows EBIC also fails when the columns are
  only nearly as many as the rows, from about 80%: name `AutoKConfig(k_method="perm_gap", min_k=0)`.
- `max_k=100` bounds the path and is what costs time. If the pick equals `max_k`, raise it.

```names
sift: AutoKConfig AutoKConfig.default AutoKConfig.predictive AutoKConfig.discovery AutoKConfig.downstream AutoKConfig.from_groups
sift: evaluate_feature_path FeaturePathEvaluationResult
sift.selection.auto_k_options: AutoKObjectiveOptions AutoKTestOptions AutoKPermutationOptions AutoKKnockoffOptions AutoKCVOptions
sift.selection.auto_k_options: AutoKStabilityOptions AutoKExperimentalOptions
```

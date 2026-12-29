# results: tables, curves, stand-ins, and a record of how a selection was made

Functions return plain names. `return_result=True` returns everything known about the selection, and `as_result` puts every kind of result
into one shape.

```python
import json

import numpy as np
import pandas as pd
from sift import KnockoffSelector, StabilitySelector, as_result, select_cefsplus, set_verbosity

rng, n = np.random.default_rng(0), 500
X = pd.DataFrame(rng.normal(size=(n, 10)), columns=[f"x{i}" for i in range(10)])
X["twin"] = X["x0"] + 0.1 * rng.normal(size=n)
y = 2 * X["x0"] - X["x1"] + 0.5 * X["x2"] + 0.5 * rng.normal(size=n)

result = select_cefsplus(X, y, k="auto", return_result=True, store_proxies=True)
view = as_result(result, input_features=X.columns)
print(view.features, view.indices, view.k)
print(view.table.head())     # every column: selected, path_rank, relevance
print(view.metadata["selector"], view.metadata["n_rows_used"], view.metadata["top_m"])
```

## What a view has

| Accessor | Content |
| --- | --- |
| `features`, `indices`, `k` | Names in the order of the selector, positions in `X`, how many |
| `table` | One row per column with what the selector knew: relevance, `W`, frequency, hits, importance; `reason_dropped` for unusable ones |
| `curve` | After automatic `k`: `k`, `criterion`, `criterion_se`, `selected`; empty otherwise |
| `metadata` | Settings and facts, such as the criterion and its direction |
| `diagnostics` | What only this selector has; `["auto_k"]["auto_routing"]` says which rule ran and why |
| `support_` | A mask over the columns of `X` |
| `to_dict()` | Everything as JSON; `plot()` draws the curve or the relevances (needs matplotlib) |

What `as_result` takes: results of the filters, `select_fdr`, `select_boruta(return_result=True)`, `evaluate_feature_path`,
`catboost_select`, `permutation_importance(return_result=True)`, and fitted `StabilitySelector`, `Stabilized` and `ModelSelector`.
`select_cached(return_result=True)` is a view already.

What it refuses: a bare list, and fitted filter or Boruta classes, which keep no result. Call the function instead, or use
`KnockoffSelector(...).result_` and `BorutaSelector(...).result_()`.

- Pass `input_features=X.columns`, otherwise names of dropped columns may be unknown. `metadata["table_complete"]` tells.
- `metadata["criterion_direction"]` differs in words by source (`lower_is_better`, `minimize`). Read it, do not assume it.
- For blocks and one-hot categories `view.k` counts columns of `X`, the metadata also blocks and dummies.
- `transform` works on views of fitted stability selectors only. For pipelines use the selector classes.
- An importance view has all columns selected (`selection_semantics` is `"ranking_only"`): there was no selection.

## Did the automatic k work?

```python
routing = view.diagnostics["auto_k"]["auto_routing"]
print(routing["chosen"], routing["reason"])
print(view.curve.loc[view.curve["selected"]])
gap = view.curve["criterion"].max() - view.curve["criterion"]
print(view.curve.loc[gap < 2, "k"].tolist())  # other counts that are about as good under EBIC
```

Look for three things: a pick at `max_k` (raise it), an empty set (noise, or a question too strict), and a flat curve, where the exact count
means little and the smaller one is as good.

## Who could stand in for a chosen column?

`store_proxies=True` keeps the rank correlations between chosen and other columns (at most 64 MiB, never `X`). It answers "why is my favorite
column missing?": usually because its twin came first.

```python
print(view.proxies("x0", r_min=0.8))          # unchosen columns close to x0
print(view.redundancy_report(r_min=0.8))      # all such pairs
print(view.proxy_clusters(r_min=0.8))         # families of a chosen column and its stand-ins
```

Swapping a column for a stand-in with a correlation of 0.95 or more hardly changes a model. So prefer the member that is cheaper, more often
present, or easier to explain, and check with `compare`. Available for CEFS+, Gaussian mRMR, JMI and JMIM, `select_cached`,
`select_cefsplus_binary(loss="brier")`, `StabilitySelector` and `Stabilized`. The last two also fill `cluster_frequency`: how often any member
of the family was chosen.

```python
votes = StabilitySelector(store_proxies=True, n_bootstrap=30).fit(X, y).result_view_
print(votes.proxy_clusters(r_min=0.8)[["feature", "selected", "cluster_frequency"]])
```

## Keep a record

```python
payload = json.dumps(view.to_dict())                          # schema_version "1"; missing numbers become null
manifest = result.reproducibility_(X=X, y=y, hash_data=True)  # versions, commit, settings, seeds, hashes
print(sorted(manifest), manifest["environment"]["sift"], manifest["input"]["data_hash"][:12])
```

- Store the manifest beside the list of columns. Every result, view and `CompareResult` has `reproducibility_()`. Data are hashed only if asked,
  and never stored.
- The same input, order of rows and seed give the same answer. `random_state` is 0 almost everywhere, 42 in `AutoKConfig`, `sample_rows` and
  `evaluate_feature_path`. Sampled things (rows above `subsample`, knockoffs, resampling) change with the order of rows.
- To compare two runs, also hold `subsample`, `top_m`, `max_k` and the folds fixed.

## Progress and logs

`verbose=True` logs to the logger `sift`. `set_verbosity("info")`, `"debug"` or `None` (silence) sets it for the whole process.
Long selections take `callback=f` with `f(step, total, info)`, called after each step; exceptions in it stop the run, which is a way to set
a time limit.

```python
set_verbosity(None)
steps = []
select_cefsplus(X, y, k=3, callback=lambda step, total, info: steps.append((step, total)))
print(steps)
```

## Common messages

| Message | Meaning |
| --- | --- |
| `groups and time are supported only with k='auto'` | A fixed `k` has no use for them (`panels`) |
| `k='auto' requires time, groups, or auto_k_config` | mRMR, JMI and JMIM must validate somewhere (`auto-k`) |
| `Non-numeric columns found` | Choose a `cat_encoding` (`data-types`) |
| `cache was built from` ... | Other rows or columns than the cache; build it again (`caches`) |
| `knockoff+ (offset=1) cannot select any tested unit` | Too few columns for this `q` (`knockoffs`) |
| `training fold 0 is empty` | Purging or group exclusion took all; fewer splits or another splitter (`panels`) |
| `Unknown SmartSamplerConfig field(s)` | Code for sift 1.x; the message names the new field |

```names
sift: as_result SelectionView SelectionView.proxies SelectionView.proxies_at SelectionView.redundancy_report
sift: SelectionView.proxy_clusters SelectionView.to_dict SelectionView.reproducibility_ FilterSelectionResult
sift: FilterSelectionResult.get_feature_ranking set_verbosity __version__
```

# knockoffs: which columns can be trusted at a false discovery rate q

`select_fdr` returns the columns that beat synthetic twins with the same correlations but no relation to `y`. It answers "which
discoveries hold up", not "which set predicts best": use `auto-k` or `compare` for the latter. `KnockoffSelector` is the scikit-learn form.

```python
import numpy as np
import pandas as pd
from sift import KnockoffSelector, build_cache, sample_knockoffs, select_fdr

rng, n = np.random.default_rng(0), 800
X = pd.DataFrame(rng.normal(size=(n, 40)), columns=[f"x{i}" for i in range(40)])
y = X.iloc[:, :12] @ np.linspace(1.8, 1.1, 12) + rng.normal(size=n)

result = select_fdr(X, y, q=0.1)
print(result.selected_features)          # may be empty, and that is an answer
print(result.W.head())                   # the statistic of every tested column; positive and large is good
print(result.selector_metadata["fdr_control"], result.selector_metadata["min_feasible_q"])
```

## Read the guarantee literally

`result.selector_metadata["fdr_control"]` says what the call may claim. With `feature_groups` or `feature_blocks` it is always `"none"`:

| Call | `fdr_control` |
| --- | --- |
| one draw with any `statistic`, weights included | `"approximate_plugin"` |
| `aggregation="evalues"` with `"relevance"` | `"approximate_plugin"` |
| `aggregation="evalues"` with `"ridge"` | `"approximate_plugin"` if `screen_pairs` covers every eligible column, else `"none"` |
| `n_draws > 1` with a vote (`eta`) | `"none"` |
| `aggregation="evalues"` with `"lsm"` or `"cefsplus"` | `"none"` |
| `feature_groups`, `feature_blocks`, any number of draws | `"none"`, for the groups as for their columns: quote no `q` |
| `KnockoffSelector` with a supervised encoding | `"none"`, with a warning |

`"approximate_plugin"` means: valid if the Gaussian copula fitted to this very `X` were the true law of the columns. Exact Model-X
control would need the true law, which SIFT does not claim. Weighted runs are importance-weighted approximations. The adaptive
statistics `"lsm"` and `"cefsplus"` have no proof of sign symmetry, whatever their label for one draw.

## An empty result

**Knockoff+ cannot select one or two columns at a small q.** With `offset=1` the first possible discovery needs `1/q` columns, rounded up,
above the threshold: ten at `q=0.1`, three at `q=0.34`. False ones count among them. So five true drivers can be returned at `q=0.1`, but only
with at least five false columns beside them, and that is rare however strong they are: 1 of 200 simulated tables.

```python
few = 2.0 * X["x0"] - 1.5 * X["x1"] + X["x2"] + 0.3 * rng.normal(size=n)
print(select_fdr(X, few, q=0.1).selected_features)   # []
print(select_fdr(X, few, q=0.34).selected_features)  # ['x0', 'x1', 'x2']
```

In order: look at `result.W`; count `selector_metadata["n_discoveries_offset_0"]`, what the milder `offset=0` rule (modified FDR) would
return; raise `q` **before** looking at names; or decide that another question is meant, such as `StabilitySelector` or
`AutoKConfig.discovery`. **Never rerun with other seeds until something is selected.** That voids `q`.

## Which statistic

800 rows, 40 columns, 12 true (20 when dense and weak), `q=0.1`, 30 seeds. Power, and realized false discovery proportion:

| Columns | `relevance` (default) | `ridge` | `lsm` | `cefsplus` |
| --- | --- | --- | --- | --- |
| independent | 0.99, 0.007 | 1.00, 0 | 1.00, 0 | 0.24, 0 |
| AR(1), 0.5 | 1.00, 0.010 | 0.88, 0 | 1.00, 0 | 0.03, 0.003 |
| blocks, 0.7 | 0.97, 0.061 | 0.42, 0 | 0.91, 0 | 0, 0 |
| dense, weak | 0.99, 0.022 | 1.00, 0.002 | 1.00, 0 | 0.90, 0 |

- `relevance` compares marginal information with that of the twin. It is the fastest and keeps its power under correlation.
- `ridge` compares joint coefficients. Fewest false discoveries, but it loses power as columns correlate.
- `lsm` (lasso path) did best here, but has no proof behind it. Good as a second opinion.
- `cefsplus` is conditional and exploratory, and found next to nothing among correlated columns. Its path doubles when it is full;
  `statistic_options={"path_depth": 16}` is a hard cap.

## Correlated columns

**One pair of near-duplicates can silence all columns under the default `s_method="equi"`**, because it gives every twin the same small
distance. How near depends on the rows: a correlation of 0.995 took nearly all power at 800 rows and none at 40,000.
In the data above, with `x1` nearly a copy of `x0`, `equi` found 0 columns, `"mvr"` and `"me"` found 10, dropping the copy 11,
and `feature_groups="auto"` all 12. A warning about "very little power" and a tiny `s_mean` in the metadata are the signs.

- Correlated tables: `s_method="mvr"` or `"me"`. Judge them by selections, not by `s_mean`.
- Near-duplicates: drop them, or test families. `feature_groups="auto"` clusters by correlation (`group_corr_threshold=0.7`); or pass
  one label per column. A chosen group returns all of its members.
- Families have no FDR claim (`group_fdr_control` is `"none"`). `"auto"` tests one column per cluster, so a cluster beside a true one can win:
  at `q=0.2` about 30% of its chosen clusters were false on AR(1) columns with correlation 0.9. Labels fixed beforehand stayed below `q`
  in simulations; that is no proof.
- `gamma` is how far the covariance was shrunk to make sampling possible. Large values have the same cause.

```python
family = [f"family{i // 2}" for i in range(40)]
grouped = select_fdr(X, y, q=0.2, feature_groups=family, s_method="mvr")
print(len(grouped.selected_features), grouped.selector_metadata["fdr_control"])
```

`feature_blocks` is the same argument with `{name: columns}`. Here `"auto"` means correlation clusters, not name prefixes as in filters.

## Less randomness

One draw depends on the seed. Two ways to average:

```python
voted = select_fdr(X, y, q=0.1, n_draws=11, eta=0.6)                     # in 60% of draws; stable, no FDR claim
merged = select_fdr(X, y, q=0.1, n_draws=11, aggregation="evalues")      # averaged e-values and e-BH; keeps the claim
print(voted.selection_frequency.head(), merged.selected_features)
```

Prefer `aggregation="evalues"` with `relevance` or `ridge` when the claim matters. With `ridge` and more than 2,000 eligible columns, raise
`screen_pairs` or set it to `None`: a screen that depends on the draw voids the claim. E-values need `n_draws > 1` and `offset=1`, and they
are conservative: they can return nothing where single draws return something. Reports of `n_draws=1` must name the seed. Row order
matters as well; keep it fixed.

## Restrict and condition

`include`, `exclude` and `candidates` work, but the claim depends on where the choice came from, so `include_provenance=` is required:
`"prespecified"`, `"sample_split"` (chosen on other rows), or `"data_derived"`, which gives up the claim. Included columns are
conditioned on, not tested.

```python
beside = select_fdr(X, y, q=0.2, include=["x0", "x1"], include_provenance="prespecified")
print(beside.selected_features[:2], beside.selector_metadata["fdr_control"])
```

## Inputs, scale and reuse

- `y` is numeric: continuous or 0/1. Integer classes with 3 to 20 values warn; run one target per class. Strings are refused.
- Rows are taken as independent; there is no `groups=` or `time=`. Repeated rows of an entity overstate the evidence. Aggregate to one row
  per entity, or ask for selection frequencies over whole entities instead (`stability`).
- `select_fdr` takes no strings. `KnockoffSelector` has `cat_encoding=`, but refuses `target_cv`, and other target encodings void the claim.
  `ordinal` and `frequency` ignore the target; the Gaussian model of such columns is rough.
- `screen_pairs=2000` caps the column pairs that `ridge`, `lsm` and `cefsplus` test on wide tables. The default `relevance` ignores it and
  tests every eligible column. `n_tested_per_draw` in the metadata says how many.
- `draw_method="direct"` of `select_fdr` is direct-moment sampling (direct_moment): it draws the correlations of the twins with `y` from
  one normal number per column, not one per row and column. The distribution is the same and long tables are faster, but a given seed
  can select other columns than with `"sample_space"`, the default.
- 2,000 rows by 100 columns take 12 ms, 20,000 by 100 take 0.13 s, 2,000 by 500 take 0.10 s. Five times the columns
  took eight times as long.
- For many targets build one cache. The seed then drives new draws, while rows and weights are fixed by the cache:

```python
cache = build_cache(X, compute_Rxx=True)
by_target = {name: select_fdr(cache=cache, y=target, q=0.34).selected_features for name, target in {"y": y, "few": few}.items()}
twins = sample_knockoffs(cache, s_method="mvr", random_state=1)  # the synthetic columns, for a statistic of your own
```

A statistic of your own must flip its sign when a column and its twin are swapped. Then `knockoff_threshold(W, q)` gives the cut.
In a pipeline:

```python
selector = KnockoffSelector(q=0.1, s_method="mvr").fit(X, y)
print(selector.selected_features_[:3], selector.result_.selector_metadata["gamma"])
```

An empty set makes `transform` return no columns, which most models refuse. `compare` (`models`) handles that case.

```names
sift: select_fdr KnockoffSelector KnockoffSelectionResult KnockoffSelectionResult.get_feature_ranking sample_knockoffs
sift.selection: knockoff_threshold
sift.estimators.knockoffs: fit_gaussian_knockoffs sample_gaussian_knockoffs
```

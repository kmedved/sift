# sampling: train on fewer rows without losing much

`sample_rows` picks rows, not columns, and returns their weights. **Select features on all rows if you can, then train the expensive final
model on a 20% sample.** On a panel (player by date) use `method="chronological"`; otherwise the uniform default.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sift import SmartSamplerConfig, StabilitySelector, panel_config, sample_rows, select_mrmr, smart_sample
from sift.sampling import chronological_sample, combine_anchors, event_window_anchors, first_per_group

rng = np.random.default_rng(0)
names = [f"x{i}" for i in range(6)]
df = pd.DataFrame(rng.normal(size=(3000, 6)), columns=names)
df["player"], df["day"] = np.repeat(np.arange(50), 60), np.tile(np.arange(60), 50)
df["season"] = df["day"] // 20
df["target"] = 2 * df["x0"] - 1.5 * df["x1"] + rng.normal(size=3000)
train = df[df["day"] < 50]  # split off validation first, sample only training rows

chosen = select_mrmr(train[names], train["target"], k=2, task="regression")
s = sample_rows(size=0.2, method="chronological", groups=train["player"], time=train["day"], strata=train["season"], random_state=0)
model = HistGradientBoostingRegressor(learning_rate=0.1, max_iter=20).fit(
    s.take(train[chosen]), s.take(train["target"]), sample_weight=s.weights)
```

`s.indices` are row positions, `s.take(table)` selects them, `s.weights` have mean one, `s.inclusion_prob` is each row's chance. The size is exact
(a fraction or a count). **Always pass the weights**, also when they are all 1, so that the code stays right if the method changes.

## Which method

| `method` | Draws | Needs | For |
| --- | --- | --- | --- |
| `"uniform"` (default) | Every row alike | `size` and any table | Tables without entities |
| `"chronological"` | Every row alike, spread over each entity's timeline, a fair share per stratum | `groups` or `time`, best also `strata` (season) | **Panels** |
| `"residual"` | Half evenly, half in proportion to the error of a quick pilot model; weights undo it | `X`, `y`; on panels also the timeline | Expensive, weight-aware models on 10% of the rows |

`size=0.2` is the point where the loss gets small. RMSE above that of a fit to all of about 770,000 player-season rows (boosting, 50
fixed columns, five stable targets):

| Rows | chronological | uniform |
| ---: | ---: | ---: |
| 10% | +0.99% | about +1.7% |
| 15% | +0.61% | about +1.2% |
| 20% | +0.39% | about +0.8% |
| 25% | +0.37% | about +0.7% |

Differences in RMSE on the same panel, 30 seeds, with 95% intervals (negative is better for the first):

| | 10% of rows | 20% of rows |
| --- | --- | --- |
| chronological - uniform | -0.55% [-0.73, -0.37] | -0.53% [-0.73, -0.34] |
| residual along timelines - chronological | -0.48% [-0.68, -0.30] | 0.00% [-0.15, +0.14] |
| residual without timelines - chronological | +0.01% [-0.16, +0.18] | +0.16% [+0.04, +0.28] |

So **residual sampling pays only at about 10% of the rows, only with `groups`, `time` and `strata`, and only for stable targets**. On targets
that are mostly noise it was 1.1% and 0.7% worse than chronological (unresolved), and a chronological sample of 20% beat a residual one of 10%.
The pilot takes 2.7 s where a chronological draw takes 0.4 s; the full fit took 47 s. With a linear model the pilot costs more than it saves.

```python
r = sample_rows(train[chosen], train["target"], size=0.1, method="residual",
                groups=train["player"], time=train["day"], strata=train["season"], random_state=0)
print(r.weights.min(), r.weights.max())  # hard rows were drawn more often and count less
```

## Selecting on a sample

Rarely worth it. On that panel CEFS+ chose 50 of 294 columns in 18 s from all rows and in 3.4 s from 20%, but the whole job became only 16 to
22% faster, because the fit dominates. The chosen sets overlapped by 0.52 to 0.85 (Jaccard). The test error changed by +0.8% (uniform)
and +0.1% (chronological) on one target and within noise on the other; the seed of the model alone moves it by 0.7 to 0.9%.

If selection itself is the bottleneck, use a chronological 20% with seasons as strata. Remember that filters thin to
`subsample=50_000` rows anyway, uniformly and with your weights, unless you pass `subsample=None`.

## As a table, and with forced rows

`smart_sample` does the same on a DataFrame and adds a `sample_weight` column. `panel_config` is the chronological preset.

```python
small = smart_sample(train, names, "target", panel_config("player", "day", size=0.2, strata_col="season"))
print(small.shape, small["sample_weight"].mean())

train = train.assign(traded=rng.random(len(train)) < 0.005)
keep = combine_anchors(first_per_group, event_window_anchors("traded", window=2))
config = SmartSamplerConfig(size=0.3, method="chronological", group_col="player", time_col="day", anchor_fn=keep)
print(len(smart_sample(train, names, "target", config)))
```

Forced rows (`anchor_fn=`, or `always_include=` as a boolean mask) are kept with certainty, count toward `size`, and get smaller weights. Others get
larger ones, so few forced rows are better. Anchors: `first_per_group`, `first_and_last_per_group`, `periodic_anchors("month")`,
`quantile_anchors("usage", 0.95)`, `event_window_anchors("traded", 3)`, or any function of `(df, group_col, time_col)` that returns a mask.

`chronological_sample(frame, n, group_col=, time_col=, stratum_col=)` returns positions only. For stability selection draw once in front of the
resampling, and name the features so that the keys stay out:

```python
picked = StabilitySelector(use_smart_sampler=True, sampler_config=panel_config("player", "day", size=0.3), n_bootstrap=20)
print(picked.fit(train[[*names, "player", "day"]], train["target"], feature_names=names).selected_feature_names_)
positions = chronological_sample(train, 500, group_col="player", time_col="day", stratum_col="season", random_state=0)
```

## Traps

- Split first, then sample. A sample drawn over all rows puts neighbours of validation rows into training.
- **Pin what a learner derives from the number of rows**: learning rate, leaf sizes, regularization. An "auto" learning rate moves with the
  sample and swamps the comparison.
- An entity with fewer rows than `1 / size` may get none. Force one with `first_per_group` if each must appear.
- On noisy targets a sample can beat the full fit by luck (2 to 5% here). Judge by test error, not by distance to the full fit.
- `uniform_mix=0.5`, the even half of residual sampling, is the only value that was measured. It bounds the weights.
- For totals rather than fits weight by `1 / s.inclusion_prob`; `s.weights` are rescaled to mean one.
- The default pilot needs numeric columns. Give `pilot=` an estimator or an array of predictions otherwise. The other methods take any columns.
- `groups`, `time` and `strata` are refused by `"uniform"`, which would ignore them.

**Tried without gain**: smoothing the residuals, better or ensembled pilots, leverage scores, weights for covariate shift, two rounds of
sampling, keeping the hardest rows outright. Do not propose these again without new evidence.

```names
sift: sample_rows RowSample RowSample.take smart_sample SmartSamplerConfig panel_config
sift.sampling: chronological_sample no_anchors first_per_group first_and_last_per_group periodic_anchors quantile_anchors
sift.sampling: event_window_anchors combine_anchors
```

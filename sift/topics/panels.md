# panels: repeated rows per player, team or customer, and rows with dates

Rows of one entity are not independent, and the future must not choose features for the past. SIFT takes `groups=` (who) and `time=`
(when), but **only where they change something**. Elsewhere they are refused.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sift import (AutoKConfig, CEFSPlusSelector, GroupPurgedTimeSeriesSplit, ModelSelector, PurgedTimeSeriesSplit, StabilitySelector,
                  compare, permutation_importance, select_cefsplus)

rng, players, games = np.random.default_rng(2), 30, 20
player, day = np.repeat(np.arange(players), games), np.tile(np.arange(games), players)
X = pd.DataFrame(rng.normal(size=(600, 8)), columns=[f"x{i}" for i in range(8)])
X["height"], X["college"] = rng.normal(size=(2, players))[:, player]  # constant per player, and pure noise here
talent = rng.normal(size=players)[player]                             # not in the table
y = 2 * talent + 0.8 * X["x1"] - 0.6 * X["x2"] + rng.normal(size=600)
```

## Which question, which tool

| You want | Use |
| --- | --- |
| How many columns, with repeated rows | `k="auto", groups=`: the criterion counts players, not rows |
| How many columns predict **new players** | `AutoKConfig.predictive("group_cv")` with `groups=` |
| How many columns predict **later dates** | `AutoKConfig.predictive("time_holdout")` with `time=` |
| What moves with an entity's own ups and downs | `within="groups"`; also net of the calendar: `within="two_way"` |
| How reproducible is a set if other players were drawn | `StabilitySelector(resample="groups")`, `Stabilized(..., resample="groups")` |
| Compare whole recipes without leaks | `compare(..., cv=PurgedTimeSeriesSplit(...), time=)`, or `GroupKFold` with `groups=` |
| Importance of a fitted model on ordered rows | `permutation_importance(..., groups=, time=)` |
| A training sample that keeps the timelines | `sample_rows(method="chronological")` (`sampling`) |

A fixed-`k` filter refuses `groups` and `time`, which would not change the ranking, unless `within=` needs them.

## Traits of an entity look better than they are

A column that is constant per player has as many values as there are players, but as many rows as the table. Whatever it shares with
unobserved talent by accident then looks certain.

```python
print(select_cefsplus(X, y, k="auto"))                 # x1, x2 and a noise trait
print(select_cefsplus(X, y, k="auto", groups=player))  # x1, x2
```

- **Always pass `groups=` to `k="auto"` on panels.** In four toy panels like this one EBIC took one or two noise traits without it, none
  with it. `k_method="perm_gap"` took them too: it shuffles within players, which leaves traits as they are.
- The ranking itself still counts rows. With a fixed `k` a noise trait can precede a weak true column.
- Row resampling has the same blind spot, since every player is in every draw. Noise traits reached a frequency of 1.0 by rows and 0.4 to
  0.8 by players: resample groups *and* raise the threshold.

```python
stable = StabilitySelector(resample="groups", threshold=0.8, n_bootstrap=60).fit(X, y, groups=player)
print(stable.selected_feature_names_)  # ['x1']: the price is a weak true column, x2
```

## Within an entity

`within="groups"` subtracts each player's weighted mean from `X` and `y` before ranking, so traits drop out and only a player's own
variation counts. `"two_way"` also takes out dates. CEFS+ and regression with mRMR, JMI and JMIM have it.

**The result is raw columns, ranked on demeaned ones.** Demean them for the model as well and give it the player's level separately; a slope
on the raw column can have the wrong sign. The means are over all rows passed, later games included (hindsight), so a pregame model needs
means from earlier rows only.

```python
view = select_cefsplus(X, y, k=2, groups=player, within="groups", return_result=True)
print(view.ranking_[["feature", "within_relevance", "between_relevance"]].head(4))
```

`between_relevance` compares player means. It has only as many points as players and is on another scale than `within_relevance`; use it
as a hint about traits, never as a ranking.

Automatic `k` has to fit the means on training rows, so only some rules can score it:

| | `evaluate` | `gaussian_cv`, `xfit_objective` |
| --- | --- | --- |
| `within="groups"`, `time_holdout` | yes | yes |
| `within="groups"`, `kfold` | no | yes |
| `within="two_way"`, `kfold` | no | yes |
| `within="two_way"`, `time_holdout` | no | no |
| `within="groups"`, `group_cv` | no | no |

```python
by_folds = AutoKConfig(k_method="gaussian_cv", strategy="kfold", min_k=1)
print(select_cefsplus(X, y, k="auto", groups=player, within="groups", auto_k_config=by_folds))
```

The router, EBIC and the stops are refused with `within`. Players or dates unseen in training get no effect of their own, with a warning.
Entities with one row have no variation to offer: drop them. `include`, `exclude` and `candidates` go only with `evaluate` here.

## Splits for dated rows

`PurgedTimeSeriesSplit` cuts between dates, never through one. If a label looks ahead (points over the next 5 games), give each row
`event_end`; training rows whose label window touches validation are dropped. `embargo` leaves an extra gap before validation, in the unit
of `time`.

```python
cv = PurgedTimeSeriesSplit(n_splits=3, embargo=1)
for train, valid in cv.split(X, time=day, event_end=day + 2):
    assert day[train].max() + 2 < day[valid].min()

table = compare({"cefs3": lambda: CEFSPlusSelector(k=3), "cefs6": lambda: CEFSPlusSelector(k=6)}, X, y,
                estimator=Ridge(), cv=cv, time=day, event_end=day + 2)
print(table.summary[["selector", "score_mean", "mean_k"]])
```

- **`GroupPurgedTimeSeriesSplit` wants later dates and new entities at once.** On a panel where players persist, every training row belongs
  to a player who is also in validation, so the fold is empty and it raises. Use it for entities with short lives (loans, sessions).
- `ModelSelector` picks that splitter by itself if it gets both `groups` and `time`. Pass `cv=PurgedTimeSeriesSplit(...)` and only `time`.
- `mode="purged_kfold"` trains on both sides of the block. It uses more data and is not a backtest.
- Dates can be numbers, datetimes or periods. A datetime `time` needs a timedelta as `embargo`. Strings are refused.
- "Training fold 0 is empty" means that label window and embargo eat the first block: fewer splits, or a smaller embargo.

```python
search = ModelSelector(Ridge(), n_features_to_select=[1, 2, 3], cv=PurgedTimeSeriesSplit(3))
print(search.fit(X, y, time=day, event_end=day + 2).selected_features_)
```

## Importance on ordered rows

`permute_method="auto"` rotates each player's series when `time` is given and shuffles within players when only `groups` is given. Both keep
the structure that a global shuffle would destroy. **Both also leave traits unchanged, so a trait always scores zero**; judge
those with `permute_method="global"` on held-out players.

```python
fitted = Ridge().fit(X[day < 15], y[day < 15])
late = day >= 15
inside = permutation_importance(fitted, X[late], y[late], groups=player[late], time=day[late])
across = permutation_importance(fitted, X[late], y[late], permute_method="global")
print(inside.set_index("feature")["importance_mean"]["height"], across.set_index("feature")["importance_mean"]["height"])
```

## Shapes and names

- With a DataFrame, `groups="player"` or `time="date"` name columns, which are then taken out of the features.
- `time` may tie, must not be missing, and only its order matters outside purging.
- Season effects: put the season into the columns, or use `within="two_way"`.
- `StabilitySelector` with `groups` *and* `time` draws blocks of each player's games (`block_size`, `block_method`), which keeps serial
  dependence but again every player. Block draws and group draws answer different questions; run both if in doubt.

```names
sift: PurgedTimeSeriesSplit PurgedTimeSeriesSplit.split GroupPurgedTimeSeriesSplit
```

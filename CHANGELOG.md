# Changelog

What changes in behavior between versions. Older history: `git show pre-agent-docs:docs/release-notes.md`

## Unreleased

The documentation is now for agents and inside the package. Selections, defaults and signatures of what 2.4.0 has are unchanged but for
one default and two fixes:

**Changed default.** `AutoKConfig()` has `k_method="auto"` instead of `"evaluate"`, so `AutoKConfig(max_k=60)` caps the router of CEFS+ and
no longer replaces it by a time holdout that keeps noise. On 20 tables of 1,000 rows and 120 collinear noise columns it kept a median of
15 columns and up to 60, now 0 and at most 1; with eight true factors it finds all eight in 11 columns instead of 30.

- It changes `k="auto"` with a config that names no `k_method`, in `select_cefsplus`, `select_cefsplus_binary`, Gaussian mRMR, JMI and
  JMIM, and their classes; CEFS+ then needs no `groups` or `time`. **`k_method="evaluate"` restores the old result.** `strategy`, `metric`
  and other held-out settings no longer choose held-out scoring; where the router does not read them, a `UserWarning` says so. With
  `within=`, or `target_cv` with `groups` or `time`, such a config is now refused, as `k="auto"` without one is on CEFS+.
- Classic mRMR, JMI and JMIM, `auto_k_mode="nested"` and `select_k_auto` have no router. There `"auto"` means `"evaluate"`, so their
  results stay, and an explicit `k_method="auto"` works instead of raising.

**Fix that can change results.** Automatic counts that score held-out rows no longer ignore `groups` when `time` is missing. With only
`groups`, `AutoKConfig(k_method="auto")` on Gaussian mRMR, JMI and JMIM shuffled the rows, so most entities stood on both sides of each
split; now it holds out whole entities. On 400 rows of 40 entities and 40 columns of noise it keeps 5 to 8 columns instead of 18 or 19
(`min_k` is 5).

- The same holds for `auto_dense_check` and for `gaussian_cv` and `xfit_objective` inside `consensus`, on CEFS+.
- `strategy="group_cv"` without `groups` raises a `ValueError` there instead of shuffling rows. An inferred `group_cv` needs two groups and
  labels without missing values, as a named one does. `strategy="kfold"` restores the old folds.
- `auto_routing["strategy"]` and `selector_metadata["auto_k_strategy"]` name the splits that the router used.

**Fixed: `k="auto"` of CEFS+ kept noise when columns outnumber rows.** The router took EBIC there, which a path nearly as long as the table
has rows always beats: on 390 noise tables of 25 to 100 rows and 80 to 500 columns it kept 44 columns on average, now 0.2. It takes
`perm_gap`, or `chi2_stop` with `groups`, `include`, `exclude` or `candidates`. The order of the columns and tables with fewer columns than
effective rows are unchanged.

- It holds for `select_cefsplus`, `CEFSPlusSelector` and binary CEFS+ with `loss="brier"`. True columns that EBIC took in along with the
  noise can now be missing on tables under 60 rows. `AutoKConfig(k_method="penalized_objective", objective_penalty="ebic", min_k=0)`
  restores the old result. `perm_gap` reruns the path 20 times: about 0.05 s at 100 rows and 500 columns.
- Blocks, `onehot`, a 2-D `y` and binary log loss stay on EBIC, because no calibrated stop takes them.

- **New: `select_bayes`** finds the columns that a target depends on, with one Bayesian search over lines, curves, pairs and differences of
  close columns. It chooses the count itself and takes `groups`, `time` and weights, and learns from the data how much the weights say about
  the noise. In two blind tests on 18 and 14 public tables it ranked the true columns higher than elastic net, CEFS+ and LightGBM gain,
  with 12% and 9% false picks. It is not meant to predict better than CEFS+. Limits and numbers: `python -m sift stability`.
  After those tests, we changed the yes/no search to reduce false picks on rare labels. It corrects larger working scores with
  one-dimensional Bernoulli likelihood gains at fixed offsets. The joint fit remains approximate. Swapping labels preserves the
  result, and the search keeps the residual error separate from its noise floor. With both `groups` and `time`, binary panels
  now get an approximate adjustment for persistence within entities. A time key alone gives no binary lag adjustment.
  The search for measured targets is unchanged. In a blind test of this change, false picks on 90 tables with rare labels and no signal
  fell from 1,488 to 7. Small wide tables with labels near balance now bring in more noise columns than before.

- **`python -m sift`** prints the version with its commit and a map of what is here: how existing pieces compose, which one does which task,
  what every selector can take, and the traps. `python -m sift TOPIC` prints one of ten cards with the signatures of the installed build,
  `--api NAME` a name with its docstring, `--search TEXT` whatever has these words. It needs no checkout and answers in under 0.2 s.
- The manual, the guides, the generated reference, the MkDocs site with the `docs` extra, the old specifications and `refactor/` are gone.
  What they knew is in `sift/DISCOVER.md`, `sift/topics/` and docstrings. The old pages: `git show pre-agent-docs:DOCS.MD`.
- `import sift` loads names on first use: about 0.02 s, and NumPy, Numba and scikit-learn only when needed. `dir(sift)` lists every public
  name.
- `AGENTS.md` has the rules for changing the package and replaces `CONTRIBUTING.md`.
- `.ignore` keeps `benchmarks/results/` out of searches with ripgrep. The records stay in the repository.

## 2.4.0 (2026-12-28)

**Changed default.** Classic `select_mrmr` lets up to 2,000 candidate columns compete when `top_m` is unset, instead of the
`max(5 * k, 250)` most relevant, so selections can change on wider tables. The same holds for `MRMRSelector`, CatBoost's `"mrmr"`
prefilter and its `"cefsplus"` prefilter for classification. `top_m=max(5 * k, 250)`, with `max_k` for an
automatic count, restores the old screen. (#184)

**Fixes that can change results**

- Weighted `select_cefsplus_binary(k="auto")` with `penalized_objective`, `k_posterior` or `changepoint` no longer admits noise: gains are
  scaled for uneven weights. Unweighted results are unchanged. (#173)
- Rows with zero weight no longer reach Boruta's imputation, shadows and held-out splits (#180), the smoothing and label order of
  `loo_logit`, `target_cv` with `class_weight="balanced"` (#182), or the weight scale of binary CEFS+ (#183).
- `group_cv` splits accept object labels that mix integers and strings; missing labels raise (#181). Permutation importance, Boruta and the
  permutation null accept labels that mix `None` with others, and all missing labels form one group (#177).
- `compare()` passes `groups`, `time` and `sample_weight` to the pipeline steps that accept them (#172), and takes pipelines whose earlier
  step returns an ndarray (#176).
- CatBoost selectors accept integer `cat_features` and `text_features` (#174).
- `StabilitySelector` reports mark only the features kept under `max_features`, and it accepts `pd.NA` (#179).

**Compatibility and speed.** scikit-learn 1.10 works (#178). JMI and JMIM with the binned estimator are 2.0 to 3.4 times faster (#175),
permutation importance of `Ridge` and `LinearRegression` with a named regression scorer 1.5 to 2.4 times (#177).

# Agent notes, for changing this package

**To use SIFT, stop here and run `python -m sift`.** This page is for whoever edits the repository: the rules, the contracts, how to test,
and where things are. It does not ship in the wheel.

| Question | Read |
| --- | --- |
| What can it do? Which selector, which rule for the count? Does this exist already? | `python -m sift`, then a topic: [sift/DISCOVER.md](sift/DISCOVER.md) |
| What does this argument, field or name mean? | `python -m sift --api NAME`: the docstring in the code |
| What was measured, and how do I measure again? | [benchmarks/README.md](benchmarks/README.md); `rg --no-ignore TEXT benchmarks/results` |
| What changed, and when? | [CHANGELOG.md](CHANGELOG.md); older pages and specifications are in git at the tag `pre-agent-docs` |

## Rules

- **The workflows in `.github/workflows` are the owner's.** Never change them, and never start, rerun, watch or propose a run. No check on
  GitHub decides whether work is finished; run the same commands here.
- **Recorded results stay.** Never overwrite, shorten or delete files in `benchmarks/results/`; add new ones with their date and provenance.
- **Few settings, good defaults.** Prefer a rule that decides by itself to a new option. Public behavior stays compatible unless the change
  is meant to break it, and then the changelog says so.
- Selections are deterministic under a fixed `random_state`. Scores, orders and seeded results of existing calls do not move silently.
- Optional dependencies stay optional: `import sift` and every public name load without CatBoost, `category_encoders` and SHAP.
- Say exactly what knockoffs promise. `select_fdr` reports approximate plug-in validity unless the true distribution of the features is
  known; `fdr_control` in the metadata is the authority, and majority votes promise nothing.
- Invalid input raises a `ValueError` that says what to do instead, before anything expensive is computed.
- Column names and order of result tables are public. So are the 68 names in `sift.__all__` and the 50 stored fields of `AutoKConfig`.
- Releases are GitHub Releases with the checked wheel and sdist. **Never publish to PyPI.** The tag is `v` plus `sift.__version__`.

## Contracts

- **Filters go through one dispatcher.** `filter_api.py` makes the request, picks a `FilterSpec` and formats the answer; `filter_payloads.py`
  does the work of each selector; `filter_auto_k.py` and its siblings size the path. A rule that a selector cannot take has no handler in
  its spec, and is refused before caches, encodings or paths are built. Do not branch on `spec.name` elsewhere.
- `auto_k*.py` knows score curves and objectives, not selectors. `auto_k_config.py::_warn_unused_method_fields` decides which field each rule reads.
- `select_fdr` stands beside the dispatcher: it is asked for `q`, not for a count, always returns a `KnockoffSelectionResult`, and uses the
  knockoff+ threshold. It shares the rank-Gaussian `FeatureCache` with CEFS+.
- `ModelSelector` and the CatBoost preset share `selection/orchestration.py`.
- `estimators/spike_slab.py` passed a blind test as it is (`benchmarks/README.md`). A change that moves its answers needs a new test, on
  tables and planted effects that nobody has tuned it on.
- Selector classes clone, validate names and order of the columns in `transform`, and lose their fitted state when a refit fails.
- **`sift/__init__.py` is lazy.** A public name stands in `__all__`, in `_HOME` and under `TYPE_CHECKING`, and nothing heavy loads before it
  is used. `python -m sift` answers in under 0.2 s and reads its texts with `importlib.resources`, never from the checkout.

## The map and the cards

- `sift/DISCOVER.md` and `sift/topics/*.md` ship in the wheel. **Change them with the code**: a new public name goes into the `names` block of a
  card, a new capability or refusal into the tables.
- **Each fact stands in one place**: composition, choice, measurements and traps on a card, the meaning of an argument in its numpydoc
  docstring, how to change the code here. No signature is copied by hand.
- **If something works only by composing, or is refused, say so on the map.** Agents have specified engines that already existed.
- The map stays under 3,000 tokens, a card under 5,000, the README under 600. Python blocks of one text share a namespace and run in the
  tests without warnings; `# requires: catboost` in the first line skips a block where CatBoost is missing. README links are absolute,
  because it is also the description of the distribution.
- `tests/test_agent_discovery.py` checks all of this: names, examples, every cell of the ability tables by a small fit, sizes, speed and the
  built wheel. If it fails after your change, the text is wrong or the change is.

## Working here

```bash
python -m pip install -e ".[test]"        # Python 3.11 to 3.15; ".[all,test]" adds CatBoost and category_encoders
python -m pytest tests/test_filter_rankings.py -q   # the files of your area while you work
python -m pytest -q -m "not slow"         # before you finish; "slow" are the Monte Carlo checks of knockoffs
python -m ruff check sift tests scripts
git diff --check
```

- Tests marked `catboost` or `categorical` skip where the package is missing.
- **Warnings are errors.** Assert one that a test means to cause with `pytest.warns`; if a call gives several, record all and look for yours. One
  that a test causes by the way gets a local `filterwarnings` with a comment. A warning that a field of `AutoKConfig` is not used means that
  the test is wrong: drop the field. The one exemption for the whole suite is loky's notice about `fork`, which cannot be avoided here.
- A new option needs tests of its validation, of a small deterministic fit on a DataFrame and on an ndarray, and with weights if it takes them.
- Results in float32 from LAPACK differ in the last digit between builds: compare those with a tolerance, and repeated runs in one process
  exactly.
- The floors are tested together on Python 3.11: NumPy 1.24, pandas 2.0, scikit-learn 1.3, SciPy 1.10, Numba 0.59, joblib 1.3,
  threadpoolctl 3.1. Install these with `==X.Y.*` and SIFT with `--no-deps`.
- scikit-learn 1.9 and later refuse duplicate column labels in their own estimators; SIFT keeps them apart by position.
- Lines of up to 120 characters in `sift/selection/filter_*.py`; type hints on public functions; comments only for what the code cannot say.

After a change that can cost time, compare before and after with `python benchmarks/run_benchmarks.py --quick --output /tmp/sift.json` or the
`bench_*.py` of the area. `benchmarks/summarize_auto_k_gates.py --verify-against` compares numbers within `1e-9`, not bytes, and needs the
full git history for its provenance files.

Before a release: the whole suite with `python -m pytest -q`, the version in `sift/__init__.py`, the changelog, `python -m build`,
`python -m twine check dist/*`, and from another directory in a new environment with the wheel `python scripts/verify_wheel_install.py`.

## Where things are

| Area | Files in `sift/` |
| --- | --- |
| What agents read | `DISCOVER.md` (the map), `topics/` (the cards), `__main__.py` (the command that prints them) |
| Public functions and classes | `__init__.py` (lazy), `api.py` (functions), `selectors.py` (scikit-learn classes), `experimental.py` |
| Input: names, encodings, weights, missing values | `_preprocess.py`, `_impute.py`, `_unsupervised_cat.py`, `_metadata.py`, `_selector_compat.py` |
| Filters | `selection/filter_api.py`, `filter_payloads.py`, `loops.py` (greedy paths), `blocks.py`, `conditioning.py`, `proxies.py` |
| CEFS+ | `selection/cefsplus.py`, `cefsplus_multi.py` (several targets), `cefsplus_binary.py`, `objective.py` |
| Automatic counts | `selection/auto_k.py`, `auto_k_config.py`, `auto_k_*.py` (one per family of rules), `filter_auto_k*.py` (for filters), `panel.py` (candidates) |
| Knockoffs | `selection/knockoff_filter.py`, `estimators/knockoffs.py` (samplers) |
| Scores and caches | `estimators/relevance.py`, `joint_mi.py`, `copula.py` (`FeatureCache`), `classic_cache.py` |
| Results | `selection/result.py`, `view*.py`, `path_eval.py`, `reproducibility.py` |
| Model-backed search, comparison, splits | `selection/model_selector.py`, `orchestration.py`, `compare.py`, `purged_cv.py`, `catboost*.py`, `scoring.py` |
| Bayesian search | `selection/bayes.py` (`select_bayes`), `estimators/spike_slab.py` (its engine) |
| Resampling and importance | `stability.py`, `selection/stabilized.py`, `boruta.py`, `importance.py`, `_permute.py` |
| Samples of rows | `sampling/smart.py`, `chronological.py`, `anchors.py`, `stability.py` (bootstrap splits) |

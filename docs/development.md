# Development

This guide covers local setup, validation, and release-oriented checks for SIFT.

## Setup

Use Python 3.11 through 3.15. Routine CI checks Python 3.12. Run the full
five-version matrix on demand from the Actions tab before a release.

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

Optional dependencies:

```bash
python -m pip install -e ".[categorical]"
python -m pip install -e ".[catboost]"
python -m pip install -e ".[docs]"
python -m pip install -e ".[all]"
```

## Validation

Pull requests and main pushes check public imports, README examples and
selected numerical contracts. They also run lint and install a clean wheel.
Use **Run workflow** on the
**Tests** workflow for the full Python matrix, dependency-floor, optional
CatBoost, latest-dependency, documentation-build, and benchmark checks before
releases or for numerical changes.

Run the full test suite:

```bash
python -m pytest -q
```

Run focused slices while working on specific areas:

```bash
python -m pytest tests/test_public_api.py -q
python -m pytest tests/test_cefsplus_multitarget.py tests/test_cefsplus_binary.py -q
python -m pytest tests/test_gaussian_knockoffs.py tests/test_knockoff_discovery.py -q
python -m pytest tests/test_target_encoding.py tests/test_subset_evaluation.py -q
python -m pytest tests/test_filter_rankings.py tests/test_feature_caches.py -q
python -m pytest tests/test_stability_selection.py tests/test_stabilized.py -q
python -m pytest tests/test_sklearn_selectors.py tests/test_boruta.py -q
python -m pytest tests/test_permutation_importance.py -q
```

Check formatting-sensitive diffs:

```bash
python -m ruff check sift tests scripts
git diff --check
```

### Test markers

`pyproject.toml` sets `testpaths = ["tests"]`, so a bare `python -m pytest`
collects the suite from anywhere in the repository. Three markers are registered:

| marker | meaning |
| --- | --- |
| `slow` | Monte Carlo knockoff discovery checks and the large Gaussian knockoff covariance draw. |
| `catboost` | Needs the optional `catboost` dependency. |
| `categorical` | Needs the optional `category_encoders` dependency. |

The dependency markers select cases for an installed backend. Individual
tests skip when the backend is unavailable. To run a marked subset:

```bash
python -m pytest -m "not slow" -q
python -m pytest -m slow -q
python -m pytest -m "catboost or categorical" -q
```

### Warning policy

`filterwarnings` starts from `error`: any warning that escapes a test fails the
run. The allowlist is deliberately tiny and every entry names an exact message
prefix *and* a category — never a bare category. Adding an entry requires a
comment saying why the project cannot fix the warning at its source.

The current allowlist has one entry: loky's `DeprecationWarning` about calling
`fork()` from a multi-threaded process. It is emitted by
`joblib/externals/loky/backend/fork_exec.py` whenever the process backend starts
workers after a thread pool exists, it depends on how many threads happen to be
running at fork time (so it appears and disappears between runs on the same
machine), and nothing in this project can prevent it.

Everything else is handled at the site instead of suite-wide:

- A warning a test *intends* to trigger is asserted with `pytest.warns`. Where a
  call emits several legitimate warnings, record them all and assert the one you
  mean — `with pytest.warns(UserWarning) as record:` followed by
  `assert any("..." in str(w.message) for w in record)`. pytest 7 silently
  discarded non-matching warnings inside `pytest.warns`; pytest 8+ re-emits them,
  where `error` turns them into failures, so the plain `match=` form is fragile
  for calls with more than one advisory.
- A warning a single test incidentally triggers gets a local
  `@pytest.mark.filterwarnings("ignore:...")` with a comment, so the exemption
  stays visible next to the test that needs it.
- A warning that says an option is inert (`AutoKConfig.<field> is set but
  k_method=... does not use it`) means the fixture is wrong: drop the inert
  field. `sift/selection/auto_k.py::_warn_unused_method_fields` is the authority
  on which field each method consumes.

For selector-layer refactors, keep the dispatcher contract honest with:

```bash
rg "direct_result|select_binary_api|build_binary_result|spec\\.name|match spec|is_binary|if ctx\\.estimator|Optional\\[Callable\\]" sift tests
awk 'length($0)>120 {print FILENAME ":" FNR ":" length($0)}' \
  sift/selection/filter_api.py \
  sift/selection/filter_payloads.py \
  sift/selection/filter_auto_k.py
```

The first command should only return unrelated hits; the second should print
nothing.

## Documentation Checks

`README.md` is the package long description. Its links should be absolute so they
work outside the checkout. The public API tests import the supported names and
execute each fenced Python example in the README in a fresh namespace.

```bash
python -m pytest tests/test_public_api.py -q
```

When adding or renaming public exports, update both `sift/__init__.py` and
`DOCS.MD`. If the export is a first-screen workflow such as `select_fdr`, also
update `README.md`, [docs/user-guide.md](user-guide.md),
[docs/results.md](results.md), and the release notes.

### Docstring standard

The generated API reference takes its text from the public
[numpydoc docstrings](https://numpydoc.readthedocs.io/en/latest/format.html).
Document accepted values, defaults, result types and the errors each entry
point can raise. For estimators, include constructor parameters and fitted
attributes. Keep examples small enough for readers to run and identify any
optional dependencies they need.

### Checking examples and generated pages

Run changed examples in `DOCS.MD`, the guides and the docstrings while reviewing
them. The README examples run automatically in `tests/test_public_api.py`.
Check generated reference pages, the input-support table and the rendered
documentation with:

```bash
python scripts/generate_api_reference.py --check
python scripts/generate_data_type_matrix.py --check
mkdocs build --strict
```

### Stale references

When moving private selector internals, also check docs and tests for stale
module names:

```bash
rg "mrmr_api|jmi_api|cefsplus_api|cefsplus_binary_api|filter_api_common|api_helpers|stability_api|catboost_api" \
  README.md DOCS.MD docs tests sift
```

## Benchmarks

Benchmark scripts live under `benchmarks/` and emit promotion-oriented JSON.

```bash
python benchmarks/run_benchmarks.py --quick --output /tmp/sift-benchmarks.json
```

Use the individual benchmark scripts when working on a hot path:

```bash
python benchmarks/bench_mrmr.py --quick --output /tmp/bench-mrmr.json
python benchmarks/bench_jmi.py --quick --output /tmp/bench-jmi.json
python benchmarks/bench_permutation.py --quick --output /tmp/bench-permutation.json
python benchmarks/bench_cefsplus.py --quick --output /tmp/bench-cefsplus.json
python benchmarks/bench_knockoffs.py --quick --output /tmp/bench-knockoffs.json
python benchmarks/bench_knockoff_statistic_bakeoff.py --smoke \
  --output /tmp/knockoff-statistic-bakeoff-smoke.csv
python benchmarks/bench_stability.py --quick --output /tmp/bench-stability.json
```

## CI and Releases

Pull requests and pushes to main run the Python 3.12 smoke checks and a
clean-wheel installation smoke test. A manual run of the **Tests** workflow adds
the full suite on Python 3.11 through 3.15, a `min-pins` job on the declared
dependency floors, optional CatBoost coverage, a latest-dependency canary, and a
quick benchmark gate. Nothing runs on a schedule. Every job sets
`timeout-minutes` and uses `cache: pip`, and the workflow declares a
`concurrency` group that cancels superseded pull-request runs while letting
branch and manual runs finish so their artifacts stay complete. Published GitHub releases build and metadata-check source and wheel
distributions, clean-install the exact wheel, and attach those distributions to
the GitHub Release. This project does not publish those artifacts to PyPI.

### The `min-pins` job

`min-pins` installs every direct runtime requirement at its advertised floor and
then installs the package with `--no-deps` so pip cannot quietly upgrade them:

```bash
python -m venv /tmp/sift-min-pins
/tmp/sift-min-pins/bin/python -m pip install \
  "numpy==1.24.*" "pandas==2.0.*" "scikit-learn==1.3.*" "scipy==1.10.*" \
  "numba==0.59.*" "joblib==1.3.*" "threadpoolctl==3.1.*" pytest
/tmp/sift-min-pins/bin/python -m pip install -e . --no-deps
/tmp/sift-min-pins/bin/python -m pytest -q
```

The floors are mutually consistent and resolve to numpy 1.24.4, pandas 2.0.3,
scikit-learn 1.3.2, scipy 1.10.1, numba 0.59.1, joblib 1.3.2 and
threadpoolctl 3.1.0. numba 0.59 constrains numpy to `<1.27`, which is what makes
1.24 the binding floor rather than an arbitrary one. CI runs this on Python 3.11.

Two behaviours differ at the floor and are worth knowing before you debug a
failure there: older LAPACK returns a slightly smaller minimum eigenvalue, so the
Gaussian knockoff shrinkage advisory fires where it does not on newer NumPy/SciPy;
and `matplotlib` is not a declared dependency, so the one plotting test skips.

### Python 3.13

Python 3.13 runs the full suite in the same CI matrix as 3.11 and 3.12. Its
install step first selects `numba>=0.61`, the first Numba line with cp313 wheels;
the package's declared `numba>=0.59` floor and the separate Python 3.11
`min-pins` job are unchanged. The first passing GitHub runner used Python
3.13.15, NumPy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, SciPy 1.18.1,
and Numba 0.67.0: [2,792 passed, 34 skipped](https://github.com/kmedved/sift/actions/runs/35549323358).
The Python 3.12 job still owns the optional PyArrow and generated-reference
checks, so the 3.13 result does not claim those optional paths.

### Python 3.14 and 3.15

Python 3.14 and 3.15 run the full suite in the same CI matrix, with no install
pin: pip selects the newest Numba, and Numba ships wheels for them from 0.63.0
and 0.68.0. The declared `numba>=0.59` floor and the Python 3.11 `min-pins` job
are unchanged. As with 3.13, the Python 3.12 job owns the optional PyArrow and
generated-reference checks.

### Verified dependency band

**The whole declared band is supported — there is no ceiling below what
`pyproject.toml` allows.** Each row is a full-suite run under the
warnings-as-errors policy:

| dependency set | result |
| --- | --- |
| floors (numpy 1.24.4 / pandas 2.0.3 / sklearn 1.3.2 / scipy 1.10.1 / numba 0.59.1), Python 3.11 | green — 1,566 passed / 30 skipped |
| **base** (numpy 1.26.4 / pandas 2.2.2 / sklearn 1.5.1), Python 3.12 | green — 3,745 passed / 44 skipped (29 need catboost or category_encoders, 8 are catboost doc blocks, 4 are literal docstring examples, 3 skip by contract) |
| numpy 2.4.6 / pandas 2.3.3 / sklearn 1.7.2 | green |
| numpy 2.5.2 / pandas 2.3.3 / sklearn 1.7.2 / scipy 1.18.1 / numba 0.67.0, Python 3.12 | green — 1,680 passed / 30 skipped |
| **latest** — numpy 2.5.2 / pandas 3.0.5 / sklearn 1.9.0 / scipy 1.18.1 / numba 0.67.0, Python 3.12 | green — 1,680 passed / 30 skipped |
| Python 3.13 CI — numpy 2.5.3 / pandas 3.0.6 / sklearn 1.9.1 / scipy 1.18.1 / numba 0.67.0 | green — 2,792 passed / 34 skipped |
| Python 3.14.10, local macOS — numpy 2.5.4 / pandas 3.1.0 / sklearn 1.9.1 / scipy 1.18.1 / numba 0.68.1 | green — 3,755 passed / 34 skipped |
| Python 3.15.2, local macOS — numpy 2.5.4 / pandas 3.1.0 / sklearn 1.9.1 / scipy 1.18.1 / numba 0.68.1 | green — 3,755 passed / 34 skipped |

Every row is a dated snapshot rather than a count re-measured per commit, so
its absolute counts can trail the suite as tests are added. Re-measure a row
before quoting its number as current.

The previously recorded ceiling (scikit-learn `<1.8`, numpy `<2.5`) is gone. Its
13 failures are closed and described in `docs/release-notes.md` under
*Stage 2 — latest-dependency compatibility*; the largest group, nine
`target_cv` failures on scikit-learn 1.9, were a `FutureWarning` from
`TargetEncoder(shuffle=..., random_state=...)` that the Stage 1 encoder rewrite
had already eliminated by dropping that backend entirely.

Reproduce the latest row with:

```bash
python3.12 -m venv /tmp/sift-latest
/tmp/sift-latest/bin/pip install "numpy>=2.5" "scikit-learn>=1.9" "pandas>=3" \
  scipy numba joblib threadpoolctl pytest
/tmp/sift-latest/bin/pip install -e . --no-deps
/tmp/sift-latest/bin/python -m pytest -q
```

numpy 2.5 ships cp312 wheels and above, so this row needs Python 3.12+; on 3.11
pip resolves numpy 2.4.6 instead.

Two failure modes are worth knowing before pinning anything new. scikit-learn
1.9 routes dataframe validation through narwhals, which rejects duplicate column
labels in both `fit` and `predict` — that is an estimator-side limit, not a SIFT
one, and SIFT still keeps duplicate labels distinct by position. And pinned
float32 goldens derived from LAPACK plus float32 BLAS are only reproducible to
about one ulp across NumPy/SciPy builds, so compare them with a tolerance;
same-seed determinism inside one interpreter is exact and should stay pinned
exactly.

### Auto-K gate summarizer

The manual `benchmark-smoke` job regenerates the Auto-K G1-G6 gate table from
the committed raw campaign CSVs and uploads it as the `sift-auto-k-gate-table`
artifact. The job compares the regenerated metrics with the committed table
using the summarizer’s `--verify-against` option.

That verification is **numeric, not `cmp`**. Gate floats are rendered with 12
significant digits and compared with `rtol=1e-9`; every other cell must match
exactly. A raw `repr` differed in the 17th digit between macOS/arm64 and Linux
CI, so a byte-for-byte comparison would fail on platform-dependent last-ulp
summation rather than on a real change to the inputs or the aggregation. Use
`--verify-against` rather than `cmp`:

```bash
python benchmarks/summarize_auto_k_gates.py \
  --main benchmarks/results/auto_k_v2_main.csv \
  --null benchmarks/results/auto_k_v2_null.csv \
  --timing benchmarks/results/auto_k_v2_d9.csv \
  --fixed-k-path-timing benchmarks/results/auto_k_v2_d9_fixed_k_path_2026-08-31.csv \
  --oracle-aggregation mean \
  --output /tmp/auto_k_v2_gates_mean_oracle.csv \
  --verify-against benchmarks/results/auto_k_v2_gates_mean_oracle_2026-08-31.csv
```

Every argument is required, including `--oracle-aggregation`, so the denominator
convention is always recorded rather than inferred. The summarizer verifies the
path-timing provenance sidecar by hashing its recorded source files *at the commit
the sidecar names*, which is why the job checks out with `fetch-depth: 0`; a
shallow clone cannot resolve that commit and the summarizer fails closed.

Before release-oriented promotion, run:

```bash
python -m pytest -q
python -m pytest tests/test_benchmarks.py -q
python -m build --wheel
python -m twine check dist/*
python -m venv /tmp/sift-wheel-smoke
/tmp/sift-wheel-smoke/bin/python -m pip install --force-reinstall dist/*.whl
(cd /tmp && /tmp/sift-wheel-smoke/bin/python "$OLDPWD/scripts/verify_wheel_install.py")
python benchmarks/bench_knockoffs.py --quick --output /tmp/bench-knockoffs.json
python benchmarks/run_benchmarks.py --quick --output /tmp/sift-benchmarks.json
git diff --check
```

Release tags must match `v` plus the release version. The latest published tag
is `v2.1.0` (2026-11-18); later source stays untagged until the next release.
The release workflow verifies the exact wheel it attaches to the existing GitHub
Release. There is no publication step and no package index: releasing SIFT means
creating a GitHub Release with the checked source and wheel distributions
attached, and nothing else.

## Generated Files

Tests and Numba compilation may create `__pycache__`, `.nbc`, `.nbi`, and
`catboost_info` artifacts. Keep generated artifacts out of documentation or
source commits unless the project intentionally tracks them.

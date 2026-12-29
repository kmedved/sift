# SIFT

Feature selection for tables: fast filters that respect redundancy (mRMR, JMI, CEFS+), automatic feature counts, knockoffs at a false
discovery rate, stability selection, Boruta, model-backed search, honest comparison, and row samples of large panels.

```bash
python -m pip install .                 # from a checkout (not on PyPI), Python 3.11 or later; extras: catboost, categorical
python -m sift                          # what is here, and which piece to use
python -m sift auto-k                   # one topic, with the signatures of the installed build
python -m sift --api select_cefsplus    # one name
python -m sift --search near duplicate  # names, docstrings and topics
```

The same text is in [sift/DISCOVER.md](https://github.com/kmedved/sift/blob/main/sift/DISCOVER.md) and `sift/topics/`, inside the
installed package. **Read it before you say that something is missing**: most new selectors are compositions of what is here.

```python
import numpy as np
import pandas as pd
from sift import select_cefsplus

X = pd.DataFrame(np.random.default_rng(0).normal(size=(500, 20))).add_prefix("x")
y = 2 * X["x0"] - 1.5 * X["x1"] + np.random.default_rng(1).normal(size=500)
print(select_cefsplus(X, y, k="auto"))  # ['x0', 'x1']
```

The distribution is called `sift-feature-selection`, the import `sift`; Sift Science's SDK uses the same import, so keep them apart.

- Changing the package: [AGENTS.md](https://github.com/kmedved/sift/blob/main/AGENTS.md).
- What each version changes: [CHANGELOG.md](https://github.com/kmedved/sift/blob/main/CHANGELOG.md).
- Measurements: [benchmarks/](https://github.com/kmedved/sift/blob/main/benchmarks/README.md). `.ignore` keeps their results out of searches.

MIT license. SIFT began as a fork of [smazzanti/mrmr](https://github.com/smazzanti/mrmr), whose notice the license keeps.

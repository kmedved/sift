"""Which columns have a role in a target: a Bayesian search over lines, curves, pairs and differences."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sift._metadata import resolve_row_metadata
from sift._preprocess import ensure_weights, validate_inputs
from sift._selector_compat import validate_fit_matrix
from sift.selection.result import FilterSelectionResult, build_selector_metadata

_EFFECTS = 100  # pairs and differences in the diagnostics


def select_bayes(
    X: Any,
    y: Any,
    *,
    groups: Any = None,
    time: Any = None,
    sample_weight: Any = None,
    random_state: int = 0,
    return_result: bool = False,
) -> list[Any] | FilterSelectionResult:
    """Find the columns that have a role in a target (Bayesian variable selection, spike and slab).

    One search over straight lines, curves such as U-shapes and thresholds, pairs of columns that act together, and
    differences of close columns. It samples many models of the average of ``y``, and keeps the columns with a role in
    more than half of them. The count follows from that rule; there is nothing to tune.

    Parameters
    ----------
    X : DataFrame or ndarray of shape (n_samples, n_features)
        Numeric columns. Missing and infinite values are replaced by the mean of the column. Encode text first.
    y : array-like of shape (n_samples,)
        A number, or any two labels for a yes/no target. Numbers with three or more values are measurements, also when
        they stand for classes. Outlying values are pulled in.
    groups : array-like or str, optional
        Entity of each row, or the name of a column of ``X``, which is then no candidate. Rows of an entity may share
        noise, so a column that is constant per entity is judged by the number of entities, not of rows. That takes at
        least five entities with more than three rows each on average; with fewer rows they count as independent. If
        ``y`` has a single value per entity, or per time, the rows are averaged to one outcome each.
    time : array-like or str, optional
        Time of each row, or the name of a column of ``X``. Rows at one time may share noise, and noise may linger from
        one row of an entity to the next; without ``groups`` and with mostly distinct times all rows are one series.
        For a yes/no target, noise that lingers is looked for only with ``groups`` and ``time`` together.
    sample_weight : array-like of shape (n_samples,), optional
        How much each row counts, up to a common factor: how precise it is (minutes played, attempts, 1 / variance), or
        only how much it matters to you (recent rows). The data tell which: precise rows are then worth more evidence.
    random_state : int, default 0
        Seed of the search. The same seed and data give the same answer on the same kind of machine. Between kinds of
        processor (Apple and Intel, for example) answers differ about as much as between two seeds.
    return_result : bool, default False
        Return a ``FilterSelectionResult`` instead of the names.

    Returns
    -------
    list or FilterSelectionResult
        Names of the selected columns, most valuable first; empty if nothing stands out. In the result:

        - ``ranking_`` has all columns, best first. ``relevance`` is the chance that the column has any role, ``alone``
          the chance of a line or curve of its own. A column with a role but a low ``alone`` acts within pairs.
        - ``diagnostics_["effects"]`` has the likeliest pairs: ``kind`` is ``"pair"`` for two columns that act together
          and ``"difference"`` for close columns whose difference matters.

    Raises
    ------
    ValueError
        For text or date columns, missing or infinite ``y``, three or more text labels, or row data of a wrong length.

    Notes
    -----
    The chances are those of the model, not a false discovery rate: with ``q`` in mind use ``select_fdr``.

    A sampled model holds about 100 terms (lines, shapes, products) at most, which also limits how many columns can be
    selected.

    Near-copies share the chance. If any of ten columns could carry an effect, each may stay under one half and none
    is selected, although the ranking has one of them first. For a set that predicts well, take the first ``k`` rows of
    ``ranking_`` or use ``select_cefsplus``.

    Only the average of ``y`` is modelled, not its spread. Memory grows with the square of the number of columns, about
    5 GB for 10,000.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from sift import select_bayes
    >>> rng = np.random.default_rng(1)
    >>> X = pd.DataFrame(rng.normal(size=(600, 8)), columns=list("abcdefgh"))
    >>> y = X["a"] + X["b"] ** 2 + X["c"] * X["d"] + rng.normal(size=600)
    >>> sorted(select_bayes(X, y))
    ['a', 'b', 'c', 'd']
    """
    if isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, (int, np.integer)):
        raise ValueError(f"random_state must be an integer such as 0, got {random_state!r}")
    if not 0 <= random_state < 2**31:
        raise ValueError(f"random_state must be from 0 to 2**31 - 1, got {random_state!r}")
    row_data = resolve_row_metadata(X, groups=groups, time=time, sample_weight=sample_weight)
    X = row_data.X
    validate_fit_matrix(X)
    if isinstance(X, pd.DataFrame):
        text = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
        if text:
            raise ValueError(f"select_bayes takes numeric columns only; encode or drop {text[:5]}")
    target = _target(y)
    values, target, names = validate_inputs(X, target, "regression", impute=False)
    weights = ensure_weights(row_data.sample_weight, len(target))
    groups = _codes(row_data.groups, "groups", len(target))
    time = _codes(row_data.time, "time", len(target))

    used = values[weights > 0]
    used = np.where(np.isfinite(used), used, np.nan)
    with np.errstate(invalid="ignore"):
        low, high = np.fmin.reduce(used), np.fmax.reduce(used)
    if not (high > low).any():
        raise ValueError("Every column of X is constant or missing in the rows with weight; there is nothing to select")
    far = np.maximum(np.abs(low), np.abs(high)) > 1e3 * (high - low)
    if far.any():  # single precision would blur columns that vary little around a large number, such as dates
        values = np.where(far, values - np.where(far, low, 0), values)  # a new array: this one can be the caller's

    n_features = values.shape[1]
    role = alone = np.zeros(n_features)
    rank, selected, effects = list(range(n_features)), [], []
    if len(np.unique(target[weights > 0])) > 1:
        from sift.estimators.spike_slab import search

        found = search(values.astype(np.float32), target, weights, groups, time, int(random_state))
        role, alone, selected = found["role"], found["alone"], found["selected"]
        rest = np.argsort(-role, kind="stable")
        rank = found["rank"] + [int(j) for j in rest[~np.isin(rest, found["rank"])]]
        kinds = ("pair", found["pairs"], found["pair"]), ("difference", found["close"], found["diff"])
        for kind, pairs, chance in kinds:
            top = np.argsort(-chance, kind="stable")[:_EFFECTS]
            effects += [(names[i], names[j], kind, float(c)) for (i, j), c in zip(pairs[top], chance[top], strict=True)]
    features = [names[j] for j in selected]
    if not return_result:
        return features

    chosen = np.isin(np.arange(n_features), selected)
    ranking = pd.DataFrame(
        {
            "feature": [names[j] for j in rank],
            "rank": np.arange(1, n_features + 1),
            "selected": chosen[rank],
            "selected_index": rank,
            "relevance": role[rank],
            "alone": alone[rank],
        }
    )
    table = pd.DataFrame(effects, columns=["feature_1", "feature_2", "kind", "chance"])
    table = table.sort_values("chance", ascending=False, kind="stable").head(_EFFECTS).reset_index(drop=True)
    metadata = build_selector_metadata(
        "bayes", k=len(selected), k_requested="auto", top_m=None, n_features=n_features, auto_k=False,
        extra={"n_rows_used": int((weights > 0).sum()), "random_state": int(random_state)},
    )
    return FilterSelectionResult(features, selected, metadata, ranking, {"effects": table})


def _target(y: Any) -> np.ndarray:
    """One number per row; two labels become 0 and 1."""
    values = y.to_numpy() if hasattr(y, "to_numpy") else np.asarray(y)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise ValueError(f"select_bayes takes one target; y has shape {values.shape}. Call it once per target")
    if pd.isna(values).any():
        raise ValueError("y has missing values; drop those rows first")
    if values.dtype.kind in "biuf":
        return values.astype(np.float64)
    codes, labels = pd.factorize(values, sort=True)
    if len(labels) > 2:
        try:
            return values.astype(np.float64)
        except (TypeError, ValueError):
            raise ValueError(
                f"y has {len(labels)} labels; select_bayes takes a number or a yes/no target. Compare one label with "
                "the rest, or use select_mrmr(task='classification')"
            ) from None
    return codes.astype(np.float64)


def _codes(labels: Any, name: str, n_rows: int) -> np.ndarray | None:
    """Sorted positions of the labels, or None without labels."""
    if labels is None:
        return None
    codes, _ = pd.factorize(np.asarray(labels).reshape(-1), sort=True)
    if len(codes) != n_rows:
        raise ValueError(f"{name} has {len(codes)} elements but X has {n_rows} rows")
    if (codes < 0).any():
        raise ValueError(f"{name} must not contain missing values")
    return codes

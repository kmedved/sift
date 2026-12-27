"""Weighted panel within-transforms applied before filter ranks.

``within="groups"`` subtracts per-entity weighted means of ``X`` and ``y``.
``within="two_way"`` alternates entity and time demeaning until the largest
weighted entity-mean and time-mean residual, scaled by the column's weighted
standard deviation, drops below ``TWO_WAY_TOLERANCE`` (cap
``TWO_WAY_MAX_ITERATIONS`` passes). After the first pass the remaining effects
are solved exactly from the weighted normal equations whenever the smaller of
the two dimensions has at most ``TWO_WAY_DIRECT_MAX_LEVELS`` levels, so the
next pass normally just confirms convergence; larger panels keep sweeping.
Balanced, unweighted panels reproduce the closed form
``x - mean_i - mean_t + grand``. ``n_iterations`` reports the passes
actually used, ``converged`` whether the tolerance was met, and
``max_residual`` the final scaled residual. Unseen entity ids at transform
time fall back to the training grand mean; unseen time ids add no extra time
effect (time effects are residual after entity demeaning). The transform
itself requires finite numeric ``X`` and ``y``; callers using paths with their
own preprocessing should make the path's missing-data policy explicit. In
particular, classic filter entry points may impute feature values before this
helper, whereas the helper itself never imputes.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.sparse.csgraph import connected_components

from sift._preprocess import reject_datetime_like_features

WithinMode = Literal["groups", "two_way"]

#: Scaled residual below which the alternating projection is called converged.
TWO_WAY_TOLERANCE = 1e-10
#: Hard cap on alternating passes; hitting it emits a ``UserWarning``.
TWO_WAY_MAX_ITERATIONS = 200
#: Largest ``min(n_entities, n_times)`` solved directly; the dense system is
#: this size squared (about 134 MB at 4096).
TWO_WAY_DIRECT_MAX_LEVELS = 4096
_VALID_WITHIN = frozenset({"groups", "two_way"})


def validate_within(within: str | None) -> str | None:
    """Return a canonical within mode or ``None``."""
    if within is None:
        return None
    if isinstance(within, (bool, np.bool_)) or not isinstance(within, str):
        raise ValueError("within must be None, 'groups', or 'two_way'")
    if within not in _VALID_WITHIN:
        raise ValueError("within must be None, 'groups', or 'two_way'")
    return within


def require_within_context(
    within: str | None,
    *,
    task: str | None = None,
    groups=None,
    time=None,
    X=None,
) -> str | None:
    """Validate a public within option before any path or scoring work."""
    resolved = validate_within(within)
    if resolved is None:
        return None
    if task is not None and task != "regression":
        raise ValueError("within is only supported for task='regression'")
    if groups is None:
        raise ValueError(f"within={resolved!r} requires groups")
    if resolved == "two_way" and time is None:
        raise ValueError("within='two_way' requires groups and time")
    if X is not None:
        reject_datetime_like_features(X)
    return resolved


def _require_finite_xy(X: np.ndarray, y: np.ndarray) -> None:
    bad_X = not np.isfinite(X).all()
    bad_y = not np.isfinite(y).all()
    if not (bad_X or bad_y):
        return
    if bad_X and bad_y:
        offender = "X and y contain"
    elif bad_X:
        offender = "X contains"
    else:
        offender = "y contains"
    raise ValueError(
        f"within demeaning requires finite X and y, but {offender} NaN or "
        "infinite values; this path never imputes. Impute or drop the "
        "non-finite rows before selecting (classic estimators mean-impute "
        "features automatically before demeaning, so estimator='classic' "
        "accepts missing X; missing y is never imputed)"
    )


#: (k_method, strategy) pairs whose splits can never leave a within level
#: seen in training, keyed by the within mode they break.
_IMPOSSIBLE_WITHIN_SPLITS: dict[str, dict[str, str]] = {
    "groups": {
        "group_cv": (
            "strategy='group_cv' holds out whole entities, so no validation "
            "entity is ever seen in the training fold"
        ),
    },
    "two_way": {
        "group_cv": (
            "strategy='group_cv' holds out whole entities, so no validation "
            "entity is ever seen in the training fold"
        ),
        "time_holdout": (
            "strategy='time_holdout' puts every validation period after the "
            "split, so no validation time level is ever seen in the training "
            "fold"
        ),
    },
}


#: The fold-scored route that keeps levels on both sides of a split, and the
#: selectors that offer it: ``gaussian_cv`` / ``xfit_objective`` exist only on
#: the Gaussian path, never on classic estimators or ``select_k_auto``.
_KFOLD_WITHIN_ROUTE = "k_method='gaussian_cv' or 'xfit_objective' with strategy='kfold'"
_GAUSSIAN_PATH = (
    "the Gaussian path (select_cefsplus / CEFSPlusSelector, or "
    "estimator='gaussian' for mRMR, JMI and JMIM)"
)


def within_split_guidance(mode: str) -> str:
    """Name the auto-k combinations that can satisfy the within guard.

    Kept in one place so the up-front rejection, the fold guard and the
    ``AutoKConfig`` validator all quote the same working routes.  The text
    names the Gaussian path because a classic estimator rejects
    ``gaussian_cv`` / ``xfit_objective`` outright, and ``select_k_auto``
    scores only ``evaluate``.
    """
    if mode == "two_way":
        return (
            f"within='two_way' scores only under {_KFOLD_WITHIN_ROUTE}, which "
            "keeps entity and time levels on both sides of every split; those "
            f"methods run on {_GAUSSIAN_PATH}, so select_k_auto and the "
            "classic estimators cannot validate within='two_way'"
        )
    return (
        "within='groups' scores under k_method='gaussian_cv' or "
        "'xfit_objective' with strategy='kfold' or 'time_holdout' on "
        f"{_GAUSSIAN_PATH}, or under k_method='evaluate' with "
        "strategy='time_holdout'; a time_holdout split needs entities that "
        "persist across the holdout boundary"
    )


def reject_conditioned_within_auto_k(
    within: str | None,
    config,
    *,
    conditioning: bool,
) -> None:
    """Reject auto-k configs that cannot combine ``within`` with conditioning.

    Exact ``include`` / ``exclude`` / ``candidates`` conditioning needs a
    prefix-truncation auto-k method, while ``gaussian_cv`` and
    ``xfit_objective`` rebuild an unconditioned path.  Those two are the only
    methods that validate ``within='two_way'``, so no auto-k method serves
    both; under ``within='groups'`` only ``evaluate`` with ``time_holdout``
    does.  Saying so keeps the conditioning and within rejections from
    sending the caller back and forth.  ``config`` is the resolved
    ``AutoKConfig``.

    Callers run this only where the within or conditioning rejection it
    replaces would fire, after every structural, config, cache, encoding and
    conditioning check, so an input with a more basic problem keeps that
    error.  Each exit it names works as written: a fixed ``k`` under
    ``groups`` takes no ``time``, and the two methods that validate
    ``two_way`` exist only on the Gaussian path.
    """
    if within is None or not conditioning:
        return
    if within == "two_way":
        raise ValueError(
            "within='two_way' cannot choose k automatically with "
            f"include/exclude/candidates: only {_KFOLD_WITHIN_ROUTE} can validate "
            "within='two_way', and those methods rebuild an unconditioned path, "
            "so they cannot honor exact conditioning. Pass a fixed integer k, or "
            "omit include, exclude and candidates and use one of those methods "
            f"on {_GAUSSIAN_PATH}"
        )
    k_method = str(config.k_method)
    strategy = str(config.strategy)
    if k_method == "evaluate" and strategy == "time_holdout":
        return
    got = f"k_method={k_method!r}"
    if k_method == "evaluate":
        got += f" with strategy={strategy!r}"
    raise ValueError(
        "within='groups' with include/exclude/candidates chooses k "
        "automatically only under k_method='evaluate' with "
        "strategy='time_holdout' (pass time; entities must persist across the "
        f"holdout boundary); got {got}. k_method='gaussian_cv' and "
        "'xfit_objective' rebuild an unconditioned path, so they cannot honor "
        "exact conditioning, and the other auto-k methods cannot validate "
        "within. Use that evaluate route, pass a fixed integer k (and drop "
        "time), or omit include, exclude and candidates and use k_method="
        "'gaussian_cv' or 'xfit_objective' with strategy='kfold' or "
        f"'time_holdout' on {_GAUSSIAN_PATH}"
    )


def reject_impossible_within_split(
    within: str | None,
    *,
    k_method: str,
    strategy: str,
) -> None:
    """Reject split schemes that can never satisfy the within guard.

    ``group_cv`` holds out whole entities and ``time_holdout`` holds out whole
    periods, so those splits leave the demeaned dimension with no overlap by
    construction.  Raising here keeps the user from paying for a full feature
    path before the fold guard fails.
    """
    if within is None:
        return
    reason = _IMPOSSIBLE_WITHIN_SPLITS.get(str(within), {}).get(str(strategy))
    if reason is None:
        return
    raise ValueError(
        f"within={within!r} cannot be validated with k_method={k_method!r} and "
        f"strategy={strategy!r}: {reason}. {within_split_guidance(str(within))}"
    )


def _positive_weights(sample_weight: np.ndarray, n_rows: int) -> np.ndarray:
    w = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    if w.shape[0] != n_rows:
        raise ValueError("sample_weight length must match X rows")
    if not np.isfinite(w).all() or np.any(w < 0.0):
        raise ValueError("sample_weight must be finite and non-negative")
    if float(w.sum()) <= 0.0:
        raise ValueError("sample_weight must sum to > 0")
    return w


def _factorize(ids: np.ndarray, *, label: str) -> tuple[pd.Index, np.ndarray]:
    ids_arr = np.asarray(ids).reshape(-1)
    codes, uniques = pd.factorize(ids_arr, sort=False)
    codes = np.asarray(codes, dtype=np.int64)
    if np.any(codes < 0):
        raise ValueError(f"{label} used with within must not contain missing values")
    return pd.Index(uniques), codes


@dataclass
class UnseenWithinLevelTally:
    """Running count of validation rows whose within level was unseen.

    One tally spans a whole auto-k call so the partial-overlap warning is
    emitted once, not once per fold.  ``strategy`` is the split that produced
    the folds; the warning uses it so its remedy never recommends that split.
    """

    mode: str | None = None
    n_rows: int = 0
    entity_unseen: int = 0
    time_unseen: int = 0
    _dimensions: list[str] = field(default_factory=list)
    strategy: str | None = None

    def add(self, *, mode: str, n_rows: int, entity_unseen: int, time_unseen: int) -> None:
        self.mode = mode
        self.n_rows += int(n_rows)
        self.entity_unseen += int(entity_unseen)
        self.time_unseen += int(time_unseen)


def _unseen_clause(dimension: str, unseen: int, n_rows: int) -> str:
    fraction = float(unseen) / float(n_rows) if n_rows else 0.0
    return f"{unseen} of {n_rows} validation rows ({fraction:.1%}) had an unseen {dimension} level"


def _unseen_level_remedy(mode: str, strategy: str | None) -> str:
    """Say how to avoid unseen levels without recommending the split that made them."""
    if strategy == "kfold":
        # kfold is the route within_split_guidance recommends, so name the
        # cause (levels with very few rows) instead of the route.
        return (
            "Under strategy='kfold' a level is unseen only when all of its rows "
            "fall in the same validation fold, so the affected levels have very "
            "few rows (a single-row level is always unseen): drop or pool them, "
            "or raise AutoKConfig.xfit_folds so fewer of their rows are held "
            "out together"
        )
    remedy = "Drop or otherwise handle late-entering or early-exiting entities"
    if strategy == "time_holdout":
        return (
            f"{remedy}, or switch to {_KFOLD_WITHIN_ROUTE} on {_GAUSSIAN_PATH}, "
            "which holds out rows instead of whole periods"
        )
    return (
        f"{remedy}, or choose a split that keeps levels overlapping: "
        f"{within_split_guidance(mode)}"
    )


def warn_unseen_within_validation_levels(tally: "UnseenWithinLevelTally | None") -> None:
    """Emit one warning per auto-k call for partially unseen validation levels.

    ``require_seen_within_validation_levels`` only rejects folds in which *no*
    level overlaps training. Rows with an unseen entity use the training grand
    mean for that effect; an unseen time level contributes no time effect.
    Effects from a seen level in the other dimension still apply.

    The recommended ``strategy="kfold"`` route warns too: those rows are
    scored with the same partial demeaning whichever split produced them, and
    staying silent would hide panels dominated by one- or two-row levels.  Its
    remedy names that cause (and ``AutoKConfig.xfit_folds``) rather than
    recommending ``kfold`` again; a ``time_holdout`` remedy likewise points
    away from the holdout.
    """
    if tally is None or tally.n_rows <= 0:
        return
    clauses = []
    if tally.entity_unseen:
        clauses.append(_unseen_clause("entity", tally.entity_unseen, tally.n_rows))
    if tally.time_unseen:
        clauses.append(_unseen_clause("time", tally.time_unseen, tally.n_rows))
    if not clauses:
        return
    mode = tally.mode or "groups"
    missing_effects = []
    if tally.entity_unseen:
        missing_effects.append("the unavailable entity effect fell back to the training grand mean")
    if tally.time_unseen:
        missing_effects.append("the unavailable time effect was omitted")
    other_effect = (
        "A fitted effect in the other dimension still applies when its level is seen. "
        if mode == "two_way" else ""
    )
    warnings.warn(
        f"within={mode!r} auto-k scoring: {' and '.join(clauses)}; "
        f"{' and '.join(missing_effects)}. {other_effect}The chosen k "
        "uses a mixture of fully and partially demeaned rows. "
        f"{_unseen_level_remedy(mode, tally.strategy)}",
        UserWarning,
        stacklevel=3,
    )


def _no_seen_level_remedy(mode: str, strategy: str | None, dimension: str) -> str:
    """Explain a fold with no seen level without recommending its own split.

    ``dimension`` is ``"entity"`` or ``"time"``.  Mirrors
    ``_unseen_level_remedy``: under ``kfold`` (the recommended route) the cause
    is levels with very few rows, and the fold count cuts both ways -- more
    folds hold fewer rows of a level out together but make each validation
    fold smaller, so a fold made only of unseen rows gets more likely.
    """
    if dimension == "entity":
        article, noun, plural, between = "an", "entity", "entities", "between-entity"
    else:
        article, noun, plural, between = "a", "period", "periods", "between-time"
    if strategy == "kfold":
        return (
            "Under strategy='kfold' this happens when every validation row of a "
            f"fold belongs to {article} {noun} whose rows all fall in that fold, "
            f"which takes many {plural} with very few rows (a single-row {noun} "
            "is never seen in training): drop or pool them, or lower "
            "AutoKConfig.xfit_folds -- more folds hold fewer rows of each "
            f"{noun} out together but make each validation fold smaller, so a "
            f"fold with no seen {noun} gets more likely. Or omit within when "
            f"validating {between} effects"
        )
    if strategy == "time_holdout" and dimension == "entity":
        return (
            "Under strategy='time_holdout' every validation entity first appears "
            "after the holdout boundary: drop or otherwise handle late-entering "
            f"entities, or switch to {_KFOLD_WITHIN_ROUTE} on {_GAUSSIAN_PATH}, "
            "which holds out rows instead of whole periods. Or omit within when "
            f"validating {between} effects"
        )
    return (
        f"{within_split_guidance(mode)}, or omit within when validating "
        f"{between} effects"
    )


def require_seen_within_validation_levels(
    fitted: "WithinTransform",
    groups: np.ndarray,
    time: np.ndarray | None = None,
    *,
    tally: "UnseenWithinLevelTally | None" = None,
) -> None:
    """Require each scored demeaned dimension to overlap training levels.

    This guard is for fold-based validation only.  ``WithinTransform.transform``
    intentionally keeps its causal fallback for ordinary transforms of rows
    containing unseen entity or time ids.  Partial overlap still scores; pass a
    ``tally`` to collect the fallback row counts and report them once through
    ``warn_unseen_within_validation_levels``.  The tally's ``strategy`` also
    picks the remedy of the no-overlap error, so it never recommends the split
    that produced the fold.
    """
    strategy = None if tally is None else tally.strategy
    group_codes = fitted.group_index.get_indexer(np.asarray(groups).reshape(-1))
    if not np.any(group_codes >= 0):
        raise ValueError(
            "within validation requires at least one entity level seen in the "
            "training fold; no validation entity can be demeaned from training "
            f"effects. {_no_seen_level_remedy(fitted.mode, strategy, 'entity')}"
        )
    time_codes = None
    if fitted.mode == "two_way":
        if fitted.time_index is None:
            raise RuntimeError("two-way within transform is missing time effects")
        if time is None:
            raise ValueError("within='two_way' requires validation time")
        time_codes = fitted.time_index.get_indexer(np.asarray(time).reshape(-1))
        if not np.any(time_codes >= 0):
            raise ValueError(
                "within validation requires at least one time level seen in the "
                "training fold; no validation time can be demeaned from training "
                f"effects. {_no_seen_level_remedy(fitted.mode, strategy, 'time')}"
            )
    if tally is not None:
        tally.add(
            mode=fitted.mode,
            n_rows=int(group_codes.shape[0]),
            entity_unseen=int(np.count_nonzero(group_codes < 0)),
            time_unseen=0 if time_codes is None else int(np.count_nonzero(time_codes < 0)),
        )


def _weighted_mean_rows(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        return np.asarray([_weighted_mean_scalar(values, weights)], dtype=np.float64)
    w_sum = float(weights.sum())
    anchor = np.array(values[0], dtype=np.float64, copy=True)
    return anchor + (weights @ (values - anchor)) / w_sum


def _weighted_mean_scalar(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    w_sum = float(weights.sum())
    anchor = float(values[0])
    return anchor + float(weights @ (values - anchor) / w_sum)


def _level_means(
    values: np.ndarray,
    codes: np.ndarray,
    n_levels: int,
    weights: np.ndarray,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    squeeze = values.ndim == 1
    if squeeze:
        values = values.reshape(-1, 1)
    codes = np.asarray(codes, dtype=np.int64).reshape(-1)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    wsum = np.bincount(codes, weights=weights, minlength=n_levels).astype(np.float64)
    first = np.full(n_levels, values.shape[0], dtype=np.int64)
    np.minimum.at(first, codes, np.arange(codes.size, dtype=np.int64))
    seen = first < values.shape[0]
    anchors = np.zeros((n_levels, values.shape[1]), dtype=np.float64)
    if np.any(seen):
        anchors[seen] = values[first[seen]]
    centered = values - anchors[codes]
    level_sums = sparse.csc_array(
        (weights, codes, np.arange(codes.size + 1)), shape=(n_levels, codes.size)
    )
    means = level_sums @ centered
    positive = wsum > 0.0
    means[positive] /= wsum[positive, None]
    means[positive] += anchors[positive]
    if np.any(~positive):
        grand = _weighted_mean_rows(values, weights)
        means[~positive] = grand
    if squeeze:
        return means[:, 0]
    return means


def _weighted_sd_columns(
    values: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
) -> np.ndarray:
    """Per-column weighted standard deviation, with zero-sd columns set to 1."""
    values = np.asarray(values, dtype=np.float64)
    centered = values - np.asarray(means, dtype=np.float64).reshape(1, -1)
    w_sum = float(np.asarray(weights, dtype=np.float64).sum())
    variance = (np.asarray(weights, dtype=np.float64) @ (centered * centered)) / w_sum
    sd = np.sqrt(np.maximum(variance, 0.0))
    # A constant column has no scale to measure a residual against; its level
    # means are already exactly zero, so any positive divisor works.
    return np.where(sd > 0.0, sd, 1.0)


def _scaled_max(level_means: np.ndarray, scale: np.ndarray) -> float:
    """Largest absolute level mean measured in column standard deviations."""
    if level_means.size == 0:
        return 0.0
    return float(np.max(np.abs(level_means) / scale.reshape(1, -1)))


def _solve_two_way_effects(
    values: np.ndarray,
    g_codes: np.ndarray,
    t_codes: np.ndarray,
    n_groups: int,
    n_times: int,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact weighted entity and time effects of ``values``.

    The larger dimension is eliminated and the dense Schur complement of the
    smaller one is Cholesky-solved for every column at once.  Each connected
    entity/time component leaves one constant free to move between the two
    sets of effects; it is fixed so weighted time effects sum to zero within
    the component, which is the split alternating demeaning converges to.
    """
    keep_time = n_times <= n_groups
    if keep_time:
        codes, n_kept, out_codes, n_out = t_codes, n_times, g_codes, n_groups
    else:
        codes, n_kept, out_codes, n_out = g_codes, n_groups, t_codes, n_times
    mass = np.bincount(codes, weights=weights, minlength=n_kept)
    out_root = np.sqrt(np.bincount(out_codes, weights=weights, minlength=n_out))
    means = _level_means(values, codes, n_kept, weights)
    out_means = _level_means(values, out_codes, n_out, weights)
    links = sparse.csr_array(
        (weights / out_root[out_codes], (out_codes, codes)), shape=(n_out, n_kept)
    )
    if links.nnz > 0.1 * n_out * n_kept:
        links = links.toarray()  # BLAS is far faster on a mostly full panel
        gram = links.T @ links
    else:
        gram = (links.T @ links).toarray()
    schur = np.diag(mass) - gram
    rhs = mass[:, None] * means - links.T @ (out_root[:, None] * out_means)

    n_nodes = n_out + n_kept
    n_components, component = connected_components(
        sparse.coo_array((weights, (out_codes, n_out + codes)), shape=(n_nodes, n_nodes)),
        directed=False,
    )
    out_component, kept_component = component[:n_out], component[n_out:]
    # Each component's constant is a null vector of the Schur complement.
    for label in range(n_components):
        members = np.flatnonzero(kept_component == label)
        u = mass[members]
        schur[np.ix_(members, members)] += np.outer(u, u / u.sum())
    kept = cho_solve(cho_factor(schur, overwrite_a=True), rhs)
    out = out_means - (links @ kept) / out_root[:, None]
    if keep_time:
        return out, kept
    shift = _level_means(out, out_component, n_components, out_root**2)
    return kept + shift[kept_component], out - shift[out_component]


@dataclass(frozen=True)
class WithinTransform:
    """Fitted within-demeaning map, reusable on validation rows."""

    mode: WithinMode
    group_index: pd.Index
    group_effects_X: np.ndarray
    group_effects_y: np.ndarray
    grand_mean_X: np.ndarray
    grand_mean_y: float
    time_index: pd.Index | None = None
    time_effects_X: np.ndarray | None = None
    time_effects_y: np.ndarray | None = None
    n_iterations: int = 1
    converged: bool = True
    max_residual: float = 0.0

    def transform(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        time: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply fitted effects without estimating validation-level means.

        ``X`` and ``y`` must be finite at this layer.  Unknown levels use the
        causal training fallbacks described in the module documentation.
        """
        # The 1-D reshape below can be a view of a caller-owned array.  The
        # demeaning operations are in-place, so always detach before them.
        X_arr = np.array(X, dtype=np.float64, copy=True)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1).copy()
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of rows")
        if X_arr.shape[1] != self.grand_mean_X.shape[0]:
            raise ValueError("X column count does not match the fitted within transform")
        _require_finite_xy(X_arr, y_arr)
        g_codes = self.group_index.get_indexer(np.asarray(groups).reshape(-1))
        if g_codes.shape[0] != X_arr.shape[0]:
            raise ValueError("groups length must match X rows")
        seen_g = g_codes >= 0
        X_out = X_arr
        y_out = y_arr
        if np.any(seen_g):
            X_out[seen_g] -= self.group_effects_X[g_codes[seen_g]]
            y_out[seen_g] -= self.group_effects_y[g_codes[seen_g]]
        if np.any(~seen_g):
            X_out[~seen_g] -= self.grand_mean_X
            y_out[~seen_g] -= self.grand_mean_y
        if self.mode == "two_way":
            if time is None:
                raise ValueError("within='two_way' requires time")
            if self.time_index is None or self.time_effects_X is None or self.time_effects_y is None:
                raise RuntimeError("two-way within transform is missing time effects")
            t_codes = self.time_index.get_indexer(np.asarray(time).reshape(-1))
            if t_codes.shape[0] != X_arr.shape[0]:
                raise ValueError("time length must match X rows")
            seen_t = t_codes >= 0
            if np.any(seen_t):
                X_out[seen_t] -= self.time_effects_X[t_codes[seen_t]]
                y_out[seen_t] -= self.time_effects_y[t_codes[seen_t]]
        return X_out, y_out


def fit_within_transform(
    mode: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    time: np.ndarray | None,
    sample_weight: np.ndarray,
) -> WithinTransform:
    """Fit finite-input demeaning parameters on training rows only.

    ``within="two_way"`` alternates entity and time demeaning until the
    largest weighted level-mean residual, scaled by each column's weighted
    standard deviation, falls below ``TWO_WAY_TOLERANCE``, capped at
    ``TWO_WAY_MAX_ITERATIONS`` passes.  The effects left after the first pass
    are solved exactly when the smaller dimension has at most
    ``TWO_WAY_DIRECT_MAX_LEVELS`` levels; otherwise the passes continue.
    """
    resolved = validate_within(mode)
    if resolved is None:
        raise ValueError("fit_within_transform requires within='groups' or 'two_way'")
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    else:
        X_arr = np.array(X_arr, dtype=np.float64, copy=True)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1).copy()
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("X and y must have the same number of rows")
    _require_finite_xy(X_arr, y_arr)
    w = _positive_weights(sample_weight, X_arr.shape[0])
    fit_mask = w > 0.0
    if not np.any(fit_mask):
        raise ValueError("within demeaning requires at least one positive-weight row")
    X_fit = X_arr[fit_mask]
    y_fit = y_arr[fit_mask]
    w_fit = w[fit_mask]
    groups_fit = np.asarray(groups).reshape(-1)[fit_mask]
    grand_X = _weighted_mean_rows(X_fit, w_fit)
    grand_y = _weighted_mean_scalar(y_fit, w_fit)
    group_index, g_codes = _factorize(groups_fit, label="groups")
    if resolved == "groups":
        group_X = _level_means(X_fit, g_codes, len(group_index), w_fit)
        group_y = _level_means(y_fit, g_codes, len(group_index), w_fit)
        return WithinTransform(
            mode="groups",
            group_index=group_index,
            group_effects_X=np.ascontiguousarray(group_X, dtype=np.float64),
            group_effects_y=np.ascontiguousarray(group_y, dtype=np.float64),
            grand_mean_X=np.ascontiguousarray(grand_X, dtype=np.float64),
            grand_mean_y=float(grand_y),
            n_iterations=1,
        )
    if time is None:
        raise ValueError("within='two_way' requires time")
    time_fit = np.asarray(time).reshape(-1)[fit_mask]
    time_index, t_codes = _factorize(time_fit, label="time")
    n_groups, n_times = len(group_index), len(time_index)
    work = np.column_stack([X_fit, y_fit])
    scale = _weighted_sd_columns(work, w_fit, np.append(grand_X, grand_y))
    group_effects = np.zeros((n_groups, work.shape[1]), dtype=np.float64)
    time_effects = np.zeros((n_times, work.shape[1]), dtype=np.float64)
    residual = np.inf
    n_iterations = 0
    for n_iterations in range(1, TWO_WAY_MAX_ITERATIONS + 1):
        group_step = _level_means(work, g_codes, n_groups, w_fit)
        work -= group_step[g_codes]
        group_effects += group_step
        time_step = _level_means(work, t_codes, n_times, w_fit)
        work -= time_step[t_codes]
        time_effects += time_step
        residual = max(_scaled_max(group_step, scale), _scaled_max(time_step, scale))
        if residual < TWO_WAY_TOLERANCE:
            break
        # Solving after a full pass, not before it, keeps columns that the pass
        # already zeroed (entity constants) exactly zero instead of roundoff
        # that a later rank transform would blow up into signal.
        if n_iterations == 1 and min(n_groups, n_times) <= TWO_WAY_DIRECT_MAX_LEVELS:
            try:
                group_step, time_step = _solve_two_way_effects(
                    work, g_codes, t_codes, n_groups, n_times, w_fit
                )
            except LinAlgError:
                continue
            work -= group_step[g_codes]
            work -= time_step[t_codes]
            group_effects += group_step
            time_effects += time_step
    converged = bool(residual < TWO_WAY_TOLERANCE)
    if not converged:
        warnings.warn(
            f"within='two_way' demeaning stopped at the {TWO_WAY_MAX_ITERATIONS}-pass "
            f"cap with a scaled level-mean residual of {residual:.3e}, above the "
            f"{TWO_WAY_TOLERANCE:.0e} tolerance; the entity and time effects are not "
            "fully separated. This usually means the panel splits into weakly "
            "connected entity/time components -- check for entities or periods that "
            "barely overlap the rest of the panel, or use within='groups'",
            UserWarning,
            stacklevel=2,
        )
    return WithinTransform(
        mode="two_way",
        group_index=group_index,
        group_effects_X=np.ascontiguousarray(group_effects[:, :-1]),
        group_effects_y=np.ascontiguousarray(group_effects[:, -1]),
        grand_mean_X=np.ascontiguousarray(grand_X, dtype=np.float64),
        grand_mean_y=float(grand_y),
        time_index=time_index,
        time_effects_X=np.ascontiguousarray(time_effects[:, :-1]),
        time_effects_y=np.ascontiguousarray(time_effects[:, -1]),
        n_iterations=int(n_iterations),
        converged=converged,
        max_residual=float(residual),
    )


def fit_transform_within(
    mode: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    time: np.ndarray | None,
    sample_weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, WithinTransform]:
    """Fit on these rows and return the demeaned training matrices."""
    fitted = fit_within_transform(mode, X, y, groups, time, sample_weight)
    X_out, y_out = fitted.transform(X, y, groups, time)
    if fitted.mode == "two_way":
        # Ranks amplify subtraction roundoff in fully absorbed columns. Test
        # whole columns on fit rows only, leaving held-out transforms alone.
        positive = np.asarray(sample_weight, dtype=np.float64).reshape(-1) > 0.0
        # A constant offset must not raise the cutoff for genuine variation.
        for raw, out, mean in (
            (X, X_out, fitted.grand_mean_X),
            (y, y_out[:, None], fitted.grand_mean_y),
        ):
            values = np.asarray(raw, dtype=np.float64).reshape(out.shape)
            scale = np.max(np.abs(values[positive] - mean), axis=0)
            peak = np.max(np.abs(out[positive]), axis=0)
            absorbed = peak <= 16 * np.finfo(np.float64).eps * scale
            out[np.ix_(positive, absorbed)] = 0.0
    return X_out, y_out, fitted


def restore_feature_matrix(template, values: np.ndarray):
    """Re-wrap a demeaned array as the caller's DataFrame or ndarray."""
    if isinstance(template, pd.DataFrame):
        return pd.DataFrame(values, index=template.index, columns=template.columns)
    return values


def as_float_feature_matrix(X) -> tuple[np.ndarray, object]:
    """Return a finite-capable float64 copy plus the original container."""
    reject_datetime_like_features(X)
    if isinstance(X, pd.DataFrame):
        try:
            values = X.to_numpy(dtype=np.float64, copy=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "within requires a numeric feature matrix after encoding"
            ) from exc
        return values, X
    values = np.asarray(X, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError("X must be a 2D feature matrix")
    return np.array(values, dtype=np.float64, copy=True), X


def group_level_design(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    sample_weight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse rows to one weighted-mean observation per entity.

    Empty-mass entities are dropped. This is the between-entity table used
    for ``between_relevance`` under both ``groups`` and ``two_way``.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    w = _positive_weights(sample_weight, X_arr.shape[0])
    mask = w > 0.0
    X_arr = X_arr[mask]
    y_arr = y_arr[mask]
    w = w[mask]
    group_index, codes = _factorize(np.asarray(groups).reshape(-1)[mask], label="groups")
    wsum = np.bincount(codes, weights=w, minlength=len(group_index)).astype(np.float64)
    keep = wsum > 0.0
    X_g = _level_means(X_arr, codes, len(group_index), w)[keep]
    y_g = _level_means(y_arr, codes, len(group_index), w)[keep]
    w_g = wsum[keep]
    return (
        np.ascontiguousarray(X_g, dtype=np.float64),
        np.ascontiguousarray(y_g, dtype=np.float64),
        np.ascontiguousarray(w_g, dtype=np.float64),
    )

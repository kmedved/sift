"""Cross-fitted automatic-k selectors in Gaussian-copula space."""

from __future__ import annotations

from dataclasses import replace
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import digamma
from sklearn.model_selection import GroupKFold, KFold

from sift.estimators.copula import (
    weighted_corr_with_vector,
    weighted_correlation_matrix,
    weighted_rank_gauss_1d,
    weighted_rank_gauss_2d,
)
from sift.selection.auto_k import (
    AutoKConfig,
    _group_split_codes,
    choose_k_from_score_curve,
    validate_auto_k_config,
    with_effective_k_bounds,
)
from sift.selection.auto_k_config import check_auto_k_seed
from sift.selection.auto_k_core import (
    build_score_curve_diagnostics,
    split_weights,
    time_holdout_split,
)
from sift.selection.cefsplus import (
    _gaussian_jmi_select,
    _gaussian_mrmr_select,
    cefsplus_loop_with_objective,
)
from sift.selection.conditioning import omitted_conditioning
from sift.selection.within import (
    UnseenWithinLevelTally,
    reject_impossible_within_split,
    warn_unseen_within_validation_levels,
)


def _reject_curve_conditioning(include, exclude, candidates, *, name: str) -> None:
    if omitted_conditioning(include, exclude, candidates):
        return
    raise ValueError(
        f"{name} does not support include/exclude/candidates; those "
        "arguments are not applied to fold paths. Omit them. High-level "
        "selectors reject the same combination."
    )
from sift.selection.panel import local_corr_panel, local_standardize, score_path_from_corr


def _cache_target_ranks(cache, y) -> np.ndarray:
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    if y_arr.shape[0] != cache.n_rows_original:
        raise ValueError("y length must match the cache's original row count")
    y_cache = y_arr[np.asarray(cache.row_idx, dtype=np.int64)]
    return weighted_rank_gauss_1d(y_cache, cache.sample_weight)


def _cache_aligned_metadata(cache, values, name: str):
    if values is None:
        return None
    arr = np.asarray(values).reshape(-1)
    n_cache = int(cache.Z.shape[0])
    if arr.shape[0] == n_cache:
        return arr
    if arr.shape[0] == int(cache.n_rows_original):
        return arr[np.asarray(cache.row_idx, dtype=np.int64)]
    raise ValueError(
        f"{name} has {arr.shape[0]} rows; expected cache rows ({n_cache}) "
        f"or original rows ({cache.n_rows_original})"
    )


def _kish_n_eff(w: np.ndarray) -> float:
    w_arr = np.asarray(w, dtype=np.float64).reshape(-1)
    denom = float(np.sum(w_arr * w_arr))
    return float(np.sum(w_arr) ** 2 / denom) if denom > 0.0 else float("nan")


def _fold_splits(
    n_rows: int,
    config: AutoKConfig,
    *,
    groups=None,
    time=None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if config.strategy == "time_holdout":
        if time is None:
            raise ValueError(f"{config.k_method} with strategy='time_holdout' requires time")
        train_idx, val_idx = time_holdout_split(np.asarray(time).reshape(-1), config.val_frac)
        return [(train_idx.astype(np.int64), val_idx.astype(np.int64))]

    if config.strategy == "group_cv":
        if groups is None:
            raise ValueError(f"{config.k_method} with strategy='group_cv' requires groups")
        group_codes = _group_split_codes(groups)
        n_unique = len(np.unique(group_codes))
        n_splits = min(int(config.xfit_folds), n_unique)
        if n_splits < 2:
            raise ValueError(f"group_cv requires at least 2 groups, got {n_unique}")
        splitter = GroupKFold(n_splits=n_splits)
        return [
            (train.astype(np.int64), val.astype(np.int64))
            for train, val in splitter.split(np.arange(n_rows), groups=group_codes)
        ]

    if config.strategy == "kfold":
        n_splits = min(int(config.xfit_folds), int(n_rows))
        if n_splits < 2:
            raise ValueError(f"kfold requires at least 2 rows, got {n_rows}")
        check_auto_k_seed(config)
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=int(config.random_state))
        return [
            (train.astype(np.int64), val.astype(np.int64))
            for train, val in splitter.split(np.arange(n_rows))
        ]

    raise ValueError(f"Unknown strategy: {config.strategy!r}")


def _select_local_path(panel, method: str, max_k: int, block_members=None) -> np.ndarray:
    if block_members is not None and any(len(np.asarray(m)) > 1 for m in block_members):
        from sift.selection.cefsplus import (
            _gaussian_jmi_select_blocks,
            _gaussian_mrmr_select_blocks,
            cefsplus_block_loop,
        )

        cand_set = {int(v): i for i, v in enumerate(panel.cand)}
        panel_blocks = []
        for members in block_members:
            local = [cand_set[int(v)] for v in members if int(v) in cand_set]
            if local:
                panel_blocks.append(np.asarray(local, dtype=np.int64))
        if not panel_blocks:
            return np.empty(0, dtype=np.int64)
        k_actual = min(int(max_k), len(panel_blocks))
        if method == "cefsplus":
            sel_local, _obj, _picked = cefsplus_block_loop(
                panel.R, panel.r, k_actual, panel.rel, panel_blocks, want_objective=False
            )
            return np.asarray(sel_local, dtype=np.int64)
        if method in {"mrmr_quot", "mrmr_diff"}:
            sel_local, _picked = _gaussian_mrmr_select_blocks(
                panel.R,
                panel.rel,
                k_actual,
                use_quotient=method == "mrmr_quot",
                block_members=panel_blocks,
            )
            return np.asarray(sel_local, dtype=np.int64)
        if method in {"jmi", "jmim"}:
            sel_local, _picked = _gaussian_jmi_select_blocks(
                panel.R,
                panel.r,
                panel.rel,
                k_actual,
                use_min=method == "jmim",
                block_members=panel_blocks,
            )
            return np.asarray(sel_local, dtype=np.int64)
        raise ValueError(f"Unknown Gaussian selector method: {method!r}")
    k_actual = min(int(max_k), len(panel.cand))
    if k_actual <= 0:
        return np.empty(0, dtype=np.int64)
    if method == "cefsplus":
        local_path, _objective = cefsplus_loop_with_objective(
            panel.R,
            panel.r,
            k_actual,
            panel.rel,
        )
        return np.asarray(local_path, dtype=np.int64)
    if method in {"mrmr_quot", "mrmr_diff"}:
        return _gaussian_mrmr_select(
            panel.R,
            panel.rel,
            k_actual,
            use_quotient=method == "mrmr_quot",
        ).astype(np.int64)
    if method in {"jmi", "jmim"}:
        return _gaussian_jmi_select(
            panel.R,
            panel.r,
            panel.rel,
            k_actual,
            use_min=method == "jmim",
        ).astype(np.int64)
    raise ValueError(f"Unknown Gaussian selector method: {method!r}")


def _local_step_ends(local_path: np.ndarray, panel, block_members) -> list[int]:
    """End indices (1-based) of each additional block along a local path."""
    path = np.asarray(local_path, dtype=np.int64)
    if path.size == 0:
        return []
    if block_members is None or all(len(np.asarray(m)) <= 1 for m in block_members):
        return list(range(1, int(path.size) + 1))
    owner: dict[int, int] = {}
    for bidx, members in enumerate(block_members):
        member_set = {int(v) for v in np.asarray(members, dtype=np.int64)}
        for loc in member_set:
            owner[int(loc)] = bidx
    ends: list[int] = []
    i = 0
    n = int(path.size)
    while i < n:
        valid = int(panel.cand[int(path[i])])
        bidx = owner.get(valid)
        if bidx is None:
            i += 1
            ends.append(i)
            continue
        member_set = {int(v) for v in np.asarray(block_members[bidx], dtype=np.int64)}
        take = 0
        while i + take < n and int(panel.cand[int(path[i + take])]) in member_set:
            take += 1
        i += max(take, 1)
        ends.append(i)
    return ends


def _validation_corr_for_path(
    Z_val: np.ndarray,
    zy_val: np.ndarray,
    w_val: np.ndarray,
    path: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if path.size == 0:
        return np.empty((0, 0), dtype=np.float64), np.empty(0, dtype=np.float64)
    Z_path = local_standardize(Z_val[:, path], w_val)
    zy_path = local_standardize(zy_val, w_val).reshape(-1)
    R_val = weighted_correlation_matrix(Z_path, w_val, backend="blas")
    # The correlation helper forces a unit diagonal. A zero validation
    # column contributes nothing to the prediction, including its square.
    np.fill_diagonal(R_val, np.any(Z_path, axis=0))
    r_val = weighted_corr_with_vector(Z_path, zy_path, w_val)
    return np.ascontiguousarray(R_val, dtype=np.float64), np.asarray(r_val, dtype=np.float64)


def _xfit_scores(
    objective_val: np.ndarray,
    *,
    n_eff_val: float,
    df_increments: np.ndarray | None = None,
) -> np.ndarray:
    n_steps = len(objective_val)
    if df_increments is None:
        df_increments = np.ones(n_steps, dtype=np.float64)
    df_increments = np.asarray(df_increments, dtype=np.float64).reshape(-1)
    if df_increments.size != n_steps:
        df_increments = np.ones(n_steps, dtype=np.float64)
    cum_df = np.cumsum(np.maximum(df_increments, 0.0))
    max_d = int(np.floor(cum_df[-1])) if n_steps else 0
    if max_d <= 0:
        return np.full(n_steps, np.nan, dtype=np.float64)
    ks = np.arange(1, max_d + 1, dtype=np.float64)
    nu = n_eff_val - ks - 1.0
    drift_1d = np.zeros(max_d, dtype=np.float64)
    valid = nu > 0.0
    if bool(np.any(valid)):
        drift_1d[valid] = digamma((nu[valid] + 1.0) / 2.0) - digamma(nu[valid] / 2.0)
    drift_cum_1d = np.cumsum(drift_1d)
    out = np.full(n_steps, np.nan, dtype=np.float64)
    for t in range(n_steps):
        dim = int(np.floor(cum_df[t]))
        if dim <= 0 or dim > max_d or not np.isfinite(objective_val[t]):
            continue
        if nu[dim - 1] <= 0.0:
            continue
        out[t] = float(objective_val[t] - drift_cum_1d[dim - 1])
    return out


def _solve_beta(R: np.ndarray, r: np.ndarray, ridge: float) -> np.ndarray:
    k = len(r)
    if k == 0:
        return np.empty(0, dtype=np.float64)
    base = np.asarray(R, dtype=np.float64)
    lam = float(ridge)
    for attempt in range(5):
        try:
            return np.linalg.solve(base + lam * np.eye(k), r)
        except np.linalg.LinAlgError:
            lam = max(1e-8, 10.0 * (lam if lam > 0.0 else 1e-8))
            if attempt == 0:
                warnings.warn(
                    "gaussian_cv train correlation solve was singular; increasing ridge.",
                    UserWarning,
                    stacklevel=5,
                )
    return np.linalg.pinv(base + lam * np.eye(k)) @ r


def _gaussian_cv_scores(
    R_train: np.ndarray,
    r_train: np.ndarray,
    R_val: np.ndarray,
    r_val: np.ndarray,
    *,
    ridge: float,
) -> np.ndarray:
    L = len(r_train)
    out = np.full(L, np.nan, dtype=np.float64)
    if L == 0:
        return out
    A = np.asarray(R_train, dtype=np.float64) + float(ridge) * np.eye(L)
    lam_extra = 0.0
    chol = None
    for attempt in range(5):
        try:
            chol = np.linalg.cholesky(A + lam_extra * np.eye(L))
            break
        except np.linalg.LinAlgError:
            lam_extra = max(1e-8, 10.0 * (lam_extra if lam_extra > 0.0 else 1e-8))
            if attempt == 0:
                warnings.warn(
                    "gaussian_cv train correlation Cholesky was singular; increasing ridge.",
                    UserWarning,
                    stacklevel=4,
                )
    if chol is None:
        for k in range(1, L + 1):
            beta = _solve_beta(R_train[:k, :k], r_train[:k], float(ridge) + lam_extra)
            out[k - 1] = float(
                1.0
                - 2.0 * float(beta @ r_val[:k])
                + float(beta @ R_val[:k, :k] @ beta)
            )
        return out

    for k in range(1, L + 1):
        Lk = chol[:k, :k]
        z = solve_triangular(Lk, r_train[:k], lower=True, check_finite=False)
        beta = solve_triangular(Lk.T, z, lower=False, check_finite=False)
        out[k - 1] = float(
            1.0
            - 2.0 * float(beta @ r_val[:k])
            + float(beta @ R_val[:k, :k] @ beta)
        )
    return out


def _fold_score_arrays(
    cache,
    y,
    *,
    config: AutoKConfig,
    groups=None,
    time=None,
    top_m: int,
    corr_prune,
    method: str,
    score_kind: str,
    within: str | None = None,
    within_X=None,
    within_y=None,
    feature_blocks=None,
    onehot_raw_X=None,
    onehot_cat_features=None,
    onehot_max_levels=32,
    onehot_raw_blocks=None,
    unsupervised_encoding=None,
    unsupervised_raw_X=None,
    unsupervised_cat_features=None,
    unsupervised_encoding_weight=None,
    unsupervised_encoding_weight_explicit=False,
) -> tuple[list[np.ndarray], dict]:
    from sift.selection.knockoff_filter import (
        _reject_duplicate_feature_names,
        _validate_prebuilt_cache_structure,
    )

    validate_auto_k_config(config)
    _validate_prebuilt_cache_structure(cache)
    _reject_duplicate_feature_names(cache)
    if config.xfit_mode != "shared_z":
        raise ValueError(
            f"{config.k_method} xfit_mode='exact' requires fold-local cache rebuilding; "
            "function-style cache orchestration currently supports xfit_mode='shared_z'."
        )
    if score_kind not in {"xfit_objective", "gaussian_cv"}:
        raise ValueError("score_kind must be 'xfit_objective' or 'gaussian_cv'")

    Z = np.asarray(cache.Z)
    base_w = np.asarray(cache.sample_weight, dtype=np.float64).reshape(-1)
    if Z.shape[0] != base_w.shape[0]:
        raise ValueError("cache sample weights must match cache rows")
    zy = _cache_target_ranks(cache, y)
    groups_cache = _cache_aligned_metadata(cache, groups, "groups")
    time_cache = _cache_aligned_metadata(cache, time, "time")
    reject_impossible_within_split(
        within,
        k_method=config.k_method,
        strategy=config.strategy,
    )
    splits = _fold_splits(Z.shape[0], config, groups=groups_cache, time=time_cache)
    X_fold = None
    y_fold = None
    # One tally for the whole call so partial level overlap warns once, not
    # once per fold.
    within_tally = (
        None if within is None else UnseenWithinLevelTally(strategy=config.strategy)
    )
    if within is not None:
        if within_X is None or within_y is None:
            raise ValueError("within fold scoring requires the encoded pre-rank matrix")
        from sift.selection.within import as_float_feature_matrix

        X_raw, _template = as_float_feature_matrix(within_X)
        y_raw = np.asarray(within_y, dtype=np.float64).reshape(-1)
        row_idx = np.asarray(cache.row_idx, dtype=np.int64)
        valid_cols = np.asarray(cache.valid_cols, dtype=np.int64)
        if X_raw.shape[0] != int(cache.n_rows_original):
            raise ValueError("within_X rows must match the cache original row count")
        if y_raw.shape[0] != int(cache.n_rows_original):
            raise ValueError("within_y length must match the cache original row count")
        X_fold = X_raw[row_idx][:, valid_cols]
        y_fold = y_raw[row_idx]

    fold_scores: list[np.ndarray] = []
    fold_limits: list[int] = []
    fold_n_eff: list[float] = []
    onehot_block_members = None
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        w_train = split_weights(base_w, train_idx, f"{score_kind} train fold {fold_idx}")
        w_val = split_weights(base_w, val_idx, f"{score_kind} validation fold {fold_idx}")
        n_eff_val = _kish_n_eff(w_val)
        stat_limit = max(0, int(np.floor(n_eff_val)) - 2)
        if stat_limit <= 0:
            fold_scores.append(np.empty(0, dtype=np.float64))
            fold_limits.append(0)
            fold_n_eff.append(n_eff_val)
            continue

        if unsupervised_raw_X is not None and unsupervised_encoding in {
            "ordinal",
            "frequency",
        }:
            from sift._unsupervised_cat import UnsupervisedCatEncoder

            orig_idx = np.asarray(cache.row_idx, dtype=np.int64)
            orig_train = orig_idx[train_idx]
            orig_val = orig_idx[val_idx]
            raw = unsupervised_raw_X
            if not isinstance(raw, pd.DataFrame):
                raise TypeError("unsupervised_raw_X must be a pandas DataFrame")
            cols = list(unsupervised_cat_features or [])
            if not cols:
                cols = raw.select_dtypes(
                    include=["object", "category", "string"]
                ).columns.tolist()
            orig_w = np.ones(int(cache.n_rows_original), dtype=np.float64)
            if unsupervised_encoding_weight_explicit:
                if unsupervised_encoding_weight is not None:
                    supplied = np.asarray(unsupervised_encoding_weight, dtype=np.float64).reshape(-1)
                    if supplied.size == int(cache.n_rows_original):
                        orig_w = supplied
                    elif orig_idx.size and supplied.size == orig_idx.size:
                        orig_w[orig_idx] = supplied
            elif cache.sample_weight is not None and orig_idx.size:
                orig_w[orig_idx] = np.asarray(cache.sample_weight, dtype=np.float64)
            enc = UnsupervisedCatEncoder(cols, method=unsupervised_encoding)
            enc.fit(raw.iloc[orig_train], sample_weight=orig_w[orig_train])
            X_tr = np.asarray(enc.transform(raw.iloc[orig_train]), dtype=np.float64)
            X_va = np.asarray(enc.transform(raw.iloc[orig_val]), dtype=np.float64)
            y_src = within_y if within_y is not None else y
            y_orig = np.asarray(y_src, dtype=np.float64).reshape(-1)
            if y_orig.shape[0] == int(cache.n_rows_original):
                y_tr = y_orig[orig_train]
                y_va = y_orig[orig_val]
            else:
                y_tr = y_orig[train_idx]
                y_va = y_orig[val_idx]
            if within is not None:
                from sift.selection.within import (
                    fit_transform_within,
                    require_seen_within_validation_levels,
                )

                g_tr = None if groups_cache is None else groups_cache[train_idx]
                g_va = None if groups_cache is None else groups_cache[val_idx]
                t_tr = None if time_cache is None else time_cache[train_idx]
                t_va = None if time_cache is None else time_cache[val_idx]
                X_tr, y_tr, fitted = fit_transform_within(within, X_tr, y_tr, g_tr, t_tr, w_train)
                require_seen_within_validation_levels(
                    fitted, g_va, t_va, tally=within_tally
                )
                X_va, y_va = fitted.transform(X_va, y_va, g_va, t_va)
            valid_cols = np.asarray(cache.valid_cols, dtype=np.int64)
            if valid_cols.size:
                X_tr = X_tr[:, valid_cols]
                X_va = X_va[:, valid_cols]
            Z_train = weighted_rank_gauss_2d(X_tr, w_train, n_jobs=1, rank_backend="serial")
            zy_train = weighted_rank_gauss_1d(y_tr, w_train)
            Z_val = weighted_rank_gauss_2d(X_va, w_val, n_jobs=1, rank_backend="serial")
            zy_val = weighted_rank_gauss_1d(y_va, w_val)
        elif onehot_raw_X is not None:
            from sift._preprocess import OneHotBlockEncoder, validate_onehot_max_levels

            orig_idx = np.asarray(cache.row_idx, dtype=np.int64)
            orig_train = orig_idx[train_idx]
            orig_val = orig_idx[val_idx]
            raw = onehot_raw_X
            if not isinstance(raw, pd.DataFrame):
                raise TypeError("onehot_raw_X must be a pandas DataFrame")
            cols = list(onehot_cat_features or [])
            if not cols:
                cols = raw.select_dtypes(
                    include=["object", "category", "string"]
                ).columns.tolist()
            orig_w = np.ones(int(cache.n_rows_original), dtype=np.float64)
            if cache.sample_weight is not None and orig_idx.size:
                orig_w[orig_idx] = np.asarray(cache.sample_weight, dtype=np.float64)
            enc = OneHotBlockEncoder(
                cols, max_levels=validate_onehot_max_levels(onehot_max_levels)
            )
            enc.fit(raw.iloc[orig_train], sample_weight=orig_w[orig_train])
            X_tr = np.asarray(enc.transform(raw.iloc[orig_train]), dtype=np.float64)
            X_va = np.asarray(enc.transform(raw.iloc[orig_val]), dtype=np.float64)
            y_orig = np.asarray(y, dtype=np.float64).reshape(-1)
            if y_orig.shape[0] == int(cache.n_rows_original):
                y_tr = y_orig[orig_train]
                y_va = y_orig[orig_val]
            else:
                y_tr = y_orig[train_idx]
                y_va = y_orig[val_idx]
            Z_train = weighted_rank_gauss_2d(X_tr, w_train, n_jobs=1, rank_backend="serial")
            zy_train = weighted_rank_gauss_1d(y_tr, w_train)
            Z_val = weighted_rank_gauss_2d(X_va, w_val, n_jobs=1, rank_backend="serial")
            zy_val = weighted_rank_gauss_1d(y_va, w_val)
            from sift.selection.blocks import compose_raw_blocks_through_onehot

            raw_blocks = None
            if onehot_raw_blocks is not None:
                raw_blocks = onehot_raw_blocks
            elif feature_blocks is not None:
                from sift.selection.blocks import resolve_feature_blocks

                try:
                    raw_blocks = resolve_feature_blocks(
                        feature_blocks,
                        feature_names=list(raw.columns),
                        named=True,
                    )
                except ValueError:
                    raw_blocks = None
            composed = compose_raw_blocks_through_onehot(
                raw_blocks,
                raw_names=list(raw.columns),
                encoded_names=list(enc.output_names_),
                parents=list(enc.output_parents_),
            )
            onehot_block_members = [
                np.asarray(members, dtype=np.int64) for members in composed.members
            ]
        elif within is not None:
            from sift.selection.within import (
                fit_transform_within,
                require_seen_within_validation_levels,
            )

            X_tr, y_tr = X_fold[train_idx], y_fold[train_idx]
            X_va, y_va = X_fold[val_idx], y_fold[val_idx]
            g_tr = None if groups_cache is None else groups_cache[train_idx]
            g_va = None if groups_cache is None else groups_cache[val_idx]
            t_tr = None if time_cache is None else time_cache[train_idx]
            t_va = None if time_cache is None else time_cache[val_idx]
            X_tr, y_tr, fitted = fit_transform_within(within, X_tr, y_tr, g_tr, t_tr, w_train)
            require_seen_within_validation_levels(fitted, g_va, t_va, tally=within_tally)
            X_va, y_va = fitted.transform(X_va, y_va, g_va, t_va)
            Z_train = weighted_rank_gauss_2d(X_tr, w_train, n_jobs=1, rank_backend="serial")
            zy_train = weighted_rank_gauss_1d(y_tr, w_train)
            Z_val = weighted_rank_gauss_2d(X_va, w_val, n_jobs=1, rank_backend="serial")
            zy_val = weighted_rank_gauss_1d(y_va, w_val)
        else:
            Z_train = Z[train_idx]
            zy_train = zy[train_idx]
            Z_val = Z[val_idx]
            zy_val = zy[val_idx]
        block_members = None
        if onehot_raw_X is not None:
            block_members = onehot_block_members
        elif feature_blocks is not None:
            from sift.selection.blocks import map_blocks_to_valid, resolve_feature_blocks
            from sift.selection.conditioning import named_feature_space

            cache_names = list(cache.feature_names) if cache.feature_names is not None else [
                f"x{i}"
                for i in range(int(np.max(cache.valid_cols)) + 1 if len(cache.valid_cols) else 0)
            ]
            named = named_feature_space(
                cache.feature_names,
                synthetic=bool(getattr(cache, "feature_names_are_synthetic", False))
                or cache.feature_names is None,
            )
            blocks = resolve_feature_blocks(
                feature_blocks, feature_names=cache_names, named=named
            )
            if blocks is not None:
                _ids, block_members = map_blocks_to_valid(blocks, cache.valid_cols)
        panel = local_corr_panel(
            Z_train,
            zy_train,
            w_train,
            top_m=top_m,
            corr_prune=corr_prune,
            method=method,
            local_standardize=True,
            block_members=block_members,
        )
        local_path = _select_local_path(
            panel, method, min(int(config.max_k), stat_limit), block_members=block_members
        )
        if local_path.size == 0:
            fold_scores.append(np.empty(0, dtype=np.float64))
            fold_limits.append(0)
            fold_n_eff.append(n_eff_val)
            continue

        path = np.asarray(panel.cand[local_path], dtype=np.int64)
        step_ends = _local_step_ends(local_path, panel, block_members)
        use_block_rank = block_members is not None and any(
            len(np.asarray(members)) > 1 for members in block_members
        )
        keep: list[int] = []
        kept_incs: list[float] = []
        if use_block_rank:
            from sift.selection.blocks import weighted_copula_design_rank

            prev_rank = 0
            for end in step_ends:
                if end > path.size:
                    continue
                rnk = weighted_copula_design_rank(Z_train[:, path[:end]], w_train)
                if rnk > stat_limit:
                    continue
                keep.append(int(end))
                kept_incs.append(float(max(rnk - prev_rank, 0)))
                prev_rank = rnk
        else:
            keep = [end for end in step_ends if end <= min(path.size, stat_limit)]
            kept_incs = np.diff(np.concatenate(([0], keep))).astype(np.float64).tolist()
        if not keep:
            fold_scores.append(np.empty(0, dtype=np.float64))
            fold_limits.append(0)
            fold_n_eff.append(n_eff_val)
            continue
        L = int(keep[-1])
        path = path[:L]
        local_path = local_path[:L]
        R_train = np.ascontiguousarray(panel.R[np.ix_(local_path, local_path)], dtype=np.float64)
        r_train = np.asarray(panel.r[local_path], dtype=np.float64)
        R_val, r_val = _validation_corr_for_path(Z_val, zy_val, w_val, path)
        objective_val = score_path_from_corr(R_val, r_val)
        step_idx = np.asarray(keep, dtype=np.int64) - 1
        objective_steps = np.asarray(objective_val, dtype=np.float64)[step_idx]
        df_inc = np.asarray(kept_incs, dtype=np.float64)
        if score_kind == "xfit_objective":
            scores = _xfit_scores(
                objective_steps, n_eff_val=n_eff_val, df_increments=df_inc
            )
        else:
            cv_full = _gaussian_cv_scores(
                R_train,
                r_train,
                R_val,
                r_val,
                ridge=float(config.xfit_ridge),
            )
            scores = np.asarray(cv_full, dtype=np.float64)[step_idx]
        fold_scores.append(scores)
        fold_limits.append(int(len(scores)))
        fold_n_eff.append(n_eff_val)

    warn_unseen_within_validation_levels(within_tally)

    extra = {
        "xfit_mode": config.xfit_mode,
        "xfit_folds": len(splits),
        "fold_max_k": tuple(fold_limits),
        "fold_n_eff": tuple(float(v) for v in fold_n_eff),
    }
    return fold_scores, extra


def _curve_from_fold_scores(
    fold_scores: list[np.ndarray],
    config: AutoKConfig,
    *,
    extra: dict,
    score_kind: str,
) -> pd.DataFrame:
    healthy_scores = [
        np.asarray(scores, dtype=np.float64)
        for scores in fold_scores
        if len(scores) > 0 and bool(np.isfinite(scores).any())
    ]
    dropped = len(fold_scores) - len(healthy_scores)
    if dropped and len(healthy_scores) >= 2:
        warnings.warn(
            f"{score_kind} dropped {dropped} degenerate fold(s) with no finite scores.",
            UserWarning,
            stacklevel=3,
        )
    elif dropped and len(healthy_scores) < 2:
        warnings.warn(
            f"{score_kind} has only {len(healthy_scores)} healthy fold(s) after dropping "
            "degenerate folds; falling back to the method floor.",
            UserWarning,
            stacklevel=3,
        )
        diag = pd.DataFrame()
        diag.attrs["stopped_by"] = "degenerate_folds"
        diag.attrs["healthy_folds"] = len(healthy_scores)
        diag.attrs["dropped_folds"] = dropped
        return diag
    if not healthy_scores:
        diag = pd.DataFrame()
        diag.attrs["stopped_by"] = "degenerate_folds"
        diag.attrs["healthy_folds"] = 0
        diag.attrs["dropped_folds"] = dropped
        return diag
    max_common = min((len(scores) for scores in healthy_scores), default=0)
    if max_common <= 0:
        diag = pd.DataFrame()
        diag.attrs["stopped_by"] = "degenerate_folds"
        diag.attrs["healthy_folds"] = len(healthy_scores)
        diag.attrs["dropped_folds"] = dropped
        return diag
    min_k = max(1, min(int(config.min_k), max_common))
    split_scores = {
        k: [float(scores[k - 1]) for scores in healthy_scores]
        for k in range(min_k, max_common + 1)
    }
    diag = build_score_curve_diagnostics(list(range(min_k, max_common + 1)), split_scores)
    diag["score_kind"] = score_kind
    diag["xfit_mode"] = extra["xfit_mode"]
    diag["xfit_folds"] = len(healthy_scores)
    diag["fold_max_k"] = (extra["fold_max_k"],) * len(diag)
    diag["fold_n_eff"] = (extra["fold_n_eff"],) * len(diag)
    diag["dropped_folds"] = dropped
    return diag


def xfit_objective_curves(
    cache,
    y,
    *,
    config: AutoKConfig,
    groups=None,
    time=None,
    top_m: int,
    corr_prune,
    method: str,
    within: str | None = None,
    within_X=None,
    within_y=None,
    feature_blocks=None,
    include=None,
    exclude=None,
    candidates=None,
    onehot_raw_X=None,
    onehot_cat_features=None,
    onehot_max_levels=32,
    onehot_raw_blocks=None,
    unsupervised_encoding=None,
    unsupervised_raw_X=None,
    unsupervised_cat_features=None,
    unsupervised_encoding_weight=None,
    unsupervised_encoding_weight_explicit=False,
) -> pd.DataFrame:
    """Return a cross-fitted, drift-debiased objective score curve.

    This is the curve half of ``AutoKConfig(k_method="xfit_objective")``: the
    honest version of the objective path, at correlation-math cost. Each fold
    builds its own greedy path on fold-train rows, scores that path's
    objective on fold-validation rows, and subtracts the exact Gaussian null
    drift so that a null step contributes about zero instead of a positive
    bias. It is a discovery-flavored curve -- it measures conditional
    *information*, with no downstream model, metric, or hyperparameter -- and
    it is dense in k, so every prefix length is scored. It is experimental:
    the Auto-K v2 campaign failed it for automatic sizing.

    Parameters
    ----------
    cache : FeatureCache
        Prebuilt Gaussian-copula cache from ``build_cache``. Duplicate
        non-synthetic feature names are rejected and the cache weights must
        match the cache rows.
    y : array-like of shape (n_rows_original,)
        Target aligned to the original rows, not to the cached subsample.
    config : AutoKConfig
        Must have ``k_method='xfit_objective'`` and ``xfit_mode='shared_z'``.
        Reads ``strategy``, ``xfit_folds``, ``val_frac`` (time holdout),
        ``random_state`` (shuffled k-fold), ``min_k``, and ``max_k``.
    groups : array-like, optional
        Group labels, accepted either at cache-row length or at original-row
        length. Required for ``strategy='group_cv'``.
    time : array-like, optional
        Row timestamps, accepted at either length. Required for
        ``strategy='time_holdout'``.
    top_m : int
        Screening width for each fold-local candidate panel.
    corr_prune : float, None, or {'auto'}
        Correlation-pruning threshold forwarded to the fold panel builder.
    method : {'cefsplus', 'mrmr_quot', 'mrmr_diff', 'jmi', 'jmim'}
        Greedy selector used to build each fold-train path.
    within : {'groups', 'two_way'} or None, default None
        Fold-local panel demeaning applied to the encoded pre-rank matrix
        before each fold's rank-Gaussian transform. Means are fit on
        training rows only.
    within_X : array-like or None, default None
        Encoded numeric matrix aligned to the cache's original rows. Required
        when ``within`` is set.
    within_y : array-like or None, default None
        Original target aligned to the cache's original rows. Required when
        ``within`` is set.
    feature_blocks : mapping, {"auto"} or None, default None
        Atomic column groups. Fold paths and scores use complete block
        prefixes. Identity maps reuse the column-step path.
    include : sequence or None, default None
        Not supported. Any supplied value, including an empty list, is
        rejected.
    exclude : sequence or None, default None
        Not supported. Any supplied value, including an empty list, is
        rejected.
    candidates : sequence or None, default None
        Not supported. Any supplied value, including an empty list, is
        rejected.
    onehot_raw_X : DataFrame or None, default None
        Original categorical frame for fold-local ``cat_encoding="onehot"``.
        When set, each fold fits dummy vocabulary on training rows only.
    onehot_cat_features : sequence or None, default None
        Raw categorical columns encoded from ``onehot_raw_X``.
    onehot_max_levels : int, default 32
        Cap forwarded to the fold-local one-hot encoder.
    onehot_raw_blocks : ResolvedBlocks or None, default None
        Raw-column blocks composed onto each fold's dummy columns.
    unsupervised_encoding : {'ordinal', 'frequency'} or None, default None
        When set with ``unsupervised_raw_X``, each fold fits this encoder on
        its training rows only. Every raw categorical column becomes one
        numeric column: ordinal codes ``0..C-1``, or the level's share of
        training weight (so levels of equal weight share a value), with
        levels unseen in the fold's training rows mapped to ``-1`` / ``0``.
        The fold then optionally applies ``within`` and scores the columns
        aligned to ``cache.valid_cols``; with ``feature_blocks`` a path step
        is a complete block, so one step can add several encoded columns.
    unsupervised_raw_X : DataFrame or None, default None
        Original categorical frame with ``n_rows_original`` rows. Required
        when ``unsupervised_encoding`` is set.
    unsupervised_cat_features : sequence or None, default None
        Raw categorical columns encoded from ``unsupervised_raw_X``. ``None``
        auto-detects object, category, and string columns.
    unsupervised_encoding_weight : ndarray of shape (n_rows_original,) or (n_cached,) or None, default None
        Encoding weights used only when
        ``unsupervised_encoding_weight_explicit`` is True. ``None`` then
        means unweighted fold maps. Ignored when the flag is False.
    unsupervised_encoding_weight_explicit : bool, default False
        If True, unsupervised fold maps use
        ``unsupervised_encoding_weight`` instead of cache sample weights.

    Returns
    -------
    curves : DataFrame
        Higher-is-better score curve with one row per k from the effective
        floor to the deepest depth common to all healthy folds:
        ``k``, ``score``, ``score_mean``, ``score_std``, ``score_se``,
        ``n_splits``, ``n_finite``, ``split_scores``, ``score_kind``
        (``'xfit_objective'``), ``xfit_mode``, ``xfit_folds``,
        ``fold_max_k``, ``fold_n_eff``, ``dropped_folds``, and ``debias``
        (True). On a degenerate run the frame is empty and
        ``curves.attrs`` carries ``stopped_by='degenerate_folds'``,
        ``healthy_folds``, and ``dropped_folds``.

    Raises
    ------
    ValueError
        If ``config.k_method`` is not ``'xfit_objective'``; if
        ``xfit_mode='exact'`` (fold-local cache rebuilding is not available
        from cache-only orchestration); if the requested strategy lacks its
        ``time`` or ``groups`` context, has fewer than two groups or rows, or
        is unknown; if ``groups``/``time`` match neither row count; if
        ``include``/``exclude``/``candidates`` are supplied; or if the
        cache fails its structural contract.

    Warns
    -----
    UserWarning
        When folds with no finite score are dropped, and when fewer than two
        healthy folds remain (an empty curve is returned so the caller falls
        back to its method floor).

    See Also
    --------
    select_k_xfit_objective : Turns this curve into a k.
    gaussian_cv_curves : Same folds and paths, predictive risk instead.
    compute_objective_for_path : In-sample objective on one full cache.

    Notes
    -----
    For fold ``f`` and step ``t`` the debias term is
    ``digamma((nu + 1)/2) - digamma(nu/2)`` with
    ``nu = n_eff_val - d - 1``. For genuine multi-member blocks ``d`` is the
    cumulative weighted copula rank of the prefix; no-block and identity
    maps keep the historical column-step ``d = t``. The fold is capped when
    that dimension exceeds ``floor(n_eff_val) - 2``, where ``n_eff_val`` is
    the Kish size of that fold's validation weights. ``xfit_mode='shared_z'`` keeps the
    full-cache marginal ranks and re-standardizes them inside each fold, so
    leakage is limited to the marginal transform having seen every row. Cost
    is ``folds x (panel + greedy + O(K^2) objective)`` with no model fits.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from sift import AutoKConfig, build_cache, xfit_objective_curves
    >>> rng = np.random.default_rng(0)
    >>> X = pd.DataFrame(rng.normal(size=(200, 6)), columns=list("abcdef"))
    >>> y = X["a"] + 0.7 * X["b"] + 0.2 * rng.normal(size=200)
    >>> cache = build_cache(X, compute_Rxx=True)
    >>> config = AutoKConfig(
    ...     k_method="xfit_objective",
    ...     strategy="kfold",
    ...     xfit_folds=3,
    ...     min_k=1,
    ...     max_k=4,
    ... )
    >>> curves = xfit_objective_curves(
    ...     cache,
    ...     y.to_numpy(),
    ...     config=config,
    ...     top_m=6,
    ...     corr_prune=None,
    ...     method="cefsplus",
    ... )
    >>> curves["k"].tolist()
    [1, 2, 3, 4]
    >>> curves["score_kind"].iloc[0], bool(curves["debias"].iloc[0])
    ('xfit_objective', True)
    >>> bool(curves["score_mean"].iloc[1] > curves["score_mean"].iloc[0])
    True
    """
    if config.k_method != "xfit_objective":
        raise ValueError("xfit_objective_curves requires AutoKConfig(k_method='xfit_objective')")
    _reject_curve_conditioning(
        include, exclude, candidates, name="xfit_objective_curves"
    )
    fold_scores, extra = _fold_score_arrays(
        cache,
        y,
        config=config,
        groups=groups,
        time=time,
        top_m=top_m,
        corr_prune=corr_prune,
        method=method,
        score_kind="xfit_objective",
        within=within,
        within_X=within_X,
        within_y=within_y,
        feature_blocks=feature_blocks,
        onehot_raw_X=onehot_raw_X,
        onehot_cat_features=onehot_cat_features,
        unsupervised_encoding=unsupervised_encoding,
        unsupervised_raw_X=unsupervised_raw_X,
        unsupervised_cat_features=unsupervised_cat_features,
        unsupervised_encoding_weight=unsupervised_encoding_weight,
        unsupervised_encoding_weight_explicit=unsupervised_encoding_weight_explicit,
        onehot_max_levels=onehot_max_levels,
        onehot_raw_blocks=onehot_raw_blocks,
    )
    diag = _curve_from_fold_scores(
        fold_scores,
        config,
        extra=extra,
        score_kind="xfit_objective",
    )
    if not diag.empty:
        diag["debias"] = True
    return diag


def gaussian_cv_curves(
    cache,
    y,
    *,
    config: AutoKConfig,
    groups=None,
    time=None,
    top_m: int,
    corr_prune,
    method: str,
    within: str | None = None,
    within_X=None,
    within_y=None,
    feature_blocks=None,
    include=None,
    exclude=None,
    candidates=None,
    onehot_raw_X=None,
    onehot_cat_features=None,
    onehot_max_levels=32,
    onehot_raw_blocks=None,
    unsupervised_encoding=None,
    unsupervised_raw_X=None,
    unsupervised_cat_features=None,
    unsupervised_encoding_weight=None,
    unsupervised_encoding_weight_explicit=False,
) -> pd.DataFrame:
    """Return a closed-form cross-validated Gaussian linear risk curve.

    This is the curve half of ``AutoKConfig(k_method="gaussian_cv")`` and of
    the ``AutoKConfig.predictive(...)`` preset. It reproduces the ``evaluate``
    semantics -- out-of-sample predictive risk against k -- without fitting a
    single sklearn model: in copula space the prefix model is linear, its
    coefficients come in closed form from the fold-train correlations, and its
    validation risk is a quadratic form in the fold-validation correlations.
    That makes it the predictive-sufficiency rule to reach for: honest
    fold-train paths, dense in k, no alpha noise, and a standard error worth
    trusting, which is why the parsimony rules (``one_se``, ``plateau``,
    ``tolerance``) are usable here.

    Parameters
    ----------
    cache : FeatureCache
        Prebuilt Gaussian-copula cache from ``build_cache``. Duplicate
        non-synthetic feature names are rejected and the cache weights must
        match the cache rows.
    y : array-like of shape (n_rows_original,)
        Target aligned to the original rows, not to the cached subsample.
    config : AutoKConfig
        Must have ``k_method='gaussian_cv'`` and ``xfit_mode='shared_z'``.
        Reads ``strategy``, ``xfit_folds``, ``xfit_ridge``, ``val_frac``
        (time holdout), ``random_state`` (shuffled k-fold), ``min_k``, and
        ``max_k``.
    groups : array-like, optional
        Group labels, accepted either at cache-row length or at original-row
        length. Required for ``strategy='group_cv'``.
    time : array-like, optional
        Row timestamps, accepted at either length. Required for
        ``strategy='time_holdout'``.
    top_m : int
        Screening width for each fold-local candidate panel.
    corr_prune : float, None, or {'auto'}
        Correlation-pruning threshold forwarded to the fold panel builder.
    method : {'cefsplus', 'mrmr_quot', 'mrmr_diff', 'jmi', 'jmim'}
        Greedy selector used to build each fold-train path.
    within : {'groups', 'two_way'} or None, default None
        Fold-local panel demeaning applied to the encoded pre-rank matrix
        before each fold's rank-Gaussian transform. Means are fit on
        training rows only.
    within_X : array-like or None, default None
        Encoded numeric matrix aligned to the cache's original rows. Required
        when ``within`` is set.
    within_y : array-like or None, default None
        Original target aligned to the cache's original rows. Required when
        ``within`` is set.
    feature_blocks : mapping, {"auto"} or None, default None
        Atomic column groups. Fold paths and scores use complete block
        prefixes. Identity maps reuse the column-step path.
    include : sequence or None, default None
        Not supported. Any supplied value, including an empty list, is
        rejected.
    exclude : sequence or None, default None
        Not supported. Any supplied value, including an empty list, is
        rejected.
    candidates : sequence or None, default None
        Not supported. Any supplied value, including an empty list, is
        rejected.
    onehot_raw_X : DataFrame or None, default None
        Original categorical frame for fold-local ``cat_encoding="onehot"``.
        When set, each fold fits dummy vocabulary on training rows only.
    onehot_cat_features : sequence or None, default None
        Raw categorical columns encoded from ``onehot_raw_X``.
    onehot_max_levels : int, default 32
        Cap forwarded to the fold-local one-hot encoder.
    onehot_raw_blocks : ResolvedBlocks or None, default None
        Raw-column blocks composed onto each fold's dummy columns.
    unsupervised_encoding : {'ordinal', 'frequency'} or None, default None
        When set with ``unsupervised_raw_X``, each fold fits this encoder on
        its training rows only. Every raw categorical column becomes one
        numeric column: ordinal codes ``0..C-1``, or the level's share of
        training weight (so levels of equal weight share a value), with
        levels unseen in the fold's training rows mapped to ``-1`` / ``0``.
        The fold then optionally applies ``within`` and scores the columns
        aligned to ``cache.valid_cols``; with ``feature_blocks`` a path step
        is a complete block, so one step can add several encoded columns.
    unsupervised_raw_X : DataFrame or None, default None
        Original categorical frame with ``n_rows_original`` rows. Required
        when ``unsupervised_encoding`` is set.
    unsupervised_cat_features : sequence or None, default None
        Raw categorical columns encoded from ``unsupervised_raw_X``. ``None``
        auto-detects object, category, and string columns.
    unsupervised_encoding_weight : ndarray of shape (n_rows_original,) or (n_cached,) or None, default None
        Encoding weights used only when
        ``unsupervised_encoding_weight_explicit`` is True. ``None`` then
        means unweighted fold maps. Ignored when the flag is False.
    unsupervised_encoding_weight_explicit : bool, default False
        If True, unsupervised fold maps use
        ``unsupervised_encoding_weight`` instead of cache sample weights.

    Returns
    -------
    curves : DataFrame
        Lower-is-better risk curve with one row per k from the effective floor
        to the deepest depth common to all healthy folds: ``k``, ``score``,
        ``score_mean``, ``score_std``, ``score_se``, ``n_splits``,
        ``n_finite``, ``split_scores``, ``score_kind`` (``'gaussian_cv'``),
        ``xfit_mode``, ``xfit_folds``, ``fold_max_k``, ``fold_n_eff``,
        ``dropped_folds``, ``proxy`` (``'gaussian_linear_copula'``), and
        ``xfit_ridge``. On a degenerate run the frame is empty and
        ``curves.attrs`` carries ``stopped_by='degenerate_folds'``,
        ``healthy_folds``, and ``dropped_folds``.

    Raises
    ------
    ValueError
        If ``config.k_method`` is not ``'gaussian_cv'``; if
        ``xfit_mode='exact'``; if the requested strategy lacks its ``time`` or
        ``groups`` context, has fewer than two groups or rows, or is unknown;
        if ``groups``/``time`` match neither row count; if
        ``include``/``exclude``/``candidates`` are supplied; or if the cache
        fails its structural contract.

    Warns
    -----
    UserWarning
        When the fold-train correlation matrix is singular and the ridge is
        increased (Cholesky first, then the per-k solve), when folds with no
        finite score are dropped, and when fewer than two healthy folds remain
        (an empty curve is returned).

    See Also
    --------
    select_k_gaussian_cv : Turns this curve into a k.
    xfit_objective_curves : Same folds and paths, information instead of risk.
    select_k_auto : The model-fitting ``evaluate`` rule this replaces.

    Notes
    -----
    Per fold, ``beta_k = (R_train[:k, :k] + lambda I)^-1 r_train[:k]`` and
    ``risk(k) = 1 - 2 beta_k' r_val[:k] + beta_k' R_val[:k, :k] beta_k``, the
    exact out-of-sample normalized MSE of the Gaussian-model predictor -- the
    population quantity a RidgeCV/RMSE curve estimates noisily. All k are
    obtained from one incremental Cholesky of the fold-train matrix, so the
    whole curve costs ``O(K^3/3)`` flops per fold; a singular matrix falls
    back to per-k solves with an inflated ridge. Each fold is capped at
    ``floor(n_eff_val) - 2`` in column steps, or weighted copula rank for
    genuine multi-member blocks. The proxy is copula-linear, so treat the
    curve as a well-behaved stand-in for, not a measurement of, a nonlinear
    downstream model.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from sift import AutoKConfig, build_cache, gaussian_cv_curves
    >>> rng = np.random.default_rng(0)
    >>> X = pd.DataFrame(rng.normal(size=(200, 6)), columns=list("abcdef"))
    >>> y = X["a"] + 0.7 * X["b"] + 0.2 * rng.normal(size=200)
    >>> cache = build_cache(X, compute_Rxx=True)
    >>> config = AutoKConfig(
    ...     k_method="gaussian_cv",
    ...     strategy="kfold",
    ...     xfit_folds=3,
    ...     min_k=1,
    ...     max_k=4,
    ... )
    >>> curves = gaussian_cv_curves(
    ...     cache,
    ...     y.to_numpy(),
    ...     config=config,
    ...     top_m=6,
    ...     corr_prune=None,
    ...     method="cefsplus",
    ... )
    >>> curves["k"].tolist()
    [1, 2, 3, 4]
    >>> curves["proxy"].iloc[0]
    'gaussian_linear_copula'
    >>> bool(curves["score_mean"].iloc[1] < curves["score_mean"].iloc[0])
    True
    """
    if config.k_method != "gaussian_cv":
        raise ValueError("gaussian_cv_curves requires AutoKConfig(k_method='gaussian_cv')")
    _reject_curve_conditioning(
        include, exclude, candidates, name="gaussian_cv_curves"
    )
    fold_scores, extra = _fold_score_arrays(
        cache,
        y,
        config=config,
        groups=groups,
        time=time,
        top_m=top_m,
        corr_prune=corr_prune,
        method=method,
        score_kind="gaussian_cv",
        within=within,
        within_X=within_X,
        within_y=within_y,
        feature_blocks=feature_blocks,
        onehot_raw_X=onehot_raw_X,
        onehot_cat_features=onehot_cat_features,
        unsupervised_encoding=unsupervised_encoding,
        unsupervised_raw_X=unsupervised_raw_X,
        unsupervised_cat_features=unsupervised_cat_features,
        unsupervised_encoding_weight=unsupervised_encoding_weight,
        unsupervised_encoding_weight_explicit=unsupervised_encoding_weight_explicit,
        onehot_max_levels=onehot_max_levels,
        onehot_raw_blocks=onehot_raw_blocks,
    )
    diag = _curve_from_fold_scores(
        fold_scores,
        config,
        extra=extra,
        score_kind="gaussian_cv",
    )
    if not diag.empty:
        diag["proxy"] = "gaussian_linear_copula"
        diag["xfit_ridge"] = float(config.xfit_ridge)
    return diag


def select_k_xfit_objective(
    curves: pd.DataFrame,
    config: AutoKConfig,
) -> tuple[int, pd.DataFrame]:
    """Select k from a cross-fitted objective curve.

    This is the selection half of ``AutoKConfig(k_method="xfit_objective")``,
    consuming the higher-is-better curve from ``xfit_objective_curves``.
    Because the curve measures debiased conditional information rather than
    predictive risk, this is a discovery-flavored sizing rule; a null-guard
    check refuses to name a k at all when the best fold-mean score is not
    distinguishable from zero. It is experimental for automatic sizing.

    Parameters
    ----------
    curves : DataFrame
        Score curve from ``xfit_objective_curves``, with at least ``k``,
        ``score_mean``, and ``score_se``. Higher is better.
    config : AutoKConfig
        Must have ``k_method='xfit_objective'``. Reads ``selection_rule`` and
        its tolerance fields, ``min_k``, and ``max_k``. ``selection_rule
        ='best'`` is deliberately upgraded to ``'one_se'`` here, since
        fold-level curves give a usable standard error and the raw argmax of a
        flat curve is close to a coin flip; the request is preserved in
        ``selection_rule_requested``.

    Returns
    -------
    selected_k : int
        Selected prefix length. ``max(0, min_k)`` when ``curves`` is empty;
        ``0`` (or the floor when ``min_k > 0``) when the null guard fires.
    diagnostics : DataFrame
        A copy of ``curves`` plus ``best_k``, ``best_score``,
        ``selection_rule``, ``selection_rule_effective``,
        ``selection_rule_requested``, ``one_se_unavailable``,
        ``within_tolerance``, ``in_selected_plateau``, and ``selected``. When
        the null guard fires it also carries ``stopped_by='null_guard'``,
        ``null_guard_z``, and ``null_guard_threshold``.

    Raises
    ------
    ValueError
        If ``config.k_method`` is not ``'xfit_objective'``, or if the curve
        lacks a ``k`` column.

    Warns
    -----
    UserWarning
        When every candidate score is non-finite (the method floor is
        returned), and when ``'one_se'`` has no usable standard error and
        falls back to ``'best'``.

    See Also
    --------
    xfit_objective_curves : Builds the ``curves`` argument.
    select_k_gaussian_cv : Predictive-risk sibling on the same folds.
    choose_k_from_score_curve : Shared rule engine.

    Notes
    -----
    The null guard compares the best fold-mean score with
    ``2.5 * score_se`` at that k: a debiased objective whose peak is inside
    2.5 standard errors of zero is evidence that no prefix carries
    information, so the rule returns the zero-capable floor rather than the
    argmax of noise. Otherwise selection is delegated to
    ``choose_k_from_score_curve`` with ``lower_is_better=False`` and the k
    bounds clamped to ``[max(1, min(min_k, max evaluated k)), max evaluated
    k]``. Cost is ``O(len(curves))``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from sift import (
    ...     AutoKConfig,
    ...     build_cache,
    ...     select_k_xfit_objective,
    ...     xfit_objective_curves,
    ... )
    >>> rng = np.random.default_rng(0)
    >>> X = pd.DataFrame(rng.normal(size=(200, 6)), columns=list("abcdef"))
    >>> y = X["a"] + 0.7 * X["b"] + 0.2 * rng.normal(size=200)
    >>> cache = build_cache(X, compute_Rxx=True)
    >>> config = AutoKConfig(
    ...     k_method="xfit_objective",
    ...     strategy="kfold",
    ...     xfit_folds=3,
    ...     min_k=1,
    ...     max_k=4,
    ... )
    >>> curves = xfit_objective_curves(
    ...     cache,
    ...     y.to_numpy(),
    ...     config=config,
    ...     top_m=6,
    ...     corr_prune=None,
    ...     method="cefsplus",
    ... )
    >>> selected_k, diag = select_k_xfit_objective(curves, config)
    >>> selected_k
    2
    >>> diag["selection_rule_requested"].iloc[0], diag["selection_rule_effective"].iloc[0]
    ('best', 'one_se')
    """
    validate_auto_k_config(config)
    if config.k_method != "xfit_objective":
        raise ValueError("select_k_xfit_objective requires AutoKConfig(k_method='xfit_objective')")
    if curves.empty:
        diag = curves.copy()
        return max(0, int(config.min_k)), diag
    max_k = int(curves["k"].max())
    selectable_floor = max(1, min(int(config.min_k), max_k))
    finite = curves[np.isfinite(curves["score_mean"])].copy()
    if not finite.empty:
        best = finite.sort_values(["score_mean", "k"], ascending=[False, True], kind="mergesort").iloc[0]
        best_score = float(best["score_mean"])
        best_se = float(best.get("score_se", np.nan))
        null_guard_z = 2.5
        if np.isfinite(best_se) and best_score <= null_guard_z * best_se:
            selected_k = 0 if int(config.min_k) <= 0 else selectable_floor
            diag = curves.copy()
            diag["best_k"] = int(best["k"])
            diag["best_score"] = best_score
            diag["selection_rule"] = config.selection_rule
            diag["selection_rule_effective"] = "null_guard"
            diag["one_se_unavailable"] = False
            diag["within_tolerance"] = False
            diag["in_selected_plateau"] = False
            diag["selected"] = diag["k"] == selected_k
            diag["stopped_by"] = "null_guard"
            diag["null_guard_z"] = null_guard_z
            diag["null_guard_threshold"] = null_guard_z * best_se
            return selected_k, diag

    rule_config = config
    if config.selection_rule == "best":
        rule_config = replace(config, selection_rule="one_se")
    bounded = with_effective_k_bounds(rule_config, min_k=selectable_floor, max_k=max_k)
    selected_k, diag = choose_k_from_score_curve(curves, bounded, lower_is_better=False)
    diag["selection_rule_requested"] = config.selection_rule
    return selected_k, diag


def select_k_gaussian_cv(
    curves: pd.DataFrame,
    config: AutoKConfig,
) -> tuple[int, pd.DataFrame]:
    """Select k from a closed-form Gaussian CV risk curve.

    This is the selection half of ``AutoKConfig(k_method="gaussian_cv")`` and
    of the ``AutoKConfig.predictive(...)`` preset, consuming the
    lower-is-better risk curve from ``gaussian_cv_curves``. Because the curve
    is out-of-sample predictive risk, this is the predictive-sufficiency rule:
    ``selection_rule`` is honored exactly as requested, and the standard error
    behind ``'one_se'`` is trustworthy here because it comes from fold curves
    with no model-fitting noise inside them.

    Parameters
    ----------
    curves : DataFrame
        Risk curve from ``gaussian_cv_curves``, with at least ``k`` and
        ``score_mean``. Lower is better.
    config : AutoKConfig
        Must have ``k_method='gaussian_cv'``. Reads ``selection_rule``,
        ``one_se_multiplier``, ``score_abs_tol``, ``score_rel_tol``,
        ``plateau_prefer``, ``plateau_min_points``, ``min_k``, and ``max_k``.

    Returns
    -------
    selected_k : int
        Selected prefix length, at least ``max(1, min(min_k, max evaluated
        k))``. ``max(0, config.min_k)`` when ``curves`` is empty.
    diagnostics : DataFrame
        A copy of ``curves`` plus ``best_k``, ``best_score``,
        ``selection_rule``, ``selection_rule_effective``,
        ``one_se_unavailable``, ``within_tolerance``,
        ``in_selected_plateau``, and ``selected``. Returned unchanged when
        ``curves`` is empty.

    Raises
    ------
    ValueError
        If ``config.k_method`` is not ``'gaussian_cv'``, if the curve lacks a
        ``k`` column, or if ``selection_rule`` is unknown.

    Warns
    -----
    UserWarning
        When every candidate score is non-finite (the method floor is
        returned), and when ``'one_se'`` has no usable standard error and
        falls back to ``'best'`` -- which is what a single time-holdout split
        always does.

    See Also
    --------
    gaussian_cv_curves : Builds the ``curves`` argument.
    select_k_xfit_objective : Information-flavored sibling on the same folds.
    choose_k_from_score_curve : Shared rule engine.
    select_k_auto : The model-fitting ``evaluate`` rule this replaces.

    Notes
    -----
    Selection is delegated to ``choose_k_from_score_curve`` with
    ``lower_is_better=True`` and the k bounds clamped to the evaluated range,
    so ``'best'``, ``'one_se'``, ``'plateau'``, and ``'tolerance'`` behave
    exactly as they do for ``k_method='evaluate'``. Unlike
    ``select_k_xfit_objective`` there is no null guard and no implicit rule
    upgrade: a flat risk curve returns its argmin under ``'best'``, so choose
    ``'one_se'`` when parsimony matters. Cost is ``O(len(curves))``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from sift import (
    ...     AutoKConfig,
    ...     build_cache,
    ...     gaussian_cv_curves,
    ...     select_k_gaussian_cv,
    ... )
    >>> rng = np.random.default_rng(0)
    >>> X = pd.DataFrame(rng.normal(size=(200, 6)), columns=list("abcdef"))
    >>> y = X["a"] + 0.7 * X["b"] + 0.2 * rng.normal(size=200)
    >>> cache = build_cache(X, compute_Rxx=True)
    >>> config = AutoKConfig(
    ...     k_method="gaussian_cv",
    ...     strategy="kfold",
    ...     xfit_folds=3,
    ...     min_k=1,
    ...     max_k=4,
    ... )
    >>> curves = gaussian_cv_curves(
    ...     cache,
    ...     y.to_numpy(),
    ...     config=config,
    ...     top_m=6,
    ...     corr_prune=None,
    ...     method="cefsplus",
    ... )
    >>> selected_k, diag = select_k_gaussian_cv(curves, config)
    >>> selected_k
    3
    >>> diag["selection_rule_effective"].iloc[0]
    'best'
    """
    validate_auto_k_config(config)
    if config.k_method != "gaussian_cv":
        raise ValueError("select_k_gaussian_cv requires AutoKConfig(k_method='gaussian_cv')")
    if curves.empty:
        return max(0, int(config.min_k)), curves.copy()
    max_k = int(curves["k"].max())
    floor = max(1, min(int(config.min_k), max_k))
    bounded = with_effective_k_bounds(config, min_k=floor, max_k=max_k)
    return choose_k_from_score_curve(curves, bounded, lower_is_better=True)


__all__ = [
    "gaussian_cv_curves",
    "select_k_gaussian_cv",
    "select_k_xfit_objective",
    "xfit_objective_curves",
]

"""Filter-selector orchestration around automatic k selection."""

from __future__ import annotations

from dataclasses import replace
from functools import wraps
from typing import Literal, Optional
import time as time_module
import warnings

import numpy as np
import pandas as pd

from sift.selection import auto_k as auto_k_module
from sift.selection.auto_k import AutoKConfig
from sift.selection.auto_k_config import check_auto_k_seed
from sift.selection.auto_k_knockoff import select_k_knockoff_path
from sift.selection.auto_k_resample import (
    bootstrap_paths,
    null_objective_paths,
    select_k_perm_gap,
    select_k_stability,
)
from sift.selection.auto_k_stop import (
    select_k_changepoint,
    select_k_chi2_stop,
    select_k_forward_stop,
)
from sift.selection.auto_k_xfit import (
    gaussian_cv_curves,
    select_k_gaussian_cv,
    select_k_xfit_objective,
    xfit_objective_curves,
)
from sift.selection import filter_auto_k_binary as _binary
from sift.selection.filter_auto_k_binary import (
    select_binary_elbow as select_binary_elbow,
    select_binary_evaluate as select_binary_evaluate,
)
from sift.selection.filter_auto_k_cache import (
    _cache_uses_synthetic_feature_names as _cache_uses_synthetic_feature_names,
    _cached_filter_path as _cached_filter_path,
    _require_positional_cache_dataframe_alignment as _require_positional_cache_dataframe_alignment,
    prepare_filter_eval_data as prepare_filter_eval_data,
    remap_onehot_prefix_evaluate as remap_onehot_prefix_evaluate,
    select_filter_classic_auto_k as select_filter_classic_auto_k,
)
from sift.selection.filter_auto_k_common import (
    _add_cluster_diagnostics as _add_cluster_diagnostics,
    _cluster_deflated_objective as _cluster_deflated_objective,
    _effective_max_k as _effective_max_k,
    _discovery_n_candidates as _discovery_n_candidates,
    _gain_test_candidate_inputs as _gain_test_candidate_inputs,
    _objective_n_eff as _objective_n_eff,
    _print_selected_k as _print_selected_k,
    _require_eval_split_context as _require_eval_split_context,
    _slice_auto_prefix as _slice_auto_prefix,
    _select_elbow_count as _select_elbow_count,
    _select_penalized_count as _select_penalized_count,
    _select_posterior_count as _select_posterior_count,
    _zero_capable_effective_min_k as _zero_capable_effective_min_k,
    auto_k_summary as auto_k_summary,
)
from sift.selection.filter_auto_k_curve import (
    AUTO_K_CURVE_COLUMNS as AUTO_K_CURVE_COLUMNS,
    AUTO_K_CURVE_KEY as AUTO_K_CURVE_KEY,
    _AUTO_K_CURVE_CRITERIA as _AUTO_K_CURVE_CRITERIA,
    _AUTO_K_CURVE_UNAVAILABLE as _AUTO_K_CURVE_UNAVAILABLE,
    _auto_k_curve_unavailable as _auto_k_curve_unavailable,
    build_auto_k_curve_payload as build_auto_k_curve_payload,
)
from sift.selection.filter_auto_k_router import (
    _AUTOK_FIELD_DEFAULTS as _AUTOK_FIELD_DEFAULTS,
    _auto_route_config as _auto_route_config,
    _auto_route_facts as _auto_route_facts,
    _strip_router_only_fields as _strip_router_only_fields,
    _warn_unread_held_out_fields as _warn_unread_held_out_fields,
    auto_k_mode_label as auto_k_mode_label,
    effective_split_strategy as effective_split_strategy,
    reads_inferred_splits as reads_inferred_splits,
)


EvalData = tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]
GaussianAutoKResult = tuple[list[str], list[int], pd.DataFrame, dict]


def _binary_gain_rule(rule):
    @wraps(rule)
    def run(*args, auto_k_config, **kwargs):
        if auto_k_config.greedy_order == "cluster":
            raise ValueError("greedy_order='cluster' is unavailable for binary log-loss CEFS+")
        return rule(*args, auto_k_config=auto_k_config, **kwargs)

    return run


select_binary_changepoint = _binary_gain_rule(_binary.select_binary_changepoint)
select_binary_penalized = _binary_gain_rule(_binary.select_binary_penalized)
select_binary_posterior = _binary_gain_rule(_binary.select_binary_posterior)


def _run_gaussian_routed_path(routed_config: AutoKConfig, **kwargs) -> GaussianAutoKResult:
    from sift.selection.conditioning import omitted_conditioning, require_supported_auto_k
    from sift.selection.cefsplus_multi import (
        as_regression_targets,
        reject_unsupported_multi_target_context,
    )

    method = routed_config.k_method
    kwargs = dict(kwargs)
    kwargs["auto_k_config"] = routed_config
    y = kwargs.get("y")
    cache = kwargs.get("cache")
    if y is not None and cache is not None:
        n_rows = int(getattr(cache, "n_rows_original", np.asarray(y).shape[0]))
        _y_arr, n_y = as_regression_targets(y, n_rows)
        reject_unsupported_multi_target_context(
            n_targets=n_y,
            method=str(kwargs.get("method", "cefsplus")),
            k_method=method,
            routed=True,
        )
    if not omitted_conditioning(
        kwargs.get("include"), kwargs.get("exclude"), kwargs.get("candidates")
    ):
        require_supported_auto_k(method)
    if method == "gaussian_cv":
        return select_gaussian_cv_path(**kwargs)
    if method == "perm_gap":
        return select_gaussian_perm_gap_path(**kwargs)
    if method == "penalized_objective":
        return select_gaussian_penalized_path(**kwargs)
    if method == "chi2_stop":
        return select_gaussian_chi2_path(**kwargs)
    fallback_config = replace(
        routed_config,
        k_method="penalized_objective",
        objective_penalty="ebic",
        min_k=0,
    )
    kwargs["auto_k_config"] = fallback_config
    return select_gaussian_penalized_path(**kwargs)


def _auto_dense_check_requested(config: AutoKConfig, summary: dict, route: dict) -> tuple[bool, str]:
    if not bool(config.auto_dense_check):
        return False, "disabled"
    if route.get("chosen") != "penalized_objective" or route.get("objective_penalty") != "ebic":
        return False, "route_not_ebic"
    selected_k = int(summary.get("selected_k", 0))
    effective_max_k = int(summary.get("effective_max_k", config.max_k))
    if effective_max_k <= 0:
        return False, "empty_path"
    large_by_count = selected_k >= int(config.auto_dense_min_k)
    large_by_fraction = selected_k >= float(config.auto_dense_min_frac) * effective_max_k
    if not (large_by_count or large_by_fraction):
        return False, "selected_k_not_large"
    return True, "large_ebic_pick"


def _reject_unsupported_multi_target_dense_check(config: AutoKConfig, y, cache) -> None:
    """Reject 2-D dense-check requests before any routed path is built."""
    if not bool(config.auto_dense_check):
        return
    from sift.selection.cefsplus_multi import as_regression_targets

    n_rows = int(getattr(cache, "n_rows_original", np.asarray(y).shape[0]))
    _y_arr, n_targets = as_regression_targets(y, n_rows)
    if n_targets >= 2:
        raise ValueError(
            "auto_dense_check is not supported for 2-D y; gaussian_cv cannot "
            "cross-check a joint multi-target path"
        )


def _run_auto_dense_check(
    *,
    config: AutoKConfig,
    summary: dict,
    route: dict,
    cache,
    y: np.ndarray,
    method: str,
    groups,
    time,
    top_m: int,
    corr_prune,
    feature_blocks=None,
) -> None:
    should_run, reason = _auto_dense_check_requested(config, summary, route)
    if not bool(config.auto_dense_check):
        return
    _reject_unsupported_multi_target_dense_check(config, y, cache)

    selected_k = int(summary.get("selected_k", 0))
    effective_max_k = int(summary.get("effective_max_k", config.max_k))
    route["dense_check"] = {
        "enabled": True,
        "reason": reason,
        "ran": False,
        "ebic_k": selected_k,
        "effective_max_k": effective_max_k,
        "method": "gaussian_cv/best",
        "min_k": int(config.auto_dense_min_k),
        "min_frac": float(config.auto_dense_min_frac),
        "disagreement_ratio": float(config.auto_dense_disagreement_ratio),
    }
    if not should_run:
        return

    strategy = effective_split_strategy(
        config, has_groups=groups is not None, has_time=time is not None
    )
    check_config = replace(
        config,
        k_method="gaussian_cv",
        strategy=strategy,
        selection_rule="best",
        min_k=max(1, min(int(config.min_k), max(1, effective_max_k))),
        max_k=max(1, effective_max_k),
        auto_dense_check=False,
        auto_dense_min_k=100,
        auto_dense_min_frac=0.25,
        auto_dense_disagreement_ratio=2.0,
    )
    try:
        curves = gaussian_cv_curves(
            cache,
            y,
            config=check_config,
            groups=groups,
            time=time,
            top_m=top_m,
            corr_prune=corr_prune,
            method=method,
            feature_blocks=feature_blocks,
        )
        cv_k, _diag = select_k_gaussian_cv(curves, check_config)
    except Exception as exc:
        # A diagnostic never fails the call. Shuffled k-fold rejects a seed it
        # cannot use (not an integer, or outside [0, 2**32)) as it builds its
        # folds, so such a seed skips the check with its reason, as in 1.0.
        route["dense_check"].update(
            {
                "reason": "gaussian_cv_failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        warnings.warn(
            "Auto-K dense check could not run gaussian_cv/best; selected k is unchanged. "
            f"Reason: {type(exc).__name__}: {exc}",
            UserWarning,
            stacklevel=3,
        )
        return

    cv_k = int(min(max(cv_k, 0), effective_max_k))
    denom = max(1, min(selected_k, cv_k))
    ratio = float(max(selected_k, cv_k) / denom)
    disagrees = ratio > float(config.auto_dense_disagreement_ratio)
    route["dense_check"].update(
        {
            "ran": True,
            "reason": "checked",
            "gaussian_cv_best_k": cv_k,
            "strategy": strategy,
            "ratio": ratio,
            "warned": disagrees,
        }
    )
    if disagrees:
        warnings.warn(
            "Auto-K dense-signal diagnostic: EBIC counts detectable features "
            f"(k={selected_k}); for downstream sizing consider gaussian_cv/best "
            f"or a prefix-risk curve (k≈{cv_k}).",
            UserWarning,
            stacklevel=3,
        )


def _feature_blocks_are_identity(feature_blocks, cache) -> bool:
    if feature_blocks is None or cache is None:
        return feature_blocks is None
    from sift.selection.blocks import resolve_feature_blocks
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
    blocks = resolve_feature_blocks(feature_blocks, feature_names=cache_names, named=named)
    return blocks is None or blocks.all_singletons()


def _reject_unsupported_block_auto_k(auto_k_config: AutoKConfig, unused: dict, cache=None) -> None:
    if unused.get("feature_blocks") is None:
        return
    if _feature_blocks_are_identity(unused.get("feature_blocks"), cache):
        return
    if auto_k_config.greedy_order == "cluster":
        raise ValueError("greedy_order='cluster' does not support multi-column feature_blocks")
    from sift.selection.blocks import require_block_auto_k

    require_block_auto_k(auto_k_config.k_method)


def select_gaussian_evaluate_path(
    *, cache, y: np.ndarray, method: str, max_k: int, top_m: int,
    auto_k_config: AutoKConfig, eval_X: pd.DataFrame, eval_y: np.ndarray,
    groups: Optional[np.ndarray], time: Optional[np.ndarray],
    sample_weight: Optional[np.ndarray], cat_features: Optional[list[str]], cat_encoding: str,
    corr_prune: float | None | Literal["auto"] = "auto",
    feature_names: Optional[list[str]] = None,
    verbose: bool = True,
    target_cv_n_splits: int = 5,
    target_cv_smoothing: Literal["auto"] | float = "auto",
    target_prior: float | None = None,
    warmup_policy: Literal["exclude", "zero_weight"] = "zero_weight",
    **_unused,
) -> GaussianAutoKResult:
    _require_eval_split_context(auto_k_config, groups, time)

    path, path_indices, _ = _cached_filter_path(
        cache,
        y,
        max_k,
        method=method,
        top_m=top_m,
        corr_prune=corr_prune,
        want_indices=True,
        return_objective=False,
        callback=_unused.get("callback"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        feature_blocks=_unused.get("feature_blocks"),
    )
    prefix_sizes = getattr(path, "prefix_widths", None)
    remapped = remap_onehot_prefix_evaluate(
        path_names=list(path),
        eval_X=eval_X,
        onehot_raw_X=_unused.get("onehot_raw_X"),
        onehot_encoder=_unused.get("onehot_encoder"),
        onehot_cat_features=_unused.get("onehot_cat_features"),
        onehot_max_levels=_unused.get("onehot_max_levels", 32),
        onehot_include_names=_unused.get("onehot_include_names"),
        row_idx=getattr(cache, "row_idx", None),
        encoded_prefix_sizes=prefix_sizes,
    )
    eval_frame = eval_X
    eval_path = path
    eval_cat_features = cat_features
    eval_cat_encoding = cat_encoding
    eval_base = list(_unused.get("include_names") or ())
    eval_prefix = prefix_sizes
    eval_max_levels = _unused.get("onehot_max_levels", 32)
    if remapped is not None:
        eval_frame = remapped["eval_X"]
        eval_path = remapped["path"]
        eval_cat_features = remapped["cat_features"]
        eval_cat_encoding = remapped["cat_encoding"]
        eval_base = remapped["base_features"]
        eval_prefix = remapped["prefix_sizes"]
        eval_max_levels = remapped["onehot_max_levels"]
    best_k, selected, auto_diag = auto_k_module.select_k_auto(
        eval_frame,
        eval_y,
        eval_path,
        auto_k_config,
        groups=groups,
        time=time,
        task="regression",
        cat_features=eval_cat_features,
        cat_encoding=eval_cat_encoding,
        onehot_max_levels=eval_max_levels,
        sample_weight=sample_weight,
        encoding_sample_weight=_unused.get(
            "encoding_sample_weight", auto_k_module._ENCODING_WEIGHT_INHERIT
        ),
        target_cv_n_splits=target_cv_n_splits,
        target_cv_smoothing=target_cv_smoothing,
        target_prior=target_prior,
        warmup_policy=warmup_policy,
        base_features=eval_base,
        within=_unused.get("within"),
        prefix_sizes=eval_prefix,
    )
    encoder = _unused.get("onehot_encoder")
    if remapped is not None and encoder is not None:
        selected = encoder.expand_selected(selected)
        encoded_index = {name: i for i, name in enumerate(encoder.output_names_)}
        selected_indices = [
            int(encoded_index[name]) for name in selected if name in encoded_index
        ]
    else:
        eval_feature_index = {name: idx for idx, name in enumerate(eval_X.columns)}
        selected_indices = [int(eval_feature_index[name]) for name in selected]
    _print_selected_k("CV/holdout", best_k, verbose)
    path_steps = len(eval_prefix) if eval_prefix else len(eval_path)
    summary = auto_k_summary(
        auto_k_config,
        selected_k=int(best_k),
        path_length=path_steps,
        effective_max_k=_effective_max_k(auto_k_config, path_steps),
        diagnostics=auto_diag,
        extra={"proxy_only_objective": False},
    )
    return selected, selected_indices, auto_diag, summary


def select_gaussian_elbow_path(
    *, cache, y: np.ndarray, method: str, max_k: int, top_m: int, auto_k_config: AutoKConfig,
    corr_prune: float | None | Literal["auto"] = "auto",
    verbose: bool = True,
    **_unused,
) -> GaussianAutoKResult:
    _reject_unsupported_block_auto_k(auto_k_config, _unused, cache)
    path, path_indices, objective = _cached_filter_path(
        cache,
        y,
        max_k,
        method=method,
        top_m=top_m,
        corr_prune=corr_prune,
        want_indices=True,
        return_objective=True,
        callback=_unused.get("callback"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        feature_blocks=_unused.get("feature_blocks"),
    )
    widths = getattr(path, "prefix_widths", tuple(range(1, len(path) + 1)))
    n_steps = len(np.asarray(objective).ravel()) if objective is not None else len(widths)
    selected_count, auto_diag = _select_elbow_count(objective, auto_k_config, n_steps)
    _print_selected_k("Elbow", selected_count, verbose)
    summary = auto_k_summary(
        auto_k_config,
        selected_k=selected_count,
        path_length=n_steps,
        effective_max_k=_effective_max_k(auto_k_config, n_steps),
        diagnostics=auto_diag,
        extra={"proxy_only_objective": True},
    )
    path, path_indices = _slice_auto_prefix(path, path_indices, selected_count, widths)
    return path, path_indices, auto_diag, summary


def select_gaussian_penalized_path(
    *, cache, y: np.ndarray, method: str, max_k: int, top_m: int, auto_k_config: AutoKConfig,
    corr_prune: float | None | Literal["auto"] = "auto",
    verbose: bool = True,
    **_unused,
) -> GaussianAutoKResult:
    _reject_unsupported_block_auto_k(auto_k_config, _unused, cache)
    path, path_indices, objective = _cached_filter_path(
        cache,
        y,
        max_k,
        method=method,
        top_m=top_m,
        corr_prune=corr_prune,
        want_indices=True,
        return_objective=True,
        greedy_order=auto_k_config.greedy_order,
        groups=_unused.get("groups"),
        callback=_unused.get("callback"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        feature_blocks=_unused.get("feature_blocks"),
    )
    objective, auto_k_config, cluster = _cluster_deflated_objective(
        cache, y, path_indices, objective, auto_k_config,
        groups=_unused.get("groups"), unused=_unused,
    )
    widths = getattr(path, "prefix_widths", tuple(range(1, len(path) + 1)))
    n_steps = len(np.asarray(objective).ravel()) if objective is not None else len(widths)
    n_candidates = _discovery_n_candidates(cache, _unused)
    df_path = None
    ic_dimension = "k"
    from sift.selection.cefsplus_multi import as_regression_targets, multivariate_ic_df

    n_rows = int(getattr(cache, "n_rows_original", np.asarray(y).shape[0]))
    _y_arr, n_targets = as_regression_targets(y, n_rows)
    if _unused.get("feature_blocks") is not None:
        from sift.selection.blocks import (
            eligible_discovery_block_count,
            gaussian_copula_prefix_df,
            resolve_feature_blocks,
        )
        from sift.selection.conditioning import named_feature_space, resolve_conditioning

        include = _unused.get("include")
        exclude = _unused.get("exclude")
        candidates = _unused.get("candidates")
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
            _unused.get("feature_blocks"), feature_names=cache_names, named=named
        )
        resolved = resolve_conditioning(
            include, exclude, candidates, feature_names=cache_names, named=named, k=max_k
        )
        if blocks is not None and not blocks.all_singletons():
            ic_dimension = "df"
            include_idx = resolved.include if resolved is not None else ()
            df_path = gaussian_copula_prefix_df(
                cache, path_indices, widths, include_indices=include_idx
            )
            n_candidates = eligible_discovery_block_count(
                blocks, valid_cols=cache.valid_cols, resolved=resolved
            )
            n_candidates = max(int(n_candidates), n_steps, 1)
    if n_targets >= 2:
        ic_dimension = "df"
        if df_path is None:
            df_path = multivariate_ic_df(np.arange(1, n_steps + 1, dtype=np.int64), n_targets)
        else:
            df_path = multivariate_ic_df(df_path, n_targets)
    selected_count, auto_diag = _select_penalized_count(
        objective,
        auto_k_config,
        objective_scale="n_eff",
        n_samples=len(cache.sample_weight),
        sample_weight=cache.sample_weight,
        n_candidates=n_candidates,
        path_length=n_steps,
        df_path=df_path,
        ic_dimension=ic_dimension,
    )
    _print_selected_k("Penalized objective", selected_count, verbose)
    effective_max_k = _effective_max_k(auto_k_config, n_steps)
    summary = auto_k_summary(
        auto_k_config,
        selected_k=selected_count,
        path_length=n_steps,
        effective_max_k=effective_max_k,
        effective_min_k=_zero_capable_effective_min_k(
            auto_k_config,
            selected_k=selected_count,
            effective_max_k=effective_max_k,
        ),
        diagnostics=auto_diag,
        extra={
            "objective_penalty": auto_k_config.objective_penalty,
            "objective_scale": "gaussian_2mi",
            "proxy_only_objective": True,
            **(
                {"n_targets": int(n_targets), "ic_df_rule": "q_k"}
                if n_targets >= 2
                else {}
            ),
        },
    )
    _add_cluster_diagnostics(auto_diag, summary, cluster)
    path, path_indices = _slice_auto_prefix(path, path_indices, selected_count, widths)
    return path, path_indices, auto_diag, summary


def select_gaussian_posterior_path(
    *, cache, y: np.ndarray, method: str, max_k: int, top_m: int, auto_k_config: AutoKConfig,
    corr_prune: float | None | Literal["auto"] = "auto",
    verbose: bool = True,
    **_unused,
) -> GaussianAutoKResult:
    _reject_unsupported_block_auto_k(auto_k_config, _unused, cache)
    path, path_indices, objective = _cached_filter_path(
        cache,
        y,
        max_k,
        method=method,
        top_m=top_m,
        corr_prune=corr_prune,
        want_indices=True,
        return_objective=True,
        greedy_order=auto_k_config.greedy_order,
        groups=_unused.get("groups"),
        callback=_unused.get("callback"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        feature_blocks=_unused.get("feature_blocks"),
    )
    objective, auto_k_config, cluster = _cluster_deflated_objective(
        cache, y, path_indices, objective, auto_k_config,
        groups=_unused.get("groups"), unused=_unused,
    )
    selected_count, auto_diag = _select_posterior_count(
        objective,
        auto_k_config,
        objective_scale="n_eff",
        n_samples=len(cache.sample_weight),
        sample_weight=cache.sample_weight,
        n_candidates=_discovery_n_candidates(cache, _unused),
        path_length=len(path),
    )
    _print_selected_k("K posterior", selected_count, verbose)
    extra = {
        "objective_scale": "gaussian_2mi",
        "proxy_only_objective": True,
    }
    if auto_diag is not None and not auto_diag.empty:
        for column in ("posterior_level", "hpd_lo", "hpd_hi", "p_zero", "entropy", "ebic_gamma"):
            extra[column] = auto_diag[column].iloc[0]
    effective_max_k = _effective_max_k(auto_k_config, len(path))
    summary = auto_k_summary(
        auto_k_config,
        selected_k=selected_count,
        path_length=len(path),
        effective_max_k=effective_max_k,
        effective_min_k=_zero_capable_effective_min_k(
            auto_k_config,
            selected_k=selected_count,
            effective_max_k=effective_max_k,
        ),
        diagnostics=auto_diag,
        extra=extra,
    )
    _add_cluster_diagnostics(auto_diag, summary, cluster)
    return path[:selected_count], path_indices[:selected_count], auto_diag, summary


def select_gaussian_chi2_path(
    *, cache, y: np.ndarray, method: str, max_k: int, top_m: int, auto_k_config: AutoKConfig,
    corr_prune: float | None | Literal["auto"] = "auto",
    verbose: bool = True,
    **_unused,
) -> GaussianAutoKResult:
    _reject_unsupported_block_auto_k(auto_k_config, _unused, cache)
    path, path_indices, objective = _cached_filter_path(
        cache,
        y,
        max_k,
        method=method,
        top_m=top_m,
        corr_prune=corr_prune,
        want_indices=True,
        return_objective=True,
        greedy_order=auto_k_config.greedy_order,
        groups=_unused.get("groups"),
        callback=_unused.get("callback"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        feature_blocks=_unused.get("feature_blocks"),
    )
    objective, auto_k_config, cluster = _cluster_deflated_objective(
        cache, y, path_indices, objective, auto_k_config,
        groups=_unused.get("groups"), unused=_unused,
    )
    n_eff, n_eff_source = _objective_n_eff(auto_k_config, cache.sample_weight, len(cache.sample_weight))
    p_candidates, panel_eigs = _gain_test_candidate_inputs(
        cache,
        y,
        max_k,
        top_m,
        corr_prune,
        method,
        auto_k_config,
        unused=_unused,
    )
    selected_count, auto_diag = select_k_chi2_stop(
        objective,
        auto_k_config,
        n_eff=n_eff,
        p_candidates=p_candidates,
        panel_eigs=panel_eigs,
    )
    selected_count = min(selected_count, len(path))
    _print_selected_k("Chi2 stop", selected_count, verbose)
    summary = auto_k_summary(
        auto_k_config,
        selected_k=selected_count,
        path_length=len(path),
        effective_max_k=int(auto_diag["k"].max()) if auto_diag is not None and not auto_diag.empty else 0,
        effective_min_k=0,
        diagnostics=auto_diag,
        extra={
            "alpha": auto_k_config.alpha,
            "m_mode": auto_k_config.m_mode,
            "n_eff": n_eff,
            "n_eff_source": n_eff_source,
            "p_candidates": int(p_candidates),
            "proxy_only_objective": True,
        },
    )
    _add_cluster_diagnostics(auto_diag, summary, cluster)
    return path[:selected_count], path_indices[:selected_count], auto_diag, summary


def select_gaussian_forward_stop_path(
    *, cache, y: np.ndarray, method: str, max_k: int, top_m: int, auto_k_config: AutoKConfig,
    corr_prune: float | None | Literal["auto"] = "auto",
    verbose: bool = True,
    **_unused,
) -> GaussianAutoKResult:
    _reject_unsupported_block_auto_k(auto_k_config, _unused, cache)
    path, path_indices, objective = _cached_filter_path(
        cache,
        y,
        max_k,
        method=method,
        top_m=top_m,
        corr_prune=corr_prune,
        want_indices=True,
        return_objective=True,
        greedy_order=auto_k_config.greedy_order,
        groups=_unused.get("groups"),
        callback=_unused.get("callback"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        feature_blocks=_unused.get("feature_blocks"),
    )
    objective, auto_k_config, cluster = _cluster_deflated_objective(
        cache, y, path_indices, objective, auto_k_config,
        groups=_unused.get("groups"), unused=_unused,
    )
    n_eff, n_eff_source = _objective_n_eff(auto_k_config, cache.sample_weight, len(cache.sample_weight))
    p_candidates, panel_eigs = _gain_test_candidate_inputs(
        cache,
        y,
        max_k,
        top_m,
        corr_prune,
        method,
        auto_k_config,
        unused=_unused,
    )
    selected_count, auto_diag = select_k_forward_stop(
        objective,
        auto_k_config,
        n_eff=n_eff,
        p_candidates=p_candidates,
        panel_eigs=panel_eigs,
    )
    selected_count = min(selected_count, len(path))
    _print_selected_k("ForwardStop", selected_count, verbose)
    summary = auto_k_summary(
        auto_k_config,
        selected_k=selected_count,
        path_length=len(path),
        effective_max_k=int(auto_diag["k"].max()) if auto_diag is not None and not auto_diag.empty else 0,
        effective_min_k=0,
        diagnostics=auto_diag,
        extra={
            "alpha": auto_k_config.alpha,
            "m_mode": auto_k_config.m_mode,
            "n_eff": n_eff,
            "n_eff_source": n_eff_source,
            "p_candidates": int(p_candidates),
            "proxy_only_objective": True,
        },
    )
    _add_cluster_diagnostics(auto_diag, summary, cluster)
    return path[:selected_count], path_indices[:selected_count], auto_diag, summary


def select_gaussian_changepoint_path(
    *, cache, y: np.ndarray, method: str, max_k: int, top_m: int, auto_k_config: AutoKConfig,
    corr_prune: float | None | Literal["auto"] = "auto",
    verbose: bool = True,
    **_unused,
) -> GaussianAutoKResult:
    _reject_unsupported_block_auto_k(auto_k_config, _unused, cache)
    path, path_indices, objective = _cached_filter_path(
        cache,
        y,
        max_k,
        method=method,
        top_m=top_m,
        corr_prune=corr_prune,
        want_indices=True,
        return_objective=True,
        greedy_order=auto_k_config.greedy_order,
        groups=_unused.get("groups"),
        callback=_unused.get("callback"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        feature_blocks=_unused.get("feature_blocks"),
    )
    objective, auto_k_config, cluster = _cluster_deflated_objective(
        cache, y, path_indices, objective, auto_k_config,
        groups=_unused.get("groups"), unused=_unused,
    )
    n_eff, n_eff_source = _objective_n_eff(auto_k_config, cache.sample_weight, len(cache.sample_weight))
    selected_count, auto_diag = select_k_changepoint(
        objective,
        auto_k_config,
        objective_scale=n_eff,
        n_eff=n_eff,
        p_candidates=len(cache.valid_cols),
    )
    selected_count = min(selected_count, len(path))
    _print_selected_k("Changepoint", selected_count, verbose)
    extra = {
        "objective_scale": "gaussian_n_eff_gain",
        "n_eff": n_eff,
        "n_eff_source": n_eff_source,
        "floor_z": auto_k_config.floor_z,
        "proxy_only_objective": True,
    }
    if auto_diag is not None and not auto_diag.empty:
        extra["floor_not_reached"] = bool(auto_diag["floor_not_reached"].iloc[0])
    effective_max_k = int(auto_diag["k"].max()) if auto_diag is not None and not auto_diag.empty else 0
    summary = auto_k_summary(
        auto_k_config,
        selected_k=selected_count,
        path_length=len(path),
        effective_max_k=effective_max_k,
        effective_min_k=_zero_capable_effective_min_k(
            auto_k_config,
            selected_k=selected_count,
            effective_max_k=effective_max_k,
        ),
        diagnostics=auto_diag,
        extra=extra,
    )
    _add_cluster_diagnostics(auto_diag, summary, cluster)
    return path[:selected_count], path_indices[:selected_count], auto_diag, summary


def select_gaussian_perm_gap_path(
    *, cache, y: np.ndarray, method: str, max_k: int, top_m: int, auto_k_config: AutoKConfig,
    corr_prune: float | None | Literal["auto"] = "auto",
    groups: Optional[np.ndarray] = None, time: Optional[np.ndarray] = None,
    source_groups: Optional[np.ndarray] = None,
    source_time: Optional[np.ndarray] = None,
    verbose: bool = True,
    **_unused,
) -> GaussianAutoKResult:
    _reject_unsupported_block_auto_k(auto_k_config, _unused, cache)
    del groups, time
    path, path_indices, objective = _cached_filter_path(
        cache,
        y,
        max_k,
        method=method,
        top_m=top_m,
        corr_prune=corr_prune,
        want_indices=True,
        return_objective=True,
        callback=_unused.get("callback"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        feature_blocks=_unused.get("feature_blocks"),
    )
    check_auto_k_seed(auto_k_config)
    nulls = null_objective_paths(
        cache,
        y,
        B=int(auto_k_config.perm_B),
        max_k=len(path),
        null=auto_k_config.perm_null,
        time=source_time,
        groups=source_groups,
        top_m=top_m,
        corr_prune=corr_prune,
        random_state=int(auto_k_config.random_state),
    )
    selected_count, auto_diag = select_k_perm_gap(objective, nulls, auto_k_config)
    selected_count = min(selected_count, len(path))
    _print_selected_k("Permutation gap", selected_count, verbose)
    effective_max_k = int(auto_diag["k"].max()) if auto_diag is not None and not auto_diag.empty else 0
    summary = auto_k_summary(
        auto_k_config,
        selected_k=selected_count,
        path_length=len(path),
        effective_max_k=effective_max_k,
        effective_min_k=_zero_capable_effective_min_k(
            auto_k_config,
            selected_k=selected_count,
            effective_max_k=effective_max_k,
        ),
        diagnostics=auto_diag,
        extra={
            "perm_B": int(auto_k_config.perm_B),
            "perm_null": auto_k_config.perm_null,
            "gap_rule": auto_k_config.gap_rule,
            "proxy_only_objective": True,
        },
    )
    return path[:selected_count], path_indices[:selected_count], auto_diag, summary


def select_gaussian_xfit_objective_path(
    *, cache, y: np.ndarray, method: str, max_k: int, top_m: int, auto_k_config: AutoKConfig,
    corr_prune: float | None | Literal["auto"] = "auto",
    groups: Optional[np.ndarray] = None, time: Optional[np.ndarray] = None,
    verbose: bool = True,
    **_unused,
) -> GaussianAutoKResult:
    _reject_unsupported_block_auto_k(auto_k_config, _unused, cache)
    path, path_indices, _objective = _cached_filter_path(
        cache,
        y,
        max_k,
        method=method,
        top_m=top_m,
        corr_prune=corr_prune,
        want_indices=True,
        return_objective=False,
        callback=_unused.get("callback"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        feature_blocks=_unused.get("feature_blocks"),
    )
    curves = xfit_objective_curves(
        cache,
        y,
        config=auto_k_config,
        groups=groups,
        time=time,
        top_m=top_m,
        corr_prune=corr_prune,
        method=method,
        within=_unused.get("within"),
        within_X=_unused.get("within_X"),
        within_y=_unused.get("within_y"),
        feature_blocks=_unused.get("feature_blocks"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        onehot_raw_X=_unused.get("onehot_raw_X"),
        onehot_cat_features=_unused.get("onehot_cat_features"),
        onehot_max_levels=_unused.get("onehot_max_levels", 32),
        onehot_raw_blocks=_unused.get("onehot_raw_blocks"),
        unsupervised_encoding=_unused.get("unsupervised_encoding"),
        unsupervised_raw_X=_unused.get("unsupervised_raw_X"),
        unsupervised_cat_features=_unused.get("unsupervised_cat_features"),
        unsupervised_encoding_weight=_unused.get("unsupervised_encoding_weight"),
        unsupervised_encoding_weight_explicit=_unused.get(
            "unsupervised_encoding_weight_explicit", False
        ),
    )
    selected_count, auto_diag = select_k_xfit_objective(curves, auto_k_config)
    widths = getattr(path, "prefix_widths", tuple(range(1, len(path) + 1)))
    selected_count = min(selected_count, len(widths))
    _print_selected_k("Cross-fit objective", selected_count, verbose)
    effective_max_k = int(auto_diag["k"].max()) if auto_diag is not None and not auto_diag.empty else 0
    stopped_by = None
    if auto_diag is not None:
        stopped_by = auto_diag.attrs.get("stopped_by")
        if stopped_by is None and not auto_diag.empty and "stopped_by" in auto_diag:
            stopped_by = auto_diag["stopped_by"].iloc[0]
    extra = {
        "xfit_mode": auto_k_config.xfit_mode,
        "xfit_folds": int(auto_diag["n_splits"].max()) if auto_diag is not None and not auto_diag.empty else 0,
        "debias": True,
        "proxy_only_objective": True,
    }
    if stopped_by:
        extra["stopped_by"] = stopped_by
    summary = auto_k_summary(
        auto_k_config,
        selected_k=selected_count,
        path_length=len(widths),
        effective_max_k=effective_max_k,
        effective_min_k=_zero_capable_effective_min_k(
            auto_k_config,
            selected_k=selected_count,
            effective_max_k=effective_max_k,
        ),
        diagnostics=auto_diag,
        extra=extra,
    )
    path, path_indices = _slice_auto_prefix(path, path_indices, selected_count, widths)
    return path, path_indices, auto_diag, summary


def select_gaussian_cv_path(
    *, cache, y: np.ndarray, method: str, max_k: int, top_m: int, auto_k_config: AutoKConfig,
    corr_prune: float | None | Literal["auto"] = "auto",
    groups: Optional[np.ndarray] = None, time: Optional[np.ndarray] = None,
    verbose: bool = True,
    **_unused,
) -> GaussianAutoKResult:
    _reject_unsupported_block_auto_k(auto_k_config, _unused, cache)
    path, path_indices, _objective = _cached_filter_path(
        cache,
        y,
        max_k,
        method=method,
        top_m=top_m,
        corr_prune=corr_prune,
        want_indices=True,
        return_objective=False,
        callback=_unused.get("callback"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        feature_blocks=_unused.get("feature_blocks"),
    )
    curves = gaussian_cv_curves(
        cache,
        y,
        config=auto_k_config,
        groups=groups,
        time=time,
        top_m=top_m,
        corr_prune=corr_prune,
        method=method,
        within=_unused.get("within"),
        within_X=_unused.get("within_X"),
        within_y=_unused.get("within_y"),
        feature_blocks=_unused.get("feature_blocks"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        onehot_raw_X=_unused.get("onehot_raw_X"),
        onehot_cat_features=_unused.get("onehot_cat_features"),
        onehot_max_levels=_unused.get("onehot_max_levels", 32),
        onehot_raw_blocks=_unused.get("onehot_raw_blocks"),
        unsupervised_encoding=_unused.get("unsupervised_encoding"),
        unsupervised_raw_X=_unused.get("unsupervised_raw_X"),
        unsupervised_cat_features=_unused.get("unsupervised_cat_features"),
        unsupervised_encoding_weight=_unused.get("unsupervised_encoding_weight"),
        unsupervised_encoding_weight_explicit=_unused.get(
            "unsupervised_encoding_weight_explicit", False
        ),
    )
    selected_count, auto_diag = select_k_gaussian_cv(curves, auto_k_config)
    widths = getattr(path, "prefix_widths", tuple(range(1, len(path) + 1)))
    selected_count = min(selected_count, len(widths))
    stopped_by = None
    if auto_diag is not None:
        stopped_by = auto_diag.attrs.get("stopped_by")
    if stopped_by is None:
        stopped_by = curves.attrs.get("stopped_by")
    _print_selected_k("Gaussian CV", selected_count, verbose)
    effective_max_k = (
        int(auto_diag["k"].max()) if auto_diag is not None and not auto_diag.empty else len(widths)
    )
    summary = auto_k_summary(
        auto_k_config,
        selected_k=selected_count,
        path_length=len(widths),
        effective_max_k=effective_max_k,
        diagnostics=auto_diag,
        extra={
            "xfit_mode": auto_k_config.xfit_mode,
            "xfit_folds": int(auto_diag["n_splits"].max()) if auto_diag is not None and not auto_diag.empty else 0,
            "proxy": "gaussian_linear_copula",
            "xfit_ridge": float(auto_k_config.xfit_ridge),
            "proxy_only_objective": False,
            "stopped_by": stopped_by,
        },
    )
    path, path_indices = _slice_auto_prefix(path, path_indices, selected_count, widths)
    return path, path_indices, auto_diag, summary


def select_gaussian_knockoff_path(
    *, cache, y: np.ndarray, method: str, max_k: int, top_m: int, auto_k_config: AutoKConfig,
    corr_prune: float | None | Literal["auto"] = "auto",
    verbose: bool = True,
    **_unused,
) -> GaussianAutoKResult:
    _reject_unsupported_block_auto_k(auto_k_config, _unused, cache)
    del method
    selected_valid, selected_count, auto_diag = select_k_knockoff_path(
        cache,
        y,
        auto_k_config,
        top_m=top_m,
    )
    selected_original = np.asarray(cache.valid_cols, dtype=np.int64)[selected_valid]
    if cache.feature_names is not None:
        names = list(cache.feature_names)
    else:
        n_names = int(np.max(cache.valid_cols)) + 1 if len(cache.valid_cols) else 0
        names = [f"x{i}" for i in range(n_names)]
    if auto_k_config.knockoff_return == "prefix":
        path, path_indices, _objective = _cached_filter_path(
            cache,
            y,
            max_k,
            method="cefsplus",
            top_m=top_m,
            corr_prune=corr_prune,
            want_indices=True,
            return_objective=False,
            callback=_unused.get("callback"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        feature_blocks=_unused.get("feature_blocks"),
        )
        selected_count = min(selected_count, len(path))
        selected = path[:selected_count]
        selected_indices = path_indices[:selected_count]
        path_length = len(path)
        fdr_control = "none"
        approximate_fdr_control = False
    else:
        selected = [names[int(i)] for i in selected_original]
        selected_indices = selected_original.astype(int).tolist()
        path_length = selected_count
        fdr_control = (
            "approximate_plugin"
            if int(auto_k_config.knockoff_draws) == 1
            else "none"
        )
        approximate_fdr_control = int(auto_k_config.knockoff_draws) == 1
    _print_selected_k("Knockoff path", selected_count, verbose)
    summary = auto_k_summary(
        auto_k_config,
        selected_k=selected_count,
        path_length=path_length,
        effective_max_k=path_length,
        effective_min_k=0,
        diagnostics=auto_diag,
        extra={
            "knockoff_q": float(auto_k_config.knockoff_q),
            "knockoff_draws": int(auto_k_config.knockoff_draws),
            "knockoff_s_method": auto_k_config.knockoff_s_method,
            "knockoff_return": auto_k_config.knockoff_return,
            "fdr_control": fdr_control,
            "approximate_fdr_control": approximate_fdr_control,
            "per_draw_fdr_control": "approximate_plugin",
            "q_scope": "per_draw",
            "aggregation": (
                "single_draw"
                if int(auto_k_config.knockoff_draws) == 1
                else "selection_frequency"
            ),
            "aggregation_threshold": (
                None if int(auto_k_config.knockoff_draws) == 1 else 0.5
            ),
            "aggregation_fdr_control": (
                "not_applicable"
                if int(auto_k_config.knockoff_draws) == 1
                else "none"
            ),
            "aggregation_preserves_per_draw_fdr": (
                int(auto_k_config.knockoff_draws) == 1
            ),
            "count_only": auto_k_config.knockoff_return == "prefix",
            "corr_prune_disabled": True,
        },
    )
    return selected, selected_indices, auto_diag, summary


def select_gaussian_stability_path(
    *, cache, y: np.ndarray, method: str, max_k: int, top_m: int, auto_k_config: AutoKConfig,
    corr_prune: float | None | Literal["auto"] = "auto",
    verbose: bool = True,
    **_unused,
) -> GaussianAutoKResult:
    _reject_unsupported_block_auto_k(auto_k_config, _unused, cache)
    path, path_indices, _objective = _cached_filter_path(
        cache,
        y,
        max_k,
        method=method,
        top_m=top_m,
        corr_prune=corr_prune,
        want_indices=True,
        return_objective=False,
        callback=_unused.get("callback"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        feature_blocks=_unused.get("feature_blocks"),
    )
    check_auto_k_seed(auto_k_config)
    boot = bootstrap_paths(
        cache,
        y,
        B=int(auto_k_config.boot_B),
        max_k=len(path),
        boot_mode=auto_k_config.boot_mode,
        top_m=top_m,
        corr_prune=corr_prune,
        random_state=int(auto_k_config.random_state),
        method=method,
    )
    selected_count, auto_diag = select_k_stability(boot, len(cache.valid_cols), auto_k_config)
    selected_count = min(selected_count, len(path))
    freq = np.zeros(len(cache.valid_cols), dtype=np.float64)
    for boot_path in boot:
        prefix = np.asarray(boot_path[:selected_count], dtype=np.int64)
        prefix = prefix[(prefix >= 0) & (prefix < len(freq))]
        if prefix.size:
            freq[prefix] += 1.0
    if boot:
        freq /= float(len(boot))
    freq_order = np.lexsort((np.arange(len(freq), dtype=np.int64), -freq))
    freq_order = freq_order[freq[freq_order] > 0.0][:100]
    top_freq = {
        int(cache.valid_cols[int(i)]): float(freq[int(i)])
        for i in freq_order
    }
    _print_selected_k("Stability", selected_count, verbose)
    summary = auto_k_summary(
        auto_k_config,
        selected_k=selected_count,
        path_length=len(path),
        effective_max_k=int(auto_diag["k"].max()) if auto_diag is not None and not auto_diag.empty else 0,
        effective_min_k=_zero_capable_effective_min_k(
            auto_k_config,
            selected_k=selected_count,
            effective_max_k=int(auto_diag["k"].max()) if auto_diag is not None and not auto_diag.empty else 0,
        ),
        diagnostics=auto_diag,
        extra={
            "boot_B": int(auto_k_config.boot_B),
            "boot_mode": auto_k_config.boot_mode,
            "stability_rule": auto_k_config.stability_rule,
            "stopped_by": auto_diag.attrs.get("stopped_by")
            if auto_diag is not None
            else None,
            "max_phi": auto_diag.attrs.get("max_phi")
            if auto_diag is not None
            else None,
            "pi_at_k_hat": top_freq,
            "proxy_only_objective": True,
        },
    )
    return path[:selected_count], path_indices[:selected_count], auto_diag, summary


def select_gaussian_auto_path(
    *, cache, y: np.ndarray, method: str, max_k: int, top_m: int, auto_k_config: AutoKConfig,
    corr_prune: float | None | Literal["auto"] = "auto",
    groups: Optional[np.ndarray] = None, time: Optional[np.ndarray] = None,
    source_groups: Optional[np.ndarray] = None,
    source_time: Optional[np.ndarray] = None,
    verbose: bool = True,
    **kwargs,
) -> GaussianAutoKResult:
    auto_k_module.validate_auto_k_config(auto_k_config)
    if auto_k_config.k_method != "auto":
        raise ValueError("select_gaussian_auto_path requires AutoKConfig(k_method='auto')")
    _warn_unread_held_out_fields(
        auto_k_config,
        reads_splits=reads_inferred_splits(auto_k_config, method),
    )
    if auto_k_config.n_eff_mode == "cluster" and groups is None:
        raise ValueError("n_eff_mode='cluster' requires groups")
    from sift.selection.conditioning import omitted_conditioning, require_supported_auto_k

    from sift.selection.cefsplus_multi import as_regression_targets

    n_rows = int(getattr(cache, "n_rows_original", np.asarray(y).shape[0]))
    _y_arr, n_targets = as_regression_targets(y, n_rows)
    _reject_unsupported_multi_target_dense_check(auto_k_config, y, cache)
    conditioning_active = not omitted_conditioning(
        kwargs.get("include"), kwargs.get("exclude"), kwargs.get("candidates")
    )
    facts = _auto_route_facts(
        cache, method=method, groups=groups, time=time, n_targets=n_targets,
        conditioned=conditioning_active,
    )
    routed_config, reason = _auto_route_config(auto_k_config, facts)
    if auto_k_config.greedy_order == "cluster" and routed_config.k_method not in {
        "penalized_objective", "chi2_stop",
    }:
        raise ValueError(
            f"greedy_order='cluster' is unavailable on the routed {routed_config.k_method!r} "
            "path. Use Gaussian CEFS+ with k_method='penalized_objective' or 'chi2_stop'."
        )
    if kwargs.get("feature_blocks") is not None and not _feature_blocks_are_identity(
        kwargs.get("feature_blocks"), cache
    ):
        from sift.selection.blocks import SUPPORTED_BLOCK_AUTO_K

        if routed_config.k_method not in SUPPORTED_BLOCK_AUTO_K:
            routed_config = _strip_router_only_fields(
                replace(
                    auto_k_config,
                    k_method="penalized_objective",
                    objective_penalty="ebic",
                    min_k=0,
                )
            )
            reason = f"{reason}_blocks_fallback_ebic"
    route = {
        "chosen": routed_config.k_method,
        "reason": reason,
        "facts": facts,
        "objective_penalty": routed_config.objective_penalty
        if routed_config.k_method == "penalized_objective"
        else None,
        "strategy": routed_config.strategy
        if routed_config.k_method == "gaussian_cv"
        else None,
    }
    if conditioning_active and bool(auto_k_config.auto_dense_check):
        raise ValueError(
            "k_method='auto' with exact include/exclude/candidates conditioning "
            "cannot use auto_dense_check because the dense check rebuilds an "
            "unconditioned gaussian_cv path"
        )
    if conditioning_active:
        try:
            require_supported_auto_k(route["chosen"])
        except ValueError:
            remedy = (
                "k_method='penalized_objective', objective_penalty='ebic'"
                if method == "cefsplus" else "k_method='elbow'"
            )
            raise ValueError(
                "k_method='auto' cannot honor exact include/exclude/candidates "
                f"conditioning because the router chose unsupported "
                f"k_method={route['chosen']!r}. Use an explicit conditioned "
                f"method such as {remedy}, or omit the conditioning keywords."
            ) from None
    check_auto_k_seed(routed_config, auto_route=reason)
    runner_kwargs = {
        "cache": cache,
        "y": y,
        "method": method,
        "max_k": max_k,
        "top_m": top_m,
        "auto_k_config": routed_config,
        "corr_prune": corr_prune,
        "groups": groups,
        "time": time,
        "source_groups": source_groups,
        "source_time": source_time,
        "verbose": verbose,
        **kwargs,
    }
    with auto_k_module._suppress_auto_k_unused_field_warnings():
        selected, selected_indices, auto_diag, summary = _run_gaussian_routed_path(
            routed_config,
            **runner_kwargs,
        )
    stopped_by = summary.get("stopped_by")
    degenerate_stop = stopped_by in {"degenerate_folds", "degenerate"}
    empty_terminal_stop = not selected and stopped_by == "max_k"
    if (
        (degenerate_stop or empty_terminal_stop)
        and routed_config.k_method != "penalized_objective"
    ):
        fallback_config = _strip_router_only_fields(
            replace(
                auto_k_config,
                k_method="penalized_objective",
                objective_penalty="ebic",
                min_k=0,
            )
        )
        route["primary"] = route["chosen"]
        route["chosen"] = "penalized_objective"
        route["objective_penalty"] = "ebic"
        route["strategy"] = None
        route["fallback"] = {
            "chosen": "penalized_objective",
            "objective_penalty": "ebic",
            "reason": f"primary stopped_by={stopped_by}",
        }
        with auto_k_module._suppress_auto_k_unused_field_warnings():
            selected, selected_indices, auto_diag, summary = _run_gaussian_routed_path(
                fallback_config,
                **{
                    **runner_kwargs,
                    "auto_k_config": fallback_config,
                    # The fallback rebuilds the same greedy path under a different
                    # stopping rule. Do not duplicate/reset path progress events.
                    "callback": None,
                },
            )

    summary = dict(summary)
    summary["method"] = "auto"
    summary["routed_method"] = route["chosen"]
    saturated = bool(summary.get("selected_at_effective_max_k", False))
    configured_max_k = int(summary.get("max_k", routed_config.max_k))
    effective_max_k = int(summary.get("effective_max_k", configured_max_k))
    path_length = int(summary.get("path_length", len(selected)))
    selected_k = int(summary.get("selected_k", len(selected)))
    path_exhausted = bool(path_length < configured_max_k)
    evaluation_limited = bool(
        effective_max_k < min(path_length, configured_max_k)
    )
    summary["path_exhausted_before_max_k"] = path_exhausted
    summary["evaluation_limited_before_path_end"] = evaluation_limited
    summary["selected_at_path_end"] = bool(selected_k == path_length)
    route["saturated"] = saturated
    if saturated:
        if evaluation_limited:
            route["saturation_reason"] = "evaluation_curve_limited"
            message = (
                "Auto-K router selected the effective max_k because the evaluation "
                "curve ended before the available candidate path; the result is "
                "censored at a fold/statistical limit. Increasing max_k alone "
                "cannot extend this curve; inspect fold sample sizes and evaluation "
                "diagnostics."
            )
        elif path_exhausted and selected_k >= path_length:
            route["saturation_reason"] = "candidate_path_exhausted"
            message = (
                "Auto-K router selected the effective max_k because the candidate "
                "path was exhausted before configured max_k; the result is censored "
                "at the available path boundary. Increasing max_k alone cannot "
                "extend this path; inspect valid candidates and corr_prune/top_m "
                "settings."
            )
        else:
            route["saturation_reason"] = "configured_max_k"
            message = (
                "Auto-K router selected the effective max_k; the configured max_k "
                "was reached, so the result is censored and should be interpreted "
                "as at least that many features. Increase max_k or inspect the "
                "objective/risk curve before treating this as an interior "
                "automatic-k optimum."
            )
        warnings.warn(message, UserWarning, stacklevel=2)
    if not omitted_conditioning(
        runner_kwargs.get("include"),
        runner_kwargs.get("exclude"),
        runner_kwargs.get("candidates"),
    ) and bool(auto_k_config.auto_dense_check):
        raise ValueError(
            "auto_dense_check cannot honor exact include/exclude/candidates "
            "conditioning because it rebuilds an unconditioned gaussian_cv path"
        )
    with auto_k_module._suppress_auto_k_unused_field_warnings():
        _run_auto_dense_check(
            config=auto_k_config,
            summary=summary,
            route=route,
            cache=cache,
            y=y,
            method=method,
            groups=groups,
            time=time,
            top_m=top_m,
            corr_prune=corr_prune,
            feature_blocks=runner_kwargs.get("feature_blocks"),
        )
    summary["auto_routing"] = route
    return selected, selected_indices, auto_diag, summary


def _consensus_method_seed(random_state: int, method: str) -> int:
    """Derive deterministic, method-distinct consensus RNG streams."""
    entropy = [int(random_state) % (2**32), *[ord(char) for char in method.lower()]]
    return int(np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint32)[0])


def _consensus_method_k(
    name: str,
    *,
    cache,
    y,
    method: str,
    objective: np.ndarray,
    config: AutoKConfig,
    top_m: int,
    corr_prune,
    groups,
    time,
    source_groups,
    source_time,
    path_length: int,
) -> tuple[int | None, str]:
    lower = name.lower()
    base = replace(
        config,
        min_k=min(int(config.min_k), int(path_length)),
        max_k=path_length,
    )
    if lower in {"ebic", "ric"}:
        cfg = replace(
            base,
            k_method="penalized_objective",
            objective_penalty=lower,
            min_k=0,
        )
        k_hat, _diag = _select_penalized_count(
            objective,
            cfg,
            objective_scale="n_eff",
            n_samples=len(cache.sample_weight),
            sample_weight=cache.sample_weight,
            n_candidates=_discovery_n_candidates(cache, None),
            path_length=path_length,
        )
        return k_hat, ""
    if lower in {"posterior", "k_posterior"}:
        cfg = replace(base, k_method="k_posterior", min_k=0)
        k_hat, _diag = _select_posterior_count(
            objective,
            cfg,
            objective_scale="n_eff",
            n_samples=len(cache.sample_weight),
            sample_weight=cache.sample_weight,
            n_candidates=_discovery_n_candidates(cache, None),
            path_length=path_length,
        )
        return k_hat, ""
    if lower == "chi2_stop":
        cfg = replace(base, k_method="chi2_stop", min_k=0)
        n_eff, _source = _objective_n_eff(cfg, cache.sample_weight, len(cache.sample_weight))
        p_candidates, panel_eigs = _gain_test_candidate_inputs(
            cache,
            y,
            path_length,
            top_m,
            corr_prune,
            method,
            cfg,
        )
        k_hat, _diag = select_k_chi2_stop(
            objective,
            cfg,
            n_eff=n_eff,
            p_candidates=p_candidates,
            panel_eigs=panel_eigs,
        )
        return min(k_hat, path_length), ""
    if lower == "forward_stop":
        cfg = replace(base, k_method="forward_stop", min_k=0)
        n_eff, _source = _objective_n_eff(cfg, cache.sample_weight, len(cache.sample_weight))
        p_candidates, panel_eigs = _gain_test_candidate_inputs(
            cache,
            y,
            path_length,
            top_m,
            corr_prune,
            method,
            cfg,
        )
        k_hat, _diag = select_k_forward_stop(
            objective,
            cfg,
            n_eff=n_eff,
            p_candidates=p_candidates,
            panel_eigs=panel_eigs,
        )
        return min(k_hat, path_length), ""
    if lower == "changepoint":
        cfg = replace(base, k_method="changepoint")
        n_eff, _source = _objective_n_eff(cfg, cache.sample_weight, len(cache.sample_weight))
        k_hat, _diag = select_k_changepoint(
            objective,
            cfg,
            objective_scale=n_eff,
            n_eff=n_eff,
            p_candidates=len(cache.valid_cols),
        )
        return min(k_hat, path_length), ""
    if lower == "perm_gap":
        cfg = replace(
            base,
            k_method="perm_gap",
            random_state=_consensus_method_seed(int(config.random_state), lower),
        )
        nulls = null_objective_paths(
            cache,
            y,
            B=int(cfg.perm_B),
            max_k=path_length,
            null=cfg.perm_null,
            time=source_time,
            groups=source_groups,
            top_m=top_m,
            corr_prune=corr_prune,
            random_state=int(cfg.random_state),
        )
        k_hat, _diag = select_k_perm_gap(objective, nulls, cfg)
        return min(k_hat, path_length), ""
    if lower in {"gaussian_cv", "xfit_objective"}:
        strategy = effective_split_strategy(
            config, has_groups=groups is not None, has_time=time is not None
        )
        cfg = replace(
            base,
            k_method=lower,
            strategy=strategy,
            random_state=_consensus_method_seed(int(config.random_state), lower),
        )
        if lower == "gaussian_cv":
            curves = gaussian_cv_curves(
                cache,
                y,
                config=cfg,
                groups=groups,
                time=time,
                top_m=top_m,
                corr_prune=corr_prune,
                method=method,
            )
            k_hat, _diag = select_k_gaussian_cv(curves, cfg)
        else:
            curves = xfit_objective_curves(
                cache,
                y,
                config=cfg,
                groups=groups,
                time=time,
                top_m=top_m,
                corr_prune=corr_prune,
                method=method,
            )
            k_hat, _diag = select_k_xfit_objective(curves, cfg)
        return min(k_hat, path_length), f"strategy={strategy}"
    if lower == "stability":
        cfg = replace(
            base,
            k_method="stability",
            random_state=_consensus_method_seed(int(config.random_state), lower),
        )
        boot = bootstrap_paths(
            cache,
            y,
            B=int(cfg.boot_B),
            max_k=path_length,
            boot_mode=cfg.boot_mode,
            top_m=top_m,
            corr_prune=corr_prune,
            random_state=int(cfg.random_state),
        )
        k_hat, _diag = select_k_stability(boot, len(cache.valid_cols), cfg)
        return min(k_hat, path_length), ""
    return None, "unknown_method"


def select_gaussian_consensus_path(
    *, cache, y: np.ndarray, method: str, max_k: int, top_m: int, auto_k_config: AutoKConfig,
    corr_prune: float | None | Literal["auto"] = "auto",
    groups: Optional[np.ndarray] = None, time: Optional[np.ndarray] = None,
    source_groups: Optional[np.ndarray] = None,
    source_time: Optional[np.ndarray] = None,
    verbose: bool = True,
    **_unused,
) -> GaussianAutoKResult:
    _reject_unsupported_block_auto_k(auto_k_config, _unused, cache)
    auto_k_module.validate_auto_k_config(auto_k_config)
    path, path_indices, objective = _cached_filter_path(
        cache,
        y,
        max_k,
        method=method,
        top_m=top_m,
        corr_prune=corr_prune,
        want_indices=True,
        return_objective=True,
        callback=_unused.get("callback"),
        include=_unused.get("include"),
        exclude=_unused.get("exclude"),
        candidates=_unused.get("candidates"),
        feature_blocks=_unused.get("feature_blocks"),
    )
    gain_objective, auto_k_config, cluster = _cluster_deflated_objective(
        cache, y, path_indices, objective, auto_k_config, groups=groups, unused=_unused
    )
    check_auto_k_seed(auto_k_config)
    rows = []
    for name in auto_k_config.consensus_methods:
        start = time_module.perf_counter()
        note = ""
        with auto_k_module._suppress_auto_k_unused_field_warnings():
            try:
                k_hat, note = _consensus_method_k(
                    name,
                    cache=cache,
                    y=y,
                    method=method,
                    # perm_gap compares raw gains with its own permuted paths.
                    objective=objective if name.lower() == "perm_gap" else gain_objective,
                    config=auto_k_config,
                    top_m=top_m,
                    corr_prune=corr_prune,
                    groups=groups,
                    time=time,
                    source_groups=source_groups,
                    source_time=source_time,
                    path_length=len(path),
                )
            except Exception as exc:
                raise ValueError(f"consensus submethod {name!r} failed: {exc}") from exc
        if k_hat is None:
            raise ValueError(f"consensus submethod {name!r} did not return a k value: {note}")
        rows.append(
            {
                "method": name,
                "k_hat": int(k_hat),
                "runtime_s": float(time_module.perf_counter() - start),
                "note": note,
                "participated": True,
            }
        )
    auto_diag = pd.DataFrame(rows)
    participated = auto_diag[auto_diag["participated"]]
    if participated.empty:
        notes = ", ".join(
            f"{row.method}: {row.note or 'no result'}"
            for row in auto_diag.itertuples(index=False)
        )
        raise ValueError(
            "consensus auto-k did not get a result from any configured method; "
            f"methods={tuple(auto_k_config.consensus_methods)!r}; notes={notes}"
        )
    values = sorted(participated["k_hat"].astype(int).tolist())
    selected_count = int(values[(len(values) - 1) // 2])
    selected_count = min(selected_count, len(path))
    min_k = max(1, int(np.nanmin(participated["k_hat"].to_numpy(dtype=float))))
    spread = float(np.nanmax(participated["k_hat"].to_numpy(dtype=float)) / min_k)
    if np.isfinite(spread) and spread > 2.0:
        warnings.warn(
            "consensus auto-k methods disagree by more than 2x; k is ill-determined.",
            UserWarning,
            stacklevel=2,
        )
    auto_diag["selected"] = auto_diag["k_hat"] == selected_count
    _print_selected_k("Consensus", selected_count, verbose)
    effective_max_k = len(path)
    summary = auto_k_summary(
        auto_k_config,
        selected_k=selected_count,
        path_length=len(path),
        effective_max_k=effective_max_k,
        effective_min_k=_zero_capable_effective_min_k(
            auto_k_config,
            selected_k=selected_count,
            effective_max_k=effective_max_k,
        ),
        diagnostics=auto_diag,
        extra={
            "consensus_spread": spread,
            "consensus_n_methods": int(participated.shape[0]),
            "proxy_only_objective": True,
        },
    )
    _add_cluster_diagnostics(auto_diag, summary, cluster)
    return path[:selected_count], path_indices[:selected_count], auto_diag, summary

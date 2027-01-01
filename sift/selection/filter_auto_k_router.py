"""Auto-k router configuration helpers."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from sift._deprecate import warn_external
from sift.selection.auto_k import AutoKConfig
from sift.selection.auto_k_config import _differs_from_default


def auto_k_mode_label(config: AutoKConfig) -> str:
    labels = {
        "auto": "auto",
        "chi2_stop": f"chi2_stop/alpha={config.alpha:g}",
        "forward_stop": f"forward_stop/alpha={config.alpha:g}",
        "perm_gap": f"perm_gap/{config.perm_null}/{config.gap_rule}",
        "knockoff_path": f"knockoff_path/q={config.knockoff_q:g}/{config.knockoff_return}",
        "xfit_objective": f"xfit_objective/{config.strategy}/{config.selection_rule}",
        "gaussian_cv": f"gaussian_cv/{config.strategy}/{config.selection_rule}",
        "k_posterior": f"k_posterior/{config.posterior_pick}",
        "stability": f"stability/{config.stability_rule}",
        "changepoint": "changepoint",
        "consensus": "consensus",
        "elbow": "elbow",
        "penalized_objective": f"penalized_objective/{config.objective_penalty}",
        "evaluate": f"evaluate/{config.strategy}/{config.selection_rule}",
    }
    return labels[config.k_method]


def _auto_route_facts(
    cache, *, method: str, groups, time, n_targets: int = 1, conditioned: bool = False
) -> dict:
    w = np.asarray(cache.sample_weight, dtype=np.float64).reshape(-1)
    weight_sum = float(np.sum(w))
    sum_sq = float(np.sum(w * w))
    n_eff_kish = float(weight_sum * weight_sum / sum_sq) if sum_sq > 0.0 else float("nan")
    n_rows = int(w.size)
    p_valid = int(len(cache.valid_cols))
    return {
        "selector_method": method,
        "n_rows": n_rows,
        "p_valid": p_valid,
        "n_eff_kish": n_eff_kish,
        "n_eff_over_p": float(n_eff_kish / p_valid) if p_valid > 0 else float("inf"),
        "weight_skew_ratio": float(n_eff_kish / n_rows) if n_rows > 0 else float("nan"),
        "has_groups": groups is not None,
        "has_time": time is not None,
        "n_targets": int(n_targets),
        "has_conditioning": bool(conditioned),
    }


_AUTOK_FIELD_DEFAULTS = AutoKConfig()


def _strip_router_only_fields(config: AutoKConfig) -> AutoKConfig:
    """Reset fields consumed by the router itself before dispatching a routed method.

    The dense-check knobs are read from the caller's original ``auto`` config;
    leaving them on the routed copy makes the routed method's unused-field
    validation warn about options the router already honored.
    """
    return replace(
        config,
        auto_dense_check=_AUTOK_FIELD_DEFAULTS.auto_dense_check,
        auto_dense_min_k=_AUTOK_FIELD_DEFAULTS.auto_dense_min_k,
        auto_dense_min_frac=_AUTOK_FIELD_DEFAULTS.auto_dense_min_frac,
        auto_dense_disagreement_ratio=_AUTOK_FIELD_DEFAULTS.auto_dense_disagreement_ratio,
    )


def reads_inferred_splits(config: AutoKConfig, method: str) -> bool:
    """Whether this run scores held-out rows under splits that follow the context.

    True for the router on Gaussian mRMR, JMI and JMIM, for its dense check on
    CEFS+, and for the cross-fitted members of a consensus.
    """
    if config.k_method == "consensus":
        members = {name.lower() for name in config.consensus_methods}
        return bool(members & {"gaussian_cv", "xfit_objective"})
    return config.k_method == "auto" and (method != "cefsplus" or bool(config.auto_dense_check))


def effective_split_strategy(config: AutoKConfig, *, has_groups: bool, has_time: bool) -> str:
    """Return the split scheme that the supplied context allows.

    Without ``time`` the default ``'time_holdout'`` holds out whole groups, or
    shuffled rows if there are no groups either.
    """
    if config.strategy == "group_cv" and not has_groups:
        raise ValueError(
            f"k_method={config.k_method!r} with strategy='group_cv' requires groups. "
            "Pass groups=, or use strategy='kfold' for rows that are independent."
        )
    if config.strategy == "time_holdout" and not has_time:
        return "group_cv" if has_groups else "kfold"
    return config.strategy


def _warn_unread_held_out_fields(config: AutoKConfig, *, reads_splits: bool) -> None:
    """Name held-out settings that no route reads.

    They ask for a held-out score, which the router gives only to the Gaussian
    mRMR, JMI and JMIM paths and to the dense check (``reads_splits``), and by
    its own metric and rule even there.
    """
    fields = ["metric", "n_splits", "selection_rule", "score_abs_tol", "score_rel_tol"]
    fields += ["plateau_prefer", "plateau_min_points"]
    if not reads_splits:
        fields += ["strategy", "val_frac", "one_se_multiplier"]
    unread = [
        name
        for name in fields
        if _differs_from_default(getattr(config, name), getattr(_AUTOK_FIELD_DEFAULTS, name))
    ]
    if unread:
        warn_external(
            f"AutoKConfig sets {', '.join(unread)}, but k_method='auto' does not use "
            "that here. Set k_method='evaluate' to size by held-out score.",
            UserWarning,
        )


def _auto_route_config(config: AutoKConfig, facts: dict) -> tuple[AutoKConfig, str]:
    if facts["selector_method"] != "cefsplus":
        strategy = effective_split_strategy(
            config, has_groups=facts["has_groups"], has_time=facts["has_time"]
        )
        # A time holdout is a single split, so the one-SE rule has no split
        # spread to work with and would immediately fall back to "best" with a
        # warning. Route that case to "best" explicitly.
        selection_rule = "best" if strategy == "time_holdout" else "one_se"
        routed = replace(
            config,
            k_method="gaussian_cv",
            strategy=strategy,
            selection_rule=selection_rule,
            min_k=max(1, int(config.min_k)),
        )
        reason = "non_cefsplus_gaussian_selector"
    elif facts["p_valid"] > facts["n_eff_kish"]:
        # With more columns than rows a deep path fits any target exactly, and
        # its gains outgrow every EBIC penalty.
        reason = "p_valid_exceeds_kish_n_eff"
        if int(facts.get("n_targets", 1)) >= 2:
            routed = replace(
                config,
                k_method="penalized_objective",
                objective_penalty="ebic",
                min_k=0,
            )
            reason = f"{reason}_multi_target_ebic"
        elif facts["has_groups"] or facts["has_conditioning"] or config.greedy_order == "cluster":
            # perm_gap has no conditioned null, and shuffling within groups
            # hides columns that are constant in a group.
            routed = replace(config, k_method="chi2_stop", min_k=0)
            reason = f"{reason}_groups_or_conditioning"
        else:
            routed = replace(config, k_method="perm_gap", min_k=0, perm_null="auto")
    elif facts["weight_skew_ratio"] < 0.8:
        multi_target = int(facts.get("n_targets", 1)) >= 2
        # perm_gap cannot apply the requested cluster design effects.
        if multi_target or config.n_eff_mode == "cluster":
            routed = replace(
                config,
                k_method="penalized_objective",
                objective_penalty="ebic",
                min_k=0,
            )
            reason = (
                "heavy_weight_skew_multi_target_ebic"
                if multi_target
                else "heavy_weight_skew_cluster_ebic"
            )
        else:
            routed = replace(config, k_method="perm_gap", min_k=0, perm_null="auto")
            reason = "heavy_weight_skew"
    else:
        routed = replace(
            config,
            k_method="penalized_objective",
            objective_penalty="ebic",
            min_k=0,
        )
        reason = "measured_default_ebic"
    return _strip_router_only_fields(routed), reason

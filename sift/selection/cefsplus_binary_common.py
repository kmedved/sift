"""Shared validation and preparation helpers for binary CEFS+."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd

from sift._logging import logger
from sift._progress import ProgressCallback
from sift._preprocess import (
    BalancedBinaryWeights,
    TargetCVEncoder,
    encode_categoricals,
    ensure_weights,
    subsample_xy,
    validate_inputs,
    validate_k,
)
from sift._unsupervised_cat import (
    UnsupervisedCatEncoder,
    is_unsupervised_cat_encoding,
    require_unsupervised_auto_k,
)
from sift.selection.auto_k import (
    AutoKConfig,
)
from sift.selection.cefsplus_binary import (
    BinaryCEFSPlusPath,
    _weighted_standardize_dropping_exact_constants,
    fit_logistic_ridge,
    predict_logistic,
    select_binary_logistic_path,
    validate_corr_prune,
    weighted_standardize,
)


@dataclass(frozen=True)
class BinaryOptions:
    k_value: int | Literal["auto"]
    loss: str
    top_m: int | None
    corr_prune: float | None
    subsample: int | None
    ridge: float
    refit_every: int
    loo_smoothing: float
    loo_clip_min: float
    loo_clip_max: float


@dataclass(frozen=True)
class BinaryProblem:
    n_rows: int
    n_features_input: int
    groups: np.ndarray | None
    time: np.ndarray | None
    y01: np.ndarray
    raw_y: np.ndarray
    target_mapping: dict
    weights: np.ndarray
    weighted: bool
    encoding_sample_weight: np.ndarray | None = None
    target_balance: BalancedBinaryWeights | None = None


@dataclass(frozen=True)
class BinaryPathRun:
    path: BinaryCEFSPlusPath
    feature_names: list[str]
    X_sub: np.ndarray
    y_sub: np.ndarray
    w_sub: np.ndarray
    row_idx: np.ndarray
    top_m_eff: int | None
    cat_features: list[str] | None
    #: The fitted encoder's own ``encoding_cv_``, or ``None`` when no
    #: categorical encoding ran.  Result metadata reads this instead of
    #: reconstructing a split count from rows the encoder never used.
    encoding_cv: dict | None = None
    include_original: tuple[int, ...] = ()
    prefix_widths: tuple[int, ...] | None = None
    n_discovery_candidates: int | None = None


@dataclass(frozen=True)
class BinarySelection:
    selected_features: list[str]
    selected_original: list[int]
    selected_scores: list[float]
    auto_diag: pd.DataFrame | None = None
    auto_objective: np.ndarray | None = None
    auto_summary: dict | None = None


def resolve_cat_features(
    X: Union[pd.DataFrame, np.ndarray],
    cat_features: Optional[List[str]],
) -> Optional[List[str]]:
    if cat_features is None and isinstance(X, pd.DataFrame):
        return X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    return cat_features


def validate_binary_options(
    k,
    *,
    loss: str,
    top_m: Optional[int],
    corr_prune: float | None,
    subsample: Optional[int],
    ridge: float,
    refit_every: int,
    cat_encoding: str,
    loo_smoothing: float,
    loo_clip_min: float,
    loo_clip_max: float,
    sample_weight: np.ndarray | None,
    class_weight,
) -> BinaryOptions:
    k_value = validate_k(k)
    try:
        ridge_float = float(ridge)
    except (TypeError, ValueError) as exc:
        raise ValueError("ridge must be positive and finite") from exc
    if not np.isfinite(ridge_float) or ridge_float <= 0.0:
        raise ValueError("ridge must be positive and finite")
    if (
        isinstance(refit_every, (bool, np.bool_))
        or not isinstance(refit_every, (int, np.integer))
        or int(refit_every) < 1
    ):
        raise ValueError("refit_every must be a positive integer")
    if cat_encoding not in {
        "none",
        "target_cv",
        "target",
        "loo",
        "james_stein",
        "loo_logit",
        "onehot",
        "ordinal",
        "frequency",
    }:
        raise ValueError(
            "cat_encoding must be one of 'none', 'target_cv', 'onehot', "
            "'ordinal', 'frequency', 'target', 'loo', 'james_stein', or "
            "'loo_logit'."
        )

    try:
        loo_smoothing_float = float(loo_smoothing)
        loo_clip_min_float = float(loo_clip_min)
        loo_clip_max_float = float(loo_clip_max)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "loo_smoothing and LOO-logit clip bounds must be finite numeric values"
        ) from exc
    if loo_smoothing_float <= 0.0 or not np.isfinite(loo_smoothing_float):
        raise ValueError("loo_smoothing must be positive and finite")
    if (
        not np.isfinite(loo_clip_min_float)
        or not np.isfinite(loo_clip_max_float)
        or not 0.0 < loo_clip_min_float < loo_clip_max_float < 1.0
    ):
        raise ValueError("loo_clip_min and loo_clip_max must satisfy 0 < min < max < 1")

    loss_eff = str(loss).lower()
    if loss_eff not in {"logloss", "brier"}:
        raise ValueError("loss must be one of 'logloss' or 'brier'")

    return BinaryOptions(
        k_value=k_value,
        loss=loss_eff,
        top_m=validate_optional_positive_int(top_m, "top_m"),
        corr_prune=validate_corr_prune(corr_prune),
        subsample=validate_optional_positive_int(subsample, "subsample"),
        ridge=ridge_float,
        refit_every=int(refit_every),
        loo_smoothing=loo_smoothing_float,
        loo_clip_min=loo_clip_min_float,
        loo_clip_max=loo_clip_max_float,
    )


def prepare_binary_problem(
    X,
    y,
    *,
    groups: Optional[np.ndarray],
    time: Optional[np.ndarray],
    sample_weight: np.ndarray | None,
    class_weight,
) -> BinaryProblem:
    x_shape = X.shape if hasattr(X, "shape") else np.asarray(X).shape
    if len(x_shape) != 2:
        raise ValueError("X must be a 2D feature matrix")
    n_rows = int(x_shape[0])
    n_features_input = int(x_shape[1])
    y01, raw_y, target_mapping = validate_binary_target(y)
    if len(y01) != n_rows:
        raise ValueError(f"X has {n_rows} rows but y has {len(y01)}")
    weights, weighted = resolve_binary_weights(
        y01,
        raw_y,
        sample_weight=sample_weight,
        class_weight=class_weight,
    )
    check_binary_effective_weights(y01, weights)
    return BinaryProblem(
        n_rows=n_rows,
        n_features_input=n_features_input,
        groups=groups,
        time=time,
        y01=y01,
        raw_y=raw_y,
        target_mapping=target_mapping,
        weights=weights,
        weighted=weighted,
        encoding_sample_weight=(
            None
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        ),
        target_balance=(
            BalancedBinaryWeights(sample_weight) if class_weight == "balanced" else None
        ),
    )


def build_binary_logloss_path(
    X,
    problem: BinaryProblem,
    options: BinaryOptions,
    *,
    auto_k_config: AutoKConfig | None,
    cat_features: Optional[List[str]],
    cat_encoding: str,
    allow_full_data_target_encoding: bool,
    random_state: int,
    verbose: bool,
    target_cv_n_splits: int = 5,
    target_cv_smoothing: Literal["auto"] | float = "auto",
    target_prior: float | None = None,
    warmup_policy: Literal["exclude", "zero_weight"] = "zero_weight",
    callback: ProgressCallback | None = None,
    include_idx: np.ndarray | None = None,
    candidate_idx: np.ndarray | None = None,
    feature_blocks=None,
) -> BinaryPathRun:
    path_k = int(auto_k_config.max_k) if options.k_value == "auto" else int(options.k_value)
    cat_features = resolve_cat_features(X, cat_features)
    if is_unsupervised_cat_encoding(cat_encoding) and auto_k_config is not None:
        require_unsupervised_auto_k(auto_k_config.k_method)
    if is_unsupervised_cat_encoding(cat_encoding):
        encoding_weight = problem.encoding_sample_weight
    else:
        encoding_weight = problem.weights if problem.weighted else None
    fit_idx = None
    if (
        is_unsupervised_cat_encoding(cat_encoding)
        and auto_k_config is not None
        and str(auto_k_config.k_method) == "evaluate"
        and auto_k_config.strategy == "time_holdout"
        and problem.time is not None
        and isinstance(X, pd.DataFrame)
    ):
        from sift.selection.auto_k_core import time_holdout_split

        fit_idx, _ = time_holdout_split(problem.time, float(auto_k_config.val_frac))
        fit_idx = np.asarray(fit_idx)
    X_encoded, encoding_weights, encoding_cv = encode_categoricals_for_binary_selector(
        X,
        problem.y01,
        cat_features,
        cat_encoding,
        allow_full_data_target_encoding=allow_full_data_target_encoding,
        loo_smoothing=options.loo_smoothing,
        loo_clip_min=options.loo_clip_min,
        loo_clip_max=options.loo_clip_max,
        sample_weight=encoding_weight,
        target_balance=problem.target_balance,
        groups=problem.groups,
        time=problem.time,
        target_cv_n_splits=target_cv_n_splits,
        target_cv_smoothing=target_cv_smoothing,
        target_prior=target_prior,
        warmup_policy=warmup_policy,
        return_effective_weights=True,
        fit_idx=fit_idx,
    )
    # The logistic path works in float64 throughout; skipping the classic
    # float32 round trip keeps large-offset or tiny-scale columns intact.
    X_arr, _, feature_names = validate_inputs(
        X_encoded, problem.y01, "regression", dtype=np.float64
    )
    X_sub, y_sub, w_sub, row_idx = subsample_xy(
        X_arr,
        problem.y01,
        options.subsample,
        random_state,
        sample_weight=problem.weights if encoding_weights is None else encoding_weights,
        return_idx=True,
    )
    check_binary_effective_weights(y_sub, w_sub)

    top_m_eff = None if options.top_m is None else max(options.top_m, path_k)
    if verbose:
        print_binary_path_message(problem, options, auto_k_config, path_k, top_m_eff)

    path = select_binary_logistic_path(
        X_sub.astype(np.float64, copy=False),
        y_sub.astype(np.float64, copy=False),
        w_sub.astype(np.float64, copy=False),
        feature_names,
        k=path_k,
        top_m=top_m_eff,
        corr_prune=options.corr_prune,
        ridge=options.ridge,
        refit_every=options.refit_every,
        callback=callback,
        include_idx=include_idx,
        candidate_idx=candidate_idx,
        feature_blocks=feature_blocks,
    )
    prefix_widths = tuple(path.prefix_widths) if path.prefix_widths else None
    return BinaryPathRun(
        path=path,
        feature_names=feature_names,
        X_sub=X_sub,
        y_sub=y_sub,
        w_sub=w_sub,
        row_idx=row_idx,
        top_m_eff=top_m_eff,
        cat_features=cat_features,
        encoding_cv=encoding_cv,
        include_original=tuple(int(i) for i in (include_idx if include_idx is not None else ())),
        prefix_widths=prefix_widths,
        n_discovery_candidates=(
            int(path.n_discovery_candidates) if prefix_widths is not None else None
        ),
    )


def print_binary_path_message(
    problem: BinaryProblem,
    options: BinaryOptions,
    auto_k_config: AutoKConfig | None,
    path_k: int,
    top_m_eff: int | None,
) -> None:
    weighted_label = "weighted " if problem.weighted else ""
    if options.k_value != "auto":
        logger.info(
            f"CEFS+ binary {weighted_label}logloss: selecting {path_k} features "
            f"(top_m={top_m_eff}, corr_prune={options.corr_prune})"
        )
        return
    assert auto_k_config is not None
    if auto_k_config.k_method == "elbow":
        mode = "elbow"
    elif auto_k_config.k_method == "penalized_objective":
        mode = (
            f"penalized_objective/{auto_k_config.objective_penalty}/"
            f"{auto_k_config.binary_objective_mode}"
        )
    else:
        mode = f"evaluate/{auto_k_config.strategy}/{auto_k_config.selection_rule}"
    logger.info(
        f"CEFS+ binary {weighted_label}logloss auto-k ({mode}): "
        f"building path to {path_k} features "
        f"(top_m={top_m_eff}, corr_prune={options.corr_prune})"
    )


def binary_selection_prefix(
    path,
    selected_count: int,
    *,
    selected_features: list[str] | None = None,
    auto_diag: pd.DataFrame | None = None,
    auto_objective: np.ndarray | None = None,
    auto_summary: dict | None = None,
) -> BinarySelection:
    widths = tuple(getattr(path, "prefix_widths", ()) or ())
    n_steps = max(int(selected_count), 0)
    if selected_features is None:
        if widths:
            raw_n = 0 if n_steps <= 0 else int(widths[min(n_steps, len(widths)) - 1])
            selected_features = path.selected_features[:raw_n]
            selected_original = path.selected_original[:raw_n]
        else:
            selected_features = path.selected_features[:n_steps]
            selected_original = path.selected_original[:n_steps]
    else:
        raw_n = len(selected_features)
        selected_original = path.selected_original[:raw_n]
    n_scores = n_steps if widths else len(selected_original)
    return BinarySelection(
        selected_features=selected_features,
        selected_original=selected_original,
        selected_scores=path.path_scores[:n_scores],
        auto_diag=auto_diag,
        auto_objective=auto_objective,
        auto_summary=auto_summary,
    )


def validate_binary_target(y) -> tuple[np.ndarray, np.ndarray, dict]:
    raw_nd = np.asarray(y)
    if raw_nd.ndim == 2 and int(raw_nd.shape[1]) > 1:
        raise ValueError(
            "2-D y is not supported for binary CEFS+; use select_cefsplus for "
            "joint continuous multi-target selection"
        )
    raw = raw_nd.ravel()
    if pd.isna(raw).any():
        raise ValueError("Missing values in y are not allowed for binary CEFS+.")
    if raw.size == 0:
        raise ValueError("y must contain at least one row")

    try:
        numeric = raw.astype(np.float64)
    except (TypeError, ValueError):
        numeric = None
    if numeric is not None and not np.isfinite(numeric).all():
        raise ValueError("Non-finite values in y are not allowed for binary CEFS+.")

    unique = pd.unique(raw)
    if len(unique) != 2:
        raise ValueError("binary CEFS+ requires exactly two target classes")

    unique_values = [
        value.item() if isinstance(value, np.generic) else value
        for value in unique.tolist()
    ]
    if all(isinstance(value, (bool, np.bool_)) for value in unique_values):
        y01 = raw.astype(bool).astype(np.float64)
        classes = [False, True]
    elif numeric is not None:
        classes = sorted(
            unique_values,
            key=lambda value: (float(value), type(value).__qualname__, repr(value)),
        )
        class0_numeric = float(classes[0])
        class1_numeric = float(classes[1])
        if class0_numeric != class1_numeric:
            # Common numeric and numeric-string targets can be mapped in one
            # vectorized pass. Preserve the slower raw-value mapping only for
            # distinct labels with the same numeric representation (for
            # example, "2" and "02").
            y01 = (numeric == class1_numeric).astype(np.float64)
        else:
            class_to_code = {classes[0]: 0.0, classes[1]: 1.0}
            y01 = np.asarray(
                [
                    class_to_code[
                        value.item() if isinstance(value, np.generic) else value
                    ]
                    for value in raw
                ],
                dtype=np.float64,
            )
    else:
        classes = sorted(
            unique_values,
            key=lambda value: (type(value).__qualname__, repr(value)),
        )
        class_to_code = {classes[0]: 0.0, classes[1]: 1.0}
        y01 = np.asarray(
            [
                class_to_code[value.item() if isinstance(value, np.generic) else value]
                for value in raw
            ],
            dtype=np.float64,
        )

    return y01, raw, {classes[0]: 0, classes[1]: 1}


def resolve_binary_weights(
    y01: np.ndarray,
    raw_y: np.ndarray,
    *,
    sample_weight: np.ndarray | None,
    class_weight,
) -> tuple[np.ndarray, bool]:
    n = len(y01)
    w = ensure_weights(sample_weight, n, normalize=False)
    weighted = sample_weight is not None or class_weight is not None
    balanced = isinstance(class_weight, str) and class_weight == "balanced"
    if isinstance(class_weight, dict):
        multipliers = np.ones(n, dtype=np.float64)
        for code in (0.0, 1.0):
            mask = y01 == code
            raw_key = pd.unique(raw_y[mask])[0]
            multipliers[mask] = class_weight_value(class_weight, raw_key)
        w = w * multipliers
    elif class_weight is not None and not balanced:
        raise ValueError("class_weight must be None, 'balanced', or a dict")

    # Zero-weight rows must stay out of the mean: target encoding smooths by
    # weight mass, so including them would inflate every other row's evidence.
    active = w > 0.0
    weights = np.zeros(n, dtype=np.float64)
    if balanced:
        weights[active] = BalancedBinaryWeights(w[active]).resolve(y01[active])
    else:
        weights[active] = ensure_weights(w[active], int(active.sum()), normalize=True)
    return weights, weighted


def class_weight_value(class_weight: dict, raw_key) -> float:
    if raw_key not in class_weight:
        raise ValueError(
            "class_weight dict must provide weights for both raw binary class labels"
        )
    try:
        value = float(class_weight[raw_key])
    except (TypeError, ValueError) as exc:
        raise ValueError("class_weight values must be finite and non-negative") from exc
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("class_weight values must be finite and non-negative")
    return value


def check_binary_effective_weights(y01: np.ndarray, w: np.ndarray) -> None:
    for cls in (0.0, 1.0):
        if float(np.sum(w[y01 == cls])) <= 0.0:
            raise ValueError("Each binary class must have positive effective weight")


def validate_optional_positive_int(value, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer or None")
    value_int = int(value)
    if value_int < 1:
        raise ValueError(f"{name} must be a positive integer or None")
    return value_int


def encode_categoricals_for_binary_selector(
    X: Union[pd.DataFrame, np.ndarray],
    y01: np.ndarray,
    cat_features: Optional[List[str]],
    cat_encoding: str,
    *,
    allow_full_data_target_encoding: bool,
    loo_smoothing: float,
    loo_clip_min: float,
    loo_clip_max: float,
    sample_weight: np.ndarray | None,
    target_balance: BalancedBinaryWeights | None = None,
    groups: np.ndarray | None = None,
    time: np.ndarray | None = None,
    target_cv_n_splits: int = 5,
    target_cv_smoothing: Literal["auto"] | float = "auto",
    target_prior: float | None = None,
    warmup_policy: Literal["exclude", "zero_weight"] = "zero_weight",
    return_effective_weights: bool = False,
    fit_idx: np.ndarray | None = None,
) -> Union[
    pd.DataFrame,
    np.ndarray,
    tuple[Union[pd.DataFrame, np.ndarray], np.ndarray | None, dict | None],
]:
    """Encode binary-route categoricals.

    With ``return_effective_weights=True`` the result is
    ``(X_encoded, effective_weights, encoding_cv)``, where ``encoding_cv`` is
    the fitted ``target_cv`` encoder's own fold metadata or ``None`` when no
    encoding was applied.
    """
    effective_weights = None
    encoding_cv: dict | None = None
    if not cat_features or cat_encoding == "none":
        return (
            (X, effective_weights, encoding_cv) if return_effective_weights else X
        )
    if not isinstance(X, pd.DataFrame):
        raise TypeError("cat_features/cat_encoding require X to be a pandas DataFrame.")
    present_cat_features = [col for col in cat_features if col in X.columns]
    if not present_cat_features:
        # A requested-but-absent categorical column is silently ignored, exactly
        # as the legacy supervised encodings do; no encoding metadata is
        # attached because no encoding ran.
        return (
            (X, effective_weights, encoding_cv) if return_effective_weights else X
        )
    if cat_encoding in {"target", "loo", "james_stein", "loo_logit"} and not allow_full_data_target_encoding:
        raise ValueError(
            f"cat_encoding='{cat_encoding}' fits a supervised categorical encoder "
            "on the full dataset in function-style selectors. Pass "
            "allow_full_data_target_encoding=True to opt into this leakage-prone "
            "behavior, or set cat_encoding='none' and pre-encode categoricals in a "
            "leakage-safe pipeline."
        )
    if is_unsupervised_cat_encoding(cat_encoding):
        encoder = UnsupervisedCatEncoder(present_cat_features, method=cat_encoding)
        fit_frame = X
        fit_weight = sample_weight
        if fit_idx is not None:
            idx = np.asarray(fit_idx)
            fit_frame = X.iloc[idx]
            if fit_weight is not None:
                fit_weight = np.asarray(fit_weight)[idx]
        encoder.fit(fit_frame, sample_weight=fit_weight)
        X_encoded = encoder.transform(X)
    elif cat_encoding == "target_cv":
        encoder = TargetCVEncoder(
            present_cat_features,
            target_type="binary",
            smooth=target_cv_smoothing,
            cv=target_cv_n_splits,
            target_prior=target_prior,
            warmup_policy=warmup_policy,
        )
        X_encoded = encoder.fit_transform(
            X,
            y01,
            sample_weight=sample_weight,
            balance=target_balance,
            groups=groups,
            time=time,
        )
        effective_weights = getattr(encoder, "effective_sample_weight_", None)
        encoding_cv = dict(encoder.encoding_cv_)
    else:
        X_encoded = encode_categoricals(
            X,
            y01,
            present_cat_features,
            cat_encoding,
            loo_smoothing=loo_smoothing,
            loo_clip_min=loo_clip_min,
            loo_clip_max=loo_clip_max,
            sample_weight=sample_weight,
            target_type="binary",
        )
    return (
        (X_encoded, effective_weights, encoding_cv)
        if return_effective_weights
        else X_encoded
    )


def binary_refit_loglik_gains(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    w_sub: np.ndarray,
    selected_original: list[int],
    *,
    ridge: float,
    include_original: Sequence[int] | None = None,
    prefix_widths: Sequence[int] | None = None,
) -> tuple[np.ndarray, int]:
    """Compute unpenalized weighted log-likelihood gains along a binary path."""
    if not selected_original:
        return np.empty(0, dtype=np.float64), 0
    base = [int(i) for i in (include_original or ())]
    columns = base + [int(i) for i in selected_original]
    X_selected = np.asarray(X_sub[:, columns], dtype=np.float64)
    if prefix_widths:
        Z_selected, valid_mask, _, _ = _weighted_standardize_dropping_exact_constants(
            X_selected, w_sub
        )
    else:
        Z_selected, valid_mask, _, _ = weighted_standardize(X_selected, w_sub)
    n_steps = len(prefix_widths) if prefix_widths else len(selected_original)
    gains = np.full(n_steps, -np.inf, dtype=np.float64)
    failures = 0
    if prefix_widths is None and not bool(np.all(valid_mask)):
        failures += int(np.sum(~valid_mask))

    p0 = np.clip(float(np.sum(w_sub * y_sub) / np.sum(w_sub)), 1e-12, 1.0 - 1e-12)
    ll0 = binary_loglik_from_prob(
        y_sub,
        w_sub,
        np.full(len(y_sub), p0, dtype=np.float64),
    )
    n_base = int(np.sum(valid_mask[: len(base)])) if len(base) else 0
    beta = None
    if n_base:
        try:
            beta = fit_logistic_ridge(
                Z_selected[:, :n_base], y_sub, w_sub, ridge=ridge
            )
            p_base = predict_logistic(Z_selected[:, :n_base], beta)
            ll0 = binary_loglik_from_prob(y_sub, w_sub, p_base)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            raise ValueError(
                "include features could not be fit in the binary logistic path; "
                "they cannot initialize exact conditioning"
            )
    if prefix_widths:
        orig_to_z = {}
        z_pos = 0
        for i, keep in enumerate(valid_mask):
            if keep:
                orig_to_z[int(columns[i])] = z_pos
                z_pos += 1
        step_ends: list[int] = []
        for width in prefix_widths:
            raw_prefix = base + [int(i) for i in selected_original[: int(width)]]
            end = n_base
            for orig in raw_prefix[len(base):]:
                if int(orig) in orig_to_z:
                    end = orig_to_z[int(orig)] + 1
            step_ends.append(end)
        loop = list(enumerate(step_ends, start=1))
    else:
        max_prefix = min(Z_selected.shape[1] - n_base, len(selected_original))
        loop = [(t, n_base + t) for t in range(1, max_prefix + 1)]
    for t, end in loop:
        try:
            beta = fit_logistic_ridge(
                Z_selected[:, :end],
                y_sub,
                w_sub,
                ridge=ridge,
                beta_init=beta,
            )
            p = predict_logistic(Z_selected[:, :end], beta)
            gains[t - 1] = binary_loglik_from_prob(y_sub, w_sub, p) - ll0
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            failures += 1
            beta = None
    return gains, failures


def binary_loglik_from_prob(y: np.ndarray, w: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    return float(np.sum(w * (y * np.log(p) + (1.0 - y) * np.log1p(-p))))

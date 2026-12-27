from collections.abc import Hashable, Iterable, Mapping, Set
from dataclasses import replace
from functools import wraps
import inspect
import numbers
import numpy as np
import pandas as pd
from typing import Literal, Optional, List, Tuple, Union
import warnings

from sklearn import config_context
from sklearn.base import BaseEstimator, clone
from sklearn.feature_selection import SelectorMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    Lasso, LassoCV, ElasticNet, ElasticNetCV,
    LogisticRegression, LogisticRegressionCV, Ridge,
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import get_scorer
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.metadata_routing import UNUSED
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from sift._logging import logger
from sift._metadata import resolve_row_metadata
from sift._progress import ProgressCallback, report_progress
from sift._preprocess import ensure_weights, reject_datetime_like_features
from sift._selector_compat import (
    feature_names_array,
    inverse_selected_matrix,
    ordered_indices,
    reject_sparse,
    selector_tags,
    validate_fit_matrix,
    validate_output_order,
)
from sift.sampling.smart import SmartSamplerConfig, smart_sample
from sift.scoring import (
    UnsupportedScorerSampleWeightError,
    is_sklearn_scorer,
    score_with_sklearn_scorer,
    sklearn_scorer_label,
)


def _coerce_feature_names(feature_names, *, argument: str = "feature_names") -> list[Hashable]:
    """Normalize an ordered one-dimensional collection of hashable column labels."""
    invalid_container = isinstance(
        feature_names,
        (str, bytes, bytearray, memoryview, Mapping, Set),
    )
    ndim = getattr(feature_names, "ndim", None)
    if invalid_container or (ndim is not None and ndim != 1):
        raise ValueError(
            f"{argument} must be an ordered, one-dimensional iterable of names; "
            "pass a list, tuple, pandas Index, or one-dimensional NumPy array, "
            "not a string, bytes-like object, mapping, set, scalar, or matrix."
        )
    try:
        names = list(feature_names)
    except TypeError as exc:
        raise ValueError(
            f"{argument} must be an ordered, one-dimensional iterable of names."
        ) from exc
    for name in names:
        try:
            hash(name)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{argument} entries must be hashable column labels."
            ) from exc
    return names


def _feature_names_object_array(feature_names) -> np.ndarray:
    """Build a one-dimensional object array without expanding tuple labels."""
    return feature_names_array(feature_names)


def _feature_names_index(feature_names) -> pd.Index:
    """Build a flat object Index with exact tuple and missing-label semantics."""
    return pd.Index(
        _feature_names_object_array(feature_names),
        dtype=object,
        tupleize_cols=False,
    )


def _exact_column_positions(columns, required_names) -> np.ndarray:
    """Resolve required labels exactly, without pandas MultiIndex partial keys."""
    available = _feature_names_index(columns)
    required = _feature_names_index(required_names)
    return available.get_indexer(required)


def _single_target_y(y):
    """Reject a wide target and flatten a single-column one.

    Stability selection fits one target per bootstrap run; a wide ``y`` used
    to die deep inside the weighted-average call with a bare numpy
    ``TypeError``. Mirrors the filter guard in
    ``sift.selection.filter_payloads._reject_multi_target_unless_cefsplus``.
    A single-column ``y`` -- an ``(n, 1)`` array or a one-column DataFrame --
    is the 1-D target it holds, as for the filter selectors, and selects
    exactly what that 1-D target selects.
    """
    try:
        arr = np.asarray(y)
    except (TypeError, ValueError):
        return y
    if arr.ndim >= 2 and int(arr.shape[1]) > 1:
        raise ValueError(
            "2-D y is only supported for select_cefsplus / CEFSPlusSelector "
            "and select_cached(method='cefsplus'); stability selection fits "
            f"one target per bootstrap run, but y has shape {tuple(arr.shape)}. "
            "Pass a 1-D y and run the selector once per target column"
        )
    if arr.ndim == 2 and int(arr.shape[1]) == 1:
        return y.iloc[:, 0] if isinstance(y, pd.DataFrame) else arr[:, 0]
    return y


def _require_fit_target_shape(y, n_rows: int) -> None:
    """Reject a ``y`` that ``_single_target_y`` left in a shape ``fit`` cannot use.

    A zero-width, 3-D or scalar ``y``, or one whose length differs from the
    rows of ``X``, used to surface as a numpy ``TypeError`` or ``IndexError``
    from inside the bootstrap loop.
    """
    try:
        shape = tuple(np.shape(y))
    except (TypeError, ValueError):
        return
    if len(shape) != 1:
        raise ValueError(
            "y must be 1-D or a single column of shape (n_samples, 1); "
            "stability selection fits one target per bootstrap run, but y has "
            f"shape {shape}. Pass a 1-D y"
        )
    if shape[0] != int(n_rows):
        raise ValueError(
            f"X and y must have the same number of rows; X has {int(n_rows)} "
            f"rows but y has {shape[0]}"
        )


# =============================================================================
# Stability Selector
# =============================================================================

from sift.sampling.stability import (
    _block_bootstrap_indices,
    _bootstrap_indices,
    _group_subsample_indices,
)


def _single_threaded_blas(func):
    """Keep bootstrap model fits from multiplying native BLAS threads."""

    @wraps(func)
    def wrapped(*args, **kwargs):
        with threadpool_limits(limits=1):
            return func(*args, **kwargs)

    return wrapped


def _cv_alpha_grid_kwargs(model_cls, n_alphas: int) -> dict[str, int]:
    """Return sklearn-version-compatible alpha-grid kwargs for CV estimators."""
    params = inspect.signature(model_cls).parameters
    if "n_alphas" in params:
        return {"n_alphas": int(n_alphas)}
    return {"alphas": int(n_alphas)}


def _logistic_penalty_kwargs(model_cls, penalty: str) -> dict[str, object]:
    """Return sparse-logistic kwargs across sklearn's penalty transition."""
    if penalty not in {"l1", "l2"}:
        raise ValueError("penalty must be 'l1' or 'l2'.")
    penalty_default = inspect.signature(model_cls).parameters["penalty"].default
    if penalty_default == "deprecated":
        return {"l1_ratio": 1.0} if penalty == "l1" else {}
    return {"penalty": penalty}


class StabilitySelector(SelectorMixin, BaseEstimator):
    """
    Stability selection for linear models with optional smart sampling.

    Fits Lasso/ElasticNet (regression) or LogisticRegression (classification)
    on bootstrap subsamples and keeps features selected consistently across runs.
    Handles correlated features by revealing which ones are robustly predictive
    vs. interchangeable proxies.

    Note: This is a practical stability selection implementation inspired by
    Meinshausen & Bühlmann (2010), but does not provide formal false-positive
    control. Use it as a robust heuristic for pre-filtering features.

    Parameters
    ----------
    n_bootstrap : int, default=50
        Number of bootstrap iterations.
    sample_frac : float, default=0.5
        Fraction of data to use in each bootstrap sample. With
        ``resample="groups"`` it is the fraction of groups instead:
        ``floor(sample_frac * n_groups)`` whole groups are drawn.
    threshold : float, default=0.6
        Minimum selection frequency to keep a feature.
    alpha : float, optional
        Regularization strength, a positive float. If None, estimated via CV
        with ``alpha_rule``. ``penalty`` is a permanent alias for this
        parameter: set either one, and supplying both with unequal values
        raises.
    alpha_rule : {'one_se', 'best'}, default='one_se'
        Rule used when ``alpha`` is estimated. ``one_se`` chooses the strongest
        regularization whose CV score is within one standard error of the best;
        ``best`` chooses the prediction-optimal grid point. It is ignored when
        ``alpha``/``penalty`` fixes the value, and ``alpha_rule_effective_``
        then reports ``'fixed'``.
    l1_ratio : float, default=1.0
        ElasticNet mixing (1.0 = Lasso, <1.0 = ElasticNet). Only for regression.
    task : str, default='regression'
        Either 'regression' or 'classification'.
    max_features : int, optional
        Hard cap on number of selected features. The convenience wrappers
        ``stability_regression`` and ``stability_classif`` set it from
        their ``k`` argument.
    block_size : int or "auto", default="auto"
        Block length for the block bootstrap that runs when ``fit`` receives
        both ``groups`` and ``time``. ``"auto"`` uses ``sqrt(n_per_group)``;
        an explicit value must be a positive integer. Ignored by the i.i.d.
        bootstrap used without that row context.
    block_method : {'moving', 'circular', 'stationary'}, default='moving'
        Block bootstrap flavor for the same path.
    resample : {'auto', 'groups'}, default='auto'
        Which rows each bootstrap fit sees. ``'auto'`` draws rows: the block
        bootstrap when ``fit`` receives both ``groups`` and ``time``, the
        i.i.d. bootstrap otherwise, so ``groups`` alone leaves every group in
        every draw. ``'groups'`` requires ``groups`` at ``fit`` and draws
        whole groups without replacement, each with all of its rows; ``time``
        then only orders the alpha search. Use it for panel data with
        entity-level effects, where a column that is constant within an
        entity survives every row draw and so looks stable.
    use_smart_sampler : bool, default=False
        Whether to subsample rows before stability selection.
        ``sift.smart_sample`` draws them once (by default a uniform random
        sample; ``sift.panel_config`` gives a chronological one), and the
        resamples run on that sample. Selecting on all rows is the
        better-tested choice when it is affordable.
    sampler_config : SmartSamplerConfig, optional
        Sampler settings; ``SmartSamplerConfig()`` (a uniform 20% of rows)
        when omitted.
        ``task`` is always set from this selector's own ``task``.
    store_coefs : bool, default=True
        Whether to store full coefficient matrix from all bootstraps.
        Set False to save memory (disables get_coef_stability and plot_coef_distributions).
    store_proxies : bool, default=False
        If True, retain the rank-Gaussian candidate×selected correlation
        block and per-resample boolean selection indicators for
        ``SelectionView.redundancy_report`` and ``proxy_clusters``.
        Independent of ``store_coefs``. False or omitted leaves existing
        fits bit-identical. The resample matrix is capped by actual
        retained bool bytes (default 16 MiB).
    coef_threshold : float, default=1e-8
        Threshold for considering a coefficient as non-zero.
    n_jobs : int, default=1
        Number of parallel jobs. Pass ``-1`` to use all cores.
    parallel_backend : str, default='threads'
        Joblib backend preference. 'threads' has lower memory overhead,
        'processes' is more isolated. Set to None for joblib default.
    random_state : int or None, default=0
        Random seed for reproducibility. Explicit ``None`` draws
        nondeterministic entropy. Each unseeded fit records its realized integer root in the result
        view and manifest, without changing the configured ``None``. Refit
        with that integer and the same inputs/options to replay its streams.
    verbose : bool, default=False
        Emit the bootstrap scheme, the per-fit selection summary and any
        ``tune_threshold`` table at INFO on the ``sift`` logger. Use
        ``sift.set_verbosity`` for a process-wide default.
    callback : callable, optional
        Called after each completed bootstrap as
        ``callback(step, total, info)``. Cross-validation fits inside
        ``tune_threshold`` do not re-fire it.
    penalty : float, optional
        Permanent alias for ``alpha``, kept beside it rather than deprecated.
        Set one or the other; equal values are accepted and unequal
        simultaneous values raise.
    output_order : {'legacy', 'original'}, default='original'
        Order used by transform, selected support indices, feature names, and
        inverse transform. Legacy is descending selection frequency; original
        is ascending fitted feature position.

    Attributes
    ----------
    selection_frequencies_ : ndarray of shape (n_features,)
        Fraction of bootstrap runs in which each feature was selected.
    selected_features_ : ndarray
        Indices of selected features.
    selected_feature_names_ : list of hashable labels
        Names of selected features.
    n_features_selected_ : int
        Number of selected features.
    alpha_ : float
        Regularization alpha used.
    alpha_rule_effective_ : str
        ``alpha_rule`` when alpha was estimated, or ``'fixed'`` when
        ``alpha``/``penalty`` supplied it.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        One-dimensional object array of fitted candidate feature names.
    n_features_in_ : int
        Number of candidate features seen during ``fit``.
    mean_abs_coef_ : ndarray of shape (n_features,)
        Mean absolute coefficient across bootstrap runs.
    coef_bootstrap_ : ndarray of shape (n_bootstrap, n_features), optional
        Coefficients from each bootstrap run. Only available if store_coefs=True.

    See Also
    --------
    stability_regression : One-call regression wrapper returning feature names.
    stability_classif : One-call classification wrapper.
    sift.as_result : Normalize a fitted selector into a ``SelectionView``;
        also exposed as the dynamic ``result_view_`` property.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from sift import StabilitySelector
    >>> rng = np.random.default_rng(0)
    >>> X = pd.DataFrame(rng.normal(size=(200, 6)),
    ...                  columns=[f"f{i}" for i in range(6)])
    >>> y = 3.0 * X["f0"] + 2.0 * X["f1"] + 0.1 * rng.normal(size=200)
    >>> selector = StabilitySelector(n_bootstrap=10, threshold=0.6,
    ...                              max_features=2, random_state=0,
    ...                              verbose=False)
    >>> selector.fit(X, y).selected_feature_names_
    ['f0', 'f1']
    >>> selector.selection_frequencies_[:2].round(2).tolist()
    [1.0, 1.0]
    >>> selector.transform(X).shape
    (200, 2)
    """

    __metadata_request__fit = {"feature_names": UNUSED}

    def __init__(
        self,
        n_bootstrap: int = 50,
        sample_frac: float = 0.5,
        threshold: float = 0.6,
        alpha: Optional[float] = None,
        alpha_rule: str = "one_se",
        l1_ratio: float = 1.0,
        task: str = 'regression',
        max_features: Optional[int] = None,
        block_size: int | str = "auto",
        block_method: str = "moving",
        use_smart_sampler: bool = False,
        sampler_config: Optional[SmartSamplerConfig] = None,
        store_coefs: bool = True,
        coef_threshold: float = 1e-8,
        n_jobs: int = 1,
        parallel_backend: str = 'threads',
        random_state: Optional[int] = 0,
        verbose: bool = False,
        callback: ProgressCallback | None = None,
        penalty: Optional[float] = None,
        output_order: str = "original",
        store_proxies: bool = False,
        resample: Literal["auto", "groups"] = "auto",
    ):
        self.n_bootstrap = n_bootstrap
        self.sample_frac = sample_frac
        self.threshold = threshold
        self.alpha = alpha
        self.alpha_rule = alpha_rule
        self.l1_ratio = l1_ratio
        self.task = task
        self.max_features = max_features
        self.block_size = block_size
        self.block_method = block_method
        self.use_smart_sampler = use_smart_sampler
        self.sampler_config = sampler_config
        self.store_coefs = store_coefs
        self.coef_threshold = coef_threshold
        self.n_jobs = n_jobs
        self.parallel_backend = parallel_backend
        self.random_state = random_state
        self.verbose = verbose
        self.output_order = output_order
        self.callback = callback
        self.penalty = penalty
        self.store_proxies = store_proxies
        self.resample = resample

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
        groups: np.ndarray | None = None,
        time: np.ndarray | None = None,
        feature_names: Optional[Iterable[Hashable]] = None
    ) -> 'StabilitySelector':
        """
        Run stability selection.

        Parameters
        ----------
        X : array-like or DataFrame of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,) or (n_samples, 1)
            Target values. A single-column 2-D target (including a
            one-column DataFrame) is used as its 1-D column. Any other shape
            (a wider, zero-width or 3-D target), or a length that differs
            from the rows of ``X``, raises ``ValueError``.
        sample_weight : array-like of shape (n_samples,), optional
            Sample weights.
        groups : array, optional
            Group labels. If provided with time, uses block bootstrap.
            Required for ``resample="groups"``, which draws whole groups.
        time : array, optional
            Time values. If provided with groups, uses block bootstrap.
        feature_names : ordered iterable of hashable labels, optional
            Feature names. Strings, bytes-like objects, mappings, sets, scalar
            arrays, and matrix-like containers are rejected.

        Returns
        -------
        self
        """
        self._clear_fit_state()
        try:
            y = _single_target_y(y)
            metadata = resolve_row_metadata(X, groups=groups, time=time)
            X = metadata.X
            # Smart-sampler group/time columns live in X but are not candidate
            # features. Its candidate-frame validation below rejects temporal
            # features after excluding those metadata columns.
            if not (self.use_smart_sampler and isinstance(X, pd.DataFrame)):
                reject_datetime_like_features(X)
            validate_fit_matrix(X)
            validate_output_order(self.output_order)
            groups = metadata.groups
            time = metadata.time
            self._row_metadata_columns_ = metadata.extracted_columns
            self._fit_input_kind_ = (
                "dataframe" if isinstance(X, pd.DataFrame) else "positional"
            )
            self._fit_used_sample_weight_ = sample_weight is not None
            self._fit_used_groups_ = groups is not None
            self._fit_used_time_ = time is not None
            self._fit_feature_names_generated_ = (
                feature_names is None and not isinstance(X, pd.DataFrame)
            )
            shape = getattr(X, "shape", None)
            self._n_rows_original_ = int(
                shape[0] if shape is not None else np.asarray(X).shape[0]
            )
            _require_fit_target_shape(y, self._n_rows_original_)
            if isinstance(X, pd.DataFrame):
                column_index = _feature_names_index(X.columns)
                duplicate_mask = column_index.duplicated()
            else:
                duplicate_mask = np.zeros(0, dtype=bool)
            if duplicate_mask.any():
                duplicates = column_index[duplicate_mask].unique().tolist()[:5]
                raise ValueError(
                    "Duplicate DataFrame column labels are not supported: "
                    f"{duplicates}. Rename columns before fitting."
                )
            if feature_names is not None:
                feature_names = _coerce_feature_names(feature_names)
                if len(feature_names) == 0:
                    raise ValueError(
                        "feature_names must be a non-empty list of unique names "
                        "when provided; pass None to derive names from X."
                    )
                feature_index = _feature_names_index(feature_names)
                if feature_index.duplicated().any():
                    raise ValueError(
                        "feature_names must be unique; duplicate names (including "
                        "repeated NaN labels) make name-based selection and "
                        "transform ambiguous."
                    )
                if isinstance(X, pd.DataFrame):
                    positions = _exact_column_positions(X.columns, feature_names)
                    missing = [
                        feature_names[i]
                        for i in np.flatnonzero(positions < 0)
                    ]
                    if missing:
                        sample = missing[:5]
                        suffix = "..." if len(missing) > 5 else ""
                        raise ValueError(
                            "feature_names must reference existing DataFrame "
                            f"columns; missing: {sample}{suffix}"
                        )
            X_proxy, w_proxy, X_scaled, y, sample_weight, feature_names, groups, time = (
                self._prepare_stability_fit(
                    X, y, sample_weight, groups, time, feature_names
                )
            )
            split_iter = self._make_stability_split_iterator(len(y), y, groups, time)
            sel_count, sum_abs_coef, n_runs = self._run_stability_chunks(
                X_scaled,
                y,
                sample_weight,
                split_iter,
            )
            self._finalize_stability_selection(sel_count, sum_abs_coef, n_runs, feature_names)
            if self.store_proxies:
                self._store_proxy_payload(X_proxy, w_proxy)
            from sift.selection.reproducibility import snapshot_selector_kwargs

            self._fit_configured_options_ = snapshot_selector_kwargs(self.get_params(deep=False))
        except Exception:
            self._clear_fit_state()
            raise
        return self

    def _clear_fit_state(self) -> None:
        for attr in (
            "_impute_means_",
            "_label_encoder",
            "_scaler",
            "_alpha_ref_weight_",
            "_target_center_",
            "_fit_feature_names_generated_",
            "_fit_configured_options_",
            "_fit_input_kind_",
            "_fit_used_groups_",
            "_fit_used_sample_weight_",
            "_fit_used_time_",
            "_row_metadata_columns_",
            "_actual_random_state_",
            "_n_rows_original_",
            "alpha_",
            "alpha_rule_effective_",
            "classes_",
            "coef_bootstrap_",
            "feature_names_in_",
            "mean_abs_coef_",
            "n_features_in_",
            "n_features_selected_",
            "sampled_n_",
            "selected_feature_names_",
            "selected_features_",
            "selection_frequencies_",
            "_proxy_correlations",
            "_resample_selections_",
        ):
            if hasattr(self, attr):
                delattr(self, attr)

    def _prepare_stability_fit(self, X, y, sample_weight, groups, time, feature_names):
        # Input validation
        self._validate_runtime_params()
        if self.resample == "groups" and groups is None:
            raise ValueError("resample='groups' requires groups at fit time")
        if self.random_state is None:
            self._actual_random_state_ = int(np.random.SeedSequence().generate_state(1)[0])
        else:
            self._actual_random_state_ = self.random_state
        if self.use_smart_sampler and (groups is not None or time is not None):
            raise ValueError("groups/time are not supported when use_smart_sampler=True.")
        if self.use_smart_sampler:
            X, y, sample_weight, feature_names = self._apply_smart_sampler(
                X, y, sample_weight, feature_names
            )
        else:
            X, y, sample_weight, feature_names = self._prep_arrays(
                X, y, sample_weight, feature_names
            )

        if self.task == "regression":
            self._target_center_ = float(
                np.average(
                    np.asarray(y, dtype=np.float64),
                    weights=np.asarray(sample_weight, dtype=np.float64),
                )
            )
            y = np.asarray(y, dtype=np.float64) - self._target_center_

        n, p = X.shape
        self.feature_names_in_ = feature_names_array(feature_names)
        self.n_features_in_ = p

        if groups is not None:
            groups = np.asarray(groups)
            if len(groups) != n:
                raise ValueError(f"groups has {len(groups)} rows but X has {n}")
        if time is not None:
            time = np.asarray(time)
            if len(time) != n:
                raise ValueError(f"time has {len(time)} rows but X has {n}")

        # Tune alpha on raw rows so every CV fold owns its imputation and scale
        # statistics. Full-data preprocessing below is only for final fits.
        self._alpha_ref_weight_ = None
        configured_alpha = self.penalty if self.penalty is not None else self.alpha
        if configured_alpha is None:
            self.alpha_ = self._find_alpha(
                X,
                y,
                sample_weight,
                groups=groups,
                time=time,
            )
            self.alpha_rule_effective_ = self.alpha_rule
        else:
            self.alpha_ = configured_alpha
            self.alpha_rule_effective_ = "fixed"

        X_proxy = None
        w_proxy = None
        if self.store_proxies:
            from sift._impute import mean_impute
            from sift._preprocess import ensure_weights

            X_arr = np.asarray(X, dtype=np.float64)
            weights = ensure_weights(sample_weight, n, normalize=True)
            positive = np.flatnonzero(weights > 0.0)
            if positive.size == 0:
                raise ValueError(
                    "store_proxies=True requires at least one positive-weight row"
                )
            X_proxy = mean_impute(X_arr[positive], copy=True)
            w_proxy = np.asarray(weights[positive], dtype=np.float64).copy()

        # Impute and standardize the final fit data after alpha is chosen.
        X = self._impute_with_fit_stats(X, fit=True)
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)

        if self.verbose:
            task_str = 'classification' if self.task == 'classification' else 'regression'
            logger.info(
                f"Stability selection ({task_str}): {self.n_bootstrap} bootstraps, "
                f"α={self.alpha_:.4f}, threshold={self.threshold}"
            )

        return X_proxy, w_proxy, X_scaled, y, sample_weight, feature_names, groups, time

    def _random_seed_for_fit(self):
        """Use one recorded root for an unseeded fit, without changing params."""
        return getattr(self, "_actual_random_state_", self.random_state)

    def _make_stability_split_iterator(self, n: int, y, groups, time):
        if self.resample == "groups":
            if self.verbose:
                logger.info(
                    f"Using whole-group subsampling (sample_frac={self.sample_frac})"
                )
            return _group_subsample_indices(
                groups,
                self.n_bootstrap,
                self.sample_frac,
                self._random_seed_for_fit(),
                y=y if self.task == "classification" else None,
                task=self.task,
            )

        use_block = groups is not None and time is not None
        if use_block:
            if self.verbose:
                logger.info(
                    f"Using block bootstrap (method={self.block_method}, size={self.block_size})"
                )
            split_iter = _block_bootstrap_indices(
                n=n,
                n_bootstrap=self.n_bootstrap,
                groups=groups,
                time=time,
                block_size=self.block_size,
                block_method=self.block_method,
                y=y if self.task == "classification" else None,
                task=self.task,
                random_state=self._random_seed_for_fit(),
                sample_frac=self.sample_frac,
            )
        else:
            if self.verbose:
                logger.info("Using i.i.d. bootstrap")
            split_iter = _bootstrap_indices(
                n=n,
                n_bootstrap=self.n_bootstrap,
                sample_frac=self.sample_frac,
                y=y if self.task == "classification" else None,
                task=self.task,
                random_state=self._random_seed_for_fit(),
            )

        return split_iter

    def _fit_single_stability_run(self, X_scaled, y, sample_weight, train_idx, seed):
        train_idx, train_weight = self._dedupe_train_weights(train_idx, sample_weight)
        if self.task == 'classification':
            model = LogisticRegression(
                solver='saga', C=self._classification_C(train_weight),
                max_iter=3000, random_state=seed, n_jobs=1,
                **_logistic_penalty_kwargs(LogisticRegression, "l1"),
            )
        elif self.l1_ratio >= 1.0:
            model = Lasso(alpha=self.alpha_, max_iter=3000)
        else:
            model = ElasticNet(alpha=self.alpha_, l1_ratio=self.l1_ratio, max_iter=3000)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_scaled[train_idx], y[train_idx], sample_weight=train_weight)

        coef = model.coef_
        if coef.ndim == 2 and coef.shape[0] == 1:
            coef_summary = coef[0]
            selected = np.abs(coef_summary) > self.coef_threshold
        elif coef.ndim == 2:
            selected = np.any(np.abs(coef) > self.coef_threshold, axis=0)
            coef_summary = np.max(np.abs(coef), axis=0)
        else:
            coef_summary = coef.ravel()
            selected = np.abs(coef_summary) > self.coef_threshold
        return selected.astype(np.int8), coef_summary.astype(np.float32)

    @staticmethod
    def _dedupe_train_weights(train_idx, sample_weight):
        train_idx = np.asarray(train_idx, dtype=np.int64)
        unique_idx, inverse = np.unique(train_idx, return_inverse=True)
        if len(unique_idx) == len(train_idx):
            return train_idx, sample_weight[train_idx]
        summed_weight = np.bincount(
            inverse,
            weights=np.asarray(sample_weight, dtype=np.float64)[train_idx],
            minlength=len(unique_idx),
        )
        return unique_idx, summed_weight.astype(np.float32, copy=False)

    @_single_threaded_blas
    def _run_stability_chunks(self, X_scaled, y, sample_weight, split_iter):
        p = X_scaled.shape[1]
        rng = np.random.default_rng(self._random_seed_for_fit())

        # Chunked execution to reduce peak memory. Splits are streamed instead
        # of materialized up front, which matters for large block bootstraps.
        chunk_size = min(20, self.n_bootstrap)

        sel_count = np.zeros(p, dtype=np.int32)
        sum_abs_coef = np.zeros(p, dtype=np.float64)

        if self.store_coefs:
            self.coef_bootstrap_ = np.empty((self.n_bootstrap, p), dtype=np.float32)
        resample_selections = None
        if self.store_proxies:
            from sift.selection.proxies import MAX_RESAMPLE_SELECTION_BYTES

            storage_bytes = int(self.n_bootstrap) * int(p) * np.dtype(bool).itemsize
            if storage_bytes > MAX_RESAMPLE_SELECTION_BYTES:
                limit_mib = MAX_RESAMPLE_SELECTION_BYTES / 1024**2
                requested_mib = storage_bytes / 1024**2
                raise ValueError(
                    "store_proxies=True would retain "
                    f"{requested_mib:.2f} MiB of resample selection indicators, "
                    f"exceeding the {limit_mib:.0f} MiB limit"
                )
            resample_selections = np.zeros((self.n_bootstrap, p), dtype=bool)

        bootstrap_idx = 0
        split_iterator = iter(split_iter)
        while True:
            chunk_splits = []
            chunk_seeds = []
            for _ in range(chunk_size):
                try:
                    chunk_splits.append(next(split_iterator))
                except StopIteration:
                    break
                chunk_seeds.append(int(rng.integers(0, 2**31)))

            if not chunk_splits:
                break

            chunk_seeds_arr = np.asarray(chunk_seeds, dtype=np.int64)

            chunk_results = Parallel(n_jobs=self.n_jobs, prefer=self.parallel_backend)(
                delayed(self._fit_single_stability_run)(
                    X_scaled,
                    y,
                    sample_weight,
                    train_idx,
                    seed,
                )
                for (train_idx, _), seed in zip(chunk_splits, chunk_seeds_arr)
            )

            # Aggregate this chunk immediately, then discard
            for selected, coef_summary in chunk_results:
                sel_count += selected.astype(np.int32)
                sum_abs_coef += np.abs(coef_summary)

                if self.store_coefs:
                    self.coef_bootstrap_[bootstrap_idx] = coef_summary
                if resample_selections is not None:
                    resample_selections[bootstrap_idx] = selected.astype(bool, copy=False)
                bootstrap_idx += 1
                if self.callback is not None:
                    report_progress(
                        self.callback,
                        bootstrap_idx,
                        self.n_bootstrap,
                        stage="bootstrap",
                        task=self.task,
                        selected_features=int(np.count_nonzero(selected)),
                    )

            # chunk_results goes out of scope here, memory freed

        if bootstrap_idx == 0:
            raise ValueError("No valid bootstrap splits could be generated.")

        if self.store_coefs:
            self.coef_bootstrap_ = self.coef_bootstrap_[:bootstrap_idx]
        if resample_selections is not None:
            self._resample_selections_ = np.ascontiguousarray(
                resample_selections[:bootstrap_idx]
            )

        return sel_count, sum_abs_coef, bootstrap_idx

    def _finalize_stability_selection(self, sel_count, sum_abs_coef, bootstrap_idx: int, feature_names) -> None:
        p = len(feature_names)
        self.selection_frequencies_ = (sel_count / bootstrap_idx).astype(np.float64)
        self.mean_abs_coef_ = (sum_abs_coef / bootstrap_idx).astype(np.float32)

        # Select features
        mask = self.selection_frequencies_ >= self.threshold

        if self.max_features is not None and mask.sum() > self.max_features:
            top_idx = np.argsort(-self.selection_frequencies_, kind="mergesort")[:self.max_features]
            mask = np.zeros(p, dtype=bool)
            mask[top_idx] = True

        selected = np.where(mask)[0]
        order = np.argsort(-self.selection_frequencies_[selected], kind="mergesort")
        self.selected_features_ = selected[order]
        self.selected_feature_names_ = [feature_names[i] for i in self.selected_features_]
        self.n_features_selected_ = len(self.selected_features_)

        if self.verbose:
            logger.info(f"Selected {self.n_features_selected_} / {p} features")

        return self

    def _store_proxy_payload(self, X_proxy, sample_weight) -> None:
        """Retain copula correlations from a positive-weight imputed slice."""
        from sift.estimators.copula import weighted_rank_gauss_2d
        from sift.selection.proxies import (
            _check_storage_size,
            reject_unavailable_proxy_positions,
            weighted_correlation_columns,
        )

        Xs = np.asarray(X_proxy, dtype=np.float64)
        ws = np.asarray(sample_weight, dtype=np.float64).ravel()
        if Xs.ndim != 2:
            raise ValueError("proxy features must be a 2-d array")
        if ws.shape[0] != Xs.shape[0]:
            raise ValueError("proxy weights length must match proxy rows")
        if Xs.shape[0] == 0 or float(ws.sum()) <= 0.0:
            raise ValueError(
                "store_proxies=True requires at least one positive-weight row"
            )
        p = int(Xs.shape[1])
        varying = np.array(
            [float(np.ptp(Xs[:, j])) > 0.0 for j in range(p)],
            dtype=bool,
        )
        selected = [int(i) for i in np.asarray(self.selected_features_)]
        varying_raw = np.flatnonzero(varying).astype(np.int64)
        reject_unavailable_proxy_positions(
            selected,
            available_original=varying_raw,
            feature_names=getattr(self, "feature_names_in_", None),
            # Stability selection has no atomic-block concept: the remedy is to
            # drop the constant column or fit without store_proxies.
            blocks_in_play=False,
        )
        candidate_raw = sorted(set(varying_raw.tolist()) | set(selected))
        _check_storage_size(len(candidate_raw), len(selected))
        varying_selected = [pos for pos in selected if bool(varying[pos])]
        if varying_raw.size and varying_selected:
            Z = weighted_rank_gauss_2d(Xs[:, varying_raw], ws)
            raw_to_local = {int(raw): local for local, raw in enumerate(varying_raw.tolist())}
            local_selected = [raw_to_local[pos] for pos in varying_selected]
            varying_block = weighted_correlation_columns(Z, ws, local_selected)
        else:
            raw_to_local = {}
            local_selected = []
            varying_block = np.zeros((int(varying_raw.size), 0), dtype=np.float64)
        varsel_to_col = {pos: j for j, pos in enumerate(varying_selected)}
        block = np.zeros((len(candidate_raw), len(selected)), dtype=np.float64)
        for row, cand in enumerate(candidate_raw):
            for col, sel in enumerate(selected):
                if cand == sel:
                    block[row, col] = 1.0
                elif cand in raw_to_local and sel in varsel_to_col:
                    block[row, col] = varying_block[raw_to_local[cand], varsel_to_col[sel]]
        self._proxy_correlations = pd.DataFrame(
            block.astype(np.float32, copy=False),
            index=pd.Index(candidate_raw, name="selected_index"),
            columns=pd.Index(selected, name="selected_index"),
        )

    @property
    def result_view_(self):
        """Return a normalized, non-cached view of this fitted selector."""
        from sift.selection.view import as_result

        return as_result(self)

    def _select_dataframe_columns(
        self,
        X: pd.DataFrame,
        required_names: Iterable[Hashable],
        *,
        operation: str,
        selected_only: bool,
    ) -> pd.DataFrame:
        """Apply the fitted DataFrame identity contract for a public operation."""
        if getattr(self, "_fit_feature_names_generated_", False):
            raise ValueError(
                "This StabilitySelector was fitted on a positional array with "
                f"generated feature names; pass a positional ndarray to {operation}, "
                "or refit on a DataFrame to establish column names."
            )
        column_index = _feature_names_index(X.columns)
        duplicate_mask = column_index.duplicated()
        if duplicate_mask.any():
            duplicates = column_index[duplicate_mask].unique().tolist()[:5]
            raise ValueError(
                "Duplicate DataFrame column labels are not supported in "
                f"{operation}: {duplicates}. Rename columns so name-based "
                "selection is unambiguous."
            )
        names = list(required_names)
        positions = _exact_column_positions(X.columns, names)
        missing = [names[i] for i in np.flatnonzero(positions < 0)]
        if missing:
            sample = missing[:5]
            suffix = "..." if len(missing) > 5 else ""
            descriptor = "selected feature" if selected_only else "fitted feature"
            raise ValueError(
                f"X is missing {descriptor} column(s) {sample}{suffix}; "
                f"{operation} selects fitted columns by name and requires them "
                "to be present."
            )
        return X.iloc[:, positions]

    def transform(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Reduce X to selected features."""
        check_is_fitted(self, ["selected_features_", "selected_feature_names_"])
        reject_sparse(X, operation="transform")
        selected_indices = ordered_indices(self.selected_features_, self.output_order)
        if isinstance(X, pd.DataFrame):
            selected_names = [self.feature_names_in_[i] for i in selected_indices]
            selected = self._select_dataframe_columns(
                X,
                selected_names,
                operation="transform",
                selected_only=True,
            )
            return selected.values
        X_arr = np.asarray(X)
        if X_arr.ndim != 2:
            raise ValueError("X must be a 2-dimensional array-like object")
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X_arr.shape[1]} features, but StabilitySelector was fitted "
                f"with {self.n_features_in_} features"
            )
        return X_arr[:, selected_indices]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return names of selected columns using sklearn's transformer contract."""
        check_is_fitted(self, ["selected_features_", "selected_feature_names_", "feature_names_in_"])
        if input_features is not None:
            supplied_names = _coerce_feature_names(
                input_features, argument="input_features"
            )
            if len(supplied_names) != self.n_features_in_:
                raise ValueError(
                    "input_features must contain one name for each fitted feature"
                )
            supplied = _feature_names_index(supplied_names)
            fitted = _feature_names_index(self.feature_names_in_)
            if not supplied.equals(fitted):
                raise ValueError("input_features do not match feature_names_in_")
        selected_indices = ordered_indices(self.selected_features_, self.output_order)
        return _feature_names_object_array(
            [self.feature_names_in_[i] for i in selected_indices]
        )

    def fit_transform(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        **fit_params
    ) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X, y, **fit_params).transform(X)

    def get_feature_info(self) -> pd.DataFrame:
        """Return feature frequencies, mean coefficient magnitude, and support."""
        check_is_fitted(
            self,
            ["feature_names_in_", "selection_frequencies_", "mean_abs_coef_"],
        )
        return pd.DataFrame({
            'feature': self.feature_names_in_,
            'frequency': self.selection_frequencies_,
            'mean_abs_coef': self.mean_abs_coef_,
            'selected': self.selection_frequencies_ >= self.threshold
        }).sort_values('frequency', ascending=False, kind="mergesort").reset_index(drop=True)

    def get_support(self, indices: bool = False) -> np.ndarray:
        """Get mask or indices of selected features."""
        if indices:
            check_is_fitted(self, ["selected_features_", "n_features_in_"])
            return ordered_indices(self.selected_features_, self.output_order)
        return self._get_support_mask()

    def _get_support_mask(self) -> np.ndarray:
        check_is_fitted(self, ["selected_features_", "n_features_in_"])
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.selected_features_] = True
        return mask

    def inverse_transform(self, X):
        """Restore selected values to their fitted raw-column positions."""
        check_is_fitted(self, ["selected_features_", "n_features_in_"])
        return inverse_selected_matrix(
            X,
            n_features=self.n_features_in_,
            selected_indices=ordered_indices(
                self.selected_features_,
                self.output_order,
            ),
        )

    def _more_tags(self):
        parent = getattr(super(), "_more_tags", None)
        return selector_tags({} if parent is None else parent())

    def __sklearn_tags__(self):
        parent = getattr(super(), "__sklearn_tags__", None)
        if parent is None:
            return self._more_tags()
        return selector_tags(parent())

    def get_metadata_routing(self):
        routing = super().get_metadata_routing()
        if self.use_smart_sampler:
            unsupported = [
                name
                for name in ("sample_weight", "groups", "time")
                if routing.fit.requests.get(name) not in (None, False)
            ]
            if unsupported:
                raise ValueError(
                    "StabilitySelector with use_smart_sampler=True cannot request "
                    "sample_weight, groups, or time metadata"
                )
        return routing

    def get_coef_stability(self) -> pd.DataFrame:
        """Return coefficient mean, std, and CV across bootstrap runs."""
        if not hasattr(self, 'coef_bootstrap_'):
            raise ValueError(
                "Coefficient matrix not available. "
                "Set store_coefs=True when creating the selector."
            )

        coef_mean = self.coef_bootstrap_.mean(axis=0)
        coef_std = self.coef_bootstrap_.std(axis=0)
        # ``np.where`` evaluates both branches, so guard the ratio: a feature
        # that no bootstrap ever selected has a zero mean and a zero std, and
        # 0/0 would otherwise raise numpy's invalid-value RuntimeWarning.
        with np.errstate(divide="ignore", invalid="ignore"):
            coef_ratio = coef_std / np.abs(coef_mean)
        coef_cv = np.where(
            np.abs(coef_mean) > 1e-10,
            coef_ratio,
            np.inf
        )

        return pd.DataFrame({
            'feature': self.feature_names_in_,
            'coef_mean': coef_mean,
            'coef_std': coef_std,
            'coef_cv': coef_cv,
            'frequency': self.selection_frequencies_,
            'selected': self.selection_frequencies_ >= self.threshold
        }).sort_values('frequency', ascending=False).reset_index(drop=True)

    def tune_threshold(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        thresholds: tuple[float, ...] = (0.4, 0.5, 0.6, 0.7, 0.8),
        cv: int = 3,
        scoring: object | None = None,
        sample_weight: Optional[np.ndarray] = None,
        groups: np.ndarray | None = None,
        time: np.ndarray | None = None,
    ) -> Tuple[float, pd.DataFrame]:
        """Choose a threshold with nested, fold-local stability selection.

        Pass the same ``sample_weight``, ``groups``, and ``time`` context used
        for ``fit``. Group labels select group-disjoint outer folds; time
        values select ordered time-series folds when groups are absent. The
        context is also forwarded to each fold-local stability fit.
        """

        if not hasattr(self, 'selection_frequencies_'):
            raise ValueError("Must call fit() before tune_threshold()")
        self._validate_runtime_params()

        metadata = resolve_row_metadata(X, groups=groups, time=time)
        X = metadata.X
        groups = metadata.groups
        time = metadata.time

        if not isinstance(cv, numbers.Integral) or cv <= 1:
            raise ValueError("cv must be an integer greater than 1.")
        if not isinstance(thresholds, (list, tuple, np.ndarray)) or len(thresholds) == 0:
            raise ValueError("thresholds must be a non-empty sequence of floats.")
        for thresh in thresholds:
            if not isinstance(thresh, numbers.Real) or not (0 <= float(thresh) <= 1):
                raise ValueError("thresholds must contain values in [0, 1].")

        required_context = (
            ("sample_weight", "_fit_used_sample_weight_", sample_weight),
            ("groups", "_fit_used_groups_", groups),
            ("time", "_fit_used_time_", time),
        )
        missing_context = [
            name
            for name, attr, value in required_context
            if getattr(self, attr, False) and value is None
        ]
        if missing_context:
            raise ValueError(
                "tune_threshold requires the fit-time context for: "
                + ", ".join(missing_context)
            )

        if isinstance(X, pd.DataFrame):
            X_feature_source = self._select_dataframe_columns(
                X,
                self.feature_names_in_,
                operation="tune_threshold",
                selected_only=False,
            )
            X_values = X_feature_source.to_numpy()
            # Fold-local smart sampling still needs configured group/time
            # metadata, while scoring must remain restricted to fitted
            # features. Keep those two views separate.
            X_selector_source = X if self.use_smart_sampler else X_feature_source
        else:
            X_values = np.asarray(X)
            X_selector_source = X_values
        if X_values.ndim != 2 or X_values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must have {self.n_features_in_} feature columns for threshold tuning"
            )
        y_values = np.asarray(_single_target_y(y)).ravel()
        if y_values.shape[0] != X_values.shape[0]:
            raise ValueError("X and y must have the same number of rows")
        n_rows = X_values.shape[0]
        weight_values = (
            None
            if sample_weight is None
            else ensure_weights(sample_weight, n_rows, normalize=True)
        )
        groups_values = None if groups is None else np.asarray(groups).ravel()
        time_values = None if time is None else np.asarray(time).ravel()
        for name, values in (("groups", groups_values), ("time", time_values)):
            if values is not None and values.shape[0] != n_rows:
                raise ValueError(f"{name} has {values.shape[0]} rows but X has {n_rows}")

        # TimeSeriesSplit assumes rows are already chronological. Reorder all
        # aligned inputs locally rather than requiring callers to mutate them.
        if time_values is not None and groups_values is None:
            order = np.argsort(time_values, kind="mergesort")
            X_values = X_values[order]
            X_selector_source = (
                X_selector_source.iloc[order]
                if isinstance(X_selector_source, pd.DataFrame)
                else X_selector_source[order]
            )
            y_values = y_values[order]
            time_values = time_values[order]
            if weight_values is not None:
                weight_values = weight_values[order]

        scoring = scoring or ('accuracy' if self.task == 'classification' else 'r2')
        if isinstance(scoring, str):
            scorer = get_scorer(scoring)
            scoring_label = scoring
        elif is_sklearn_scorer(scoring):
            scorer = scoring
            scoring_label = sklearn_scorer_label(scoring)
        else:
            raise TypeError(
                "scoring must be a scorer name or an sklearn scorer object"
            )
        if groups_values is not None:
            n_groups = len(np.unique(groups_values))
            if n_groups < 2:
                raise ValueError("groups must contain at least two distinct values")
            splitter = GroupKFold(n_splits=min(int(cv), n_groups))
            split_iter = splitter.split(X_values, y_values, groups_values)
        elif time_values is not None:
            if n_rows < 3:
                raise ValueError("time-aware threshold tuning requires at least 3 rows")
            splitter = TimeSeriesSplit(n_splits=min(int(cv), n_rows - 1))
            split_iter = splitter.split(X_values)
        else:
            splitter = (
                StratifiedKFold(n_splits=int(cv), shuffle=True, random_state=self.random_state)
                if self.task == 'classification'
                else KFold(n_splits=int(cv), shuffle=True, random_state=self.random_state)
            )
            split_iter = splitter.split(
                X_values,
                y_values if self.task == 'classification' else None,
            )
        threshold_values = [float(value) for value in thresholds]
        fold_scores = {value: [] for value in threshold_values}
        fold_sizes = {value: [] for value in threshold_values}

        for train_idx, val_idx in split_iter:
            fold_selector = clone(self).set_params(
                store_coefs=False,
                store_proxies=False,
                verbose=False,
                callback=None,
            )
            X_selector_train = (
                X_selector_source.iloc[train_idx]
                if isinstance(X_selector_source, pd.DataFrame)
                else X_selector_source[train_idx]
            )
            fold_fit_kwargs = {}
            if weight_values is not None:
                fold_fit_kwargs["sample_weight"] = weight_values[train_idx]
            if groups_values is not None:
                fold_fit_kwargs["groups"] = groups_values[train_idx]
            if time_values is not None:
                fold_fit_kwargs["time"] = time_values[train_idx]
            if isinstance(X_selector_train, pd.DataFrame) and self.use_smart_sampler:
                fold_fit_kwargs["feature_names"] = list(self.feature_names_in_)
            fold_selector.fit(
                X_selector_train,
                y_values[train_idx],
                **fold_fit_kwargs,
            )
            frequencies = np.asarray(
                fold_selector.selection_frequencies_, dtype=np.float64
            )

            for thresh in threshold_values:
                selected = np.flatnonzero(frequencies >= thresh)
                if self.max_features is not None and selected.size > self.max_features:
                    order = np.argsort(-frequencies[selected], kind="mergesort")
                    selected = selected[order[: self.max_features]]
                fold_sizes[thresh].append(int(selected.size))
                if selected.size == 0:
                    fold_scores[thresh].append(float("nan"))
                    continue

                downstream = (
                    LogisticRegression(
                        solver='lbfgs',
                        max_iter=1000,
                        **_logistic_penalty_kwargs(LogisticRegression, "l2"),
                    )
                    if self.task == 'classification'
                    else Ridge(alpha=1.0)
                )
                model = make_pipeline(
                    SimpleImputer(strategy="mean"),
                    StandardScaler(),
                    downstream,
                )
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        downstream_fit_kwargs = {}
                        if weight_values is not None:
                            final_name = model.steps[-1][0]
                            downstream_fit_kwargs[f"{final_name}__sample_weight"] = (
                                weight_values[train_idx]
                            )
                        with config_context(enable_metadata_routing=False):
                            model.fit(
                                X_values[train_idx][:, selected],
                                y_values[train_idx],
                                **downstream_fit_kwargs,
                            )
                        X_score = X_values[val_idx][:, selected]
                        y_score = y_values[val_idx]
                        if is_sklearn_scorer(scorer):
                            score = score_with_sklearn_scorer(
                                scorer,
                                model,
                                X_score,
                                y_score,
                                sample_weight=(
                                    None
                                    if weight_values is None
                                    else weight_values[val_idx]
                                ),
                            )
                        else:
                            score = float(scorer(model, X_score, y_score))
                except UnsupportedScorerSampleWeightError:
                    raise
                except Exception as exc:
                    warnings.warn(
                        "Threshold tuning failed on one outer fold and recorded "
                        f"a missing score: {type(exc).__name__}: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    score = float("nan")
                fold_scores[thresh].append(score)

        rows = []
        for thresh in threshold_values:
            scores = np.asarray(fold_scores[thresh], dtype=np.float64)
            finite = scores[np.isfinite(scores)]
            sizes = np.asarray(fold_sizes[thresh], dtype=np.float64)
            rows.append({
                'threshold': thresh,
                'n_features': float(np.mean(sizes)) if sizes.size else 0.0,
                'min_features': int(np.min(sizes)) if sizes.size else 0,
                'max_features': int(np.max(sizes)) if sizes.size else 0,
                'mean_score': (
                    float(np.mean(scores))
                    if scores.size and finite.size == scores.size
                    else np.nan
                ),
                'std_score': float(np.std(finite)) if finite.size else np.nan,
                'n_finite': int(finite.size),
                'n_splits': int(scores.size),
            })

        results = pd.DataFrame(rows)
        valid = results.dropna(subset=['mean_score'])
        best_thresh = threshold_values[0] if valid.empty else valid.loc[valid['mean_score'].idxmax(), 'threshold']
        if self.verbose:
            logger.info(f"Threshold tuning results (scoring={scoring_label}):")
            logger.info(results.to_string(index=False))
            logger.info(f"Best threshold: {best_thresh}")
        return best_thresh, results

    def set_threshold(self, threshold: float) -> 'StabilitySelector':
        """Update threshold and recompute selected features."""
        if not hasattr(self, 'selection_frequencies_'):
            raise ValueError("Must call fit() before set_threshold()")
        if not isinstance(threshold, numbers.Real) or not (0 <= float(threshold) <= 1):
            raise ValueError("threshold must be in [0, 1].")

        self.threshold = threshold
        mask = self.selection_frequencies_ >= threshold
        if self.max_features is not None and mask.sum() > self.max_features:
            top_idx = np.argsort(-self.selection_frequencies_, kind="mergesort")[:self.max_features]
            mask = np.zeros(self.n_features_in_, dtype=bool)
            mask[top_idx] = True

        selected = np.where(mask)[0]
        order = np.argsort(-self.selection_frequencies_[selected], kind="mergesort")
        self.selected_features_ = selected[order]
        self.selected_feature_names_ = [self.feature_names_in_[i] for i in self.selected_features_]
        self.n_features_selected_ = len(self.selected_features_)
        if self.verbose:
            logger.info(
                f"Updated threshold to {threshold}: "
                f"{self.n_features_selected_} features selected"
            )
        return self

    def plot_frequencies(
        self,
        top_n: int = 50,
        figsize: Optional[Tuple[float, float]] = None,
        show_coef: bool = False
    ):
        """Bar plot of selection frequencies."""
        import matplotlib.pyplot as plt

        info = self.get_feature_info().head(top_n)
        if figsize is None:
            figsize = (10, max(6, top_n * 0.25))

        fig, ax = plt.subplots(figsize=figsize)
        if show_coef:
            coef_norm = info['mean_abs_coef'] / (info['mean_abs_coef'].max() + 1e-10)
            colors = plt.cm.Blues(0.3 + 0.7 * coef_norm)
        else:
            colors = ['steelblue' if s else 'lightgray' for s in info['selected']]

        ax.barh(range(len(info)), info['frequency'], color=colors)
        ax.set_yticks(range(len(info)))
        ax.set_yticklabels(info['feature'])
        ax.axvline(self.threshold, color='red', linestyle='--', label=f'threshold={self.threshold}')
        ax.set_xlabel('Selection Frequency')
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
        ax.legend(loc='lower right')
        ax.set_title(f'Stability Selection ({self.n_features_selected_} features selected)')
        plt.tight_layout()
        return fig, ax

    def plot_coef_distributions(
        self,
        features: Optional[Iterable[Hashable]] = None,
        top_n: int = 12,
    ):
        """Plot coefficient distributions across bootstrap runs."""
        if not hasattr(self, 'coef_bootstrap_'):
            raise ValueError(
                "Coefficient matrix not available. "
                "Set store_coefs=True when creating the selector."
            )
        if features is None:
            features = self.get_feature_info()['feature'].head(top_n).tolist()
        else:
            features = _coerce_feature_names(features, argument="features")
        if len(features) == 0:
            raise ValueError("features must contain at least one feature.")
        positions = _exact_column_positions(self.feature_names_in_, features)
        if np.any(positions < 0):
            missing = [features[i] for i in np.flatnonzero(positions < 0)]
            raise ValueError(
                "features must reference fitted feature names; "
                f"missing: {missing[:5]}"
            )

        import matplotlib.pyplot as plt

        n_features = len(features)
        ncols = min(4, n_features)
        nrows = int(np.ceil(n_features / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 2.5 * nrows))
        axes = np.atleast_2d(axes).flatten()

        for i, (feat, idx) in enumerate(zip(features, positions)):
            ax = axes[i]
            coefs = self.coef_bootstrap_[:, idx]
            ax.hist(coefs, bins=20, edgecolor='white', alpha=0.7)
            ax.axvline(0, color='red', linestyle='--', alpha=0.5)
            ax.set_title(f'{feat}\nfreq={self.selection_frequencies_[idx]:.2f}', fontsize=9)
            ax.set_xlabel('Coefficient')

        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        plt.tight_layout()
        return fig, axes

    def _validate_runtime_params(self) -> None:
        """Validate estimator options before fitting or threshold tuning."""
        if self.task not in ('regression', 'classification'):
            raise ValueError(
                f"task must be 'regression' or 'classification', got '{self.task}'"
            )

        if not isinstance(self.n_bootstrap, numbers.Integral) or self.n_bootstrap <= 0:
            raise ValueError("n_bootstrap must be a positive integer.")

        if not isinstance(self.sample_frac, numbers.Real) or not (0 < float(self.sample_frac) <= 1):
            raise ValueError("sample_frac must be in (0, 1].")

        if not isinstance(self.threshold, numbers.Real) or not (0 <= float(self.threshold) <= 1):
            raise ValueError("threshold must be in [0, 1].")

        if self.block_method not in ("moving", "circular", "stationary"):
            raise ValueError(
                "block_method must be one of 'moving', 'circular', or 'stationary'. "
                f"Got '{self.block_method}'."
            )

        if self.resample not in ("auto", "groups"):
            raise ValueError(
                f"resample must be 'auto' or 'groups'. Got '{self.resample}'."
            )

        if self.parallel_backend is not None and self.parallel_backend not in ("threads", "processes"):
            raise ValueError(
                "parallel_backend must be one of 'threads', 'processes', or None. "
                f"Got '{self.parallel_backend}'."
            )

        if self.max_features is not None:
            if not isinstance(self.max_features, numbers.Integral) or self.max_features <= 0:
                raise ValueError("max_features must be a positive integer or None.")

        if self.block_size != "auto" and (
            not isinstance(self.block_size, numbers.Integral) or self.block_size <= 0
        ):
            raise ValueError("block_size must be a positive integer or 'auto'.")

        if not isinstance(self.coef_threshold, numbers.Real) or self.coef_threshold < 0:
            raise ValueError("coef_threshold must be non-negative.")

        if self.alpha is not None and (
            not isinstance(self.alpha, numbers.Real) or self.alpha <= 0
        ):
            raise ValueError("alpha must be positive when provided.")
        if self.penalty is not None and (
            not isinstance(self.penalty, numbers.Real) or self.penalty <= 0
        ):
            raise ValueError("penalty must be positive when provided.")
        if (
            self.alpha is not None
            and self.penalty is not None
            and float(self.alpha) != float(self.penalty)
        ):
            raise ValueError(
                "alpha and penalty specify the same regularization strength; "
                "pass only one or give them equal values"
            )

        if self.alpha_rule not in {"one_se", "best"}:
            raise ValueError("alpha_rule must be 'one_se' or 'best'.")

        if not isinstance(self.l1_ratio, numbers.Real) or not (0 <= float(self.l1_ratio) <= 1):
            raise ValueError("l1_ratio must be in [0, 1].")

        if not isinstance(self.store_proxies, (bool, np.bool_)):
            raise ValueError("store_proxies must be a boolean")
        self.store_proxies = bool(self.store_proxies)

    def _impute_with_fit_stats(self, X: np.ndarray, *, fit: bool = False) -> np.ndarray:
        """Mean-impute using fit-time statistics, optionally storing them."""
        X_arr = np.asarray(X, dtype=np.float32)
        X_arr = np.where(np.isfinite(X_arr), X_arr, np.nan)
        if not np.isnan(X_arr).any():
            if fit:
                self._impute_means_ = np.mean(X_arr, axis=0).astype(np.float32, copy=False)
                self._impute_means_ = np.where(np.isfinite(self._impute_means_), self._impute_means_, 0.0)
            return X_arr

        if fit:
            with np.errstate(all="ignore"):
                means = np.nanmean(X_arr, axis=0)
            self._impute_means_ = np.where(np.isfinite(means), means, 0.0).astype(np.float32, copy=False)
        elif not hasattr(self, "_impute_means_"):
            raise ValueError("Imputation statistics are unavailable. Call fit() before transforming.")

        means = np.asarray(self._impute_means_, dtype=X_arr.dtype)
        mask = ~np.isfinite(X_arr)
        if mask.any():
            X_arr = X_arr.copy()
            X_arr[mask] = np.nan
            row_idx, col_idx = np.where(mask)
            X_arr[row_idx, col_idx] = means[col_idx]
        return X_arr

    def _prep_arrays(
        self,
        X,
        y,
        sample_weight,
        feature_names
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Hashable]]:
        """Convert inputs to arrays, extract feature names."""
        exclude = set()
        if self.use_smart_sampler and self.sampler_config:
            cfg = self.sampler_config
            exclude.update(c for c in (cfg.group_col, cfg.time_col, cfg.strata_col) if c)

        if isinstance(X, pd.DataFrame):
            if feature_names is None:
                feature_names = [c for c in X.columns if c not in exclude]
            positions = _exact_column_positions(X.columns, feature_names)
            if np.any(positions < 0):
                missing = [
                    feature_names[i] for i in np.flatnonzero(positions < 0)
                ]
                raise ValueError(
                    "feature_names must reference existing DataFrame columns; "
                    f"missing: {missing[:5]}"
                )
            feature_frame = X.iloc[:, positions]
            reject_datetime_like_features(feature_frame)
            X = feature_frame.values
        else:
            reject_datetime_like_features(X)
            X = np.asarray(X)
            if X.ndim != 2:
                raise ValueError("X must be a 2-dimensional array-like object")
            if feature_names is None:
                feature_names = [f"x{i}" for i in range(X.shape[1])]

        if len(feature_names) != X.shape[1]:
            raise ValueError(
                f"feature_names has {len(feature_names)} entries but X has "
                f"{X.shape[1]} features"
            )

        if isinstance(y, pd.Series):
            y = y.values

        y_raw = np.asarray(y)

        X = np.asarray(X, dtype=np.float32)
        X = np.where(np.isfinite(X), X, np.nan)
        if np.isnan(X).any():
            X = X.copy()

        # Handle labels properly for classification
        if self.task == 'classification':
            if pd.isna(y_raw).any():
                raise ValueError("Missing labels are not allowed for classification.")
            # Use LabelEncoder to handle string/categorical labels
            self._label_encoder = LabelEncoder()
            y = self._label_encoder.fit_transform(y_raw).astype(np.int32)
            self.classes_ = self._label_encoder.classes_
        else:
            if not np.isfinite(y_raw).all():
                raise ValueError("Target values must be finite for regression.")
            y = y_raw.astype(np.float64)

        sample_weight = ensure_weights(sample_weight, len(y), normalize=True).astype(np.float32)

        return X, y, sample_weight, feature_names

    def _apply_smart_sampler(
        self,
        X,
        y,
        sample_weight=None,
        feature_names=None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Hashable]]:
        """Apply smart sampler to reduce data size."""
        if not isinstance(X, pd.DataFrame):
            raise ValueError("use_smart_sampler=True requires X to be a DataFrame")

        # Don't allow user sample_weight with smart sampler - they conflict
        if sample_weight is not None:
            raise ValueError(
                "Cannot use both sample_weight and use_smart_sampler=True. "
                "The smart sampler generates its own weights. Either pass sample_weight "
                "with use_smart_sampler=False, or let the smart sampler generate weights."
            )

        config = replace(self.sampler_config) if self.sampler_config is not None else SmartSamplerConfig()
        # Fix: use `is None` check to handle random_state=0
        if config.random_state is None:
            seed = self._random_seed_for_fit()
            config.random_state = seed if seed is not None else 42
        config.verbose = self.verbose

        # The pilot's gradient follows the selector's task, not the label dtype.
        config.task = self.task

        exclude = {c for c in (config.group_col, config.time_col, config.strata_col) if c}
        if feature_names is None:
            candidate_cols = [c for c in X.columns if c not in exclude]
        else:
            # An explicit feature_names list is a feature-subset contract. Keep
            # its order, retain the sampler's group/time exclusions, and never
            # widen it back to every numeric DataFrame column.
            candidate_cols = [c for c in feature_names if c not in exclude]
        positions = _exact_column_positions(X.columns, candidate_cols)
        if np.any(positions < 0):
            missing = [candidate_cols[i] for i in np.flatnonzero(positions < 0)]
            raise ValueError(
                "feature_names for use_smart_sampler must reference existing "
                f"DataFrame columns; missing: {missing[:5]}"
            )
        candidate_frame = X.iloc[:, positions]
        reject_datetime_like_features(candidate_frame)
        if feature_names is not None:
            non_numeric = candidate_frame.select_dtypes(
                exclude=[np.number]
            ).columns.tolist()
            if non_numeric:
                raise ValueError(
                    "feature_names for use_smart_sampler must reference numeric "
                    f"columns; non-numeric: {non_numeric[:5]}"
                )
        feature_names = candidate_frame.select_dtypes(
            include=[np.number]
        ).columns.tolist()
        dropped = [c for c in candidate_cols if c not in feature_names]
        if dropped:
            warnings.warn(
                f"Smart sampler uses numeric features only; dropping {len(dropped)} non-numeric column(s): "
                f"{dropped[:5]}{'...' if len(dropped) > 5 else ''}",
                UserWarning,
                stacklevel=4,
            )
        if not feature_names:
            raise ValueError("No numeric feature columns available for smart sampling.")

        # Build df with encoded y BEFORE sampling
        df = X.copy()

        if isinstance(y, pd.Series):
            y_raw = y.values
        else:
            y_raw = np.asarray(y)

        if self.task == 'classification':
            if pd.isna(y_raw).any():
                raise ValueError("Missing labels are not allowed for classification.")
            # Encode labels BEFORE sampling so string labels work
            self._label_encoder = LabelEncoder()
            y_enc = self._label_encoder.fit_transform(y_raw).astype(np.int32)
            self.classes_ = self._label_encoder.classes_
            y_col = '_y_enc'
            df[y_col] = y_enc
        else:
            if not np.isfinite(y_raw).all():
                raise ValueError("Target values must be finite for regression.")
            y_col = '_y'
            df[y_col] = y_raw.astype(np.float64)

        sampled = smart_sample(
            df=df,
            feature_cols=feature_names,
            y_col=y_col,
            config=config
        )

        X_out = sampled[feature_names].values.astype(np.float32)
        weights_out = sampled['sample_weight'].values.astype(np.float32)

        if self.task == 'classification':
            y_out = sampled[y_col].values.astype(np.int32)

            # Check that all classes survived sampling
            present_classes = np.unique(y_out)
            if len(present_classes) != len(self.classes_):
                missing = set(range(len(self.classes_))) - set(present_classes)
                missing_labels = [self.classes_[i] for i in missing]
                raise ValueError(
                    f"Smart sampler dropped class(es): {missing_labels}. "
                    f"Increase the sampler size or disable use_smart_sampler for classification."
                )
        else:
            y_out = sampled[y_col].values.astype(np.float64)

        self.sampled_n_ = len(sampled)

        return X_out, y_out, weights_out, feature_names

    def _find_alpha(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray,
        *,
        groups: np.ndarray | None = None,
        time: np.ndarray | None = None,
    ) -> float:
        """Estimate alpha via CV on subsample."""
        n = X.shape[0]
        rng = np.random.default_rng(self._random_seed_for_fit())
        idx = rng.choice(n, size=min(30_000, n), replace=False)
        if time is not None:
            if groups is None:
                idx = idx[np.argsort(np.asarray(time)[idx], kind="mergesort")]
            else:
                groups_sub = np.asarray(groups)[idx]
                if len(np.unique(groups_sub)) < 2:
                    idx = idx[np.argsort(np.asarray(time)[idx], kind="mergesort")]
        cv = self._alpha_cv(idx, y, groups, time)

        if self.task == 'classification':
            model = LogisticRegression(
                solver='saga',
                tol=1e-3,
                max_iter=2000,
                random_state=self._random_seed_for_fit(),
                n_jobs=1,
                **_logistic_penalty_kwargs(LogisticRegression, "l1"),
            )
            # Preserve the sparse-selection contract of the prior
            # LogisticRegressionCV path while keeping imputation/scaling local
            # to every fold. Accuracy also selects the strongest penalty among
            # tied grid points because C is ordered from small to large.
            param_grid = {"model__C": np.logspace(-4, 4, 20)}
            scoring = "accuracy"
        else:
            y_scale = float(np.std(np.asarray(y)[idx]))
            if not np.isfinite(y_scale) or y_scale <= 0.0:
                y_scale = np.finfo(np.float64).tiny * 1e4
            alpha_grid = y_scale * np.logspace(-4, 0, 30)
            if self.l1_ratio >= 1.0:
                model = Lasso(max_iter=2000)
            else:
                model = ElasticNet(l1_ratio=self.l1_ratio, max_iter=2000)
            param_grid = {"model__alpha": alpha_grid}
            scoring = "neg_mean_squared_error"

        pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", StandardScaler()),
                ("model", model),
            ]
        )
        search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score=np.nan,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # GridSearchCV is private implementation detail here.  An outer
            # routed Pipeline must not reinterpret its legacy ``step__param``
            # kwargs when sklearn metadata routing is globally enabled.
            with config_context(enable_metadata_routing=False):
                search.fit(
                    np.asarray(X)[idx],
                    np.asarray(y)[idx],
                    model__sample_weight=np.asarray(sample_weight)[idx],
                )

        if self.task == 'classification':
            self._alpha_ref_weight_ = self._cv_train_weight(cv, idx, sample_weight)
            parameter = "model__C"
            best_value = float(search.best_params_[parameter])
            if self.alpha_rule == "one_se":
                best_value = self._one_se_parameter(search, parameter, prefer="smaller")
            return 1.0 / best_value
        parameter = "model__alpha"
        best_value = float(search.best_params_[parameter])
        if self.alpha_rule == "one_se":
            best_value = self._one_se_parameter(search, parameter, prefer="larger")
        return best_value

    @staticmethod
    def _one_se_parameter(search, parameter: str, *, prefer: str) -> float:
        """Return the strongest parameter within one SE of the best CV score."""
        results = search.cv_results_
        means = np.asarray(results["mean_test_score"], dtype=np.float64)
        stds = np.asarray(results["std_test_score"], dtype=np.float64)
        finite = np.isfinite(means) & np.isfinite(stds)
        if not bool(finite.any()):
            return float(search.best_params_[parameter])
        best_idx = int(np.nanargmax(np.where(finite, means, -np.inf)))
        n_splits = max(int(getattr(search, "n_splits_", 1)), 1)
        cutoff = means[best_idx] - stds[best_idx] / np.sqrt(n_splits)
        eligible = np.flatnonzero(finite & (means >= cutoff))
        values = np.asarray(
            [params[parameter] for params in results["params"]],
            dtype=np.float64,
        )
        if prefer == "larger":
            chosen = int(eligible[np.argmax(values[eligible])])
        elif prefer == "smaller":
            chosen = int(eligible[np.argmin(values[eligible])])
        else:
            raise ValueError("prefer must be 'larger' or 'smaller'")
        return float(values[chosen])

    @staticmethod
    def _cv_train_weight(cv, idx: np.ndarray, sample_weight: np.ndarray) -> float:
        """Mean total sample weight of the CV training folds used for alpha search."""
        w_idx = np.asarray(sample_weight, dtype=np.float64)[idx]
        if isinstance(cv, (int, np.integer)):
            return float(w_idx.sum()) * (int(cv) - 1) / int(cv)
        totals = [float(w_idx[np.asarray(train, dtype=np.int64)].sum()) for train, _ in cv]
        return float(np.mean(totals)) if totals else float(w_idx.sum())

    def _classification_C(self, train_weight: np.ndarray) -> float:
        """Bootstrap-fit C keeping the CV-calibrated per-sample regularization."""
        C = 1.0 / self.alpha_
        ref = getattr(self, "_alpha_ref_weight_", None)
        if ref is None or not np.isfinite(ref) or ref <= 0.0:
            return C
        total = float(np.sum(train_weight))
        if not np.isfinite(total) or total <= 0.0:
            return C
        return C * ref / total

    def _alpha_cv(self, idx: np.ndarray, y: np.ndarray, groups, time):
        if groups is not None:
            groups_sub = np.asarray(groups)[idx]
            n_groups = len(np.unique(groups_sub))
            if n_groups >= 2:
                splitter = GroupKFold(n_splits=min(3, n_groups))
                return list(splitter.split(np.zeros((len(idx), 1)), y[idx], groups_sub))
        if time is not None and len(idx) >= 4:
            return list(TimeSeriesSplit(n_splits=min(3, len(idx) - 1)).split(idx))
        return 3


def stability_select(
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    threshold: float = 0.6,
    n_bootstrap: int = 50,
    *,
    callback: ProgressCallback | None = None,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    """Quick stability selection returning selected indices and frequencies."""
    selector = StabilitySelector(
        threshold=threshold,
        n_bootstrap=n_bootstrap,
        callback=callback,
        **kwargs,
    )
    selector.fit(X, y)
    return selector.selected_features_, selector.selection_frequencies_


def _stability_task_features(
    task: str,
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    k: int,
    **kwargs,
) -> Union[List[Hashable], List[int]]:
    sample_weight = kwargs.pop("sample_weight", None)
    groups = kwargs.pop("groups", None)
    time = kwargs.pop("time", None)
    return_indices = kwargs.pop("return_indices", None)
    kwargs["task"] = task
    kwargs["max_features"] = k

    selector = StabilitySelector(**kwargs)
    selector.fit(X, y, sample_weight=sample_weight, groups=groups, time=time)

    if return_indices is None:
        return_indices = not isinstance(X, pd.DataFrame)
    if return_indices:
        return selector.selected_features_.tolist()
    return selector.selected_feature_names_


def stability_regression(
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    k: int,
    *,
    callback: ProgressCallback | None = None,
    **kwargs,
) -> Union[List[Hashable], List[int]]:
    """Stability selection for regression.

    One-call wrapper that builds a ``StabilitySelector`` with
    ``task="regression"`` and ``max_features=k``, fits it, and returns just the
    surviving features. Use it when the Lasso/ElasticNet bootstrap heuristic is
    all that is wanted and the fitted estimator itself is not needed;
    instantiate ``StabilitySelector`` directly for ``transform``,
    ``tune_threshold``, frequency tables or ``result_view_``.

    Returns up to ``k`` features whose selection frequency clears ``threshold``
    (``k`` caps the count via ``max_features``; it is not an exact-size
    guarantee). Never-selected features are not used to pad the result.

    Parameters
    ----------
    X : DataFrame or ndarray of shape (n_samples, n_features)
        Candidate feature matrix.
    y : Series or ndarray of shape (n_samples,) or (n_samples, 1)
        Continuous target. A single-column 2-D target is used as its 1-D
        column.
    k : int
        Upper bound on the number of returned features, forwarded as
        ``max_features``.
    callback : callable, optional
        ``callback(step, total, info)``, called after each completed bootstrap.
    **kwargs
        ``sample_weight``, ``groups`` and ``time`` are forwarded to ``fit``
        (supplying both ``groups`` and ``time`` switches on the block
        bootstrap; ``resample="groups"`` with ``groups`` draws whole groups
        instead); ``return_indices`` selects the return kind; every other
        keyword must be a ``StabilitySelector`` constructor option and is
        passed through unchanged. The ones that matter most here are
        ``threshold`` (default 0.6, the minimum selection frequency),
        ``n_bootstrap`` (default 50), ``sample_frac`` (default 0.5),
        ``alpha`` or its permanent alias ``penalty`` (either sets the
        regularization strength; unequal simultaneous values raise),
        ``alpha_rule`` (default ``"one_se"``, the strongest alpha within one
        standard error of the CV best, versus ``"best"``), ``l1_ratio``,
        ``n_jobs`` (default 1; pass -1 for all cores) and ``random_state``.

    Returns
    -------
    list
        Selected feature labels for DataFrame input, or integer column
        positions for ndarray input. Pass ``return_indices=True`` or ``False``
        to choose explicitly. Order is descending selection frequency with
        stable input-position ties.

    Raises
    ------
    TypeError
        If a keyword is neither a fit-time datum nor a ``StabilitySelector``
        constructor option.
    ValueError
        From the underlying estimator, for example when ``groups``/``time``
        accompany ``use_smart_sampler=True`` or an option is out of range.

    See Also
    --------
    StabilitySelector : The estimator behind this wrapper.
    stability_classif : The classification counterpart.

    Notes
    -----
    Stability selection here is a practical heuristic inspired by Meinshausen
    and Buhlmann (2010); it provides no formal false-positive control, unlike
    ``sift.select_fdr``. For 0.9 compatibility, automatic alpha selection
    passes sample weights to the sparse model fits but keeps the historical
    unweighted CV validation score and scaler.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from sift import stability_regression
    >>> rng = np.random.default_rng(0)
    >>> X = pd.DataFrame(rng.normal(size=(200, 6)),
    ...                  columns=[f"f{i}" for i in range(6)])
    >>> y = 3.0 * X["f0"] + 2.0 * X["f1"] + 0.1 * rng.normal(size=200)
    >>> stability_regression(X, y, k=2, n_bootstrap=10, random_state=0,
    ...                      verbose=False)
    ['f0', 'f1']
    """
    return _stability_task_features(
        "regression", X, y, k, callback=callback, **kwargs
    )


def stability_classif(
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    k: int,
    *,
    callback: ProgressCallback | None = None,
    **kwargs,
) -> Union[List[Hashable], List[int]]:
    """Stability selection for classification.

    One-call wrapper that builds a ``StabilitySelector`` with
    ``task="classification"`` and ``max_features=k``, fits L1-penalized
    logistic regressions on bootstrap subsamples, and returns just the
    surviving features. Use it when the bootstrap heuristic is all that is
    wanted and the fitted estimator itself is not needed; instantiate
    ``StabilitySelector`` directly for ``transform``, ``tune_threshold``,
    frequency tables or ``result_view_``.

    Returns up to ``k`` features whose selection frequency clears ``threshold``
    (``k`` caps the count via ``max_features``; it is not an exact-size
    guarantee). Never-selected features are not used to pad the result.

    Parameters
    ----------
    X : DataFrame or ndarray of shape (n_samples, n_features)
        Candidate feature matrix.
    y : Series or ndarray of shape (n_samples,) or (n_samples, 1)
        Class labels; they are label-encoded internally. A single-column 2-D
        target is used as its 1-D column.
    k : int
        Upper bound on the number of returned features, forwarded as
        ``max_features``.
    callback : callable, optional
        ``callback(step, total, info)``, called after each completed bootstrap.
    **kwargs
        ``sample_weight``, ``groups`` and ``time`` are forwarded to ``fit``
        (supplying both ``groups`` and ``time`` switches on the block
        bootstrap; ``resample="groups"`` with ``groups`` draws whole groups
        instead); ``return_indices`` selects the return kind; every other
        keyword must be a ``StabilitySelector`` constructor option and is
        passed through unchanged. The ones that matter most here are
        ``threshold`` (default 0.6, the minimum selection frequency),
        ``n_bootstrap`` (default 50), ``sample_frac`` (default 0.5),
        ``alpha`` or its permanent alias ``penalty`` (either sets the
        regularization strength; unequal simultaneous values raise),
        ``alpha_rule`` (default ``"one_se"``, the strongest alpha within one
        standard error of the CV best, versus ``"best"``), ``n_jobs``
        (default 1; pass -1 for all cores) and ``random_state``. ``l1_ratio`` applies to
        regression only.

    Returns
    -------
    list
        Selected feature labels for DataFrame input, or integer column
        positions for ndarray input. Pass ``return_indices=True`` or ``False``
        to choose explicitly. Order is descending selection frequency with
        stable input-position ties.

    Raises
    ------
    TypeError
        If a keyword is neither a fit-time datum nor a ``StabilitySelector``
        constructor option.
    ValueError
        From the underlying estimator, for example when ``groups``/``time``
        accompany ``use_smart_sampler=True`` or an option is out of range.

    See Also
    --------
    StabilitySelector : The estimator behind this wrapper.
    stability_regression : The regression counterpart.

    Notes
    -----
    Stability selection here is a practical heuristic inspired by Meinshausen
    and Buhlmann (2010); it provides no formal false-positive control, unlike
    ``sift.select_fdr``. For 0.9 compatibility, automatic alpha selection
    passes sample weights to the sparse model fits but keeps the historical
    unweighted CV validation score and scaler.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from sift import stability_classif
    >>> rng = np.random.default_rng(0)
    >>> X = pd.DataFrame(rng.normal(size=(200, 6)),
    ...                  columns=[f"f{i}" for i in range(6)])
    >>> y = (3.0 * X["f0"] + 2.0 * X["f1"] > 0).astype(int)
    >>> stability_classif(X, y, k=2, n_bootstrap=10, random_state=0,
    ...                   verbose=False)
    ['f0', 'f1']
    """
    return _stability_task_features(
        "classification", X, y, k, callback=callback, **kwargs
    )

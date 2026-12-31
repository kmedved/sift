"""Resampling and aggregating fitted selectors with Stabilized."""

from __future__ import annotations

import pickle
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
import sklearn
from packaging.version import Version
from sklearn import config_context
from sklearn.base import BaseEstimator, clone
from sklearn.feature_selection import (
    SelectFromModel,
    SelectKBest,
    SelectorMixin,
    SequentialFeatureSelector,
    VarianceThreshold,
    f_regression,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline

import sift
from sift import (
    AutoKConfig,
    CEFSPlusSelector,
    JMISelector,
    KnockoffSelector,
    ModelSelector,
    Stabilized,
    build_cache,
)


def test_real_model_selector_cv_never_sees_duplicate_source_rows():

    class UniqueRowsKFold(KFold):
        def split(self, X, y=None, groups=None):
            assert len(np.unique(np.asarray(X)[:, 0])) == len(X)
            yield from super().split(X, y, groups)

    rng = np.random.default_rng(3)
    X = np.column_stack([np.arange(40), rng.normal(size=(40, 2))])
    y = X[:, 0] + rng.normal(size=40)
    fitted = Stabilized(
        ModelSelector(LinearRegression(), cv=UniqueRowsKFold(2), n_features_to_select=[1, 2]),
        n_resamples=2,
        resample="bootstrap",
        random_state=5,
        verbose=False,
    ).fit(X, y)
    assert fitted.selection_frequencies_.shape == (3,)


def test_unweighted_cv_base_restricted_to_half():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 3))
    y = X[:, 0]
    base = SequentialFeatureSelector(KNeighborsRegressor(2), n_features_to_select=1, cv=2)
    with pytest.raises(ValueError, match="inner-CV.*sample_weight"):
        Stabilized(base, n_resamples=1, resample="bootstrap", verbose=False).fit(X, y)
    assert Stabilized(base, n_resamples=1, verbose=False).fit(X, y).get_support().sum() == 1


def test_ksg_inner_cv_reports_replacement_restriction_and_half_works():
    rng = np.random.default_rng(903)
    X = rng.normal(size=(80, 3))
    y = X[:, 0] + rng.normal(size=80)
    time = np.arange(80)
    base = JMISelector(
        k="auto",
        estimator="ksg",
        task="regression",
        verbose=False,
        auto_k_config=AutoKConfig(
            k_method="evaluate", strategy="time_holdout", min_k=1, max_k=2, val_frac=0.3
        ),
    )
    row_context = {"time": time}
    row_context["groups"] = np.repeat(np.arange(8), 10)
    with pytest.raises(ValueError, match="resample='half'"):
        Stabilized(base, n_resamples=1, resample="blocks", verbose=False).fit(
            X, y, **row_context
        )
    fitted = Stabilized(base, n_resamples=1, resample="half", verbose=False).fit(
        X, y, time=time
    )
    assert fitted.get_support().any()


def test_nested_sizing_keeps_copies_of_a_row_out_of_different_splits():
    rng = np.random.default_rng(904)
    X = rng.normal(size=(80, 3))
    y = X[:, 0] + rng.normal(size=80)
    for mode, protected in {"nested": True, "prefix_only": False}.items():
        config = AutoKConfig(auto_k_mode=mode, min_k=1, max_k=2)
        base = CEFSPlusSelector(k="auto", auto_k_config=config, verbose=False)
        fitted = Stabilized(base, n_resamples=1, resample="bootstrap", verbose=False).fit(X, y, time=np.arange(80))
        assert fitted._multiplicity_weights_synthesized_ is protected


def test_prebuilt_row_cache_rejected_before_resampling():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(40, 3))
    y = X[:, 0]
    base = CEFSPlusSelector(k=1, cache=build_cache(X, subsample=None), verbose=False)
    with pytest.raises(ValueError, match="prebuilt feature cache"):
        Stabilized(base, n_resamples=1, resample="half", verbose=False).fit(X, y)


def test_nested_cache_rejected_and_full_data_evalues_cache_retained():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(80, 12))
    y = X[:, 0]
    cache = build_cache(X, subsample=None)
    nested = SelectFromModel(CEFSPlusSelector(k=1, cache=cache, verbose=False))
    with pytest.raises(ValueError, match="nested estimator cache"):
        Stabilized(nested, n_resamples=1, verbose=False).fit(X, y)
    base = KnockoffSelector(cache=cache, q=0.2, verbose=False)
    result = Stabilized(base, aggregation="evalues", n_resamples=2, verbose=False).fit(X, y)
    assert result.selection_frequencies_.shape == (12,)


def _proxy_source_frame():
    """Two informative and two noise columns, none of them near-duplicates."""
    rng = np.random.default_rng(23)
    n = 200
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = X["a"].to_numpy() + 0.8 * X["b"].to_numpy() + 0.3 * rng.normal(size=n)
    return (X, y)


def test_stabilized_fit_survives_levels_that_do_not_convert_to_float():
    huge = Decimal("sNaN")
    X, y = _proxy_source_frame()
    levels = pd.Series([huge if i % 3 == 0 else i % 4 for i in range(len(X))], dtype=object)
    codes = pd.Series([99 if i % 3 == 0 else i % 4 for i in range(len(X))])

    def fit(cat):
        return sift.Stabilized(
            sift.CEFSPlusSelector(
                k=2, cat_features=["cat"], cat_encoding="ordinal", verbose=False
            ),
            n_resamples=3,
            random_state=0,
            verbose=False,
        ).fit(X.assign(cat=cat), y)

    fitted = fit(levels)
    view = sift.as_result(fitted)
    assert view.metadata["proxy_input_numeric"] is False
    assert list(fitted.get_feature_names_out()) == list(fit(codes).get_feature_names_out())


def _seed_frame():
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.normal(size=(150, 6)), columns=[f"f{i}" for i in range(6)])
    y = pd.Series(2.0 * X["f0"] + X["f1"] + 0.3 * rng.normal(size=len(X)))
    return (X, y)


def test_stabilized_frequency_mode_still_derives_seeds_for_an_unseeded_knockoff_base():
    X, y = _seed_frame()
    fitted = Stabilized(
        KnockoffSelector(q=0.5, random_state=None), n_resamples=3, random_state=4
    ).fit(X, y)
    control = fitted._base_seed_control_
    assert control["derived_parameters"] == ["random_state"]
    assert fitted.selection_frequencies_.shape == (6,)


SKLEARN_VERSION = Version(sklearn.__version__).release[:2]


class MeanSignSelector(SelectorMixin, BaseEstimator):
    """Select columns whose (weighted) mean is strictly above ``cutoff``."""

    def __init__(self, cutoff=0.0):
        self.cutoff = cutoff

    def fit(self, X, y=None, sample_weight=None, groups=None, time=None):
        values = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = values.shape[1]
        if sample_weight is None:
            means = values.mean(axis=0)
        else:
            weights = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            if weights.size != values.shape[0]:
                raise ValueError("sample_weight length mismatch")
            means = np.average(values, axis=0, weights=weights)
        if groups is not None and np.asarray(groups).reshape(-1).size != values.shape[0]:
            raise ValueError("groups length mismatch")
        if time is not None and np.asarray(time).reshape(-1).size != values.shape[0]:
            raise ValueError("time length mismatch")
        self.support_ = means > float(self.cutoff)
        return self

    def _get_support_mask(self):
        return np.asarray(self.support_, dtype=bool)


class ScriptedSelector(SelectorMixin, BaseEstimator):
    """Select the support scripted for the current fit call, in order."""

    calls = []

    def __init__(self, script=(), n_features=0):
        self.script = script
        self.n_features = n_features

    def fit(self, X, y=None):
        values = np.asarray(X)
        self.n_features_in_ = values.shape[1]
        chosen = self.script[len(type(self).calls) % len(self.script)]
        type(self).calls.append(tuple(chosen))
        self.support_ = np.zeros(self.n_features_in_, dtype=bool)
        self.support_[list(chosen)] = True
        return self

    def _get_support_mask(self):
        return np.asarray(self.support_, dtype=bool)


def test_frequencies_are_the_hand_counted_scripted_selection_share():
    script = ((0, 1), (0, 2), (0, 1), (1,), ())
    expected = np.array([0.6, 0.6, 0.2, 0.0])
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    y = rng.normal(size=30)
    ScriptedSelector.calls = []
    fitted = Stabilized(
        ScriptedSelector(script=script, n_features=4),
        n_resamples=5,
        resample="half",
        threshold=0.6,
        random_state=1,
        verbose=False,
    ).fit(X, y)
    assert ScriptedSelector.calls == list(script)
    np.testing.assert_array_equal(fitted.selection_frequencies_, expected)
    assert fitted.selection_frequencies_.dtype == np.float64
    # threshold 0.6 keeps the two 0.6 features, tied and left in column order.
    assert list(fitted.selected_features_) == ["x0", "x1"]
    assert fitted.selected_indices_.tolist() == [0, 1]


def test_sample_weight_and_metadata_are_sliced_with_rows():
    n = 30
    row_id = np.arange(n, dtype=np.float64)
    X = np.column_stack([row_id, np.zeros(n)])
    y = np.zeros(n)
    weights = 10.0 + row_id
    groups = row_id.copy()
    time = row_id.copy()

    class AlignedSelector(SelectorMixin, BaseEstimator):
        def fit(self, X, y=None, sample_weight=None, groups=None, time=None):
            values = np.asarray(X, dtype=np.float64)
            self.n_features_in_ = values.shape[1]
            weight = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            group = np.asarray(groups).reshape(-1)
            clock = np.asarray(time).reshape(-1)
            aligned = (
                weight.size == values.shape[0]
                and np.allclose(weight, 10.0 + values[:, 0])
                and np.allclose(group, values[:, 0])
                and np.allclose(clock, values[:, 0])
            )
            self.support_ = np.array([aligned, False], dtype=bool)
            return self

        def _get_support_mask(self):
            return np.asarray(self.support_, dtype=bool)

    fitted = Stabilized(
        AlignedSelector(),
        n_resamples=8,
        resample="bootstrap",
        sample_frac=1.0,
        threshold=0.0,
        random_state=0,
        verbose=False,
    ).fit(X, y, sample_weight=weights, groups=groups, time=time)
    assert fitted._fit_used_sample_weight_ is True
    assert fitted._fit_used_groups_ is True
    assert fitted._fit_used_time_ is True
    assert fitted.selection_frequencies_[0] == 1.0


def test_clone_pickle_and_pandas_output():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 4)), columns=list("abcd"))
    y = X["a"] + rng.normal(scale=0.1, size=40)
    selector = Stabilized(
        SelectKBest(f_regression, k=1), n_resamples=6, random_state=0, verbose=False
    )
    cloned = clone(selector)
    fitted = cloned.fit(X, y)
    roundtrip = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_array_equal(
        roundtrip.selection_frequencies_, fitted.selection_frequencies_
    )
    pandas_out = roundtrip.set_output(transform="pandas").transform(X)
    assert isinstance(pandas_out, pd.DataFrame)
    assert list(pandas_out.columns) == list(roundtrip.get_feature_names_out())


def test_opt_in_cluster_frequency_and_manifest_omits_matrices():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(50, 4)), columns=list("abcd"))
    X["b"] = X["a"] + 0.01 * rng.normal(size=50)
    X.loc[0, "c"] = 424242.424242
    y = X["a"] + rng.normal(scale=0.05, size=50)
    fitted = Stabilized(
        SelectKBest(f_regression, k=1),
        n_resamples=8,
        store_proxies=True,
        random_state=0,
        verbose=False,
    ).fit(X, y)
    view = fitted.result_view_
    clusters = view.proxy_clusters(r_min=0.8)
    assert view.metadata["cluster_frequencies_available"] is True
    assert "cluster_frequency" in clusters.columns
    manifest = view.reproducibility_()
    blob = str(manifest)
    assert "n_resamples" in manifest["configuration"]["configured"]
    assert manifest["configuration"]["seeds"]["random_state"] == 0
    assert "424242.424242" not in blob
    assert "selection_frequencies_" not in blob


def test_fixed_k_base_rejects_unused_groups_and_blocks_require_both():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4))
    y = X[:, 0] + rng.normal(scale=0.1, size=40)
    groups = np.repeat(np.arange(8), 5)
    time = np.tile(np.arange(5), 8)
    selector = Stabilized(
        CEFSPlusSelector(k=1, verbose=False),
        n_resamples=3,
        resample="half",
        random_state=0,
        verbose=False,
    )
    with pytest.raises(ValueError, match="groups was supplied but not used"):
        selector.fit(X, y, groups=groups)
    with pytest.raises(ValueError, match="requires both groups and time"):
        Stabilized(MeanSignSelector(), resample="blocks", n_resamples=2, verbose=False).fit(
            X, y, groups=groups
        )
    fitted = Stabilized(
        MeanSignSelector(),
        n_resamples=4,
        resample="blocks",
        threshold=0.0,
        random_state=0,
        verbose=False,
    ).fit(X, y, groups=groups, time=time)
    assert fitted._fit_used_groups_ is True
    assert fitted._fit_used_time_ is True
    assert fitted.selection_frequencies_.dtype == np.float64


class RowRecorder(SelectorMixin, BaseEstimator):
    """Record the row ids (column 0) and targets of every fit."""

    fits = []

    def fit(self, X, y=None):
        values = np.asarray(X)
        self.n_features_in_ = values.shape[1]
        type(self).fits.append((values[:, 0].astype(int), np.asarray(y)))
        self.support_ = np.ones(self.n_features_in_, dtype=bool)
        return self

    def _get_support_mask(self):
        return self.support_


def test_group_resampling_keeps_players_out_of_target_encoding_folds():
    rng = np.random.default_rng(42)
    players = np.repeat(np.arange(80), 15)
    effect = rng.normal(size=80)
    x = rng.normal(size=players.size)
    y = effect[players] + 0.30 * x + 0.20 * rng.normal(size=players.size)
    X = pd.DataFrame({"player_id": players.astype(str), "x": x})
    fitted = Stabilized(
        CEFSPlusSelector(k=1, cat_encoding="target_cv", subsample=None),
        resample="groups", n_resamples=20, random_state=0, verbose=False,
    ).fit(X, y, groups=players)
    np.testing.assert_array_equal(fitted.selection_frequencies_, [0.0, 1.0])


def test_group_resampling_draws_whole_groups_and_keeps_both_classes():
    groups = np.repeat(np.arange(12), [2, 9, 4, 6, 3, 8, 5, 7, 1, 6, 4, 5])
    n = groups.size
    X = np.column_stack([np.arange(n), np.zeros(n)])
    y = (groups < 3).astype(int)  # the positive class lives in 3 of 12 groups

    def fit(**options):
        RowRecorder.fits = []
        fitted = Stabilized(
            RowRecorder(), n_resamples=40, resample="groups", verbose=False, **options
        ).fit(X, y, groups=groups)
        return fitted, list(RowRecorder.fits)

    fitted, fits = fit(random_state=0)
    assert len(fits) == 40
    for rows, targets in fits:
        kept = np.unique(groups[rows])
        assert len(kept) == 6  # default sample_frac=0.5 of 12 groups
        np.testing.assert_array_equal(rows, np.flatnonzero(np.isin(groups, kept)))
        assert set(targets) == {0, 1}
    assert len({tuple(np.unique(groups[rows])) for rows, _ in fits}) > 1
    assert fitted._fit_used_groups_ is True
    metadata = fitted.result_view_.metadata
    assert metadata["resample"] == "groups"
    assert metadata["configured_options"]["resample"] == "groups"

    _, again = fit(random_state=0)
    for (rows, _), (rows_again, _) in zip(fits, again):
        np.testing.assert_array_equal(rows, rows_again)

    _, quarter = fit(random_state=0, sample_frac=0.25)
    assert {len(np.unique(groups[rows])) for rows, _ in quarter} == {3}

    with pytest.raises(ValueError, match="resample='groups' requires groups"):
        Stabilized(RowRecorder(), resample="groups", verbose=False).fit(X, y)
    with pytest.raises(ValueError, match="at least two distinct groups"):
        Stabilized(RowRecorder(), resample="groups", verbose=False).fit(
            X, y, groups=np.zeros(n)
        )
    with pytest.raises(ValueError, match="'blocks', or 'groups'"):
        Stabilized(RowRecorder(), resample="entities", verbose=False).fit(X, y)


def test_evalues_mode_matches_native_knockoff_and_rejects_overrides():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 8)), columns=[f"f{i}" for i in range(8)])
    y = X.iloc[:, :3].sum(axis=1).to_numpy() + 0.2 * rng.normal(size=120)
    native = KnockoffSelector(
        q=0.2,
        n_draws=4,
        aggregation="evalues",
        random_state=0,
        verbose=False,
        screen_pairs=None,
    ).fit(X, y)
    wrapped = Stabilized(
        KnockoffSelector(
            q=0.2,
            n_draws=4,
            aggregation="evalues",
            random_state=0,
            verbose=False,
            screen_pairs=None,
        ),
        n_resamples=4,
        aggregation="evalues",
        verbose=False,
    ).fit(X, y)
    assert list(wrapped.selected_features_) == list(native.selected_features_)
    np.testing.assert_array_equal(wrapped.selected_indices_, native.selected_indices_)
    assert wrapped.result_view_.metadata["aggregation"] == "evalues"
    assert (
        wrapped.result_view_.metadata["fdr_control"]
        == native.result_.selector_metadata["fdr_control"]
    )
    with pytest.raises(ValueError, match="does not resample rows"):
        Stabilized(
            KnockoffSelector(q=0.2, n_draws=4, aggregation="evalues", verbose=False),
            n_resamples=4,
            aggregation="evalues",
            resample="bootstrap",
            verbose=False,
        ).fit(X, y)
    with pytest.raises(TypeError, match="KnockoffSelector"):
        Stabilized(SelectKBest(f_regression, k=2), aggregation="evalues", verbose=False).fit(
            X, y
        )


@pytest.mark.skipif(
    SKLEARN_VERSION < (1, 4), reason="cross_validate(params=...) requires sklearn 1.4+"
)
def test_group_metadata_routes_through_pipeline_when_base_consumes_it():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(6), 10)
    X = rng.normal(size=(60, 4))
    y = 2.0 * X[:, 0] + rng.normal(scale=0.2, size=60)
    selector = Stabilized(
        MeanSignSelector(),
        n_resamples=4,
        resample="half",
        threshold=0.0,
        random_state=0,
        verbose=False,
    )
    with config_context(enable_metadata_routing=True):
        selector.set_fit_request(groups=True)
        result = cross_validate(
            make_pipeline(selector, Ridge()),
            X,
            y,
            cv=GroupKFold(3),
            params={"groups": groups},
            error_score="raise",
        )
    assert np.isfinite(result["test_score"]).all()


def test_dataframe_feature_names_require_exact_full_order():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("abcd"))
    y = 3 * X.a + 1.5 * X.c + 0.1 * rng.normal(size=80)
    sel = Stabilized(
        CEFSPlusSelector(k=2, verbose=False, subsample=None),
        n_resamples=3,
        threshold=0.5,
        verbose=False,
    )
    with pytest.raises(ValueError, match="column order"):
        sel.fit(X, y, feature_names=["c", "a", "b", "d"])
    with pytest.raises(ValueError, match="one name per column"):
        sel.fit(X, y, feature_names=["a"])
    with pytest.raises(ValueError, match="one name per column"):
        sel.fit(X, y, feature_names=[])
    fitted = sel.fit(X, y, feature_names=["a", "b", "c", "d"])
    assert fitted.selected_features_ == [X.columns[int(i)] for i in fitted.selected_indices_]


def test_evalue_frequencies_reindex_dropped_constant_columns():
    rng = np.random.default_rng(11)
    X = pd.DataFrame(rng.normal(size=(200, 20)), columns=[f"f{i}" for i in range(20)])
    X["f7"] = 1.0
    y = X.iloc[:, :6].sum(axis=1).to_numpy() + 0.2 * rng.normal(size=200)
    native = KnockoffSelector(
        q=0.5,
        n_draws=5,
        aggregation="evalues",
        random_state=11,
        verbose=False,
        screen_pairs=None,
    ).fit(X, y)
    wrapped = Stabilized(
        KnockoffSelector(
            q=0.5,
            n_draws=5,
            aggregation="evalues",
            random_state=11,
            verbose=False,
            screen_pairs=None,
        ),
        n_resamples=5,
        aggregation="evalues",
        verbose=False,
    ).fit(X, y)
    # The wrapper only delegates, so its answer must be the independent
    # KnockoffSelector's answer, not its own vote on the copied frequencies:
    # nine features clear the default threshold=0.6 here and e-BH still
    # rejects nothing, so a frequency vote would give a different answer.
    assert list(wrapped.selected_features_) == list(native.selected_features_)
    assert wrapped.selected_indices_.tolist() == [
        list(X.columns).index(name) for name in native.selected_features_
    ]
    assert (wrapped.selection_frequencies_ >= float(wrapped.threshold)).sum() == 9
    expected = np.zeros(20, dtype=np.float64)
    table = native.result_.W
    expected[np.asarray(table["selected_index"], dtype=np.int64)] = np.nan_to_num(
        np.asarray(table["selection_frequency"], dtype=np.float64), nan=0.0
    )
    np.testing.assert_allclose(wrapped.selection_frequencies_, expected)
    assert 7 not in set((int(v) for v in table["selected_index"]))
    assert wrapped.selection_frequencies_[7] == 0.0
    assert np.any(wrapped.selection_frequencies_ > 0.0)
    assert np.any(
        (wrapped.selection_frequencies_ > 0.0) & (wrapped.selection_frequencies_ < 1.0)
    )


def test_tags_follow_the_base_selector():
    kbest = Stabilized(SelectKBest(f_regression, k=1), verbose=False)
    kbest_tags = kbest._more_tags()
    assert kbest_tags.get("allow_nan") is False
    variance = Stabilized(VarianceThreshold(), verbose=False)
    assert variance._more_tags().get("requires_y") is False
    knockoff = Stabilized(KnockoffSelector(verbose=False), verbose=False)
    assert knockoff._more_tags().get("non_deterministic") is True
    X = np.array([[1.0, np.nan], [2.0, np.nan], [4.0, np.nan], [6.0, np.nan]])
    y = np.array([0.0, 1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="NaN"):
        Stabilized(SelectKBest(f_regression, k=1), n_resamples=2, verbose=False).fit(X, y)

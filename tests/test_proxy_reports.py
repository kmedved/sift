"""Proxy identification and its relationship to selected features."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin

import sift
import sift.selection.proxies as proxy_module
from sift import Stabilized


def _view(block: pd.DataFrame, selected: list[int], names: list[str]) -> sift.SelectionView:
    path_rank = pd.array(
        [selected.index(i) + 1 if i in selected else pd.NA for i in range(len(names))],
        dtype="Int64",
    )
    table = pd.DataFrame(
        {
            "feature": names,
            "selected_index": pd.array(range(len(names)), dtype="Int64"),
            "path_rank": path_rank,
            "selected": [i in selected for i in range(len(names))],
        }
    )
    return sift.SelectionView(
        features=[names[i] for i in selected],
        indices=selected,
        raw_features=names,
        n_raw_features=len(names),
        raw_table=table,
        metadata={"table_complete": True},
        proxy_correlations=block,
    )


def test_r_min_boundary_matches_float32_storage_precision():
    block = pd.DataFrame(
        np.array([[1.0], [0.9]], dtype=np.float64),
        index=pd.Index([0, 1], name="selected_index"),
        columns=pd.Index([0], name="selected_index"),
    )
    view = _view(block, [0], ["a", "b"])
    assert float(view._proxy_correlations.loc[1, 0]) < 0.9
    assert len(view.proxies_at(0, 0.9)) == 1
    assert len(view.redundancy_report(0.9)) == 1
    assert len(view.proxy_clusters(0.9)) == 2


def test_proxy_threshold_preserves_edge_and_cluster_order():
    block = pd.DataFrame(
        {3: [np.nan, 1.0, 0.75, -0.75, 0.1, np.nan], 0: [0.0, -0.75, 0.1, 1.0, 0.2, 0.0]},
        index=[5, 3, 2, 0, 1, 4],
    )
    kwargs = dict(selected_indices=[3, 0], raw_features=None, r_min=0.75)
    report = proxy_module.redundancy_report_frame(block, include_selected=True, **kwargs)
    expected = pd.DataFrame(
        {
            "selected_feature": [3, 3, 3, 3, 0],
            "selected_index": [3, 3, 3, 3, 0],
            "feature": [0, 2, 4, 5, 3],
            "candidate_index": [0, 2, 4, 5, 3],
            "correlation": [-0.75, 0.75, np.nan, np.nan, -0.75],
        }
    )
    pd.testing.assert_frame_equal(report, expected, check_exact=True)
    clusters = proxy_module.proxy_cluster_frame(block, **kwargs)
    assert clusters["selected_index"].tolist() == [3, 0, 2, 4, 5]
    assert clusters["cluster_id"].tolist() == [0, 0, 0, 0, 0]
    assert proxy_module.redundancy_report_frame(block.fillna(0) * 0.5, **kwargs).empty


class _SelectAll(SelectorMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def _get_support_mask(self):
        return np.ones(self.n_features_in_, dtype=bool)


def test_selected_constants_only_restrict_requested_proxy_storage():
    rng = np.random.default_rng(21)
    X = np.column_stack([np.ones(40), rng.normal(size=(40, 2))])
    y = X[:, 1] + rng.normal(size=40)
    base = Stabilized(_SelectAll(), n_resamples=1, verbose=False)
    fitted = base.fit(X, y)
    assert fitted.get_support()[0]
    with pytest.raises(ValueError, match="store_proxies=True.*constant"):
        base.set_params(store_proxies=True).fit(X, y)


def _report_block():
    raw_features = ["dup", "dup", "anchor", "bridge", "other", "noise"]
    raw_table = pd.DataFrame(
        {
            "feature": raw_features,
            "selected_index": pd.array(range(6), dtype="Int64"),
            "path_rank": pd.array([1, pd.NA, 2, pd.NA, 3, pd.NA], dtype="Int64"),
            "selected": [True, False, True, False, True, False],
        }
    )
    correlations = pd.DataFrame(
        np.asarray(
            [
                [1.0, 0.1, 0.05],
                [0.96, 0.12, 0.04],
                [0.1, 1.0, 0.08],
                [0.91, 0.88, 0.05],
                [0.05, 0.08, 1.0],
                [0.2, 0.1, 0.15],
            ],
            dtype=np.float32,
        ),
        index=[0, 1, 2, 3, 4, 5],
        columns=[0, 2, 4],
    )
    view = sift.SelectionView(
        features=["dup", "anchor", "other"],
        indices=[0, 2, 4],
        raw_features=raw_features,
        n_raw_features=6,
        raw_table=raw_table,
        metadata={"table_complete": True},
        proxy_correlations=correlations,
    )
    return (view, correlations)


def test_duplicate_labels_use_raw_positions():
    view, _ = _report_block()
    report = view.redundancy_report(r_min=0.8)
    first = report.iloc[0]
    assert first["selected_feature"] == "dup"
    assert int(first["selected_index"]) == 0
    assert first["feature"] == "dup"
    assert int(first["candidate_index"]) == 1
    clusters = view.proxy_clusters(r_min=0.8)
    selected_dups = clusters.loc[clusters["selected_index"].isin([0, 1])]
    assert set(selected_dups["selected"]) == {True, False}


def test_missing_proxy_storage_raises_store_proxies_guidance():
    X, y = _proxy_xy()
    view = sift.select_cefsplus(
        X, y, k=1, verbose=False, return_result=True, store_proxies=False
    )
    view = sift.as_result(view, input_features=X.columns)
    with pytest.raises(NotImplementedError, match="store_proxies=True"):
        view.redundancy_report()
    with pytest.raises(NotImplementedError, match="store_proxies=True"):
        view.proxy_clusters()


def test_copy_pickle_json_omit_hidden_matrices():
    view, _ = _report_block()
    payload = view.to_dict()
    dumped = str(payload)
    assert "0.96" not in dumped
    assert "resample_selections" not in payload
    restored = pickle.loads(pickle.dumps(view))
    pd.testing.assert_frame_equal(
        restored.redundancy_report(r_min=0.8), view.redundancy_report(r_min=0.8)
    )
    pd.testing.assert_frame_equal(
        restored.proxy_clusters(r_min=0.8), view.proxy_clusters(r_min=0.8)
    )


@pytest.mark.parametrize("change", ["increasing", "reverse_all", "reverse_proxy"])
def test_rank_gaussian_invariance_under_monotone_transforms(change):
    rng = np.random.default_rng(4)
    signal = rng.normal(size=180)
    frame = pd.DataFrame(
        dict(
            signal=signal,
            proxy=signal + 0.01 * rng.normal(size=180),
            noise=rng.normal(size=180),
        )
    )
    y = signal + 0.05 * rng.normal(size=180)

    def view(X):
        cache = sift.build_cache(X, subsample=None, compute_Rxx=True)
        return sift.select_cached(cache, y, k=1, return_result=True, store_proxies=True)

    original = view(frame)
    changed = (
        2 * frame + 3
        if change == "increasing"
        else -frame
        if change == "reverse_all"
        else frame.assign(proxy=-frame.proxy)
    )
    after = view(changed)

    def edges(result):
        return (
            result.redundancy_report(r_min=0)
            .set_index(["selected_index", "candidate_index"])
            .correlation.sort_index()
        )

    expected = edges(original).copy()
    if change == "reverse_proxy":
        expected *= [-1 if (i == 1) != (j == 1) else 1 for i, j in expected.index]
    pd.testing.assert_series_equal(edges(after), expected, rtol=1e-05, atol=1e-05)
    columns = ["cluster_id", "selected_index", "selected"]
    pd.testing.assert_frame_equal(
        original.proxy_clusters(r_min=0.8)[columns], after.proxy_clusters(r_min=0.8)[columns]
    )


def test_stability_cluster_frequency_on_controlled_resamples():
    view, _ = _report_block()
    resamples = np.zeros((4, 6), dtype=bool)
    resamples[0, 0] = True
    resamples[1, 1] = True
    resamples[2, 2] = True
    resamples[3, 3] = True
    with_freq = sift.SelectionView(
        features=view.features,
        indices=view.indices,
        raw_features=view.raw_features,
        n_raw_features=6,
        raw_table=view.raw_table,
        metadata={"table_complete": True},
        proxy_correlations=view._proxy_correlations,
        resample_selections=resamples,
    )
    clusters = with_freq.proxy_clusters(r_min=0.8)
    freq = {
        int(cluster_id): float(group["cluster_frequency"].iloc[0])
        for cluster_id, group in clusters.groupby("cluster_id")
    }
    assert freq[0] == pytest.approx(1.0)
    assert freq[1] == pytest.approx(0.0)
    assert with_freq.metadata["cluster_frequencies_available"] is True
    assert with_freq.metadata["n_resamples_stored"] == 4
    payload = with_freq.to_dict()
    assert "resample_selections" not in payload
    assert payload["metadata"]["cluster_frequencies_available"] is True


def test_stability_selector_store_proxies_and_cluster_frequency(monkeypatch):
    rng = np.random.default_rng(7)
    n = 80
    signal = rng.normal(size=n)
    X = pd.DataFrame(
        {"a": signal, "b": signal + 0.001 * rng.normal(size=n), "noise": rng.normal(size=n)}
    )
    y = signal + 0.05 * rng.normal(size=n)
    state = {"i": 0}

    def fake_fit(self, X_scaled, y_arr, sample_weight, train_idx, seed):
        del y_arr, sample_weight, train_idx, seed
        p = X_scaled.shape[1]
        selected = np.zeros(p, dtype=np.int8)
        coef = np.zeros(p, dtype=np.float32)
        chosen = state["i"] % 2
        selected[chosen] = 1
        coef[chosen] = 1.0
        state["i"] += 1
        return (selected, coef)

    monkeypatch.setattr(sift.StabilitySelector, "_fit_single_stability_run", fake_fit)
    selector = sift.StabilitySelector(
        n_bootstrap=10,
        threshold=0.4,
        max_features=1,
        store_coefs=False,
        store_proxies=True,
        random_state=0,
        verbose=False,
        n_jobs=1,
    )
    selector.fit(X, y)
    assert selector.selected_feature_names_ == ["a"]
    assert selector.selection_frequencies_[0] == pytest.approx(0.5)
    assert selector.selection_frequencies_[1] == pytest.approx(0.5)
    view = selector.result_view_
    clusters = view.proxy_clusters(r_min=0.8)
    selected_cluster = clusters.loc[clusters["selected_index"] == 0, "cluster_id"].iloc[0]
    members = clusters.loc[clusters["cluster_id"] == selected_cluster]
    assert set(members["selected_index"]) >= {0, 1}
    assert float(members["cluster_frequency"].iloc[0]) == pytest.approx(1.0)
    assert not hasattr(selector, "coef_bootstrap_")


def test_stability_store_proxies_zero_selection_and_ndarray_names():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(40, 4))
    y = rng.normal(size=40)
    selector = sift.StabilitySelector(
        n_bootstrap=5,
        threshold=1.0,
        store_proxies=True,
        store_coefs=False,
        random_state=0,
        verbose=False,
        n_jobs=1,
    )
    selector.fit(X, y)
    view = selector.result_view_
    assert view.k == 0
    assert view.redundancy_report(r_min=0.8).empty
    assert view.proxy_clusters(r_min=0.8).empty
    assert view.metadata["proxy_correlations_stored"] is True
    assert view.metadata["cluster_frequencies_available"] is True


def test_stability_sample_weights_change_copula_block(monkeypatch):
    rng = np.random.default_rng(8)
    n = 60
    signal = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "signal": signal,
            "proxy": np.concatenate([signal[: n // 2], rng.normal(size=n - n // 2)]),
            "noise": rng.normal(size=n),
        }
    )
    y = signal + 0.05 * rng.normal(size=n)
    weights = np.ones(n)
    weights[: n // 2] = 25.0

    def finalize(self, sel_count, sum_abs_coef, n_runs, feature_names):
        del sel_count, sum_abs_coef, n_runs
        self.selection_frequencies_ = np.zeros(len(feature_names), dtype=np.float64)
        self.selection_frequencies_[0] = 1.0
        self.mean_abs_coef_ = np.ones(len(feature_names), dtype=np.float32)
        self.selected_features_ = np.array([0], dtype=np.int64)
        self.selected_feature_names_ = [feature_names[0]]
        self.n_features_selected_ = 1

    monkeypatch.setattr(sift.StabilitySelector, "_finalize_stability_selection", finalize)
    common = dict(
        n_bootstrap=4,
        threshold=0.2,
        store_proxies=True,
        store_coefs=False,
        random_state=1,
        verbose=False,
        n_jobs=1,
    )
    unweighted = sift.StabilitySelector(**common).fit(X, y)
    weighted = sift.StabilitySelector(**common).fit(X, y, sample_weight=weights)
    left = unweighted.result_view_.redundancy_report(r_min=0.0)
    right = weighted.result_view_.redundancy_report(r_min=0.0)
    merged = left.merge(right, on=["selected_index", "candidate_index"], suffixes=("_u", "_w"))
    assert not merged.empty
    assert not np.allclose(merged["correlation_u"], merged["correlation_w"])


def _oracle_cluster_members(block, selected, r_min):
    """Components of the thresholded candidate-by-selected graph, via scipy."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    selected_list = [int(i) for i in selected]
    nodes = sorted({int(pos) for pos in block.index} | set(selected_list))
    index_of = {node: i for i, node in enumerate(nodes)}
    rows, cols = ([], [])
    for selected_pos in selected_list:
        values = block[selected_pos].to_numpy(dtype=np.float64)
        for candidate_pos, correlation in zip(np.asarray(block.index, dtype=np.int64), values):
            candidate_pos = int(candidate_pos)
            if candidate_pos == selected_pos:
                continue
            if abs(float(correlation)) >= r_min:
                rows.append(index_of[selected_pos])
                cols.append(index_of[candidate_pos])
    data = np.ones(len(rows), dtype=np.int8)
    graph = coo_matrix((data, (rows, cols)), shape=(len(nodes), len(nodes)), dtype=np.int8)
    _n, labels = connected_components(graph, directed=False)
    members: dict[int, set[int]] = {}
    for node, label in zip(nodes, labels.tolist()):
        members.setdefault(int(label), set()).add(int(node))
    anchored = {int(labels[index_of[pos]]) for pos in selected_list}
    return {frozenset(members[label]) for label in anchored}


def test_proxy_clusters_match_independent_graph_oracle():
    rng = np.random.default_rng(11)
    selected = [0, 2, 5]
    names = [f"f{i}" for i in range(7)]
    for _ in range(200):
        seed = rng.normal(size=(7, 7))
        gram = seed.T @ seed
        scale = np.sqrt(np.diag(gram))
        corr = gram / np.outer(scale, scale)
        np.fill_diagonal(corr, 1.0)
        block = pd.DataFrame(
            np.asarray(corr[:, selected], dtype=np.float32), index=range(7), columns=selected
        )
        path_rank = pd.array(
            [selected.index(i) + 1 if i in selected else pd.NA for i in range(7)], dtype="Int64"
        )
        raw_table = pd.DataFrame(
            {
                "feature": names,
                "selected_index": pd.array(range(7), dtype="Int64"),
                "path_rank": path_rank,
                "selected": [i in selected for i in range(7)],
            }
        )
        view = sift.SelectionView(
            features=[names[i] for i in selected],
            indices=list(selected),
            raw_features=names,
            n_raw_features=7,
            raw_table=raw_table,
            metadata={"table_complete": True},
            proxy_correlations=block,
        )
        impl = {
            frozenset(group["selected_index"].tolist())
            for _, group in view.proxy_clusters(r_min=0.6).groupby("cluster_id")
        }
        assert impl == _oracle_cluster_members(block, selected, 0.6)


def test_set_threshold_hides_unusable_proxy_and_resample_payload(monkeypatch):
    rng = np.random.default_rng(12)
    n = 50
    signal = rng.normal(size=n)
    X = pd.DataFrame(
        {"a": signal, "b": signal + 0.02 * rng.normal(size=n), "noise": rng.normal(size=n)}
    )
    y = signal + 0.05 * rng.normal(size=n)
    state = {"i": 0}

    def fake_fit(self, X_scaled, y_arr, sample_weight, train_idx, seed):
        del y_arr, sample_weight, train_idx, seed
        p = X_scaled.shape[1]
        selected = np.zeros(p, dtype=np.int8)
        coef = np.zeros(p, dtype=np.float32)
        selected[0] = 1
        coef[0] = 1.0
        if state["i"] < 6:
            selected[1] = 1
            coef[1] = 1.0
        state["i"] += 1
        return (selected, coef)

    monkeypatch.setattr(sift.StabilitySelector, "_fit_single_stability_run", fake_fit)
    selector = sift.StabilitySelector(
        n_bootstrap=10,
        threshold=0.75,
        store_coefs=False,
        store_proxies=True,
        random_state=0,
        verbose=False,
        n_jobs=1,
    )
    selector.fit(X, y)
    assert list(selector.selected_features_) == [0]
    assert hasattr(selector, "_proxy_correlations")
    assert hasattr(selector, "_resample_selections_")
    expanded = selector.set_threshold(0.5).result_view_
    assert expanded.metadata["proxy_correlations_stored"] is False
    assert expanded.metadata["cluster_frequencies_available"] is False
    with pytest.raises(NotImplementedError, match="store_proxies=True"):
        expanded.proxy_clusters()
    restored = selector.set_threshold(0.75).result_view_
    assert restored.metadata["proxy_correlations_stored"] is True
    assert restored.metadata["cluster_frequencies_available"] is True
    assert not restored.proxy_clusters(r_min=0.8).empty


def test_zero_weight_extreme_rows_match_dropped_rows(monkeypatch):
    n = 20
    x = np.linspace(0.0, 1.0, n)
    noise = np.linspace(-0.2, 0.2, n)
    X_core = pd.DataFrame({"signal": x, "noise": noise})
    y_core = x.copy()
    extreme = pd.DataFrame(
        {"signal": np.full(5, 1000000000000000.0), "noise": np.full(5, 1000000000000000.0)}
    )
    X = pd.concat([X_core, extreme], ignore_index=True)
    y = np.concatenate([y_core, np.zeros(5)])
    weights = np.concatenate([np.ones(n), np.zeros(5)])

    def finalize(self, sel_count, sum_abs_coef, n_runs, feature_names):
        del sel_count, sum_abs_coef, n_runs
        self.selection_frequencies_ = np.array([1.0, 0.0])
        self.mean_abs_coef_ = np.array([1.0, 0.0], dtype=np.float32)
        self.selected_features_ = np.array([0], dtype=np.int64)
        self.selected_feature_names_ = [feature_names[0]]
        self.n_features_selected_ = 1

    monkeypatch.setattr(sift.StabilitySelector, "_finalize_stability_selection", finalize)
    common = dict(
        n_bootstrap=3,
        threshold=0.2,
        store_proxies=True,
        store_coefs=False,
        random_state=0,
        verbose=False,
        n_jobs=1,
    )
    with_zeros = sift.StabilitySelector(**common).fit(X, y, sample_weight=weights)
    dropped = sift.StabilitySelector(**common).fit(X_core, y_core)
    left = with_zeros.result_view_.redundancy_report(r_min=0.0)
    right = dropped.result_view_.redundancy_report(r_min=0.0)
    pd.testing.assert_frame_equal(
        left.reset_index(drop=True), right.reset_index(drop=True), rtol=1e-06, atol=1e-06
    )


def test_direct_weighted_block_matches_full_correlation_oracle():
    rng = np.random.default_rng(15)
    n, p = (40, 6)
    Z = rng.normal(size=(n, p))
    w = rng.random(n) + 0.1
    sqrt_w = np.sqrt(w)
    full = (Z * sqrt_w[:, None]).T @ (Z * sqrt_w[:, None]) / w.sum()
    np.clip(full, -0.999999, 0.999999, out=full)
    np.fill_diagonal(full, 1.0)
    selected = [0, 3, 5]
    block = proxy_module.weighted_correlation_columns(Z, w, selected)
    np.testing.assert_allclose(block, full[:, selected], atol=1e-15, rtol=0)
    stored = np.asarray(block, dtype=np.float32)
    expected = np.asarray(full[:, selected], dtype=np.float32)
    np.testing.assert_array_equal(stored, expected)


def _proxy_xy(seed: int = 0):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=120)
    X = pd.DataFrame(
        {
            "signal": signal,
            "proxy": signal + 0.01 * rng.normal(size=len(signal)),
            "noise": rng.normal(size=len(signal)),
        }
    )
    y = signal + 0.05 * rng.normal(size=len(signal))
    return (X, y)


def test_proxy_name_ambiguity_has_real_positional_escape_hatch():
    raw_features = ["dup", "dup", "selected", "noise"]
    raw_table = pd.DataFrame(
        {
            "feature": raw_features,
            "selected_index": pd.array(range(4), dtype="Int64"),
            "path_rank": pd.array([pd.NA, 1, 2, pd.NA], dtype="Int64"),
            "selected": [False, True, True, False],
            "relevance": [0.9, 1.0, 0.8, 0.1],
        }
    )
    correlations = pd.DataFrame(
        np.asarray([[0.95, 0.1], [1.0, 0.2], [0.2, 1.0], [0.9, 0.1]], dtype=np.float32),
        index=[0, 1, 2, 3],
        columns=[1, 2],
    )
    view = sift.SelectionView(
        features=["dup", "selected"],
        indices=[1, 2],
        raw_features=raw_features,
        n_raw_features=4,
        raw_table=raw_table,
        metadata={"table_complete": True},
        proxy_correlations=correlations,
    )
    with pytest.raises(ValueError, match="proxies_at\\(selected_index"):
        view.proxies("dup")
    positional = view.proxies_at(1, r_min=0.8)
    assert positional["selected_index"].tolist() == [0, 3]
    assert positional["feature"].tolist() == ["dup", "noise"]
    assert not set(positional["selected_index"]).intersection(view.indices)


def test_proxy_storage_cap_is_enforced_before_retention(monkeypatch):
    monkeypatch.setattr(proxy_module, "MAX_PROXY_CORRELATION_BYTES", 4)
    raw_table = pd.DataFrame(
        {
            "feature": ["a", "b"],
            "selected_index": pd.array([0, 1], dtype="Int64"),
            "path_rank": pd.array([1, pd.NA], dtype="Int64"),
            "selected": [True, False],
        }
    )
    with pytest.raises(ValueError, match="exceeding the.*MiB limit"):
        sift.SelectionView(
            features=["a"],
            indices=[0],
            raw_features=["a", "b"],
            n_raw_features=2,
            raw_table=raw_table,
            metadata={"table_complete": True},
            proxy_correlations=pd.DataFrame([[1.0], [0.5]], index=[0, 1], columns=[0]),
        )


def test_partial_table_plot_fails_instead_of_silently_plotting_subset():
    partial = sift.FilterSelectionResult(
        selected_features=["a"],
        selected_indices=[0],
        selector_metadata={"selector": "fixture", "k": 1, "n_features": 2},
    )
    view = sift.as_result(partial)
    with pytest.raises(NotImplementedError, match="plot data is incomplete"):
        view.plot(ax=object())

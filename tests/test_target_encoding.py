"""Fold-local target encoding, training priors and protection against leakage."""

from __future__ import annotations

import inspect
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import sift
from sift import BorutaSelector, select_cefsplus, select_jmi, select_jmim, select_mrmr
from sift._preprocess import BalancedBinaryWeights, TargetCVEncoder
from sift.selection.auto_k import AutoKConfig, select_k_auto


def _fold_marker_data(seed: int, n: int = 600):
    """Give every row its own category so its target can only leak through the prior."""
    rng = np.random.default_rng(seed)
    cities = np.array([f"city_{i}" for i in range(8)], dtype=object)
    city = rng.choice(cities, size=n)
    effects = dict(zip(cities.tolist(), rng.normal(size=8).tolist()))
    x1 = rng.normal(size=n)
    y = x1 + np.array([effects[value] for value in city]) + rng.normal(scale=0.3, size=n)
    X = pd.DataFrame(
        {
            "id": [f"id_{i}" for i in range(n)],
            "city": pd.Series(city, dtype=object),
            "x1": x1,
            "x_noise": rng.normal(size=n),
        }
    )
    return (X, y)


def _regression_categorical_data(seed: int = 1701):
    rng = np.random.default_rng(seed)
    n = 90
    category = np.resize(np.array(["low", "mid", "high"], dtype=object), n)
    y = np.select(
        [category == "low", category == "mid"], [-2.0, 0.5], default=3.0
    ) + rng.normal(scale=0.03, size=n)
    X = pd.DataFrame(
        {
            "category": pd.Series(category, dtype="string"),
            "noise": rng.normal(size=n),
            "weak": rng.normal(size=n),
        }
    )
    return (X, y)


def test_target_cv_selector_uses_oof_training_and_target_blind_inference():
    n = 50
    X = pd.DataFrame({"team": [f"team_{i % 5}" for i in range(n)]})
    y = np.linspace(-3.0, 4.0, n)
    selector = sift.MRMRSelector(
        k=1, task="regression", cat_encoding="target_cv", subsample=None, verbose=False
    )
    training = selector.fit_transform(X, y)
    inference = selector.transform(X)
    assert type(training) is pd.DataFrame
    assert training.index.equals(X.index)
    assert training.columns.tolist() == ["team"]
    # Out-of-fold training values come from fold-local maps; target-blind
    # inference reuses the full-fit centered map, so the two differ.
    assert not np.allclose(training.to_numpy(), inference.to_numpy())
    assert selector.categorical_encoding_metadata_ == {"kind": "fixed_k", "n_splits": 5}
    restored = pickle.loads(pickle.dumps(selector))
    probe = pd.DataFrame({"team": ["team_0", "unseen"]})
    np.testing.assert_allclose(
        restored.transform(probe).to_numpy(), selector.transform(probe).to_numpy()
    )
    # An unseen inference category emits the zero centered effect.
    assert float(selector.transform(probe).iloc[1, 0]) == 0.0


def test_target_cv_rejects_multiclass_until_block_expansion_exists():
    X = pd.DataFrame({"category": np.resize(["a", "b", "c"], 45)})
    y = np.resize([0, 1, 2], 45)
    with pytest.raises(ValueError, match="does not yet support multiclass.*block-aware"):
        sift.MRMRSelector(
            k=1, task="classification", cat_encoding="target_cv", subsample=None, verbose=False
        ).fit(X, y)


def test_target_cv_weighted_map_matches_integer_row_replication():
    X = pd.DataFrame({"category": ["a", "a", "b", "b", None, None]})
    y = np.array([0.0, 4.0, 3.0, 9.0, -2.0, 2.0])
    weight = np.array([1, 3, 2, 1, 4, 2])
    probe = pd.DataFrame({"category": ["a", "b", None, "unseen"]})
    weighted = TargetCVEncoder(["category"], target_type="continuous", smooth=2.5, cv=3).fit(
        X, y, sample_weight=weight
    )
    repeated = TargetCVEncoder(["category"], target_type="continuous", smooth=2.5, cv=3).fit(
        X.loc[X.index.repeat(weight)].reset_index(drop=True), np.repeat(y, weight)
    )
    np.testing.assert_allclose(
        weighted.transform(probe).to_numpy(),
        repeated.transform(probe).to_numpy(),
        rtol=1e-13,
        atol=1e-13,
    )


def _time_fold_fixture():
    """Two categories over three timestamp blocks."""
    X = pd.DataFrame({"category": ["a", "b", "a", "b", "a", "b"]})
    y = np.array([100.0, 200.0, 1.0, 3.0, 10.0, 14.0])
    time = np.repeat(np.arange(3), 2)
    return (X, y, time)


def test_target_cv_time_folds_use_strict_history_and_zero_weight_warmup():
    X, y, time = _time_fold_fixture()
    encoder = TargetCVEncoder(["category"], target_type="continuous", smooth=0.0, cv=3)
    training = encoder.fit_transform(X, y, time=time)
    # Block 0 has no history and stays at the neutral centered effect.
    np.testing.assert_allclose(training.iloc[:2, 0], 0.0)
    # Block 1 is encoded from block 0 alone: prior 150, so a -> -50, b -> +50.
    np.testing.assert_allclose(training.iloc[2:4, 0], [-50.0, 50.0])
    # Block 2 is encoded from blocks 0-1: prior 76, a mean 50.5, b mean 101.5.
    np.testing.assert_allclose(training.iloc[4:, 0], [-25.5, 25.5])
    np.testing.assert_array_equal(
        encoder.effective_sample_weight_, np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    )
    assert encoder.encoding_cv_ == {"kind": "time", "n_splits": 3}


def test_target_cv_time_exclude_policy_removes_warmup_from_selection_weight():
    X, y, time = _time_fold_fixture()
    encoder = TargetCVEncoder(
        ["category"], target_type="continuous", smooth=0.0, cv=3, warmup_policy="exclude"
    )
    encoder.fit_transform(X, y, time=time)
    np.testing.assert_array_equal(
        encoder.effective_sample_weight_, np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    )


def test_target_cv_auto_smoothing_weighted_map_matches_integer_row_replication():
    """The weighted ``"auto"`` prior is the integer formula with weighted mass."""
    X = pd.DataFrame({"category": ["a", "a", "b", "b", None, None]})
    y = np.array([0.0, 4.0, 3.0, 9.0, -2.0, 2.0])
    weight = np.array([1, 3, 2, 1, 4, 2])
    probe = pd.DataFrame({"category": ["a", "b", None, "unseen"]})
    weighted = TargetCVEncoder(["category"], target_type="continuous", smooth="auto", cv=3).fit(
        X, y, sample_weight=weight
    )
    repeated = TargetCVEncoder(["category"], target_type="continuous", smooth="auto", cv=3).fit(
        X.loc[X.index.repeat(weight)].reset_index(drop=True), np.repeat(y, weight)
    )
    np.testing.assert_allclose(
        weighted.transform(probe).to_numpy(),
        repeated.transform(probe).to_numpy(),
        rtol=1e-13,
        atol=1e-13,
    )


def test_target_cv_auto_smoothing_binary_route_accepts_balanced_class_weight():
    """``class_weight="balanced"`` feeds weights in, which used to reject "auto"."""
    X, y_reg = _regression_categorical_data(1709)
    y = (y_reg > np.median(y_reg)).astype(np.int64)
    result = sift.select_cefsplus_binary(
        X,
        y,
        1,
        cat_encoding="target_cv",
        class_weight="balanced",
        subsample=None,
        verbose=False,
        return_result=True,
    )
    assert result.selected_features == ["category"]
    assert result.selector_metadata["encoding_cv"] == {"kind": "fixed_k", "n_splits": 5}
    selector = sift.CEFSPlusBinarySelector(
        k=1,
        cat_features=["category"],
        cat_encoding="target_cv",
        class_weight="balanced",
        subsample=None,
        verbose=False,
    )
    selector.fit(X, y)
    assert list(selector.get_feature_names_out()) == ["category"]


def test_balanced_target_cv_uses_only_past_class_counts():
    time = np.repeat(np.arange(1, 6), 20)
    X = pd.DataFrame({"category": np.tile(np.repeat(["a", "b"], 10), 5)})
    y = np.tile([1] + [0] * 9 + [1] * 7 + [0] * 3, 5)
    config = dict(k_method="evaluate", strategy="time_holdout", min_k=1, max_k=1)
    options = dict(k="auto", cat_encoding="target_cv", class_weight="balanced")
    selector = sift.CEFSPlusBinarySelector(
        **options, auto_k_config=AutoKConfig(**config, auto_k_mode="nested")
    )
    y[time == 5] = 0
    before = selector.fit_transform(X, y, time=time)
    y[time == 5] = 1
    after = selector.fit_transform(X, y, time=time)
    np.testing.assert_allclose(before, after, rtol=0, atol=1e-12)

    # Timestamp 1 has eight positives and twelve negatives. Balance those
    # rows alone for the map applied at timestamp 2.
    history = TargetCVEncoder(["category"]).fit(
        X.iloc[:20], y[:20], sample_weight=np.where(y[:20], 10 / 8, 10 / 12)
    )
    np.testing.assert_allclose(after.iloc[20:40], history.transform(X.iloc[20:40]))

    # The functional path scores the same training matrix with the original
    # full-data class weights, excluding the first timestamp.
    result = sift.select_cefsplus_binary(
        X, y, time=time, **options, auto_k_config=AutoKConfig(**config), return_result=True
    )
    reference = sift.select_cefsplus_binary(
        after, y, k=1, sample_weight=selector.categorical_encoder_.effective_sample_weight_,
        return_result=True,
    )
    np.testing.assert_allclose(result.ranking_["score"], reference.ranking_["score"])


@pytest.mark.parametrize("smooth", ["auto", 5.0])
def test_balanced_target_cv_zero_weight_rows_match_dropping_them(smooth):
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"category": rng.choice(["a", "b", "c"], size=60)})
    y = (rng.random(60) < 0.4).astype(float)
    weight = np.where(np.arange(60) % 2, rng.uniform(0.5, 2.0, size=60), 0.0)
    active = weight > 0.0
    probe = pd.DataFrame({"category": ["a", "b", "c", "unseen"]})
    padded, dropped = (
        TargetCVEncoder(["category"], target_type="binary", smooth=smooth) for _ in range(2)
    )
    training = padded.fit_transform(
        X, y, sample_weight=weight, balance=BalancedBinaryWeights(weight)
    )
    expected = dropped.fit_transform(
        X[active],
        y[active],
        sample_weight=weight[active],
        balance=BalancedBinaryWeights(weight[active]),
    )
    pd.testing.assert_frame_equal(training[active], expected, check_exact=True)
    pd.testing.assert_frame_equal(
        padded.transform(probe), dropped.transform(probe), check_exact=True
    )


def test_target_cv_auto_smoothing_still_rejects_a_massless_fit():
    """The one genuinely undefined case: no positive weight mass."""
    X, y = _regression_categorical_data(1710)
    for smooth in ("auto", 2.0):
        with pytest.raises(ValueError, match="at least one positive value"):
            TargetCVEncoder(
                ["category"], target_type="continuous", smooth=smooth
            ).fit_transform(X, y, sample_weight=np.zeros(len(X)))


def _offset_probe_data(seed: int = 1713, n: int = 300, levels: int = 6):
    """Category effects plus a numeric covariate, both of ordinary magnitude."""
    rng = np.random.default_rng(seed)
    effects = rng.normal(size=levels)
    codes = rng.integers(0, levels, size=n)
    numeric = rng.normal(size=n)
    y = effects[codes] + 0.3 * numeric + rng.normal(scale=0.5, size=n)
    X = pd.DataFrame(
        {"cat": pd.Series([f"c{code}" for code in codes], dtype=object), "numeric": numeric}
    )
    return (X, y)


def _offset_context_kwargs(spec: dict, n: int) -> dict:
    """Materialize a fold/weight context for ``n`` rows."""
    kwargs: dict = {}
    if spec.get("sample_weight") == "int":
        kwargs["sample_weight"] = np.resize(np.array([1, 2, 3, 1, 4]), n)
    elif spec.get("sample_weight") == "float":
        kwargs["sample_weight"] = np.linspace(0.25, 3.0, n)
    if spec.get("groups"):
        kwargs["groups"] = np.repeat(np.arange(n // 20), 20)
    if spec.get("time"):
        kwargs["time"] = np.repeat(np.arange(n // 30), 30)
    return kwargs


def test_target_cv_auto_smoothing_is_invariant_to_an_additive_target_offset():
    """``smooth="auto"`` encodes ``y + c`` exactly as it encodes ``y``."""
    context = {"sample_weight": "float"}
    X, y = _offset_probe_data()
    kwargs = _offset_context_kwargs(context, len(X))
    probe = pd.DataFrame(
        {
            "cat": pd.Series([f"c{i}" for i in range(6)] + ["unseen"], dtype=object),
            "numeric": np.zeros(7),
        }
    )

    def encode(target):
        encoder = TargetCVEncoder(["cat"], target_type="continuous", smooth="auto")
        oof = encoder.fit_transform(X, target, **kwargs)["cat"].to_numpy()
        return (oof, encoder.transform(probe)["cat"].to_numpy())

    shifted = y + 100000000.0
    baseline_oof, baseline_inference = encode(y)
    shifted_oof, shifted_inference = encode(shifted)
    requantized_oof, requantized_inference = encode(shifted - 100000000.0)
    np.testing.assert_allclose(shifted_oof, requantized_oof, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(shifted_inference, requantized_inference, rtol=0.0, atol=1e-12)
    resolution = max(1e-09, float(np.spacing(100000000.0)))
    np.testing.assert_allclose(shifted_oof, baseline_oof, rtol=0.0, atol=resolution)
    np.testing.assert_allclose(shifted_inference, baseline_inference, rtol=0.0, atol=resolution)


def test_target_cv_rejects_sample_weights_with_overflowing_total_mass():
    """Finite individual weights must not silently overflow their aggregate."""
    X, y = _offset_probe_data(1720, n=120)
    sample_weight = np.full(len(X), np.finfo(np.float64).max)
    message = "finite total sample_weight"
    encoder = TargetCVEncoder(["cat"], target_type="continuous", smooth="auto", cv=5)
    with pytest.raises(ValueError, match=message):
        encoder.fit_transform(X.loc[:, ["cat"]], y, sample_weight=sample_weight)
    with pytest.raises(ValueError, match=message):
        sift.select_mrmr(
            X,
            y,
            1,
            task="regression",
            estimator="classic",
            mrmr_backend="serial",
            cat_encoding="target_cv",
            sample_weight=sample_weight,
            subsample=None,
            verbose=False,
        )


def test_unique_id_column_has_one_constant_oof_value_and_zero_variance():
    X, y = _fold_marker_data(0)
    encoder = TargetCVEncoder(["id"], target_type="continuous", cv=5)
    training = encoder.fit_transform(X.loc[:, ["id"]], y)
    column = training["id"].to_numpy()
    assert np.unique(column).size == 1
    assert float(column.var()) == 0.0
    np.testing.assert_allclose(column, 0.0)
    # Cross-fitting is still real: the full-fit inference map is not constant.
    assert float(encoder.transform(X.loc[:, ["id"]])["id"].to_numpy().var()) > 0.0


def _near_unique_id_data(seed: int, *, shared_target: bool, rows_per_id: int = 2):
    """300 identifiers x ``rows_per_id`` rows, so every level recurs in-fold."""
    rng = np.random.default_rng(seed)
    n_ids = 300
    ids = np.repeat(np.arange(n_ids), rows_per_id)
    n = ids.size
    if shared_target:
        y = np.repeat(rng.normal(size=n_ids), rows_per_id) + rng.normal(scale=0.05, size=n)
    else:
        y = rng.normal(size=n)
    X = pd.DataFrame(
        {"id": [f"id_{value}" for value in ids], "real": 0.5 * y + rng.normal(size=n)}
    )
    return (X, y)


def test_near_unique_ids_with_a_shared_target_stay_selectable_by_design():
    """The documented boundary of the centering guarantee."""
    X, y = _near_unique_id_data(11, shared_target=True)
    encoded = (
        TargetCVEncoder(["id"], target_type="continuous", smooth="auto")
        .fit_transform(X.loc[:, ["id"]], y)["id"]
        .to_numpy()
    )
    assert float(np.var(encoded)) > 0.0
    assert abs(float(np.corrcoef(encoded, y)[0, 1])) > 0.5
    selected = sift.select_mrmr(
        X,
        y,
        1,
        task="regression",
        estimator="classic",
        mrmr_backend="serial",
        cat_encoding="target_cv",
        subsample=None,
        verbose=False,
    )
    assert selected == ["id"]


def test_group_proxy_gains_no_relevance_from_complement_fold_priors():
    groups = np.repeat(np.arange(20), 30)
    rng = np.random.default_rng(1710)
    y = groups.astype(float) + rng.normal(scale=0.5, size=groups.size)
    X = pd.DataFrame({"group_proxy": [f"g_{value}" for value in groups]})
    encoder = TargetCVEncoder(["group_proxy"], target_type="continuous", smooth=1.0, cv=5)
    column = encoder.fit_transform(X, y, groups=groups)["group_proxy"].to_numpy()
    # Under raw fold priors this column reached |corr| ~ 0.38 with y purely
    # from the complement folds' means.
    assert float(column.var()) == 0.0
    np.testing.assert_allclose(column, 0.0)


def test_mutating_held_out_group_targets_leaves_centered_effects_unchanged():
    groups = np.repeat(np.arange(6), 4)
    X = pd.DataFrame({"category": np.tile(["shared", "other"], 12)})
    y = np.arange(len(X), dtype=float)
    mutated = y.copy()
    mutated[groups == 3] += 1000000.0
    baseline = TargetCVEncoder(
        ["category"], target_type="continuous", smooth=1.0, cv=3
    ).fit_transform(X, y, groups=groups)
    changed = TargetCVEncoder(
        ["category"], target_type="continuous", smooth=1.0, cv=3
    ).fit_transform(X, mutated, groups=groups)
    held_out = groups == 3
    np.testing.assert_allclose(
        baseline.loc[held_out, "category"].to_numpy(),
        changed.loc[held_out, "category"].to_numpy(),
    )


def test_mutating_future_targets_leaves_earlier_centered_effects_unchanged():
    X, y, time = _time_fold_fixture()
    mutated = y.copy()
    mutated[4:] += 1000000.0
    baseline = TargetCVEncoder(
        ["category"], target_type="continuous", smooth=0.0, cv=3
    ).fit_transform(X, y, time=time)
    changed = TargetCVEncoder(
        ["category"], target_type="continuous", smooth=0.0, cv=3
    ).fit_transform(X, mutated, time=time)
    # Blocks 0 and 1 are encoded from strictly earlier history only.
    np.testing.assert_allclose(baseline.iloc[:4, 0].to_numpy(), changed.iloc[:4, 0].to_numpy())


def test_inference_categories_are_deterministic_after_pickle_round_trip():
    X = pd.DataFrame({"category": ["a", "a", "b", "b", None, np.nan, "c", "c", "a", "b"]})
    y = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 1.0, 3.0, 5.0, 7.0])
    encoder = TargetCVEncoder(["category"], target_type="continuous", cv=2)
    encoder.fit_transform(X, y)
    probe = pd.DataFrame({"category": ["a", None, np.nan, pd.NA, "unseen"]})
    before = encoder.transform(probe).to_numpy()
    restored = pickle.loads(pickle.dumps(encoder))
    after = restored.transform(probe).to_numpy()
    np.testing.assert_array_equal(before, after)
    assert before[4, 0] == 0.0
    assert before[1, 0] == before[2, 0] == before[3, 0]
    assert before[0, 0] != before[1, 0]
    np.testing.assert_array_equal(before, encoder.transform(probe).to_numpy())


def _binary_time_block_fixture():
    """Six timestamp blocks with the two earliest zero-weighted."""
    rng = np.random.default_rng(1712)
    n = 120
    time = np.repeat(np.arange(6), 20)
    category = np.resize(np.array(["p", "q", "r"], dtype=object), n)
    y = np.resize(np.array([0, 1, 1, 0], dtype=np.int64), n)
    X = pd.DataFrame(
        {"category": pd.Series(category, dtype=object), "noise": rng.normal(size=n)}
    )
    sample_weight = np.ones(n)
    sample_weight[time < 2] = 0.0
    return (X, y, time, sample_weight)


def test_binary_time_route_reports_the_encoders_active_fold_count():
    """The encoder and public result report the same four active folds."""
    X, y, time, sample_weight = _binary_time_block_fixture()
    encoder = TargetCVEncoder(["category"], target_type="binary", smooth=2.0, cv=5)
    encoder.fit_transform(X, y.astype(float), sample_weight=sample_weight, time=time)
    result = sift.select_cefsplus_binary(
        X,
        y,
        k="auto",
        auto_k_config=AutoKConfig(
            k_method="evaluate",
            strategy="time_holdout",
            min_k=1,
            max_k=2,
            n_splits=2,
            selection_rule="best",
        ),
        time=time,
        sample_weight=sample_weight,
        cat_encoding="target_cv",
        target_cv_smoothing=2.0,
        subsample=None,
        verbose=False,
        return_result=True,
    )
    # Two of the six timestamp blocks carry zero weight, so only four blocks
    # are active. Reconstructing the count from all rows reported five.
    assert encoder.encoding_cv_ == {"kind": "time", "n_splits": 4}
    assert result.selector_metadata["encoding_cv"] == {"kind": "time", "n_splits": 4}


def _knockoff_categorical_data(seed: int = 1717, n: int = 240):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "team": pd.Series(
                np.resize(np.array(["a", "b", "c", "d"], dtype=object), n), dtype=object
            ),
            "signal": signal,
            "noise": rng.normal(size=n),
        }
    )
    y = signal + 0.4 * rng.normal(size=n)
    return (X, y)


def test_knockoff_selector_rejects_target_cv():
    """C4: target-derived preprocessing has no Model-X claim."""
    X, y = _knockoff_categorical_data()
    with pytest.raises(ValueError, match="does not support cat_encoding='target_cv'"):
        sift.KnockoffSelector(q=0.2, cat_encoding="target_cv", verbose=False).fit(X, y)
    assert "cat_encoding" not in inspect.signature(sift.select_fdr).parameters


def test_knockoff_legacy_supervised_encoding_warns_and_drops_the_fdr_claim():
    """C4: 0.8 compatibility retained only with a warning and no FDR claim."""
    X, y = _knockoff_categorical_data()
    y_binary = (y > 0).astype(np.int64)
    selector = sift.KnockoffSelector(q=0.2, cat_encoding="loo_logit", verbose=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        selector.fit(X, y_binary)
    assert all((issubclass(item.category, UserWarning) for item in caught))
    messages = [str(item.message) for item in caught]
    assert any(("no FDR claim applies" in message for message in messages))
    assert any(("m*q < 1" in message for message in messages))
    assert all(
        ("no FDR claim applies" in message or "m*q < 1" in message for message in messages)
    )
    metadata = selector.result_.selector_metadata
    assert metadata["fdr_control"] == "none"
    assert metadata["per_draw_fdr_control"] == "none"
    assert metadata["aggregation_preserves_per_draw_fdr"] is False
    assert metadata["cat_encoding"] == "loo_logit"
    assert "Model-X exchangeability" in metadata["validity_note"]


def _high_cardinality_data(n=80):
    rng = np.random.default_rng(20260420)
    signal = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "id": [f"id_{i}" for i in range(n)],
            "signal": signal,
            "noise_a": rng.normal(size=n),
            "noise_b": rng.normal(size=n),
        }
    )
    y = signal + 0.1 * rng.normal(size=n)
    return (X, y)


def test_function_selectors_reject_supervised_cat_encoding_by_default():
    kwargs = {"task": "regression", "estimator": "classic"}
    X, y = _high_cardinality_data()
    with pytest.raises(ValueError, match="allow_full_data_target_encoding=True"):
        select_mrmr(
            X,
            y,
            k=2,
            cat_features=["id"],
            cat_encoding="target",
            subsample=None,
            verbose=False,
            **kwargs,
        )


def test_category_encoder_backed_target_encoding_rejects_sample_weight():
    X, y = _high_cardinality_data()
    with pytest.raises(ValueError, match="sample_weight.*loo_logit"):
        select_cefsplus(
            X,
            y,
            k=2,
            cat_features=["id"],
            cat_encoding="target",
            allow_full_data_target_encoding=True,
            sample_weight=np.ones(len(y)),
            subsample=None,
            verbose=False,
        )


def _fold_marker_frame(seed: int, n: int = 600):
    """Unique-ID fixture reproducing the pre-0.9 target_cv fold-marker leak."""
    rng = np.random.default_rng(seed)
    cities = np.array([f"city_{i}" for i in range(8)], dtype=object)
    city = rng.choice(cities, size=n)
    effects = dict(zip(cities.tolist(), rng.normal(size=8).tolist()))
    x1 = rng.normal(size=n)
    y = x1 + np.array([effects[value] for value in city]) + rng.normal(scale=0.3, size=n)
    X = pd.DataFrame(
        {
            "id": [f"id_{i}" for i in range(n)],
            "city": pd.Series(city, dtype=object),
            "x1": x1,
            "x_noise": rng.normal(size=n),
        }
    )
    return (X, y)


def test_target_cv_is_leakage_safe_for_unique_identifier_columns():
    """A validation label cannot change its own fold’s training prior."""
    for seed in range(8):
        X, y = _fold_marker_frame(seed)
        for selector, kwargs in (
            (select_mrmr, {"task": "regression", "estimator": "classic"}),
            (select_jmi, {"task": "regression", "estimator": "r2"}),
            (select_jmim, {"task": "regression", "estimator": "r2"}),
        ):
            selected = selector(
                X, y, 3, cat_encoding="target_cv", subsample=None, verbose=False, **kwargs
            )
            assert "id" not in selected, f"{selector.__name__} seed={seed}"
    X, y = _fold_marker_frame(0)
    selector = BorutaSelector(
        n_estimators=20, max_iter=2, cat_encoding="target_cv", verbose=False
    ).fit(X, y)
    assert "id" not in selector.selected_features_


@pytest.mark.categorical
def test_select_k_auto_target_encoding_not_leaky():
    pytest.importorskip("category_encoders")
    rng = np.random.default_rng(0)
    n = 200
    X = pd.DataFrame({"id": [f"id_{i}" for i in range(n)]})
    y = rng.normal(size=n)
    feature_path = ["id"]
    cfg = AutoKConfig(strategy="time_holdout", metric="rmse", val_frac=0.25, min_k=1, max_k=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, _, diag = select_k_auto(
            X=X,
            y=y,
            feature_path=feature_path,
            config=cfg,
            time=np.arange(n),
            task="regression",
            cat_features=["id"],
            cat_encoding="target",
        )
    assert float(diag["score"].iloc[0]) > 0.5

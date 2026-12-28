"""Replaying seeded fits and serializing selection provenance."""

from __future__ import annotations

import decimal
import fractions
import hashlib
import json
import os
import pickle
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import sift
from sift import (
    AutoKConfig,
    CEFSPlusSelector,
    FilterSelectionResult,
    MRMRSelector,
    StabilitySelector,
    as_result,
    build_cache,
    compare,
    evaluate_feature_path,
    permutation_importance,
    select_boruta,
    select_cached,
    select_cefsplus,
    select_fdr,
)
from sift import catboost as cb
from sift.selection.reproducibility import _data_hash, _seed_block, row_context_digest
from sift.selection.view import _columns_hash, _label_token


def _regression_data(n: int = 240):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    y = X["f0"] + 0.5 * X["f1"] + rng.normal(scale=0.5, size=n)
    return (X, y)


def test_row_context_digest_matches_uncached_tokens_across_string_cache_limit():
    class Tagged(str):
        pass

    values = np.array(
        ["", "東京", "東京", Tagged("東京"), b"1", "1", 1, None, np.nan]
        + [str(i) for i in range(5000)]
        + ["4999", "東京", ""],
        dtype=object,
    )
    expected = hashlib.sha256(b"time:" + np.asarray(values.shape, dtype=np.int64).tobytes())
    expected.update(b"object")
    expected.update(json.dumps(
        [_label_token(item) for item in values],
        ensure_ascii=False, separators=(",", ":"), sort_keys=True,
    ).encode("utf-8"))
    assert row_context_digest(values, label="time", n_rows=len(values)) == expected.hexdigest()

    values[-1] = object()
    assert row_context_digest(values, label="time", n_rows=len(values)) == {
        "status": "opaque", "reason": "no_deterministic_token",
    }


def test_compare_accepts_a_period_time_axis_and_digests_it():
    X, y = _regression_data()
    periods = pd.period_range("2000-01", periods=len(y), freq="M")
    factories = {"mrmr": lambda: MRMRSelector(k=2, task="regression")}
    first = compare(factories, X, y, time=pd.PeriodIndex(periods))
    second = compare(factories, X, y, time=pd.PeriodIndex(periods))
    shifted = compare(factories, X, y, time=pd.PeriodIndex(periods + 1))
    digest = first.diagnostics["split"]["time_sha256"]
    assert isinstance(digest, str) and len(digest) == 64
    assert second.diagnostics["split"]["time_sha256"] == digest
    assert shifted.diagnostics["split"]["time_sha256"] != digest


def test_path_row_metadata_without_a_token_is_recorded_as_opaque():
    X, y = _regression_data()
    result = evaluate_feature_path(
        X, y, ["f0", "f1"], [1, 2], time=pd.interval_range(0, len(y))
    )
    splitter_record = result.reproducibility_()["configuration"]["configured"]["splitter"]
    assert splitter_record["time_sha256"] == {
        "status": "opaque",
        "reason": "no_deterministic_token",
    }
    assert splitter_record["event_end_sha256"] is None


def _result():
    return FilterSelectionResult(
        selected_features=["a"],
        selected_indices=[0],
        selector_metadata={"selector": "test", "k": 1, "n_features": 2, "n_rows_original": 3},
    )


def test_opaque_configured_seed_is_not_claimed_reproducible():
    seeds = _seed_block(
        {
            "configured_options": {
                "random_state": {"status": "opaque", "type": "numpy.random.Generator"}
            }
        }
    )
    assert seeds["available"] is False
    assert seeds["random_state"]["status"] == "opaque"


def test_context_hashes_are_opt_in_and_validate_rows():
    result = _result()
    X = np.zeros((3, 2))
    x_only = result.reproducibility_(X=X, hash_data=True)["input"]
    assert x_only["context_hashes_complete"] is False
    assert x_only["context_selection_time_verified"] is False
    unhashed = result.reproducibility_(
        X=X,
        y=np.arange(3),
        sample_weight=np.ones(3),
        groups=np.array(["a", "b", "a"]),
        time=np.arange(3),
        hash_data=False,
    )["input"]
    assert unhashed["y_hash"] is None
    assert unhashed["y_hash_source"] == "caller_unhashed"
    assert unhashed["context_hashes_complete"] is False
    hashed = result.reproducibility_(
        X=X,
        y=np.arange(3),
        sample_weight=np.ones(3),
        groups=np.array(["a", "b", "a"]),
        time=np.arange(3),
        hash_data=True,
    )["input"]
    assert hashed["y_hash"]
    assert hashed["sample_weight_hash"]
    assert hashed["groups_hash"]
    assert hashed["time_hash"]
    assert hashed["context_hashes_complete"] is True
    with pytest.raises(ValueError, match="rows"):
        result.reproducibility_(X=X, y=np.arange(2), hash_data=False)


def test_stability_none_seed_can_be_replayed_without_changing_configured_none():
    rng = np.random.default_rng(170)
    X = rng.normal(size=(80, 6))
    y = X[:, 0] + 0.5 * rng.normal(size=80)
    base = StabilitySelector(
        n_bootstrap=5, n_jobs=1, random_state=None, verbose=False, store_coefs=True
    )
    fitted = base.fit(X, y)
    assert fitted.get_params()["random_state"] is None
    realized = fitted._actual_random_state_
    assert isinstance(realized, int)
    replay = clone(base).set_params(random_state=realized).fit(X, y)
    np.testing.assert_array_equal(fitted.selection_frequencies_, replay.selection_frequencies_)
    np.testing.assert_array_equal(fitted.coef_bootstrap_, replay.coef_bootstrap_)
    assert fitted.alpha_ == replay.alpha_
    view = as_result(fitted)
    assert view.metadata["random_state"] is None
    assert view.metadata["realized_random_state"] == realized
    assert view.metadata["configured_options"]["random_state"] is None
    assert view.metadata["n_rows_original"] == len(X)
    # Changing constructor options after fit does not rewrite its recorded seed.
    fitted.set_params(random_state=123)
    assert as_result(fitted).metadata["random_state"] is None
    assert as_result(fitted).metadata["realized_random_state"] == realized


def _stub_native_catboost(monkeypatch, *, scores=None, paths=None, prefilter=None):
    monkeypatch.setattr(cb, "CatBoostRegressor", object)

    def fake_evaluate(**kwargs):
        del kwargs
        return (
            scores if scores is not None else {1: [0.2, 0.3]},
            paths if paths is not None else {1: [["a", "b"], ["a", "c"]]},
            prefilter if prefilter is not None else ["a", "b"],
        )

    def fake_importance(**kwargs):
        names = kwargs["selected_features"]
        return pd.Series({name: float(i + 1) for i, name in enumerate(names)})

    monkeypatch.setattr(cb, "_run_catboost_split_evaluation", fake_evaluate)
    monkeypatch.setattr(cb, "_compute_final_catboost_importances", fake_importance)


def _stubbed_catboost_manifest(monkeypatch, **overrides):
    _stub_native_catboost(monkeypatch)
    X = pd.DataFrame(np.arange(40, dtype=float).reshape(10, 4), columns=list("abcd"))
    y = pd.Series(np.arange(10, dtype=float))
    kwargs = dict(
        k=1,
        algorithm="prediction",
        prefilter_k=None,
        n_splits=2,
        n_estimators=10,
        random_state=5,
        verbose=False,
        train_early_stopping_rounds=3,
        n_jobs=1,
    )
    kwargs.update(overrides)
    result = cb.catboost_select(X, y, **kwargs)
    return result.reproducibility_(input_features=list(X.columns))["configuration"]


def test_catboost_select_manifest_reports_an_unseeded_run_honestly(monkeypatch):
    from sift.selection.reproducibility import _context_hash

    configuration = _stubbed_catboost_manifest(monkeypatch, random_state=None)
    assert configuration["captured_at"] == "selection"
    assert configuration["configured"]["random_state"] is None
    assert configuration["seeds"]["random_state"] is None
    assert configuration["seeds"]["available"] is False
    time = np.arange(10)[::-1]
    timed = _stubbed_catboost_manifest(monkeypatch, time=time)
    assert timed["configured"]["time_sha256"] == _context_hash(time, label="time", n_rows=10)


SIFT_ROOT = str(Path(sift.__file__).resolve().parents[1])


def _subprocess_json(script: str, *, hash_seed: str) -> dict:
    """Run ``script`` in a fresh interpreter and parse its single JSON line."""
    env = dict(os.environ)
    env.update(
        {
            "PYTHONHASHSEED": hash_seed,
            "PYTHONPATH": SIFT_ROOT,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


_TOKEN_SCRIPT = """
    import decimal, fractions, json, uuid
    import numpy as np
    import pandas as pd
    from sift.selection.reproducibility import _data_hash
    from sift.selection.view import _columns_hash

    labels = [
        decimal.Decimal("1.50"),
        uuid.UUID(int=7),
        complex(1.5, -2.25),
        fractions.Fraction(3, 4),
        np.complex128(1.5 - 2.25j),
        frozenset({"q", "r", "s", "t", "u", "v"}),
    ]
    cells = np.empty((2, 2), dtype=object)
    cells[:] = [[decimal.Decimal("0.10"), uuid.UUID(int=1)],
                [complex(0.0, 1.0), fractions.Fraction(-1, 3)]]
    frame = pd.DataFrame(cells, columns=["c0", "c1"])
    print(json.dumps({
        "columns": _columns_hash(labels),
        "data": _data_hash(frame),
        "per_label": [_columns_hash([value]) for value in labels],
    }))
"""


def _expected_columns_hash(tokens: list[dict]) -> str:
    """Recompute the documented digest without calling ``_label_token``."""
    encoded = json.dumps(
        tokens, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def test_typed_tokens_are_identical_under_different_hash_seeds():
    labels = [
        decimal.Decimal("1.50"),
        uuid.UUID(int=7),
        complex(1.5, -2.25),
        fractions.Fraction(3, 4),
        np.complex128(1.5 - 2.25j),
        frozenset({"q", "r", "s", "t", "u", "v"}),
    ]
    cells = np.empty((2, 2), dtype=object)
    cells[:] = [
        [decimal.Decimal("0.10"), uuid.UUID(int=1)],
        [complex(0.0, 1.0), fractions.Fraction(-1, 3)],
    ]
    frame = pd.DataFrame(cells, columns=["c0", "c1"])
    local = {
        "columns": _columns_hash(labels),
        "data": _data_hash(frame),
        "per_label": [_columns_hash([value]) for value in labels],
    }
    runs = [_subprocess_json(_TOKEN_SCRIPT, hash_seed=seed) for seed in ("0", "987654321")]
    for run in runs:
        assert run == local
    # Independent oracle: the documented token layout, spelled out by hand.
    assert local["per_label"][0] == _expected_columns_hash(
        [{"type": "decimal.Decimal", "value": "1.50"}]
    )
    assert local["per_label"][1] == _expected_columns_hash(
        [{"type": "uuid.UUID", "value": "00000000-0000-0000-0000-000000000007"}]
    )
    assert local["per_label"][2] == _expected_columns_hash(
        [{"type": "builtins.complex", "value": {"real": "1.5", "imag": "-2.25"}}]
    )
    assert local["per_label"][3] == _expected_columns_hash(
        [{"type": "fractions.Fraction", "value": "3/4"}]
    )
    # NumPy complex scalars normalize to their Python counterpart.
    assert local["per_label"][4] == local["per_label"][2]
    # Distinct values stay distinct, and a set is order-independent.
    assert len(set(local["per_label"][:4])) == 4
    assert _columns_hash([frozenset({"b", "a"})]) == _columns_hash([frozenset({"a", "b"})])


def _importance_frame(n=80, p=4, seed=11):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    y = 3.0 * X["x0"] - 2.0 * X["x1"] + 0.2 * rng.normal(size=n)
    return (X, y.to_numpy())


def test_unseeded_permutation_importance_records_a_replayable_seed():
    X, y = _importance_frame()
    model = Ridge().fit(X, y)
    realized = []
    importances = []
    for _ in range(2):
        result = permutation_importance(
            model, X, y, n_repeats=3, n_jobs=1, random_state=None, return_result=True
        )
        seeds = result.reproducibility_()["configuration"]["seeds"]
        assert seeds["available"] is True
        assert seeds["random_state"] is None
        realized.append(seeds["realized_random_state"])
        importances.append(result.importances_)
    assert all((isinstance(seed, int) for seed in realized))
    assert realized[0] != realized[1]
    assert not np.array_equal(importances[0], importances[1])
    replay = permutation_importance(
        model, X, y, n_repeats=3, n_jobs=1, random_state=realized[0], return_result=True
    )
    np.testing.assert_array_equal(replay.importances_, importances[0])
    replay_seeds = replay.reproducibility_()["configuration"]["seeds"]
    assert replay_seeds["random_state"] == realized[0]
    assert replay_seeds["realized_random_state"] == realized[0]


def test_unseeded_boruta_records_the_entropy_it_drew():
    X, y = _importance_frame(n=70, p=5, seed=2)
    first = select_boruta(
        X,
        y,
        task="regression",
        n_estimators=10,
        max_iter=4,
        random_state=None,
        verbose=False,
        return_result=True,
    )
    second = select_boruta(
        X,
        y,
        task="regression",
        n_estimators=10,
        max_iter=4,
        random_state=None,
        verbose=False,
        return_result=True,
    )
    seeds = [result.reproducibility_()["configuration"]["seeds"] for result in (first, second)]
    assert all((isinstance(block["realized_random_state"], int) for block in seeds))
    assert seeds[0]["realized_random_state"] != seeds[1]["realized_random_state"]
    assert all((block["available"] is True for block in seeds))
    replay = select_boruta(
        X,
        y,
        task="regression",
        n_estimators=10,
        max_iter=4,
        random_state=seeds[0]["realized_random_state"],
        verbose=False,
        return_result=True,
    )
    np.testing.assert_array_equal(replay.status, first.status)
    np.testing.assert_allclose(replay.mean_importance, first.mean_importance, equal_nan=True)


@pytest.fixture(scope="module")
def _distinguishing_frame():
    rng = np.random.default_rng(21)
    n, p = (90, 45)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    return X


def _selected_and_manifest(X, y, **kwargs):
    hash_kwargs = {key: kwargs.pop(key) for key in ("sample_weight",) if key in kwargs}
    result = select_cefsplus(X, y, verbose=False, return_result=True, **hash_kwargs, **kwargs)
    payload = result.reproducibility_(
        X=X, y=y, hash_data=True, input_features=list(X.columns), **hash_kwargs
    )
    return (list(result.selected_features), json.dumps(payload, sort_keys=True))


def test_manifests_distinguish_runs_that_differ_in_exactly_one_input(_distinguishing_frame):
    X = _distinguishing_frame
    rng = np.random.default_rng(5)
    noise = 0.1 * rng.normal(size=len(X))
    y_a = 3.0 * X["x0"].to_numpy() + noise
    y_b = 3.0 * X["x1"].to_numpy() + noise
    sel_a, man_a = _selected_and_manifest(X, y_a, k=1)
    sel_b, man_b = _selected_and_manifest(X, y_b, k=1)
    assert sel_a == ["x0"] and sel_b == ["x1"]
    assert man_a != man_b
    y_c = 3.0 * X["x0"].to_numpy() + 1.5 * X["x1"].to_numpy() + noise
    exclude_a = ["x0"] + [f"x{i}" for i in range(5, 44)]
    exclude_b = ["x1"] + [f"x{i}" for i in range(5, 44)]
    assert len(exclude_a) == len(exclude_b) == 40
    sel_c, man_c = _selected_and_manifest(X, y_c, k=1, exclude=exclude_a)
    sel_d, man_d = _selected_and_manifest(X, y_c, k=1, exclude=exclude_b)
    assert sel_c == ["x1"] and sel_d == ["x0"]
    assert man_c != man_d
    half = len(X) // 2
    y_e = (
        np.where(np.arange(len(X)) < half, 3.0 * X["x0"].to_numpy(), 3.0 * X["x1"].to_numpy())
        + noise
    )
    w_first = np.concatenate([np.ones(half), np.zeros(len(X) - half)])
    w_second = np.concatenate([np.zeros(half), np.ones(len(X) - half)])
    sel_e, man_e = _selected_and_manifest(X, y_e, k=1, sample_weight=w_first)
    sel_f, man_f = _selected_and_manifest(X, y_e, k=1, sample_weight=w_second)
    assert sel_e == ["x0"] and sel_f == ["x1"]
    assert man_e != man_f
    y_single = 3.0 * X["x0"].to_numpy() + noise
    y_double = np.column_stack([y_single, 3.0 * X["x1"].to_numpy() + noise])
    sel_g, man_g = _selected_and_manifest(X, y_single, k=2)
    sel_h, man_h = _selected_and_manifest(X, y_double, k=2)
    assert sel_g != sel_h
    assert man_g != man_h
    assert json.loads(man_h)["configuration"]["effective"]["n_targets"] == 2


_DETERMINISM_SCRIPT = """
    import json
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import Ridge
    from sift import (
        CEFSPlusSelector,
        KnockoffSelector,
        MRMRSelector,
        PurgedTimeSeriesSplit,
        StabilitySelector,
        Stabilized,
        catboost as cb,
        compare,
        evaluate_feature_path,
        select_cefsplus,
    )

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 5)), columns=[f"x{i}" for i in range(5)])
    y = 2.0 * X["x0"].to_numpy() + 0.1 * rng.normal(size=60)
    # Row metadata as pandas Periods, so every time / event_end digest below
    # goes through the per-value token branch rather than raw array bytes.
    months = pd.period_range("2000-01", periods=60, freq="M")
    context = dict(X=X, y=y, time=months, hash_data=True)
    knockoff = KnockoffSelector(q=0.5, n_draws=2, random_state=7).fit(X, y)
    stability = StabilitySelector(n_bootstrap=4, random_state=7).fit(X, y)

    # catboost is optional: stub its native fits so the adapter's manifest
    # (seed, options, time digest) is still built.
    cb.CatBoostRegressor = object
    cb._run_catboost_split_evaluation = lambda **kwargs: (
        {1: [0.2, 0.3]}, {1: [["x0"], ["x0"]]}, ["x0", "x1"]
    )
    cb._compute_final_catboost_importances = lambda **kwargs: pd.Series(
        {name: 1.0 for name in kwargs["selected_features"]}
    )

    manifests = {
        "select_cefsplus": select_cefsplus(
            X, y, k=2, random_state=7, verbose=False, return_result=True
        ).reproducibility_(**context),
        # Filter wrapper classes keep no result object; KnockoffSelector's
        # result_ and StabilitySelector's result_view_ are the wrapper routes.
        "KnockoffSelector": knockoff.result_.reproducibility_(**context),
        "StabilitySelector": stability.result_view_.reproducibility_(**context),
        "Stabilized": Stabilized(MRMRSelector(k=2), n_resamples=4, random_state=7)
        .fit(X, y)
        .result_view_.reproducibility_(**context),
        "compare": compare(
            {
                "mrmr": lambda: MRMRSelector(k=2, random_state=7),
                "cefsplus": lambda: CEFSPlusSelector(k=2, random_state=7),
            },
            X,
            y,
            estimator=Ridge(),
            cv=PurgedTimeSeriesSplit(n_splits=3),
            time=months,
            event_end=months + 2,
            random_state=7,
        ).reproducibility_(**context),
        "evaluate_feature_path": evaluate_feature_path(
            X, y, ["x0", "x1", "x2"], [1, 2, 3], random_state=7
        ).reproducibility_(**context),
        "evaluate_feature_path_purged": evaluate_feature_path(
            X,
            y,
            ["x0", "x1", "x2"],
            [1, 2, 3],
            splitter=PurgedTimeSeriesSplit(n_splits=3),
            time=months,
            event_end=months + 2,
        ).reproducibility_(**context),
        "catboost_select": cb.catboost_select(
            X,
            y,
            k=1,
            algorithm="prediction",
            prefilter_k=None,
            n_splits=2,
            n_estimators=10,
            random_state=7,
            verbose=False,
            train_early_stopping_rounds=3,
            n_jobs=1,
            time=months,
        ).reproducibility_(**context),
    }
    # A manifest describes a run, not its output: the seeded draws must
    # repeat exactly as well.
    draws = {
        "KnockoffSelector": np.round(
            knockoff.result_.W["W"].to_numpy(dtype=float), 9
        ).tolist(),
        "StabilitySelector": np.round(
            stability.mean_abs_coef_.astype(float), 9
        ).tolist(),
    }
    print(
        json.dumps(
            {"manifests": manifests, "draws": draws}, sort_keys=True, allow_nan=False
        )
    )
"""


def _is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64


def test_identical_runs_give_byte_identical_manifests_across_processes():
    left = _subprocess_json(_DETERMINISM_SCRIPT, hash_seed="0")
    right = _subprocess_json(_DETERMINISM_SCRIPT, hash_seed="424242")
    manifests = left["manifests"]
    assert sorted(manifests) == [
        "KnockoffSelector",
        "StabilitySelector",
        "Stabilized",
        "catboost_select",
        "compare",
        "evaluate_feature_path",
        "evaluate_feature_path_purged",
        "select_cefsplus",
    ]
    for name in manifests:
        assert json.dumps(manifests[name], sort_keys=True) == json.dumps(
            right["manifests"][name], sort_keys=True
        ), name
        assert manifests[name]["input"]["data_hash"], name
        assert manifests[name]["input"]["y_hash"], name
        # The object-dtype time went through the opt-in data hash.
        assert _is_sha256(manifests[name]["input"]["time_hash"]), name
    assert left["draws"] == right["draws"]
    for name in (
        "select_cefsplus",
        "KnockoffSelector",
        "StabilitySelector",
        "Stabilized",
        "evaluate_feature_path",
        "catboost_select",
    ):
        assert manifests[name]["configuration"]["seeds"]["random_state"] == 7, name
    compared = manifests["compare"]
    assert compared["configuration"]["seeds"]["compare_random_state"] == 7
    assert len(compared["folds"]) == 3
    # The run-time row digests this test exists to pin are all present.
    split = compared["configuration"]["configured"]["split"]
    path_splitter = manifests["evaluate_feature_path_purged"]["configuration"]["configured"][
        "splitter"
    ]
    row_digests = [
        split["time_sha256"],
        split["event_end_sha256"],
        path_splitter["time_sha256"],
        path_splitter["event_end_sha256"],
        manifests["catboost_select"]["configuration"]["configured"]["time_sha256"],
    ]
    assert all((_is_sha256(digest) for digest in row_digests)), row_digests


def _regression_frame(n=90, p=4, seed=4):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    y = 2.2 * X["x0"] + 1.1 * X["x1"] + 0.1 * rng.normal(size=n)
    return (X, y)


def _assert_export_environment(payload):
    env = payload["environment"]
    assert env["captured_at"] == "export"
    assert env["sift"] == sift.__version__
    assert isinstance(env["numpy"], str) and env["numpy"]
    assert isinstance(env["pandas"], str) and env["pandas"]
    assert isinstance(env["scikit-learn"], str) and env["scikit-learn"]
    assert env["scipy"] is None or isinstance(env["scipy"], str)
    assert env["numba"] is None or isinstance(env["numba"], str)
    assert isinstance(env["blas"], list)
    assert env["git_commit_source"] == "sift_package"
    commit = env["git_commit"]
    assert commit is None or (
        isinstance(commit, str)
        and len(commit) == 40
        and all((char in "0123456789abcdef" for char in commit))
    )


def test_selection_manifest_is_json_safe_and_does_not_retain_x():
    X, y = _regression_frame()
    result = select_cefsplus(X, y, k=2, verbose=False, return_result=True)
    view = as_result(result, input_features=list(X.columns))
    payload = view.reproducibility_()
    json.dumps(payload, allow_nan=False)
    assert payload["schema_version"] == "1"
    assert payload["kind"] == "selection"
    assert payload is not view.to_dict()
    assert payload["input"]["data_hash"] is None
    assert payload["input"]["data_hash_source"] is None
    assert payload["folds"] == []
    _assert_export_environment(payload)
    assert view.reproducibility_(X=X, hash_data=False)["input"]["data_hash"] is None
    assert not hasattr(view, "_X")
    assert "_X" not in view.__slots__
    pickled = pickle.loads(pickle.dumps(result))
    assert pickled.selected_features == result.selected_features


def test_data_hash_is_opt_in_and_requires_x():
    X, y = _regression_frame()
    result = select_cefsplus(X, y, k=1, verbose=False, return_result=True)
    with pytest.raises(ValueError, match="hash_data=True requires X"):
        result.reproducibility_(hash_data=True)
    hashed = result.reproducibility_(X=X, hash_data=True, input_features=list(X.columns))
    assert hashed["input"]["data_hash"]
    assert hashed["input"]["data_hash_source"] == "caller"
    other = X.copy()
    other.iloc[0, 0] += 1.0
    other_hash = result.reproducibility_(
        X=other, hash_data=True, input_features=list(X.columns)
    )["input"]["data_hash"]
    assert other_hash != hashed["input"]["data_hash"]


def test_legacy_result_keeps_unknown_provenance():
    result = FilterSelectionResult(
        selected_features=["f0", "f3"],
        selected_indices=[0, 3],
        selector_metadata={"selector": "mrmr", "k": 2, "n_features": 5},
    )
    view = as_result(result)
    payload = view.reproducibility_()
    assert view.metadata["input_kind"] == "unknown"
    assert payload["input"]["n_rows"] is None
    assert payload["input"]["n_rows_source"] == "unknown"
    assert payload["input"]["cache"]["available"] is False
    assert payload["input"]["cache"]["n_rows_original"] is None
    assert payload["input"]["cache"]["feature_names_are_synthetic"] is None
    assert payload["input"]["data_hash"] is None
    assert payload["configuration"]["seeds"]["available"] is False
    assert payload["configuration"]["seeds"]["random_state"] is None
    assert payload["environment"]["captured_at"] == "export"
    named = as_result(result, input_features=["f0", "f1", "f2", "f3", "f4"])
    named_payload = named.reproducibility_()
    assert named.metadata["input_kind"] == "unknown"
    assert named_payload["input"]["columns_hash"] == _columns_hash(
        ["f0", "f1", "f2", "f3", "f4"]
    )
    assert named_payload["input"]["columns_hash_source"] == "result"


def test_cache_provenance_is_retained_when_present():
    X, y = _regression_frame(n=80, p=5, seed=3)
    cache = build_cache(X)
    result = select_cached(cache, y, k=2, method="cefsplus", return_result=True)
    payload = result.reproducibility_()
    cache_block = payload["input"]["cache"]
    assert cache_block["available"] is True
    assert cache_block["n_rows_original"] == 80
    assert cache_block["feature_names_are_synthetic"] is False
    assert payload["input"]["n_rows"] == 80
    assert payload["input"]["n_rows_source"] == "cache"
    assert payload["configuration"]["effective"].get("cache_backed") is True


def test_compare_manifest_records_actual_selector_estimator_and_split():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(90, 4)), columns=list("abcd"))
    y = 5 * X.c + 0.7 * X.a + 0.01 * rng.normal(size=len(X))
    cv = KFold(n_splits=3, shuffle=True, random_state=19)
    left = compare(
        {"s": lambda: CEFSPlusSelector(k=1, random_state=17, verbose=False)},
        X,
        y,
        estimator=Ridge(alpha=0.1),
        cv=cv,
        random_state=999,
    )
    right = compare(
        {"s": lambda: CEFSPlusSelector(k=3, random_state=29, verbose=False)},
        X,
        y,
        estimator=Ridge(alpha=50),
        cv=cv,
        random_state=999,
    )
    a = left.reproducibility_()
    b = right.reproducibility_()
    json.dumps(a, allow_nan=False)
    assert a["configuration"]["effective"]["selectors"]["s"]["params"]["k"] == 1
    assert a["configuration"]["effective"]["selectors"]["s"]["params"]["random_state"] == 17
    assert b["configuration"]["effective"]["selectors"]["s"]["params"]["k"] == 3
    assert b["configuration"]["effective"]["selectors"]["s"]["params"]["random_state"] == 29
    assert a["configuration"]["effective"]["estimator"]["params"]["alpha"] == 0.1
    assert b["configuration"]["effective"]["estimator"]["params"]["alpha"] == 50
    split = a["configuration"]["effective"]["split"]
    assert split["source"] == "caller"
    assert split["params"]["n_splits"] == 3
    assert split["params"]["shuffle"] is True
    assert split["params"]["random_state"] == 19
    seeds = a["configuration"]["seeds"]
    assert seeds["compare_random_state"] == 999
    assert seeds["split_random_state"] == 19
    assert seeds["compare_random_state_used_for_split"] is False
    assert a["configuration"]["effective"] != b["configuration"]["effective"]


def test_caller_x_must_match_known_rows_and_typed_columns():
    X, y = _regression_frame(n=90, p=4, seed=2)
    result = select_cefsplus(X, y, k=1, verbose=False, return_result=True)
    with pytest.raises(ValueError, match="2D"):
        result.reproducibility_(X=X["x0"], hash_data=True, input_features=list(X.columns))
    with pytest.raises(ValueError, match="rows"):
        result.reproducibility_(X=X.iloc[:7], hash_data=True, input_features=list(X.columns))
    with pytest.raises(ValueError, match="column identity"):
        result.reproducibility_(
            X=X.rename(columns={"x0": "z0"}), hash_data=True, input_features=list(X.columns)
        )
    with pytest.raises(ValueError, match="column identity"):
        result.reproducibility_(
            X=X[list(reversed(X.columns))], hash_data=True, input_features=list(X.columns)
        )
    perturbed = X.copy()
    perturbed.iloc[0, 0] += 1.0
    hashed = result.reproducibility_(
        X=perturbed, hash_data=True, input_features=list(X.columns)
    )
    assert hashed["input"]["data_hash_source"] == "caller"


def test_knockoff_original_and_used_rows_are_distinct():
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(400, 6)), columns=[f"g{i}" for i in range(6)])
    y = 2.5 * X["g0"] + 0.4 * rng.normal(size=len(X))
    result = select_fdr(X, y, q=0.3, random_state=7, subsample=200, verbose=False)
    payload = result.reproducibility_()
    assert payload["input"]["n_rows"] == 400
    assert payload["input"]["n_rows_source"] == "result"
    assert payload["input"]["n_rows_used"] == 200
    assert payload["input"]["n_rows_used_source"] == "result"
    accepted = result.reproducibility_(X=X, hash_data=True)
    assert accepted["input"]["n_rows"] == 400
    assert accepted["input"]["n_rows_used"] == 200
    with pytest.raises(ValueError, match="rows"):
        result.reproducibility_(X=X.iloc[:7], hash_data=True)


def _probe_frame():
    rng = np.random.default_rng(37)
    X = pd.DataFrame(rng.normal(size=(90, 4)), columns=list("abcd"))
    y = 3 * X.a + X.c + 0.1 * rng.normal(size=len(X))
    return (X, y)


def test_autok_custom_penalty_and_separate_rng_are_retained():
    X, y = _probe_frame()
    left = select_cefsplus(
        X,
        y,
        k="auto",
        random_state=17,
        auto_k_config=AutoKConfig(
            k_method="penalized_objective",
            objective_penalty="custom",
            objective_penalty_weight=0.001,
            min_k=1,
        ),
        verbose=False,
        return_result=True,
    )
    right = select_cefsplus(
        X,
        y,
        k="auto",
        random_state=17,
        auto_k_config=AutoKConfig(
            k_method="penalized_objective",
            objective_penalty="custom",
            objective_penalty_weight=100,
            min_k=1,
        ),
        verbose=False,
        return_result=True,
    )
    a = left.reproducibility_(input_features=list(X.columns))
    b = right.reproducibility_(input_features=list(X.columns))
    a_cfg = a["configuration"]["configured"]["auto_k_config"]["params"]
    b_cfg = b["configuration"]["configured"]["auto_k_config"]["params"]
    assert a_cfg["objective_penalty"] == "custom"
    assert a_cfg["objective_penalty_weight"] == 0.001
    assert b_cfg["objective_penalty_weight"] == 100
    assert a["configuration"] != b["configuration"]
    assert a["configuration"]["seeds"]["random_state"] == 17
    assert a_cfg["random_state"] == 42
    assert a["configuration"]["seeds"]["auto_k_random_state"] == 42

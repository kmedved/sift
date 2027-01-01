"""``select_bayes``: what it finds, what it leaves out, and what it refuses."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.optimize import minimize_scalar

from sift import as_result, select_bayes
from sift.estimators.spike_slab import _judge, _tilts, _worth

N = 600


@pytest.fixture(scope="module")
def table():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(N, 12)), columns=[f"c{i}" for i in range(12)])
    return X, 1.5 * X["c0"] + X["c1"] ** 2 + 1.5 * X["c2"] * X["c3"] + rng.normal(size=N)


def lingering(rng, n, stays):
    noise = rng.normal(size=n)
    for i in range(1, n):
        noise[i] += stays * noise[i - 1]
    return noise


def test_finds_a_line_a_curve_and_a_pair(table):
    X, y = table
    result = select_bayes(X, y, return_result=True)
    assert {"c0", "c1", "c2", "c3"} <= {*result.selected_features} and len(result.selected_features) <= 5
    assert select_bayes(X, y) == result.selected_features
    assert select_bayes(X.to_numpy(), y.to_numpy()) == [f"x{name[1:]}" for name in result.selected_features]

    ranking = result.ranking_
    assert sorted(ranking["selected_index"]) == [*range(12)] and [*ranking["rank"]] == [*range(1, 13)]
    assert ranking["relevance"].between(0, 1).all() and {*ranking["feature"][:4]} == {"c0", "c1", "c2", "c3"}
    assert (ranking["relevance"] > 0.5).equals(ranking["selected"])
    alone = ranking.set_index("feature")["alone"]
    assert min(alone["c0"], alone["c1"]) > 0.8 and (ranking["alone"] <= ranking["relevance"] + 1e-9).all()
    first = result.diagnostics_["effects"].iloc[0]
    assert (first["kind"], {first["feature_1"], first["feature_2"]}) == ("pair", {"c2", "c3"})

    view = as_result(result, input_features=X.columns)
    assert view.features == result.selected_features and view.metadata["table_complete"]
    assert view.to_dict()["metadata"]["selector"] == "bayes"


def test_input_stays_as_it_is():
    day = 1_700_000_000.0 + np.arange(60)
    inputs = np.c_[day, day % 7], day % 5, np.arange(60) % 6, np.arange(60), np.ones(60)
    before = [a.copy() for a in inputs]
    frame = pd.DataFrame(inputs[0])
    select_bayes(frame, inputs[1])
    for a in inputs:
        a.setflags(write=False)
    X, y, groups, time, weights = inputs
    select_bayes(X, y, groups=groups, time=time, sample_weight=weights)
    assert all((a == b).all() for a, b in zip([*inputs, frame.to_numpy()], [*before, before[0]], strict=True))


def test_effects_that_exclude_each_other_add_up():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    X = pd.DataFrame({"a": a, "b": a + 0.3 * rng.normal(size=500), "c": a + 0.3 * rng.normal(size=500)})
    X["d"] = rng.normal(size=500)
    result = select_bayes(X, X["a"] - (X["b"] + X["c"]) / 2 + rng.normal(size=500), return_result=True)
    assert {*result.selected_features} == {"a", "b", "c"}
    effects = result.diagnostics_["effects"].query("kind == 'difference'")  # a model has one of them per column
    total = effects.loc[(effects["feature_1"] == "a") | (effects["feature_2"] == "a"), "chance"].sum()
    assert result.ranking_.set_index("feature").loc["a", "relevance"] >= total > 0.8


def test_yes_no_target_takes_any_two_labels(table):
    X, y = table
    won = select_bayes(X, np.where(y > y.median(), "won", "lost"))
    assert {"c0", "c1", "c2", "c3"} <= {*won}
    assert won == select_bayes(X, y > y.median()) == select_bayes(X, np.where(y > y.median(), 7, 3))


@pytest.mark.parametrize("share", [0.02, 0.067, None])
def test_rare_labels_bring_no_noise_in(share):
    # few rare labels in few rows of a column, or in a product of two columns, look like far more than they are
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1000, 400)) if share is None else (rng.random((1000, 400)) < share) * 1.0
    for seed in range(3):
        assert select_bayes(X, rng.permutation(1000) < 15, random_state=seed) == []


@pytest.mark.parametrize("one", [True, False])
def test_rare_labels_show_lines_and_pairs_but_not_their_look_alikes(one):
    rng = np.random.default_rng(5)
    X = np.repeat(rng.normal(size=(3000, 20)), 5, axis=1) + 0.5 * rng.normal(size=(3000, 100))
    logit = 1.2 * X[:, 0] + 1.2 * X[:, 10] * X[:, 20] - 4.5
    y = rng.random(3000) < 1 / (1 + np.exp(-logit))
    assert 60 < y.sum() < 240
    found = select_bayes(X, y if one else ~y, sample_weight=np.full(3000, 2.0))
    assert {"x0", "x10", "x20"} <= {*found} and len(found) <= 4


def test_sparse_columns_that_raise_the_chance_of_a_rare_label():
    rng = np.random.default_rng(2)
    X = (rng.random((4000, 100)) < 0.03) * 1.0
    y = rng.random(4000) < 0.01 + 0.3 * X[:, 0] + 0.3 * X[:, 1]
    assert {*select_bayes(X, y)} == {"x0", "x1"}


@pytest.mark.parametrize("kind", ["sparse", "product", "normal"])
def test_scores_of_labels_are_worth_their_likelihood(kind):
    rng = np.random.default_rng(1)
    n, chance = 1000, rng.uniform(0.005, 0.05, 1000).astype(np.float32)
    a = {"sparse": (np.arange(n) < 4) * 1.0, "product": rng.normal(size=n) * rng.normal(size=n)}.get(
        kind, rng.normal(size=n)
    )
    w = np.full(n, 1 / n, np.float32)
    a = ((a - a.mean()) / a.std()).astype(np.float32)
    table = _tilts(a[:, None], np.ones(n, np.float32), w, chance, float(n))[0]
    spread = np.sqrt((chance * (1 - chance) * a * a).sum())
    for score in (-2.0, 1.0, 2.5, 4.0, 5.5):
        gain = minimize_scalar(
            lambda b: np.log1p(chance * np.expm1(b * a)).sum() - b * ((chance * a).sum() + score * spread),
            bounds=(-9, 9), method="bounded", options={"xatol": 1e-9},
        )
        if abs(gain.x) < 8.9:  # else no labels have such a score
            assert _worth(table, score) * score**2 / 2 == pytest.approx(-gain.fun, rel=0.06)
    assert _worth(table, 4.0) < {"sparse": 0.45, "product": 0.9, "normal": 1.1}[kind]


def test_weights(table):
    X, y = table
    weights = np.r_[np.zeros(200), np.linspace(0.5, 2, N - 200)]
    chosen = select_bayes(X, y.mask(weights == 0, 1e6), sample_weight=weights)
    assert {"c0", "c1", "c2", "c3"} <= {*chosen}
    assert chosen == select_bayes(X[200:], y[200:], sample_weight=8 * weights[200:])


def test_weights_can_tell_how_precise_rows_are():
    rng, weights = np.random.default_rng(4), np.where(np.arange(1500) % 5 == 0, 25.0, 1.0)
    X, noise = pd.DataFrame(rng.normal(size=(1500, 10))).add_prefix("c"), rng.normal(size=1500)
    precise = 0.06 * X["c0"] - 0.06 * X["c1"] + noise / np.sqrt(weights)
    assert {*select_bayes(X, precise, sample_weight=weights)} == {"c0", "c1"}
    assert select_bayes(X, 0.06 * X["c0"] + noise, sample_weight=weights) == []  # here they tell nothing


def test_missing_constant_and_far_from_zero_columns(table):
    X, y = table
    holes = X.mask(np.random.default_rng(1).random(X.shape) < 0.05).assign(one=1.0, none=np.nan)
    assert {"c0", "c1", "c2", "c3"} <= {*select_bayes(holes, y)} <= {*X}
    seconds = X.assign(c1=1.7e9 + 50 * X["c1"])  # single precision has steps of 128 there
    assert "c1" in select_bayes(seconds, y)


def test_columns_of_entities_are_judged_by_the_number_of_entities():
    rng = np.random.default_rng(2)
    player = np.repeat(np.arange(30), 20)
    traits = pd.DataFrame(rng.normal(size=(30, 15))[player], columns=[f"trait{i}" for i in range(15)])
    X = traits.assign(form=rng.normal(size=N), player=player, day=np.tile(np.arange(20), 30))
    y = X["form"] + 2 * rng.normal(size=30)[player] + rng.normal(size=N)
    assert select_bayes(X, y, groups="player", time="day") == ["form"]
    assert len(select_bayes(X.drop(columns=["player", "day"]), y)) > 3  # what goes wrong without them


@pytest.mark.parametrize("rows", [2, 10])
@pytest.mark.parametrize("label", ["groups", "time"])
def test_one_outcome_per_entity_counts_once(rows, label):
    rng, entity = np.random.default_rng(0), np.repeat(np.arange(200), rows)
    traits = rng.normal(size=(200, 10))
    X = pd.DataFrame(traits[entity]).add_prefix("trait").assign(row=rng.normal(size=len(entity)))
    y = (traits[:, 0] + rng.normal(size=200))[entity]
    assert select_bayes(X, y, **{label: entity}) == ["trait0"]


def test_few_entities_with_one_outcome_each():
    X, entity = np.random.default_rng(0).normal(size=(64, 4)), np.repeat(np.arange(8), 8)
    for y in (entity, entity % 2, entity // 3 + np.tile(np.arange(8), 8)):  # the last: entity plus day, no noise
        assert select_bayes(X, y, groups=entity, time=np.tile(np.arange(8), 8)) == []


def test_level_of_the_target_and_length_of_entities_do_not_matter():
    rng = np.random.default_rng(0)
    size = rng.integers(3, 120, 60)
    player, game = np.repeat(np.arange(60), size), np.concatenate([np.arange(k) for k in size])
    X = pd.DataFrame(rng.normal(size=(len(game), 6))).add_prefix("c")
    X["games"], X["rare"] = game.astype(float), (rng.random(len(game)) < 0.02) * 1.0
    y = 0.4 * X["c0"] + 0.7 * rng.normal(size=60)[player] + rng.normal(size=len(game))
    for level in (0, 20):
        assert select_bayes(X, y + level, groups=player, time=game) == ["c0"]


def test_short_entities_with_uneven_weights_do_not_look_like_lingering_noise():
    rng = np.random.default_rng(0)
    size = rng.integers(2, 9, 300)
    player, weights = np.repeat(np.arange(300), size), np.exp(rng.normal(0, 1.3, size.sum()))
    weights /= weights.sum()
    spread = 1 / weights / len(weights)
    y = 0.5 * rng.normal(size=300)[player] + rng.normal(size=len(weights)) * np.sqrt(spread)
    follows = np.r_[False, player[1:] == player[:-1]]
    assert _judge(y, [player], follows, weights, spread).linger == 0


@pytest.mark.parametrize("stays", [0, 0.6, 0.9])
def test_lingering_noise_does_not_bring_columns_of_entities_or_dates_in(stays):
    """The first row of an entity keeps more of a shared shock than the later ones once lingering noise is out."""
    rng = np.random.default_rng(0)
    size, start = rng.integers(3, 12, 140), rng.integers(0, 40, 140)
    firm = np.repeat(np.arange(140), size)
    year = np.concatenate([np.arange(a, a + k) for a, k in zip(start, size)])
    noise = np.concatenate([lingering(rng, k + 50, stays)[50:] for k in size])
    X = pd.DataFrame(rng.normal(size=(140, 12))[firm]).add_prefix("trait")
    X = X.join(pd.DataFrame(rng.normal(size=(50, 4))[year]).add_prefix("yearly")).assign(own=rng.normal(size=len(firm)))
    y = X["own"] + 3 * rng.normal(size=140)[firm] + rng.normal(size=50)[year] + noise
    assert select_bayes(X, y, groups=firm, time=year) == ["own"]
    y = y + 3 * X["trait0"]
    assert set(select_bayes(X, y, groups=firm, time=year)) == {"own", "trait0"}


def test_one_series_without_groups():
    """Noise that lingers from row to row makes slow columns look useful unless the time is known."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({f"slow{i}": lingering(rng, N, 0.97) for i in range(15)}).assign(real=rng.normal(size=N))
    noise = lingering(rng, N, 0.95)
    y = noise / noise.std() + X["real"]
    days = pd.Series(pd.date_range("2026-01-01", periods=N))
    assert select_bayes(X, y, time=days) == ["real"]
    order = rng.permutation(N)
    assert select_bayes(X.iloc[order], y[order], time=days[order]) == ["real"]
    assert len(select_bayes(X, y)) > 3


def test_many_rows_bring_no_look_alikes_in():
    # what the shapes miss of a wave is significant here, and correlated columns could mend it
    rng = np.random.default_rng(1)
    X = rng.standard_t(5, size=(40_000, 2)) @ rng.normal(size=(2, 8)) + rng.normal(size=(40_000, 8))
    X = np.column_stack([X, X[:, 0] + X[:, 1]])  # the last one repeats two others exactly
    y = np.sin(X[:, 0]) + X[:, 1] / 2 + 0.5 * rng.normal(size=len(X))
    assert {"x0", "x1"} <= {*select_bayes(X, y)} <= {"x0", "x1", "x8"}


def test_target_without_noise():
    X = np.random.default_rng(0).normal(size=(200, 8))
    assert {*select_bayes(X, X[:, 0] + 2 * X[:, 1])} == {"x0", "x1"}


def test_nothing_to_find(table):
    X, _ = table
    assert select_bayes(X, np.random.default_rng(4).normal(size=N)) == []
    result = select_bayes(X, np.ones(N), return_result=True)
    assert result.selected_features == [] and len(result.ranking_) == 12 and result.diagnostics_["effects"].empty


def test_seed_is_its_own(table):
    X, y = table
    np.random.seed(5)
    expected = np.random.random()
    np.random.seed(5)
    first = select_bayes(X, y, random_state=1, return_result=True)
    assert np.random.random() == expected
    pd.testing.assert_frame_equal(first.ranking_, select_bayes(X, y, random_state=1, return_result=True).ranking_)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"y": np.tile(["a", "b", "c"], N // 3)}, "3 labels"),
        ({"y": np.zeros((N, 2))}, "one target"),
        ({"y": np.r_[np.nan, np.zeros(N - 1)]}, "missing values"),
        ({"y": np.zeros(N - 1)}, "rows but y has"),
        ({"groups": np.arange(5)}, "groups has 5 elements"),
        ({"time": np.r_[np.nan, np.arange(N - 1)]}, "time must not contain missing"),
        ({"sample_weight": -np.ones(N)}, "negative"),
        ({"random_state": None}, "random_state must be an integer"),
        ({"random_state": -1}, "random_state must be from 0"),
        ({"X": pd.DataFrame({"name": ["a"] * N})}, "numeric columns only"),
        ({"X": np.ones((N, 3))}, "Every column of X is constant"),
        ({"X": np.ones(N)}, "2D"),
    ],
)
def test_refusals(table, change, message):
    X, y = table
    with pytest.raises(ValueError, match=message):
        select_bayes(**{"X": X, "y": y, **change})


def test_refuses_sparse_input(table):
    with pytest.raises(TypeError, match="Sparse"):
        select_bayes(sparse.csr_matrix(table[0].to_numpy()), table[1])

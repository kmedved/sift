"""The map and the topic cards in the package match it: names, tables, examples, size, speed, and the wheel."""

from __future__ import annotations

import ast
import importlib
import json
import os
import pkgutil
import re
import shutil
import subprocess
import sys
import tarfile
import time
import warnings
import zipfile
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

import sift
from sift import __main__ as cli
from sift import AutoKConfig, select_bayes

ROOT = Path(__file__).resolve().parents[1]
TEXTS = {"map": cli.read_map(), **cli.read_topics()}
HEAVY = {"numba", "pandas", "scipy", "sklearn", "joblib", "catboost", "lightgbm", "optuna", "mlx", "category_encoders"}


def count_tokens(text: str) -> float:
    """Within 8% of what o200k_base counts for these texts; the same rule as in rapmkit."""
    return len(text) / 3.6


def table(text: str, *headers: str) -> list[list[str]]:
    """The rows of the Markdown table whose header has these words, header first."""
    tables = re.findall(r"^\|.*\n\| *-.*\n(?:\|.*\n)+", text, re.M)
    found = [each for each in tables if all(header in each.partition("\n")[0] for header in headers)]
    assert len(found) == 1, headers
    rows = [[cell.strip() for cell in row.strip("|").split(" | ")] for row in found[0].splitlines()]
    return [rows[0], *rows[2:]]


def runs(call) -> bool:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            call()
        except (TypeError, ValueError, NotImplementedError):
            return False
    return True


# Names


def test_every_public_name_is_on_a_card_and_every_listed_name_exists():
    listed = [pair for text in TEXTS.values() for pair in cli.names_of(text)]
    assert len(listed) == len(set(listed))
    assert set(sift.__all__) == {name for module, name in listed if module == "sift" and "." not in name}
    for module, name in listed:
        assert cli.signature_of(module, name).startswith(name)


def test_names_in_code_style_are_in_the_code():
    """Arguments, fields and results that the prose mentions exist somewhere in the package or in an example."""
    source = " ".join(path.read_text(encoding="utf-8") for path in (ROOT / "sift").rglob("*.py"))
    elsewhere = {"current_features", "cefsplusselector__sample_weight", "x0_missing", "OMP_NUM_THREADS",
                 "kmedved", "repos", "ahead_by", "GroupLassoCV", "penalty_groups"}
    known = elsewhere | {*re.findall(r"\w+", source), *(path.stem for path in (ROOT / "sift").rglob("*"))}
    fence = re.compile(r"^```.*?^```$", re.M | re.S)
    for name, text in TEXTS.items():
        quoted = " ".join(re.findall(r"`([^`\n]+)`", fence.sub("", text)))
        words = {*re.findall(r"\b[A-Za-z_]\w{3,}\b", quoted)}
        assert words - known - {*re.findall(r"\w+", " ".join(fence.findall(text)))} == set(), name


def test_topics_of_the_map_are_the_cards():
    assert re.findall(r"^- `([\w-]+)`:", TEXTS["map"], re.M) == [*cli.read_topics()]
    assert {row[-1].strip("`") for row in table(TEXTS["map"], "Task", "Topic")[1:]} == {*cli.read_topics()}
    assert 6 <= len(cli.read_topics()) <= 10


def test_lazy_modules_list_their_names():
    for found in pkgutil.walk_packages(sift.__path__, "sift."):
        module = importlib.import_module(found.name)
        assert {*getattr(module, "__all__", ())} <= {*dir(module)}, found.name
    assert {*sift.__all__} <= {*dir(sift)}
    assert all(getattr(sift, name) is not None for name in sift.__all__)


def test_imports_for_type_checkers_are_the_lazy_ones():
    tree = ast.parse(Path(sift.__file__).read_text(encoding="utf-8"))
    block = next(node for node in tree.body if isinstance(node, ast.If))
    typed = {name.name: node.module for node in block.body for name in node.names}
    eager = {"__version__": None, "set_verbosity": "sift._logging"}
    assert {**typed, **eager} == {**sift._HOME, **eager}
    assert {*typed, *eager} == {*sift.__all__}


# Size, speed and what loads


def test_token_budgets():
    assert count_tokens(TEXTS["map"]) <= 3000
    assert {name: count_tokens(card) for name, card in cli.read_topics().items() if count_tokens(card) > 5000} == {}
    assert count_tokens((ROOT / "README.md").read_text(encoding="utf-8")) <= 600
    assert all(text.isascii() for text in TEXTS.values())  # so that every console can print them
    assert not any("AGENTS.md" in text for text in TEXTS.values())  # that page is not in the wheel


def python(*arguments: str, path: Path = ROOT, cwd: Path) -> str:
    environment = {**os.environ, "PYTHONPATH": str(path)}
    command = [sys.executable, *arguments]
    return subprocess.run(command, cwd=cwd, env=environment, capture_output=True, text=True, check=True).stdout


def test_map_and_card_texts_load_nothing_heavy(tmp_path):
    script = (
        "import sys\n"
        "from sift import __main__ as cli\n"
        "cli.main([])\n"
        "texts = [next(cli.topic(card)) for card in cli.read_topics().values()]\n"
        "try: cli.main(['--help'])\n"
        "except SystemExit: pass\n"
        f"print('LOADED', sorted({HEAVY | {'numpy'}} & set(sys.modules)))"
    )
    assert python("-c", script, cwd=tmp_path).splitlines()[-1] == "LOADED []"


@pytest.mark.parametrize("arguments", [[], ["--help"]], ids=["map", "help"])
def test_starts_in_a_fifth_of_a_second(arguments, tmp_path):
    seconds = []
    for _ in range(5):
        start = time.perf_counter()
        python("-m", "sift", *arguments, cwd=tmp_path)
        seconds.append(time.perf_counter() - start)
    assert min(seconds) < 0.2


# The command line


def test_command_line_modes(capsys):
    def output(*arguments: str) -> tuple[int, str]:
        return cli.main([*arguments]), capsys.readouterr().out

    code, text = output()
    first = rf"sift {re.escape(sift.__version__)} @ (unknown|[0-9a-f]{{7,}}(-dirty)?) \((wheel|editable)\)"
    assert code == 0 and re.fullmatch(first, text.splitlines()[0]) and TEXTS["map"].strip() in text
    code, text = output("auto_k")
    assert code == 0 and "# auto-k:" in text and "```names" not in text
    assert "\n  select_cefsplus(" not in text and "\n  AutoKConfig.predictive(strategy='kfold'" in text
    code, text = output("--api", "select_fdr")
    assert code == 0 and "topic: knockoffs" in text and "q=0.1" in text and "Parameters\n----" in text
    assert output("--api", "take")[1].count("RowSample.take(data)") == 1
    code, text = output("--search", "near", "duplicate")
    assert code == 0 and "[knockoffs]" in text
    assert output("no-such-topic")[0] == output("--api", "select_mrm")[0] == 1


# Examples


@pytest.mark.parametrize("name", TEXTS)
def test_examples_run(name, tmp_path, monkeypatch):
    """The blocks of a text share a namespace, as a reader who follows it would have it."""
    monkeypatch.chdir(tmp_path)  # CatBoost writes logs
    namespace: dict = {}
    for i, code in enumerate(re.findall(r"^```python\n(.*?)^```", TEXTS[name], re.M | re.S)):
        needs = re.match(r"# requires: (\w+)", code)
        if not needs or find_spec(needs[1]):
            exec(compile(code, f"{name}[{i}]", "exec"), namespace)


# The tables, cell by cell

RNG = np.random.default_rng(0)
N = 120
X = pd.DataFrame(RNG.normal(size=(N, 6)), columns=[f"x{i}" for i in range(6)])
Y = 2 * X["x0"] - X["x1"] + 0.3 * pd.Series(RNG.normal(size=N))
TWO = pd.Series(np.where(Y > 0, "won", "lost"))
THREE = pd.Series(np.array(["low", "middle", "high"])[np.digitize(Y, [-1, 1])])
PAIR = np.column_stack([Y, X["x2"] + 0.3 * RNG.normal(size=N)])
TEXT = X.assign(text=np.tile(["a", "b", "c"], N // 3))
HOLES = X.mask(RNG.random(X.shape) < 0.1)
WEIGHTS = np.linspace(0.5, 1.5, N)
CONTEXT = {"groups": np.repeat(np.arange(N // 10), 10), "time": np.tile(np.arange(10), N // 10)}


def evaluated(context: str) -> dict:
    strategy = "group_cv" if context == "groups" else "time_holdout"
    return {"k": "auto", "auto_k_config": AutoKConfig(strategy=strategy, min_k=1, max_k=3)}


def filtered(name):
    def fit(X, y, classes=False, k=2, **options):
        if name != "select_cefsplus" and name != "select_cefsplus_binary":
            options["task"] = "classification" if classes else "regression"
        if name == "select_cefsplus_binary" and not classes and np.ndim(y) == 1:
            y = TWO
        return getattr(sift, name)(X, y, k, **options)

    return fit


def able_model():
    """Takes text, dates and missing values itself."""
    encode = (OrdinalEncoder(), make_column_selector(dtype_exclude="number"))
    return make_pipeline(
        make_column_transformer(encode, remainder="passthrough"), HistGradientBoostingRegressor(max_iter=5))


def modelled(X, y, classes=False, count=2, able=False, **options):
    model = able_model() if able else LogisticRegression() if classes else Ridge()
    selector = sift.ModelSelector(model, n_features_to_select=count, cv=2, importance="permutation")
    return selector.fit(X, y, **options)


def permuted(X, y, classes=False, able=False, **options):
    model = able_model() if able else LogisticRegression() if classes else Ridge()
    scoring = "accuracy" if classes else "neg_mse"
    return sift.permutation_importance(model.fit(X, y), X, y, n_repeats=1, scoring=scoring, **options)


def boosted(X, y, classes=False, **options):
    task = "classification" if classes else "regression"
    options = {"n_estimators": 5, "n_splits": 2, "algorithm": "forward", **options}
    return sift.catboost_select(X, y, k=2, task=task, **options)


FITS = {
    **{name: filtered(name) for name in (
        "select_mrmr", "select_jmi", "select_jmim", "select_cefsplus", "select_cefsplus_binary")},
    "select_cached": lambda X, y, classes=False, **options: sift.select_cached(sift.build_cache(X), y, 2, **options),
    "select_fdr": lambda X, y, classes=False, **options: sift.select_fdr(X, y, **options),
    "StabilitySelector": lambda X, y, classes=False, **options: sift.StabilitySelector(
        n_bootstrap=4, alpha=0.1, task="classification" if classes else "regression").fit(X, y, **options),
    "select_boruta": lambda X, y, classes=False, **options: sift.select_boruta(
        X, y, task="classification" if classes else "regression", max_iter=2, n_estimators=5, **options),
    "select_bayes": lambda X, y, classes=False, **options: select_bayes(X, y, **options),
    "ModelSelector": modelled,
    "catboost_select": boosted,
    "permutation_importance": permuted,
}
ABILITIES = table(TEXTS["map"], "text columns", "weights")


def test_ability_table_names_every_selector_once():
    named = [name for row in ABILITIES[1:] for name in re.findall(r"`(\w+)`", row[0])]
    assert sorted(named) == sorted(FITS)


@pytest.mark.parametrize("name", FITS)
def test_what_each_selector_can_take(name):
    if name == "catboost_select":
        pytest.importorskip("catboost")
    fit = FITS[name]
    assert runs(lambda: fit(X, Y))
    text, holes, weights, context, classes, pair = next(row for row in ABILITIES[1:] if f"`{name}`" in row[0])[1:]

    assert text in {"encoded", "model", "yes", "no"} and holes in {"yes", "model"}
    assert runs(lambda: fit(TEXT, Y)) == (text == "yes")
    assert runs(lambda: fit(HOLES, Y)) == (holes == "yes")
    if text == "encoded":
        assert runs(lambda: fit(TEXT, Y, cat_encoding="target_cv"))
    if "model" in (text, holes):
        assert runs(lambda: fit(TEXT, Y, able=True)) and runs(lambda: fit(HOLES, Y, able=True))

    assert runs(lambda: fit(X, Y, sample_weight=WEIGHTS)) == (weights == "yes")
    assert weights == "yes" or weights == "in cache" and runs(lambda: sift.build_cache(X, sample_weight=WEIGHTS))

    for key, value in CONTEXT.items():
        assert runs(lambda: fit(X, Y, **{key: value})) == (context == "yes")
        if context == "auto k":
            assert runs(lambda: fit(X, Y, **evaluated(key), **{key: value}))
        elif context == "searched count":
            assert runs(lambda: fit(X, Y, count=[1, 2], **{key: value}))
        else:
            assert context in {"yes", "no"}

    assert runs(lambda: fit(X, THREE, classes=True)) == (classes == "yes")
    assert runs(lambda: fit(X, PAIR)) == (pair == "yes")

    # The conditions under the table.
    if name != "catboost_select":  # it needs a DataFrame, and fails on the index of anything else
        assert not runs(lambda: fit(sparse.csr_matrix(X.to_numpy()), Y))
    dated = X.assign(date=pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(N), "D"))
    able = {"able": True} if fit in (modelled, permuted) else {}
    assert runs(lambda: fit(dated, Y, **able)) == (name == "permutation_importance")


def configured(rule: str, **options) -> dict:
    """What an automatic count by ``rule`` needs, with groups for the rules that score on held-out rows."""
    held_out = rule in {"evaluate", "gaussian_cv", "xfit_objective"}
    config = AutoKConfig(k_method=rule, min_k=1, max_k=3, strategy="group_cv" if held_out else "time_holdout")
    return {"k": "auto", "auto_k_config": config, **({"groups": CONTEXT["groups"]} if held_out else {}), **options}


ROUTES = {
    "classic mRMR, JMI, JMIM": (["select_mrmr", "select_jmi", "select_jmim"], {}),
    "Gaussian mRMR, JMI, JMIM": (["select_mrmr", "select_jmi", "select_jmim"], {"estimator": "gaussian"}),
    "CEFS+": (["select_cefsplus"], {}),
    "binary CEFS+": (["select_cefsplus_binary"], {}),
}
RULES = table(TEXTS["auto-k"], "classic mRMR", "binary CEFS+")


@pytest.mark.parametrize("row", RULES[1:], ids=lambda row: row[0].strip("`"))
def test_which_rule_sizes_which_path(row):
    for (names, options), cell in zip([ROUTES[header] for header in RULES[0][1:]], row[1:], strict=True):
        for name in names:
            call = configured(row[0].strip("`"), **options)
            if cell == "as `evaluate`":
                call |= configured("evaluate")
                call["auto_k_config"].k_method = row[0].strip("`")
            assert runs(lambda: FITS[name](X, Y, **call)) == (cell != "no"), name
            assert cell in {"yes", "no", "as `evaluate`"}


def test_rules_are_all_documented():
    documented = [row[0].strip("`") for row in RULES[1:]]
    accepted = [rule for rule in documented if runs(lambda: AutoKConfig(k_method=rule))]
    assert documented == accepted and len(accepted) == len(sift.AutoKConfig.__init__.__annotations__["k_method"].split(","))


EXTRAS = table(TEXTS["auto-k"], "`include`", "2-D `y`")


@pytest.mark.parametrize("row", EXTRAS[1:], ids=lambda row: row[0].replace("`", ""))
def test_what_goes_with_a_rule(row):
    def fit(X=X, y=Y, **options):
        return runs(lambda: sift.select_cefsplus(X, y, **options))

    for rule in re.findall(r"`(\w+)`", row[0]):
        call = configured(rule)
        tried = [
            [fit(**call, include=["x3"]), fit(**call, exclude=["x3"]), fit(**call, candidates=["x0", "x1", "x2"])],
            [fit(**call, feature_blocks={"pair": ["x0", "x3"]}), fit(TEXT, **call, cat_encoding="onehot")],
            [fit(y=PAIR, **call)],
            [fit(TEXT, cat_encoding="target_cv", **{**call, "groups": CONTEXT["groups"]})],
        ]
        for outcomes, cell in zip(tried, row[1:], strict=True):
            assert outcomes == [{"yes": True, "no": False}[cell]] * len(outcomes), rule


WITHIN = table(TEXTS["panels"], "`evaluate`", "`gaussian_cv`")


@pytest.mark.parametrize("row", WITHIN[1:], ids=lambda row: row[0].replace("`", ""))
def test_automatic_count_within_entities(row):
    within, strategy = re.fullmatch(r'`within="(\w+)"`, `(\w+)`', row[0]).groups()
    for header, cell in zip(WITHIN[0][1:], row[1:], strict=True):
        for rule in re.findall(r"`(\w+)`", header):
            context = CONTEXT if within == "two_way" or strategy == "time_holdout" else {"groups": CONTEXT["groups"]}
            assert runs(lambda: sift.select_cefsplus(
                X, Y, "auto", within=within, **context,
                auto_k_config=AutoKConfig(k_method=rule, strategy=strategy, min_k=1, max_k=3),
            )) == {"yes": True, "no": False}[cell], rule


# The wheel


def test_wheel_and_sdist_carry_the_texts(tmp_path):
    """Built from a copy, unpacked, and asked from an empty directory."""
    pytest.importorskip("setuptools", minversion="77")
    source, built, site, empty = (tmp_path / name for name in ("source", "built", "site", "empty"))
    shutil.copytree(ROOT / "sift", source / "sift", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", "README.md", "LICENSE", "AGENTS.md"):
        shutil.copy(ROOT / name, source)
    built.mkdir()
    empty.mkdir()
    for kind in ("wheel", "sdist"):
        script = f"from setuptools import build_meta; build_meta.build_{kind}({str(built)!r})"
        subprocess.run([sys.executable, "-c", script], cwd=source, check=True, capture_output=True)

    texts = {"sift/DISCOVER.md", *(f"sift/topics/{name}.md" for name in cli.read_topics())}
    with zipfile.ZipFile(next(built.glob("*.whl"))) as wheel:
        assert {name for name in wheel.namelist() if name.endswith(".md")} == texts
        wheel.extractall(site)
    with tarfile.open(next(built.glob("*.tar.gz"))) as sdist:
        assert texts <= {member.name.partition("/")[2] for member in sdist if member.isfile()}

    output = python("-m", "sift", path=site, cwd=empty)
    assert output == f"sift {sift.__version__} @ unknown (wheel)\n\n{TEXTS['map'].rstrip()}\n"
    assert "RowSample.take(data)" in python("-m", "sift", "sampling", path=site, cwd=empty)
    source_of = {"url": "https://example.org/sift", "vcs_info": {"vcs": "git", "commit_id": "0123456789abcdef"}}
    (next(site.glob("*.dist-info")) / "direct_url.json").write_text(json.dumps(source_of), encoding="utf-8")
    assert python("-m", "sift", path=site, cwd=empty).startswith(f"sift {sift.__version__} @ 0123456 (wheel)")

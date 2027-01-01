"""Null picks and recall of CEFS+ ``k="auto"`` where columns outnumber the rows.

Every table goes through the public ``select_cefsplus``: once with the router
and once per rule. ``ranking_ok`` says that the picks are a prefix of the path
at a fixed ``k``. The tall tables are the control: there the router must return
what EBIC returns.
"""

from __future__ import annotations

import argparse
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

WIDE = [(26, 80), (43, 80), *((n, p) for n in (25, 43, 60, 100) for p in (80, 200, 500) if p > n)]
TALL = [(500, 20), (2000, 100), (5000, 200)]
SIGNALS = {"noise": (0, 0.0), "strong": (3, 2.0), "weak": (3, 0.8), "many": (8, 1.5)}
DESIGNS = ("independent", "ar1", "blocks")
CONTEXTS = ("plain", "weights", "time", "groups", "include")
RULES = {
    "auto": {},
    "ebic": {"k_method": "penalized_objective", "objective_penalty": "ebic", "min_k": 0},
    "perm_gap": {"k_method": "perm_gap", "min_k": 0},
    "chi2_stop": {"k_method": "chi2_stop", "min_k": 0},
}


def make_table(n, p, design, signal, seed):
    """Return ``X``, ``y`` and the true columns: noise of sd 1, signs that alternate."""
    rng = np.random.default_rng([seed, n, p, DESIGNS.index(design), list(SIGNALS).index(signal)])
    X = rng.normal(size=(n, p))
    if design == "ar1":
        for j in range(1, p):
            X[:, j] = 0.7 * X[:, j - 1] + np.sqrt(1 - 0.7**2) * X[:, j]
    elif design == "blocks":  # families of five columns, correlated by 0.8
        X = np.sqrt(0.2) * X + np.sqrt(0.8) * np.repeat(rng.normal(size=(n, p // 5)), 5, axis=1)
    count, size = SIGNALS[signal]
    support = np.arange(count) * (p // max(count, 1))
    y = rng.normal(size=n) + X[:, support] @ (size * (-1.0) ** np.arange(count))
    return X, y, support


def run_table(job):
    from sift import AutoKConfig, select_cefsplus

    context, n, p, design, signal, seed = job
    X, y, support = make_table(n, p, design, signal, seed)
    rng = np.random.default_rng([seed, n, p])
    options, ranked, included = {}, {}, []
    if context == "weights":
        options["sample_weight"] = ranked["sample_weight"] = 0.5 ** (np.arange(n)[::-1] / (n / 5))
    elif context == "time":
        options["time"] = np.arange(n)
    elif context == "groups":
        options["groups"] = np.arange(n) // 5
        y = y + 1.5 * rng.normal(size=n)[options["groups"]]
    elif context == "include":
        included = [p - 1]
        options["include"] = ranked["include"] = included
        y = y + 2 * X[:, p - 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # empty and saturated picks are what is counted here
        fixed = select_cefsplus(X, y, k=min(100, p), verbose=False, **ranked)
        rows = []
        for rule, fields in RULES.items():
            if context == "include" and rule == "perm_gap":
                continue  # refused by design
            start = time.perf_counter()
            picks = select_cefsplus(X, y, k="auto", auto_k_config=AutoKConfig(**fields), verbose=False, **options)
            seconds = time.perf_counter() - start
            new = {int(name[1:]) for name in picks} - set(included)
            hits = len(new & set(support.tolist()))
            rows.append({
                "context": context, "design": design, "signal": signal, "n": n, "p": p, "seed": seed, "rule": rule,
                "selected": len(new), "true_found": hits, "false": len(new) - hits, "n_true": len(support),
                "ranking_ok": picks == fixed[: len(picks)], "seconds": round(seconds, 5),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    jobs = [("plain", *shape, *rest) for shape, *rest in product(WIDE + TALL, DESIGNS, SIGNALS, range(args.seeds))]
    jobs += [(context, *shape, "independent", *rest) for context, shape, *rest in product(
        CONTEXTS[1:], [(43, 80), (60, 200), (100, 200)], ("noise", "strong"), range(args.seeds))]
    with ProcessPoolExecutor(args.jobs) as pool:
        table = pd.DataFrame([row for rows in pool.map(run_table, jobs, chunksize=4) for row in rows])
    table.to_csv(args.output, index=False)
    table["recall"] = table["true_found"] / table["n_true"].where(table["n_true"] > 0)
    table["shape"] = np.where(table["n"] < table["p"], "wide", "tall")
    print(table.pivot_table(index=["shape", "context", "signal"], columns="rule", values=["false", "recall"]).round(2))
    print(table.pivot_table(index=["n", "p"], columns="rule", values="seconds").round(4))
    print("every pick is a prefix of the fixed-k path:", bool(table["ranking_ok"].all()))


if __name__ == "__main__":
    main()

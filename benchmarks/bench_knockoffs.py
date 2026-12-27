#!/usr/bin/env python
"""Compare Gaussian knockoff draw methods in select_fdr on a shared cache."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_utils import markdown_table, measure, write_json  # noqa: E402
from sift import build_cache, select_fdr  # noqa: E402


def _timed_cases(*, n: int, p: int, draws: int, repeat: int):
    rng = np.random.default_rng(409)
    X = rng.normal(size=(n, p))
    y = X[:, :20].sum(axis=1) + rng.normal(size=n)
    weights = np.linspace(0.25, 1.75, n)

    start = time.perf_counter()
    cache = build_cache(X, sample_weight=weights, subsample=None, compute_Rxx=True)
    cache_seconds = time.perf_counter() - start
    del X

    cases = [
        ("relevance", 1),
        ("cefsplus", 1),
        ("relevance", draws),
        ("ridge", draws),
        ("cefsplus", draws),
    ]
    for statistic, n_draws in cases:
        for draw_method in ("sample_space", "direct"):
            timing = measure(
                lambda: select_fdr(
                    cache=cache,
                    y=y,
                    statistic=statistic,
                    n_draws=n_draws,
                    draw_method=draw_method,
                    random_state=90_004,
                ),
                repeat=repeat,
            )
            result = timing["result"]
            threshold = float(np.median(result.diagnostics_["thresholds"]))
            total_seconds = cache_seconds + timing["median_seconds"]
            yield {
                "benchmark": "knockoffs",
                "benchmark_kind": "informational",
                "promotion_status": "informational",
                "statistic": statistic,
                "draw_method": draw_method,
                "n": n,
                "p": p,
                "n_draws": n_draws,
                "cache_seconds": cache_seconds,
                "select_fdr_seconds": timing["median_seconds"],
                "total_seconds": total_seconds,
                "median_seconds": total_seconds,
                "best_seconds": cache_seconds + timing["best_seconds"],
                "peak_memory_mb": None,
                "selected_count": len(result.selected_features),
                "signals_recovered": len(set(result.selected_indices) & set(range(20))),
                "threshold_median": threshold if np.isfinite(threshold) else None,
                "s_mean": result.selector_metadata["s_mean"],
                "gamma": result.selector_metadata["gamma"],
            }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    records = list(_timed_cases(n=2_000, p=100, draws=5, repeat=args.repeat))
    if args.full:
        for p in (500, 2_000):
            records.extend(_timed_cases(n=50_000, p=p, draws=11, repeat=args.repeat))

    print(
        markdown_table(
            records,
            [
                ("stat", "statistic"),
                ("method", "draw_method"),
                ("n", "n"),
                ("p", "p"),
                ("draws", "n_draws"),
                ("cache s", "cache_seconds"),
                ("select_fdr s", "select_fdr_seconds"),
                ("total s", "total_seconds"),
                ("selected", "selected_count"),
                ("signals", "signals_recovered"),
            ],
        )
    )
    if args.output:
        write_json(args.output, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

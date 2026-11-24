"""
Latency benchmark: end-to-end queries (candidates -> pruning -> scoring -> top-10 ledgers)
for every algorithm, in-process. Writes artifacts/latency_report.json.

Usage:  python backend/scripts/run_latency_benchmark.py [--queries 1000]
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from backend.app import config  # noqa: E402
from backend.app.artifacts import build_engines, load_artifacts  # noqa: E402
from backend.app.schemas import SolverWeights, UserConstraints  # noqa: E402

TARGET_MS = 50
WARMUP_QUERIES = 20


def random_queries(recipes, n: int, seed: int):
    """Pantries built from 2-4 random recipes, with a mix of constraint settings."""
    rng = random.Random(seed)
    queries = []
    for _ in range(n):
        pantry = set()
        for _ in range(rng.choice([2, 3, 4])):
            pantry.update(recipes.iloc[rng.randrange(len(recipes))]["ingredient_ids"])
        constraints = UserConstraints(
            max_minutes=rng.choice([30, 60, 120, 0]),
            max_calories=rng.choice([500.0, 800.0, 0.0]),
            min_protein_pdv=0.0,
            exclude_allergens=rng.choice([[], ["dairy"], ["gluten", "nuts"]]),
        )
        queries.append((sorted(pantry), constraints))
    return queries


def main(n_queries: int, seed: int) -> None:
    art = load_artifacts()
    engines = build_engines(art)
    indexer, scorer, explainer = engines.indexer, engines.scorer, engines.explainer
    weights = SolverWeights()
    queries = random_queries(art.recipes, n_queries, seed)

    for pantry, cons in queries[:WARMUP_QUERIES]:
        scorer.compute_proposed(indexer.prune_candidates(indexer.generate_candidates(pantry), cons),
                                pantry, weights)

    report = {"queries": n_queries, "corpus_recipes": int(len(art.recipes)),
              "target_ms": TARGET_MS, "algorithms": {}}
    for algo in config.ALGORITHMS:
        times, n_candidates = [], []
        for pantry, cons in queries:
            t0 = time.perf_counter()
            feasible = indexer.prune_candidates(indexer.generate_candidates(pantry), cons)
            for item in scorer.rank(algo, feasible, pantry, weights, limit=10):
                explainer.build_ledger(item["recipe_row"], item["matched_ids"], item["missing_ids"],
                                       item["match_score"], weights, cons)
            times.append((time.perf_counter() - t0) * 1000.0)
            n_candidates.append(int(feasible.size))
        t = np.array(times)
        stats = {
            "mean_ms": round(float(t.mean()), 2),
            "median_ms": round(float(np.median(t)), 2),
            "p95_ms": round(float(np.percentile(t, 95)), 2),
            "p99_ms": round(float(np.percentile(t, 99)), 2),
            "max_ms": round(float(t.max()), 2),
            "mean_candidates": round(float(np.mean(n_candidates)), 0),
            "pct_under_50ms": round(float((t < TARGET_MS).mean() * 100), 1),
        }
        report["algorithms"][algo] = stats
        print(f"{algo:<20} mean {stats['mean_ms']:6.1f} ms  p95 {stats['p95_ms']:6.1f} ms  "
              f"p99 {stats['p99_ms']:6.1f} ms  under {TARGET_MS} ms {stats['pct_under_50ms']}%")

    with open(config.LATENCY_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[OK] Report written to {config.LATENCY_REPORT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    main(args.queries, args.seed)

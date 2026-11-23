"""
Latency benchmark: 1,000 end-to-end recommendation queries (candidate generation ->
constraint pruning -> scoring -> top-10 ledger generation), per algorithm.
Writes artifacts/latency_report.json with mean / median / p95 / p99 in milliseconds.
"""

import sys
import json
import time
import pickle
import random
import argparse
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import numpy as np
import pandas as pd

from backend.app import config
from backend.app.schemas import UserConstraints, SolverWeights
from backend.app.engine.indexer import CandidateIndexer
from backend.app.engine.scorer import RecipeScorer
from backend.app.engine.explainer import ExplanationEngine

ALGORITHMS = ["proposed_idf_solver", "tfidf_cosine", "unweighted_jaccard", "popularity"]


def main(n_queries: int, seed: int):
    df = pd.read_pickle(config.RECIPES_CLEAN_PKL_PATH) if config.RECIPES_CLEAN_PKL_PATH.exists() \
        else pd.read_parquet(config.RECIPES_CLEAN_PATH)
    with open(config.INVERTED_INDEX_PATH, "rb") as f:
        inv = pickle.load(f)
    with open(config.IDF_DICT_PATH, "rb") as f:
        idf = pickle.load(f)
    with open(config.TFIDF_BASELINE_PATH, "rb") as f:
        tfidf = pickle.load(f)
    with open(config.INGREDIENT_VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    n2i = vocab["name_to_id"]
    i2n = {int(k): v for k, v in vocab["id_to_name"].items()}

    indexer = CandidateIndexer(df, inv, n2i, i2n)
    scorer = RecipeScorer(df, idf, tfidf)
    explainer = ExplanationEngine(i2n, idf, vocab["metadata"]["q33_idf"], vocab["metadata"]["q66_idf"], config.SMOOTHING_LAMBDA)
    weights = SolverWeights()

    rng = random.Random(seed)
    queries = []
    for _ in range(n_queries):
        pantry = set()
        for _ in range(rng.choice([2, 3, 4])):
            pantry.update(df.iloc[rng.randrange(len(df))]["ingredient_ids"])
        cons = UserConstraints(
            max_minutes=rng.choice([30, 60, 120, 0]),
            max_calories=rng.choice([500.0, 800.0, 0.0]),
            min_protein_pdv=0.0,
            exclude_allergens=rng.choice([[], ["dairy"], ["gluten", "nuts"]])
        )
        queries.append((sorted(pantry), cons))

    # warm-up
    for p, c in queries[:20]:
        scorer.compute_proposed(indexer.prune_candidates(indexer.generate_candidates(p), c), p, weights)

    report = {"queries": n_queries, "corpus_recipes": int(len(df)), "target_ms": 50, "algorithms": {}}
    for algo in ALGORITHMS:
        times, cands = [], []
        for p, c in queries:
            t0 = time.perf_counter()
            c0 = indexer.generate_candidates(p)
            cp = indexer.prune_candidates(c0, c)
            sc = scorer.compute(algo, cp, p, weights)
            ranked = scorer.materialize(sc, p, limit=10)
            for it in ranked:
                explainer.build_ledger(it["recipe_row"], it["matched_ids"], it["missing_ids"],
                                       it["match_score"], weights, c)
            times.append((time.perf_counter() - t0) * 1000.0)
            cands.append(int(cp.size))
        t = np.array(times)
        report["algorithms"][algo] = {
            "mean_ms": round(float(t.mean()), 2),
            "median_ms": round(float(np.median(t)), 2),
            "p95_ms": round(float(np.percentile(t, 95)), 2),
            "p99_ms": round(float(np.percentile(t, 99)), 2),
            "max_ms": round(float(t.max()), 2),
            "mean_candidates": round(float(np.mean(cands)), 0),
            "pct_under_50ms": round(float((t < 50).mean() * 100), 1),
        }
        print(algo, report["algorithms"][algo])

    out = config.ARTIFACTS_DIR / "latency_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[OK] wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    main(a.queries, a.seed)

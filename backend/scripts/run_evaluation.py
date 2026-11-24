"""
Offline evaluation: temporal leave-one-out on real Food.com user histories.

Protocol
  * Users with >= 4 liked recipes (rating >= 4) in the cleaned corpus are eligible.
  * Each session holds out a user's most recent liked recipe as the target.
  * Pantry = ingredients of the user's 2 previous liked recipes plus a random 70% or 85%
    of the target's ingredients.
  * Constraints are derived from the target, so it is always feasible: max time and calories,
    and for half the sessions a minimum protein and 1-2 allergens the target does not contain.
  * Every algorithm ranks all feasible candidates.

Metrics
  Hit@K, MRR  is the held-out target recovered (MRR over the full ranking)
  MMIC@K      mean missing ingredients among the top-K results (lower = easier to cook)
  CVR         share of top-10 results that pass every constraint when re-checked
              independently of the pruning code (a correctness check, 100% by construction)

Without data_raw/RAW_interactions.csv, sessions fall back to random "history" recipes and the
report is flagged "synthetic_history".

Usage:  python backend/scripts/run_evaluation.py [--sessions 1000] [--workers 4]
"""

import argparse
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backend.app import config  # noqa: E402
from backend.app.artifacts import Artifacts, build_engines, load_artifacts  # noqa: E402
from backend.app.schemas import SolverWeights, UserConstraints  # noqa: E402

MIN_LIKED = 4
HISTORY_LEN = 2
RETENTION_RHO = (0.70, 0.85)
CHUNK_SIZE = 20
# Columns the workers need: keeps each worker's copy of the corpus small
EVAL_COLUMNS = (["id", "ingredient_ids", "minutes", "calories", "protein_pdv", "popularity_score"]
                + [f"contains_{a}" for a in config.ALLERGENS])


def default_workers() -> int:
    """Leave one core free and cap at 4 (each worker needs roughly 0.5-0.8 GB)."""
    return max(1, min(4, (os.cpu_count() or 2) - 1))


# --------------------------------------------------------------------------- sessions
def sample_user_histories(recipes: pd.DataFrame, interactions_path: Path, n: int,
                          rng: random.Random) -> Optional[List[Tuple[int, List[int]]]]:
    """(target_row, history_rows) pairs from real interactions, or None if the CSV is missing."""
    if not interactions_path.exists():
        return None
    inter = pd.read_csv(interactions_path, usecols=["user_id", "recipe_id", "date", "rating"])
    id_to_row = pd.Series(np.arange(len(recipes)), index=recipes["id"].values)
    inter = inter[(inter["rating"] >= 4) & inter["recipe_id"].isin(id_to_row.index)]
    inter = inter.drop_duplicates(["user_id", "recipe_id"])
    counts = inter.groupby("user_id").size()
    users = sorted(counts[counts >= MIN_LIKED].index.tolist())
    print(f"[*] Users with >= {MIN_LIKED} liked in-corpus recipes: {len(users):,}")

    rng.shuffle(users)
    chosen = set(users[:n * 2])  # oversample: some sessions are rejected later
    liked = inter[inter["user_id"].isin(chosen)].sort_values(["user_id", "date", "recipe_id"])
    by_user = {u: g["recipe_id"].tolist() for u, g in liked.groupby("user_id")}

    pairs = []
    for user in users:
        if user not in by_user:
            continue
        rids = by_user[user]
        pairs.append((int(id_to_row[rids[-1]]), [int(id_to_row[r]) for r in rids[-1 - HISTORY_LEN:-1]]))
        if len(pairs) >= n:
            break
    return pairs


def synthetic_histories(n_recipes: int, n: int, rng: random.Random) -> List[Tuple[int, List[int]]]:
    pairs = []
    for _ in range(n):
        target = rng.randrange(n_recipes)
        pairs.append((target, rng.sample([i for i in range(min(n_recipes, 500)) if i != target], HISTORY_LEN)))
    return pairs


def build_sessions(recipes: pd.DataFrame, pairs, rng: random.Random) -> List[dict]:
    """Turn (target, history) pairs into pantries with constraints the target satisfies."""
    sessions = []
    for target_idx, history in pairs:
        target = recipes.iloc[target_idx]
        target_ings = list(dict.fromkeys(target["ingredient_ids"]))
        if len(target_ings) < 3:
            continue
        rho = rng.choice(list(RETENTION_RHO))
        pantry = set(rng.sample(target_ings, max(1, int(round(len(target_ings) * rho)))))
        for h in history:
            pantry.update(recipes.iloc[h]["ingredient_ids"])

        mins, cals = int(target["minutes"]), float(target["calories"])
        min_protein, excluded = 0.0, []
        if rng.random() < 0.5:
            min_protein = float(int(target["protein_pdv"] * 0.5))
            free = [a for a in config.ALLERGENS if not bool(target[f"contains_{a}"])]
            excluded = rng.sample(free, min(len(free), rng.choice([1, 2])))
        sessions.append({
            "target_row": target_idx,
            "pantry_ids": sorted(pantry),
            "constraints": UserConstraints(
                max_minutes=int(max(mins + 15, mins * 1.25)),
                max_calories=float(max(cals + 150.0, cals * 1.30)),
                min_protein_pdv=min_protein,
                exclude_allergens=excluded,
            ),
        })
    return sessions


def satisfies(row, c: UserConstraints) -> bool:
    """Re-check every constraint on a recipe row, independently of the pruning code."""
    if c.max_minutes and row["minutes"] > c.max_minutes:
        return False
    if c.max_calories and row["calories"] > c.max_calories:
        return False
    if c.min_protein_pdv and row["protein_pdv"] < c.min_protein_pdv:
        return False
    return not any(bool(row[f"contains_{a}"]) for a in c.exclude_allergens)


# --------------------------------------------------------------------------- workers
_WORKER = {}


def _init_worker(art: Artifacts, weights: SolverWeights) -> None:
    engines = build_engines(art)
    _WORKER.update(recipes=art.recipes, indexer=engines.indexer, scorer=engines.scorer, weights=weights)


def _evaluate_chunk(chunk: List[dict]) -> List[dict]:
    """Per-session results for every algorithm: (target rank, missing counts of top 10, passes)."""
    recipes, indexer, scorer, weights = (_WORKER[k] for k in ("recipes", "indexer", "scorer", "weights"))
    out = []
    for s in chunk:
        feasible = indexer.prune_candidates(indexer.generate_candidates(s["pantry_ids"]), s["constraints"])
        pantry = set(s["pantry_ids"])
        record = {"n_candidates": int(feasible.size), "algorithms": {}}
        for algo in config.ALGORITHMS:
            sc = scorer.compute(algo, feasible, s["pantry_ids"], weights)
            missing, passed = [], 0
            for row_idx in sc.top_rows(10):
                row = recipes.iloc[int(row_idx)]
                missing.append(len(set(row["ingredient_ids"]) - pantry))
                passed += satisfies(row, s["constraints"])
            record["algorithms"][algo] = (sc.rank_of_row(s["target_row"]), missing, passed)
        out.append(record)
    return out


def summarize(per_session: List[dict], algo: str) -> dict:
    n = len(per_session)
    ranks = [r["algorithms"][algo][0] for r in per_session]
    top5 = [m for r in per_session for m in r["algorithms"][algo][1][:5]]
    top10 = [m for r in per_session for m in r["algorithms"][algo][1]]
    passed = sum(r["algorithms"][algo][2] for r in per_session)
    return {
        "hit_at_5": round(sum(k is not None and k <= 5 for k in ranks) / n, 3),
        "hit_at_10": round(sum(k is not None and k <= 10 for k in ranks) / n, 3),
        "mrr": round(float(np.mean([0.0 if k is None else 1.0 / k for k in ranks])), 3),
        "mmic_at_5": round(float(np.mean(top5)) if top5 else 0.0, 2),
        "mmic_at_10": round(float(np.mean(top10)) if top10 else 0.0, 2),
        "cvr": round(passed / len(top10), 4) if top10 else 1.0,
    }


# --------------------------------------------------------------------------- main
def run_evaluation(num_sessions: int = 1000, output_path: Path = config.EVALUATION_REPORT_PATH,
                   seed: int = 42, workers: int = 1, weights: Optional[SolverWeights] = None) -> dict:
    weights = weights or SolverWeights()
    art = load_artifacts(columns=EVAL_COLUMNS)
    recipes = art.recipes
    print(f"[*] Corpus: {len(recipes):,} recipes, {len(art.name_to_id):,} ingredients")

    rng = random.Random(seed)
    pairs = sample_user_histories(recipes, config.RAW_INTERACTIONS_PATH, num_sessions, rng)
    history_source = "real_user_interactions"
    if pairs is None:
        print("[!] RAW_interactions.csv missing: using random recipes as history")
        history_source = "synthetic_history"
        pairs = synthetic_histories(len(recipes), num_sessions, rng)

    sessions = build_sessions(recipes, pairs, rng)
    chunks = [sessions[i:i + CHUNK_SIZE] for i in range(0, len(sessions), CHUNK_SIZE)]
    print(f"[*] Evaluating {len(sessions)} sessions x {len(config.ALGORITHMS)} algorithms "
          f"on {workers} process(es)")
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(art, weights)) as pool:
            per_session = [r for part in pool.map(_evaluate_chunk, chunks) for r in part]
    else:
        _init_worker(art, weights)
        per_session = [r for chunk in chunks for r in _evaluate_chunk(chunk)]

    n_candidates = [r["n_candidates"] for r in per_session]
    print(f"[*] Feasible candidates per session: mean {np.mean(n_candidates):,.0f}, "
          f"median {int(np.median(n_candidates)):,}")

    results = {algo: summarize(per_session, algo) for algo in config.ALGORITHMS}
    for algo, r in results.items():
        print(f"    {algo:<20} Hit@5 {r['hit_at_5']:.3f}  Hit@10 {r['hit_at_10']:.3f}  "
              f"MRR {r['mrr']:.3f}  MMIC@5 {r['mmic_at_5']:.2f}  CVR {r['cvr'] * 100:.1f}%")

    report = {
        "total_simulated_sessions": len(per_session),
        "algorithms": results,
        "parameters": {
            "alpha_coverage": weights.alpha_coverage,
            "beta_jaccard": weights.beta_jaccard,
            "gamma_idf": weights.gamma_idf,
            "bayesian_m": config.BAYESIAN_M,
            "retention_rho": list(RETENTION_RHO),
            "history_source": history_source,
            "history_length": HISTORY_LEN,
            "corpus_recipes": int(len(recipes)),
            "vocabulary_size": int(len(art.name_to_id)),
            "mean_candidates_per_session": round(float(np.mean(n_candidates)), 1),
            "seed": seed,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[OK] Report written to {output_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=config.EVALUATION_REPORT_PATH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", type=str, default=None,
                        help="alpha,beta,gamma for the proposed solver (default 0.35,0.15,0.5)")
    parser.add_argument("--workers", type=int, default=default_workers(),
                        help="worker processes (1 = single process)")
    args = parser.parse_args()

    weights = None
    if args.weights:
        a, b, g = (float(x) for x in args.weights.split(","))
        weights = SolverWeights(alpha_coverage=a, beta_jaccard=b, gamma_idf=g)
    run_evaluation(args.sessions, args.output, args.seed, args.workers, weights)


if __name__ == "__main__":
    main()

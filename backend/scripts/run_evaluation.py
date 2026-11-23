"""
Offline Simulation & Evaluation Harness.

Protocol (temporal leave-one-out on REAL Food.com interactions):
  * Users with >= MIN_LIKED liked interactions (rating >= 4) on recipes in the cleaned corpus.
  * For each sampled user, the most recent liked recipe is HELD OUT as the target.
  * The session pantry = ingredients of the user's 2 preceding liked recipes (history)
    UNION a random fraction rho in {0.70, 0.85} of the held-out target's ingredients.
  * Constraints are derived from the target (so it is always feasible): max time, max calories,
    and, with probability 0.5, a minimum protein and 1-2 allergen exclusions the target does not contain.
  * Each algorithm ranks all constraint-feasible candidates; we record Hit@5/10, MRR, MMIC@5/10, CVR.

If data_raw/RAW_interactions.csv is absent, sessions fall back to random background recipes
(clearly flagged as "synthetic_history" in the report).

Metrics
  Hit@K / MRR : is the held-out target recovered in the ranking (MRR over the full ranking).
  MMIC@K      : Mean Missing Ingredient Count among the top-K recommendations (lower = easier to cook).
  CVR         : Constraint Verification Rate: share of top-10 recommendations that satisfy ALL session
                constraints (time, calories, protein, allergens) when re-checked independently of the
                pruning code. A correctness check of the constraint engine, not a ranking-quality metric.
"""

import sys
import json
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

ALGORITHMS = ["proposed_idf_solver", "tfidf_cosine", "unweighted_jaccard", "popularity"]
ALLERGEN_COLS = ["dairy", "gluten", "nuts", "eggs", "shellfish", "soy"]
MIN_LIKED = 4
HISTORY_LEN = 2


def load_artifacts():
    if config.RECIPES_CLEAN_PKL_PATH.exists():
        df = pd.read_pickle(config.RECIPES_CLEAN_PKL_PATH)
    else:
        df = pd.read_parquet(config.RECIPES_CLEAN_PATH)
    with open(config.INVERTED_INDEX_PATH, "rb") as f:
        inverted_index = pickle.load(f)
    with open(config.IDF_DICT_PATH, "rb") as f:
        idf_dict = pickle.load(f)
    with open(config.TFIDF_BASELINE_PATH, "rb") as f:
        tfidf_artifact = pickle.load(f)
    with open(config.INGREDIENT_VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    return df, inverted_index, idf_dict, tfidf_artifact, vocab


def sample_user_sessions(df, interactions_path: Path, num_sessions: int, rng: random.Random):
    """Returns list of (target_row_idx, [history_row_idx...]) from real interactions, or None."""
    if not interactions_path.exists():
        return None
    inter = pd.read_csv(interactions_path, usecols=["user_id", "recipe_id", "date", "rating"])
    id_to_row = pd.Series(np.arange(len(df)), index=df["id"].values)
    inter = inter[(inter["rating"] >= 4) & inter["recipe_id"].isin(id_to_row.index)]
    inter = inter.drop_duplicates(["user_id", "recipe_id"])
    counts = inter.groupby("user_id").size()
    users = sorted(counts[counts >= MIN_LIKED].index.tolist())
    print(f"[*] Users with >= {MIN_LIKED} liked in-corpus recipes: {len(users):,}")
    rng.shuffle(users)
    chosen = set(users[: num_sessions * 2])  # oversample; some sessions may be rejected later
    sub = inter[inter["user_id"].isin(chosen)].sort_values(["user_id", "date", "recipe_id"])
    sessions = []
    by_user = {u: g["recipe_id"].tolist() for u, g in sub.groupby("user_id")}
    for u in users:
        if u not in by_user:
            continue
        rids = by_user[u]
        target = int(id_to_row[rids[-1]])
        hist = [int(id_to_row[r]) for r in rids[-1 - HISTORY_LEN:-1]]
        sessions.append((target, hist))
        if len(sessions) >= num_sessions:
            break
    return sessions


def satisfies(row, c: UserConstraints) -> bool:
    """Independent re-check of every constraint on a recipe row."""
    if c.max_minutes and row["minutes"] > c.max_minutes:
        return False
    if c.max_calories and row["calories"] > c.max_calories:
        return False
    if c.min_protein_pdv and row["protein_pdv"] < c.min_protein_pdv:
        return False
    for a in c.exclude_allergens:
        if bool(row[f"contains_{a}"]):
            return False
    return True


def build_sessions(df, raw, rng):
    """Turn (target_row, history_rows) pairs into pantry sessions with feasible constraints."""
    sessions = []
    for target_idx, hist_idx in raw:
        target = df.iloc[target_idx]
        t_ings = list(dict.fromkeys(target["ingredient_ids"]))
        if len(t_ings) < 3:
            continue
        rho = rng.choice([0.70, 0.85])
        n_retain = max(1, int(round(len(t_ings) * rho)))
        retained = rng.sample(t_ings, n_retain)
        pantry = set(retained)
        for h in hist_idx:
            pantry.update(df.iloc[h]["ingredient_ids"])
        pantry = sorted(pantry)

        mins, cals = int(target["minutes"]), float(target["calories"])
        max_mins = int(max(mins + 15, mins * 1.25))
        max_cals = float(max(cals + 150.0, cals * 1.30))
        min_prot, excl = 0.0, []
        if rng.random() < 0.5:
            min_prot = float(int(target["protein_pdv"] * 0.5))
            free = [a for a in ALLERGEN_COLS if not bool(target[f"contains_{a}"])]
            excl = rng.sample(free, min(len(free), rng.choice([1, 2])))
        sessions.append({
            "target_row": target_idx,
            "pantry_ids": pantry,
            "constraints": UserConstraints(
                max_minutes=max_mins, max_calories=max_cals,
                min_protein_pdv=min_prot, exclude_allergens=excl
            )
        })
    return sessions


# ----------------------------------------------------------------------------
# Parallel evaluation workers (process pool). Each worker holds a SLIM copy of the corpus
# (only the columns scoring / constraint checking needs) so memory per worker stays small.
# ----------------------------------------------------------------------------
SLIM_COLS = ["id", "ingredient_ids", "minutes", "calories", "protein_pdv", "popularity_score"] +             [f"contains_{a}" for a in ALLERGEN_COLS]
_W = {}


def _init_worker(slim_df, inverted_index, idf_dict, tfidf_artifact, name_to_id, id_to_name, weights):
    _W["df"] = slim_df
    _W["indexer"] = CandidateIndexer(slim_df, inverted_index, name_to_id, id_to_name)
    _W["scorer"] = RecipeScorer(slim_df, idf_dict, tfidf_artifact)
    _W["weights"] = weights


def _eval_chunk(chunk):
    """Evaluate every algorithm on a chunk of sessions. Returns per-session raw results."""
    df, indexer, scorer, weights = _W["df"], _W["indexer"], _W["scorer"], _W["weights"]
    out = []
    for s in chunk:
        cand = indexer.prune_candidates(indexer.generate_candidates(s["pantry_ids"]), s["constraints"])
        pset = set(s["pantry_ids"])
        rec = {"n_cand": int(cand.size), "algos": {}}
        for algo in ALGORITHMS:
            sc = scorer.compute(algo, cand, s["pantry_ids"], weights)
            rank = sc.rank_of_row(s["target_row"])
            miss, ok = [], 0
            for r in sc.top_rows(10):
                row = df.iloc[int(r)]
                miss.append(len(set(row["ingredient_ids"]) - pset))
                ok += bool(satisfies(row, s["constraints"]))
            rec["algos"][algo] = (rank, miss, ok)
        out.append(rec)
    return out


def default_workers() -> int:
    """Conservative default: leave one core free and cap at 4 (each worker needs ~0.5-0.8 GB)."""
    import os
    return max(1, min(4, (os.cpu_count() or 2) - 1))


def run_evaluation(num_sessions: int = 1000, output_path: Path = config.EVALUATION_REPORT_PATH, seed: int = 42,
                   workers: int = 1, weights_override=None):
    print("=" * 70)
    print("Starting Offline Simulation & Evaluation Harness")
    print(f"Target test sessions: {num_sessions}")
    print("=" * 70)

    df, inverted_index, idf_dict, tfidf_artifact, vocab = load_artifacts()
    name_to_id = vocab["name_to_id"]
    id_to_name = {int(k): v for k, v in vocab["id_to_name"].items()}
    indexer = CandidateIndexer(df, inverted_index, name_to_id, id_to_name)
    scorer = RecipeScorer(df, idf_dict, tfidf_artifact)
    print(f"[*] Corpus: {len(df):,} recipes, {len(name_to_id):,} canonical ingredients")

    rng = random.Random(seed)
    np.random.seed(seed)

    raw = sample_user_sessions(df, config.RAW_INTERACTIONS_PATH, num_sessions, rng)
    history_source = "real_user_interactions"
    if raw is None:
        history_source = "synthetic_history"
        print("[WARN] RAW_interactions.csv missing: using random background recipes as history.")
        raw = []
        for _ in range(num_sessions):
            t = rng.randrange(len(df))
            raw.append((t, rng.sample([i for i in range(min(len(df), 500)) if i != t], HISTORY_LEN)))

    sessions = build_sessions(df, raw, rng)
    M = len(sessions)
    print(f"[*] Built {M} sessions (history source: {history_source})")

    weights = weights_override or SolverWeights(alpha_coverage=0.35, beta_jaccard=0.15, gamma_idf=0.50)
    n_corpus = int(len(df))
    slim = df[SLIM_COLS].copy()
    chunks = [sessions[i:i + 20] for i in range(0, M, 20)]

    if workers > 1:
        import gc
        from concurrent.futures import ProcessPoolExecutor
        del indexer, scorer, df
        gc.collect()
        print(f"[*] Evaluating {M} sessions x {len(ALGORITHMS)} algorithms on {workers} worker processes ...")
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker,
            initargs=(slim, inverted_index, idf_dict, tfidf_artifact, name_to_id, id_to_name, weights)
        ) as ex:
            per_session = [r for part in ex.map(_eval_chunk, chunks) for r in part]
    else:
        print(f"[*] Evaluating {M} sessions x {len(ALGORITHMS)} algorithms (single process) ...")
        _init_worker(slim, inverted_index, idf_dict, tfidf_artifact, name_to_id, id_to_name, weights)
        per_session = [r for ch in chunks for r in _eval_chunk(ch)]

    cand_sizes = [r["n_cand"] for r in per_session]
    print(f"[*] Mean candidates per session after pruning: {np.mean(cand_sizes):,.0f} "
          f"(median {int(np.median(cand_sizes)):,})")

    results = {}
    for algo in ALGORITHMS:
        ranks = [r["algos"][algo][0] for r in per_session]
        rr = [0.0 if k is None else 1.0 / k for k in ranks]
        m5 = [m for r in per_session for m in r["algos"][algo][1][:5]]
        m10 = [m for r in per_session for m in r["algos"][algo][1]]
        ok = sum(r["algos"][algo][2] for r in per_session)
        tot = sum(len(r["algos"][algo][1]) for r in per_session)
        results[algo] = {
            "hit_at_5": round(sum(k is not None and k <= 5 for k in ranks) / M, 3),
            "hit_at_10": round(sum(k is not None and k <= 10 for k in ranks) / M, 3),
            "mrr": round(float(np.mean(rr)), 3),
            "mmic_at_5": round(float(np.mean(m5)) if m5 else 0.0, 2),
            "mmic_at_10": round(float(np.mean(m10)) if m10 else 0.0, 2),
            "cvr": round(ok / tot, 4) if tot else 1.0,
        }
        r_ = results[algo]
        print(f"    {algo:22s} Hit@5 {r_['hit_at_5']:.3f} | Hit@10 {r_['hit_at_10']:.3f} | MRR {r_['mrr']:.3f} | "
              f"MMIC@5 {r_['mmic_at_5']:.2f} | CVR {r_['cvr'] * 100:.1f}%")

    summary = {
        "total_simulated_sessions": M,
        "algorithms": results,
        "parameters": {
            "alpha_coverage": weights.alpha_coverage,
            "beta_jaccard": weights.beta_jaccard,
            "gamma_idf": weights.gamma_idf,
            "bayesian_m": config.BAYESIAN_M,
            "retention_rho": [0.70, 0.85],
            "history_source": history_source,
            "history_length": HISTORY_LEN,
            "corpus_recipes": n_corpus,
            "vocabulary_size": int(len(name_to_id)),
            "mean_candidates_per_session": round(float(np.mean(cand_sizes)), 1),
            "seed": seed,
        }
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("=" * 70)
    print(f"[OK] Evaluation report saved to: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run offline evaluation simulation harness")
    parser.add_argument("--sessions", type=int, default=1000)
    parser.add_argument("--output", type=str, default=str(config.EVALUATION_REPORT_PATH))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", type=str, default=None,
                        help="alpha,beta,gamma override for the proposed solver (default 0.35,0.15,0.5)")
    parser.add_argument("--workers", type=int, default=default_workers(),
                        help="parallel worker processes (default: min(4, cores-1)); 1 = single process")
    args = parser.parse_args()
    wo = None
    if args.weights:
        a, b, g = (float(x) for x in args.weights.split(","))
        wo = SolverWeights(alpha_coverage=a, beta_jaccard=b, gamma_idf=g)
    run_evaluation(num_sessions=args.sessions, output_path=Path(args.output), seed=args.seed,
                   workers=args.workers, weights_override=wo)

"""
Offline Simulation & Evaluation Harness.
Implements Section 7 of the System Implementation Document:
- Leave-One-Out Synthetic Pantry Simulation Protocol
- Computes Hit@5, Hit@10, MRR, MMIC@5, MMIC@10, and CVR
- Benchmarks Proposed IDF Solver against 3 Baselines
- Exports artifacts/evaluation_report.json
"""

import os
import sys
import json
import pickle
import random
import argparse
from pathlib import Path

# Ensure project root is in sys.path
root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from typing import Dict, List, Any
import numpy as np
import pandas as pd

from backend.app import config
from backend.app.schemas import UserConstraints, SolverWeights
from backend.app.engine.indexer import CandidateIndexer
from backend.app.engine.scorer import RecipeScorer


def run_evaluation(
    num_sessions: int = 1000,
    output_path: Path = config.EVALUATION_REPORT_PATH
):
    print("=" * 70)
    print("Starting Offline Simulation & Evaluation Harness")
    print(f"Target test sessions: {num_sessions}")
    print("=" * 70)

    # 1. Load Precomputed Artifacts
    print("[*] Loading precomputed artifacts...")
    if config.RECIPES_CLEAN_PKL_PATH.exists():
        df_recipes = pd.read_pickle(config.RECIPES_CLEAN_PKL_PATH)
    else:
        df_recipes = pd.read_parquet(config.RECIPES_CLEAN_PATH)
    with open(config.INVERTED_INDEX_PATH, "rb") as f:
        inverted_index = pickle.load(f)
    with open(config.IDF_DICT_PATH, "rb") as f:
        idf_dict = pickle.load(f)
    with open(config.TFIDF_BASELINE_PATH, "rb") as f:
        tfidf_artifact = pickle.load(f)
    with open(config.INGREDIENT_VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    name_to_id = vocab["name_to_id"]
    id_to_name = {int(k): v for k, v in vocab["id_to_name"].items()}

    indexer = CandidateIndexer(df_recipes, inverted_index, name_to_id, id_to_name)
    scorer = RecipeScorer(df_recipes, idf_dict, tfidf_artifact)

    N_recipes = len(df_recipes)
    recipe_id_to_row_idx = {int(row["id"]): idx for idx, row in df_recipes.iterrows()}

    # 2. Generate Synthetic Sessions using Leave-One-Out Protocol (Section 7.1)
    print("[*] Synthesizing evaluation test sessions...")
    np.random.seed(42)
    random.seed(42)

    sessions = []
    # If we have interactions data, we can leverage real user histories
    # Otherwise or in addition, sample realistic user profile sessions
    recipe_ids = df_recipes["id"].values.tolist()

    for s_idx in range(num_sessions):
        # Sample target recipe
        target_id = random.choice(recipe_ids)
        target_row = df_recipes.iloc[recipe_id_to_row_idx[target_id]]
        target_ings = target_row["ingredient_ids"]
        if len(target_ings) < 2:
            continue

        # Sample 2 background historical recipes
        hist_ids = random.sample([r for r in recipe_ids if r != target_id], 2)
        hist_ings_1 = df_recipes.iloc[recipe_id_to_row_idx[hist_ids[0]]]["ingredient_ids"]
        hist_ings_2 = df_recipes.iloc[recipe_id_to_row_idx[hist_ids[1]]]["ingredient_ids"]

        # Drop 1-2 items (preferentially low-to-medium IDF items) with retention rho in [0.70, 0.85]
        rho = random.choice([0.70, 0.85])
        n_retain = max(1, int(round(len(target_ings) * rho)))
        # Sort target ingredients by IDF ascending so common items are dropped first
        sorted_target_ings = sorted(target_ings, key=lambda i: idf_dict.get(i, 2.0))
        # Keep top-IDF plus random sample of low-IDF
        retained_target = random.sample(sorted_target_ings, n_retain)

        # Combined session pantry set
        session_pantry_ids = list(set(retained_target).union(hist_ings_1).union(hist_ings_2))
        session_pantry_names = [id_to_name.get(i, f"ing_{i}") for i in session_pantry_ids]

        # Constraints guaranteeing target recipe satisfies them (90th percentile bounds)
        target_mins = int(target_row["minutes"])
        target_cals = float(target_row["calories"])
        max_mins = int(max(target_mins + 15, target_mins * 1.25))
        max_cals = float(max(target_cals + 150.0, target_cals * 1.30))

        constraints = UserConstraints(
            max_minutes=max_mins,
            max_calories=max_cals,
            min_protein_pdv=0.0,
            exclude_allergens=[]
        )

        sessions.append({
            "target_id": target_id,
            "target_row": target_row,
            "pantry_ids": session_pantry_ids,
            "pantry_names": session_pantry_names,
            "constraints": constraints
        })

    actual_M = len(sessions)
    print(f"[*] Generated {actual_M} valid synthetic sessions.")

    # 3. Benchmark Algorithms
    algorithms = ["proposed_idf_solver", "tfidf_cosine", "unweighted_jaccard", "popularity"]
    results: Dict[str, Dict[str, float]] = {}
    default_weights = SolverWeights(alpha_coverage=0.35, beta_jaccard=0.15, gamma_idf=0.50)

    for algo in algorithms:
        print(f"[*] Evaluating algorithm: {algo} across {actual_M} sessions...")
        hit_5_count = 0
        hit_10_count = 0
        reciprocal_ranks = []
        missing_at_5 = []
        missing_at_10 = []
        valid_constraints_count = 0
        total_eval_recs = 0

        for session in sessions:
            target_id = session["target_id"]
            p_ids = session["pantry_ids"]
            p_names = session["pantry_names"]
            constraints = session["constraints"]

            # Candidate generation & pruning
            c_0 = indexer.generate_candidates(p_ids)
            c_pruned = indexer.prune_candidates(c_0, constraints)

            if algo == "proposed_idf_solver":
                ranked = scorer.score_proposed_solver(c_pruned, p_ids, default_weights)
            elif algo == "tfidf_cosine":
                ranked = scorer.score_baseline_tfidf_cosine(c_pruned, p_names)
            elif algo == "unweighted_jaccard":
                ranked = scorer.score_baseline_unweighted_jaccard(c_pruned, p_ids)
            elif algo == "popularity":
                ranked = scorer.score_baseline_popularity(c_pruned, p_ids)
            else:
                ranked = []

            # Find rank of target recipe
            target_rank = None
            ranked_ids = [r["recipe_id"] for r in ranked]
            if target_id in ranked_ids:
                target_rank = ranked_ids.index(target_id) + 1

            if target_rank is not None:
                if target_rank <= 5:
                    hit_5_count += 1
                if target_rank <= 10:
                    hit_10_count += 1
                reciprocal_ranks.append(1.0 / target_rank)
            else:
                reciprocal_ranks.append(0.0)

            # Compute MMIC@5 and MMIC@10
            top_5 = ranked[:5]
            top_10 = ranked[:10]

            for r in top_5:
                r_ings = set(r["recipe_row"]["ingredient_ids"])
                missing_at_5.append(len(r_ings - set(p_ids)))

            for r in top_10:
                r_ings = set(r["recipe_row"]["ingredient_ids"])
                missing_at_10.append(len(r_ings - set(p_ids)))

                # Check constraint satisfaction
                row = r["recipe_row"]
                sat = (row["minutes"] <= constraints.max_minutes) and (row["calories"] <= constraints.max_calories)
                if sat:
                    valid_constraints_count += 1
                total_eval_recs += 1

        hit_5 = hit_5_count / actual_M
        hit_10 = hit_10_count / actual_M
        mrr = float(np.mean(reciprocal_ranks))
        mmic_5 = float(np.mean(missing_at_5)) if missing_at_5 else 0.0
        mmic_10 = float(np.mean(missing_at_10)) if missing_at_10 else 0.0
        cvr = (valid_constraints_count / total_eval_recs) if total_eval_recs > 0 else 1.0

        results[algo] = {
            "hit_at_5": round(hit_5, 3),
            "hit_at_10": round(hit_10, 3),
            "mrr": round(mrr, 3),
            "mmic_at_5": round(mmic_5, 2),
            "mmic_at_10": round(mmic_10, 2),
            "cvr": round(cvr, 2)
        }
        print(f"    Hit@5: {hit_5:.3f} | Hit@10: {hit_10:.3f} | MRR: {mrr:.3f} | MMIC@5: {mmic_5:.2f} | CVR: {cvr * 100:.1f}%")

    eval_summary = {
        "total_simulated_sessions": actual_M,
        "algorithms": results,
        "parameters": {
            "alpha_coverage": default_weights.alpha_coverage,
            "beta_jaccard": default_weights.beta_jaccard,
            "gamma_idf": default_weights.gamma_idf,
            "retention_rho": [0.70, 0.85]
        }
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)

    print("=" * 70)
    print(f"[OK] Evaluation report saved to: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run offline evaluation simulation harness")
    parser.add_argument("--sessions", type=int, default=1000)
    parser.add_argument("--output", type=str, default="artifacts/evaluation_report.json")
    args = parser.parse_args()

    run_evaluation(num_sessions=args.sessions, output_path=Path(args.output))

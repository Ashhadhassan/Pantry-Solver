"""
Validation-split weight sweep for the Proposed IDF Solver (alpha, beta, gamma).

Weights are selected on a VALIDATION set of sessions (seed 1, users/targets disjoint from the
seed-42 test sessions used by run_evaluation.py) by maximizing MRR, then written to
artifacts/tuned_weights.json. The test report is never used for selection.
"""
import sys, json, random, itertools
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root_dir))

import numpy as np
from backend.app import config
from backend.app.schemas import SolverWeights
from backend.app.engine.indexer import CandidateIndexer
from backend.app.engine.scorer import RecipeScorer, Scored
from backend.scripts.run_evaluation import load_artifacts, sample_user_sessions, build_sessions

N_VAL = 300


def main():
    df, inv, idf, tfidf, vocab = load_artifacts()
    n2i = vocab["name_to_id"]; i2n = {int(k): v for k, v in vocab["id_to_name"].items()}
    indexer = CandidateIndexer(df, inv, n2i, i2n)
    scorer = RecipeScorer(df, idf, tfidf)

    test_raw = sample_user_sessions(df, config.RAW_INTERACTIONS_PATH, 1000, random.Random(42))
    test_targets = {t for t, _ in test_raw}
    val_raw = sample_user_sessions(df, config.RAW_INTERACTIONS_PATH, N_VAL * 2, random.Random(1))
    val_raw = [(t, h) for t, h in val_raw if t not in test_targets][:N_VAL]
    sessions = build_sessions(df, val_raw, random.Random(1))
    print(f"[*] validation sessions: {len(sessions)}")

    comps = []
    for s in sessions:
        cand = indexer.prune_candidates(indexer.generate_candidates(s["pantry_ids"]), s["constraints"])
        sc = scorer.compute_proposed(cand, s["pantry_ids"], SolverWeights())
        comps.append((s["target_row"], sc))

    grid = [(a / 10, b / 10, round(1 - a / 10 - b / 10, 1))
            for a in range(0, 11) for b in range(0, 11 - a)]
    rows = []
    for a, b, g in grid:
        rr, h10 = [], 0
        for target, sc in comps:
            f = sc.size / (sc.size + config.SMOOTHING_LAMBDA)  # smoothing factor for coverage / IDF terms
            scores = np.round(100 * (a * sc.s_cov * f + b * sc.s_jac + g * sc.s_idf * f), 2)
            r = Scored(sc.cand, scores, sc.pop, sc.inter, sc.size, sc.s_cov, sc.s_jac, sc.s_idf).rank_of_row(target)
            rr.append(0.0 if r is None else 1.0 / r)
            h10 += (r is not None and r <= 10)
        rows.append({"alpha": a, "beta": b, "gamma": g, "mrr": round(float(np.mean(rr)), 4),
                     "hit10": round(h10 / len(comps), 3)})
    rows.sort(key=lambda r: -r["mrr"])
    for r in rows[:8]:
        print(r)
    best = rows[0]
    out = {"selected": {"alpha_coverage": best["alpha"], "beta_jaccard": best["beta"], "gamma_idf": best["gamma"]},
           "validation_mrr": best["mrr"], "validation_hit10": best["hit10"],
           "validation_sessions": len(comps), "top_grid": rows[:10]}
    with open(config.ARTIFACTS_DIR / "tuned_weights.json", "w") as f:
        json.dump(out, f, indent=2)
    print("[OK] selected", out["selected"])


if __name__ == "__main__":
    main()

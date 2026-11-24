"""
Weight sensitivity sweep for the proposed solver on a validation split.

Validation sessions use seed 1 and exclude every target in the seed-42 test sessions used by
run_evaluation.py. Each (alpha, beta, gamma) on a 0.1 grid is scored by MRR; the result is
written to artifacts/tuned_weights.json for reference only. The reported benchmark keeps the
default weights.

Usage:  python backend/scripts/tune_weights.py
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from backend.app import config  # noqa: E402
from backend.app.artifacts import build_engines, load_artifacts  # noqa: E402
from backend.app.engine.scorer import Scored  # noqa: E402
from backend.app.schemas import SolverWeights  # noqa: E402
from backend.scripts.run_evaluation import (  # noqa: E402
    EVAL_COLUMNS, build_sessions, sample_user_histories)

N_VALIDATION = 300
TEST_SEED, VALIDATION_SEED = 42, 1


def weight_grid():
    return [(a / 10, b / 10, round(1 - a / 10 - b / 10, 1))
            for a in range(11) for b in range(11 - a)]


def main() -> None:
    art = load_artifacts(columns=EVAL_COLUMNS)
    engines = build_engines(art)
    recipes = art.recipes

    test_pairs = sample_user_histories(recipes, config.RAW_INTERACTIONS_PATH, 1000, random.Random(TEST_SEED))
    test_targets = {t for t, _ in test_pairs}
    val_pairs = sample_user_histories(recipes, config.RAW_INTERACTIONS_PATH, N_VALIDATION * 2,
                                      random.Random(VALIDATION_SEED))
    val_pairs = [(t, h) for t, h in val_pairs if t not in test_targets][:N_VALIDATION]
    sessions = build_sessions(recipes, val_pairs, random.Random(VALIDATION_SEED))
    print(f"[*] Validation sessions: {len(sessions)}")

    # Score components do not depend on the weights, so compute them once per session
    components = []
    for s in sessions:
        feasible = engines.indexer.prune_candidates(
            engines.indexer.generate_candidates(s["pantry_ids"]), s["constraints"])
        components.append((s["target_row"], engines.scorer.compute_proposed(feasible, s["pantry_ids"],
                                                                             SolverWeights())))

    rows = []
    for a, b, g in weight_grid():
        reciprocal_ranks, hits = [], 0
        for target, sc in components:
            smooth = sc.size / (sc.size + config.SMOOTHING_LAMBDA)
            scores = np.round(100 * (a * sc.s_cov * smooth + b * sc.s_jac + g * sc.s_idf * smooth), 2)
            rank = Scored(sc.cand, scores, sc.pop, sc.inter, sc.size,
                          sc.s_cov, sc.s_jac, sc.s_idf).rank_of_row(target)
            reciprocal_ranks.append(0.0 if rank is None else 1.0 / rank)
            hits += rank is not None and rank <= 10
        rows.append({"alpha": a, "beta": b, "gamma": g,
                     "mrr": round(float(np.mean(reciprocal_ranks)), 4),
                     "hit10": round(hits / len(components), 3)})

    rows.sort(key=lambda r: -r["mrr"])
    for r in rows[:5]:
        print(r)
    best = rows[0]
    out = {
        "selected": {"alpha_coverage": best["alpha"], "beta_jaccard": best["beta"], "gamma_idf": best["gamma"]},
        "validation_mrr": best["mrr"],
        "validation_hit10": best["hit10"],
        "validation_sessions": len(components),
        "top_grid": rows[:10],
    }
    with open(config.TUNED_WEIGHTS_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[OK] Best weights {out['selected']} written to {config.TUNED_WEIGHTS_PATH}")


if __name__ == "__main__":
    main()

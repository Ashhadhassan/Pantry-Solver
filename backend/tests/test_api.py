"""
Unit and Integration Test Suite for Pantry Constraint Solver Engine.
Tests:
- Inverted Index Candidate Generation & Pruning
- Proposed Set-Theoretic & IDF Scoring Formula
- Three Baseline Algorithms (TF-IDF Cosine, Jaccard, Popularity)
- Deterministic Explanation Ledger Engine (Rarity Tiers & Penalty Attribution)
- Pydantic Schema Validations
"""

import sys
import pickle
import json
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

# Ensure root is in path
root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from backend.app import config
from backend.app.schemas import (
    UserConstraints,
    SolverWeights,
    RecommendationRequest,
    AutocompleteResponse
)
from backend.app.engine.indexer import CandidateIndexer
from backend.app.engine.scorer import RecipeScorer
from backend.app.engine.explainer import ExplanationEngine


@pytest.fixture(scope="module")
def engine_fixtures():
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
    explainer = ExplanationEngine(
        id_to_name=id_to_name,
        idf_dict=idf_dict,
        q33_idf=vocab["metadata"]["q33_idf"],
        q66_idf=vocab["metadata"]["q66_idf"]
    )
    return {
        "df": df_recipes,
        "vocab": vocab,
        "indexer": indexer,
        "scorer": scorer,
        "explainer": explainer
    }


def test_candidate_generation_and_pruning(engine_fixtures):
    indexer = engine_fixtures["indexer"]
    pantry = ["chicken breast", "garlic", "olive oil"]
    pantry_ids, _ = indexer.resolve_pantry_ids(pantry)
    assert len(pantry_ids) == 3

    # Candidate union
    c_0 = indexer.generate_candidates(pantry_ids)
    assert len(c_0) > 0

    # Pruning constraints
    constraints = UserConstraints(
        max_minutes=30,
        max_calories=500.0,
        min_protein_pdv=15.0,
        exclude_allergens=["dairy"]
    )
    c_pruned = indexer.prune_candidates(c_0, constraints)
    assert len(c_pruned) <= len(c_0)

    # Verify pruned candidates obey all boundaries
    df = engine_fixtures["df"].iloc[c_pruned]
    assert (df["minutes"] <= 30).all()
    assert (df["calories"] <= 500.0).all()
    assert (df["protein_pdv"] >= 15.0).all()
    assert (~df["contains_dairy"]).all()


def test_proposed_solver_scoring(engine_fixtures):
    indexer = engine_fixtures["indexer"]
    scorer = engine_fixtures["scorer"]

    pantry = ["chicken breast", "garlic", "olive oil", "lemon juice", "salt", "black pepper"]
    pantry_ids, _ = indexer.resolve_pantry_ids(pantry)
    c_0 = indexer.generate_candidates(pantry_ids)

    weights = SolverWeights(alpha_coverage=0.35, beta_jaccard=0.15, gamma_idf=0.50)
    ranked = scorer.score_proposed_solver(c_0, pantry_ids, weights)

    assert len(ranked) > 0
    # Top score is in [0, 100]
    for r in ranked:
        assert 0.0 <= r["match_score"] <= 100.0
        assert 0.0 <= r["score_breakdown"].coverage_ratio <= 1.0
        assert 0.0 <= r["score_breakdown"].jaccard_similarity <= 1.0
        assert 0.0 <= r["score_breakdown"].idf_retention_score <= 1.0

    # Check descending order
    scores = [r["match_score"] for r in ranked]
    assert scores == sorted(scores, reverse=True)


def test_baselines(engine_fixtures):
    indexer = engine_fixtures["indexer"]
    scorer = engine_fixtures["scorer"]

    pantry = ["garlic", "olive oil"]
    pantry_ids, _ = indexer.resolve_pantry_ids(pantry)
    c_0 = indexer.generate_candidates(pantry_ids)

    # Baseline 1: TF-IDF Cosine
    b1 = scorer.score_baseline_tfidf_cosine(c_0, pantry_ids)
    assert len(b1) > 0
    assert 0.0 <= b1[0]["match_score"] <= 100.0

    # Baseline 2: Unweighted Jaccard
    b2 = scorer.score_baseline_unweighted_jaccard(c_0, pantry_ids)
    assert len(b2) > 0
    assert 0.0 <= b2[0]["match_score"] <= 100.0

    # Baseline 3: Bayesian Popularity
    b3 = scorer.score_baseline_popularity(c_0, pantry_ids)
    assert len(b3) > 0
    assert 0.0 <= b3[0]["match_score"] <= 100.0


def test_explanation_ledger(engine_fixtures):
    indexer = engine_fixtures["indexer"]
    scorer = engine_fixtures["scorer"]
    explainer = engine_fixtures["explainer"]

    pantry = ["chicken breast", "garlic", "olive oil", "lemon juice", "salt", "black pepper"]
    pantry_ids, _ = indexer.resolve_pantry_ids(pantry)
    c_0 = indexer.generate_candidates(pantry_ids)

    weights = SolverWeights(alpha_coverage=0.35, beta_jaccard=0.15, gamma_idf=0.50)
    ranked = scorer.score_proposed_solver(c_0, pantry_ids, weights)
    top = ranked[0]

    constraints = UserConstraints(max_minutes=45, max_calories=600.0, exclude_allergens=["dairy"])
    ledger = explainer.build_ledger(
        recipe_row=top["recipe_row"],
        matched_ids=top["matched_ids"],
        missing_ids=top["missing_ids"],
        match_score=top["match_score"],
        weights=weights,
        constraints=constraints
    )

    assert "% Match:" in ledger.summary_text
    assert len(ledger.constraint_checks) == 4
    for check in ledger.constraint_checks:
        assert isinstance(check.passed, bool)

    # Verify missing item tier classification and penalties
    for item in ledger.missing_ingredients:
        assert item.tier in ["Common Staple", "Standard Ingredient", "Specialty Ingredient"]
        assert item.score_penalty_pct < 0.0


def test_unrecognized_ingredients_detection(engine_fixtures):
    indexer = engine_fixtures["indexer"]
    pantry = ["chicken breast", "garlic", "dragonfruit_unrecognized"]
    pantry_ids, unrecognized = indexer.resolve_pantry_ids(pantry)
    assert len(pantry_ids) == 2
    assert unrecognized == ["dragonfruit_unrecognized"]


def _brute_proposed(df, idf_dict, cand, pantry_ids, w, lam=0.0, idf_j=False):
    """Reference (slow, loop-based) implementation of the proposed score."""
    tot = w.alpha_coverage + w.beta_jaccard + w.gamma_idf
    a, b, g = w.alpha_coverage / tot, w.beta_jaccard / tot, w.gamma_idf / tot
    P = set(pantry_ids)
    out = {}
    for idx in cand:
        R = set(df.iloc[int(idx)]["ingredient_ids"])
        if not R:
            continue
        I, U = P & R, P | R
        ridf = sum(idf_dict.get(i, 1.0) for i in R)
        cov = len(I) / (len(R) + lam)
        iidf = sum(idf_dict.get(i, 1.0) for i in I)
        if idf_j:
            uidf = sum(idf_dict.get(i, 1.0) for i in U)
            jac = iidf / uidf
        else:
            jac = len(I) / len(U)
        idf = iidf / (ridf + lam * ridf / len(R))
        out[int(idx)] = round(100 * (a * cov + b * jac + g * idf), 2)
    return out


def test_vectorized_scorer_matches_bruteforce(engine_fixtures):
    indexer = engine_fixtures["indexer"]
    scorer = engine_fixtures["scorer"]
    pantry_ids, _ = indexer.resolve_pantry_ids(["garlic", "olive oil", "chicken breast", "lemon juice"])
    cand = indexer.generate_candidates(pantry_ids)[:400]
    w = SolverWeights(alpha_coverage=0.35, beta_jaccard=0.15, gamma_idf=0.50)
    for lam, idfj in ((0.0, False), (3.0, False), (3.0, True)):
        sc = scorer.compute_proposed(cand, pantry_ids, w, smoothing=lam, idf_jaccard=idfj)
        ref = _brute_proposed(engine_fixtures["df"], scorer.idf_dict, cand, pantry_ids, w, lam, idfj)
        assert len(sc) == len(ref)
        for row, s in zip(sc.cand, sc.scores):
            assert abs(ref[int(row)] - s) < 0.02  # float32 accumulation tolerance


def test_smoothing_reduces_small_recipe_bias(engine_fixtures):
    """A fully covered 2-ingredient recipe must not outrank a well-covered larger recipe by default."""
    indexer = engine_fixtures["indexer"]
    scorer = engine_fixtures["scorer"]
    pantry_ids, _ = indexer.resolve_pantry_ids(
        ["garlic", "olive oil", "onion", "salt", "chicken breast", "lemon juice", "black pepper", "parsley"])
    cand = indexer.generate_candidates(pantry_ids)
    w = SolverWeights()
    def mean_top_size(lam):
        sc = scorer.compute_proposed(cand, pantry_ids, w, smoothing=lam)
        return float(np.mean(scorer.size[sc.top_rows(20)]))
    assert mean_top_size(3.0) > mean_top_size(0.0)


def test_ranking_is_deterministic_and_rank_of_consistent(engine_fixtures):
    indexer = engine_fixtures["indexer"]
    scorer = engine_fixtures["scorer"]
    pantry_ids, _ = indexer.resolve_pantry_ids(["garlic", "olive oil", "chicken breast"])
    cand = indexer.generate_candidates(pantry_ids)
    w = SolverWeights()
    sc = scorer.compute_proposed(cand, pantry_ids, w)
    full = sc.cand[sc.order(None)]
    assert np.array_equal(full[:25], sc.top_rows(25))
    assert np.array_equal(full, sc.cand[sc.order(None)])
    for r in (1, 7, 25):
        assert sc.rank_of_row(int(full[r - 1])) == r


def test_pruned_results_satisfy_all_constraints_end_to_end(engine_fixtures):
    indexer = engine_fixtures["indexer"]
    scorer = engine_fixtures["scorer"]
    pantry_ids, _ = indexer.resolve_pantry_ids(["egg", "flour", "milk", "butter", "sugar"])
    cons = UserConstraints(max_minutes=45, max_calories=450.0, min_protein_pdv=5.0,
                           exclude_allergens=["nuts", "soy"])
    cand = indexer.prune_candidates(indexer.generate_candidates(pantry_ids), cons)
    top = scorer.score_proposed_solver(cand, pantry_ids, SolverWeights(), limit=20)
    assert top
    for t in top:
        r = t["recipe_row"]
        assert r["minutes"] <= 45 and r["calories"] <= 450.0 and r["protein_pdv"] >= 5.0
        assert not r["contains_nuts"] and not r["contains_soy"]

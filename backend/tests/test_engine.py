"""Candidate generation, pruning, scoring, ranking and ledgers on the built artifacts."""

import numpy as np
import pytest

from backend.app.schemas import SolverWeights, UserConstraints

CHICKEN_PANTRY = ["chicken breast", "garlic", "olive oil", "lemon juice", "salt", "black pepper"]
TIERS = {"Common Staple", "Standard Ingredient", "Specialty Ingredient"}


def _ids(indexer, names):
    ids, _ = indexer.resolve_pantry_ids(names)
    return ids


def test_candidate_generation_and_pruning(indexer, artifacts):
    ids = _ids(indexer, ["chicken breast", "garlic", "olive oil"])
    assert len(ids) == 3
    candidates = indexer.generate_candidates(ids)
    assert len(candidates) > 0

    cons = UserConstraints(max_minutes=30, max_calories=500.0, min_protein_pdv=15.0,
                           exclude_allergens=["dairy"])
    pruned = indexer.prune_candidates(candidates, cons)
    assert 0 < len(pruned) <= len(candidates)
    rows = artifacts.recipes.iloc[pruned]
    assert (rows["minutes"] <= 30).all()
    assert (rows["calories"] <= 500.0).all()
    assert (rows["protein_pdv"] >= 15.0).all()
    assert (~rows["contains_dairy"]).all()


def test_non_positive_limits_are_ignored(indexer):
    candidates = indexer.generate_candidates(_ids(indexer, ["garlic"]))
    cons = UserConstraints(max_minutes=0, max_calories=0, min_protein_pdv=0)
    assert np.array_equal(indexer.prune_candidates(candidates, cons), candidates)


def test_unrecognized_ingredients(indexer):
    ids, unrecognized = indexer.resolve_pantry_ids(["chicken breast", "garlic", "dragonfruit_xyz"])
    assert len(ids) == 2
    assert unrecognized == ["dragonfruit_xyz"]


def test_proposed_scores_are_bounded_and_sorted(indexer, scorer):
    ids = _ids(indexer, CHICKEN_PANTRY)
    ranked = scorer.score_proposed_solver(indexer.generate_candidates(ids), ids, SolverWeights())
    assert ranked
    for r in ranked:
        b = r["score_breakdown"]
        assert 0.0 <= r["match_score"] <= 100.0
        assert 0.0 <= b.coverage_ratio <= 1.0
        assert 0.0 <= b.jaccard_similarity <= 1.0
        assert 0.0 <= b.idf_retention_score <= 1.0
    scores = [r["match_score"] for r in ranked]
    assert scores == sorted(scores, reverse=True)


def test_baselines_return_results(indexer, scorer):
    ids = _ids(indexer, ["garlic", "olive oil"])
    candidates = indexer.generate_candidates(ids)
    for algo in ("tfidf_cosine", "unweighted_jaccard", "popularity"):
        ranked = scorer.rank(algo, candidates, ids)
        assert ranked, algo
        assert 0.0 <= ranked[0]["match_score"] <= 100.0


def _brute_force_proposed(recipes, idf, candidates, pantry_ids, w, lam, idf_jaccard):
    """Slow, loop-based reference implementation of the proposed score."""
    total = w.alpha_coverage + w.beta_jaccard + w.gamma_idf
    a, b, g = w.alpha_coverage / total, w.beta_jaccard / total, w.gamma_idf / total
    pantry = set(pantry_ids)
    out = {}
    for row in candidates:
        recipe = set(recipes.iloc[int(row)]["ingredient_ids"])
        if not recipe:
            continue
        inter, union = pantry & recipe, pantry | recipe
        recipe_idf = sum(idf.get(i, 1.0) for i in recipe)
        inter_idf = sum(idf.get(i, 1.0) for i in inter)
        cov = len(inter) / (len(recipe) + lam)
        if idf_jaccard:
            jac = inter_idf / sum(idf.get(i, 1.0) for i in union)
        else:
            jac = len(inter) / len(union)
        ret = inter_idf / (recipe_idf + lam * recipe_idf / len(recipe))
        out[int(row)] = round(100 * (a * cov + b * jac + g * ret), 2)
    return out


def test_vectorized_scorer_matches_brute_force(indexer, scorer, artifacts):
    ids = _ids(indexer, ["garlic", "olive oil", "chicken breast", "lemon juice"])
    candidates = indexer.generate_candidates(ids)[:400]
    w = SolverWeights()
    for lam, idf_jaccard in ((0.0, False), (3.0, False), (3.0, True)):
        sc = scorer.compute_proposed(candidates, ids, w, smoothing=lam, idf_jaccard=idf_jaccard)
        ref = _brute_force_proposed(artifacts.recipes, scorer.idf_dict, candidates, ids, w,
                                    lam, idf_jaccard)
        assert len(sc) == len(ref)
        for row, score in zip(sc.cand, sc.scores):
            assert abs(ref[int(row)] - score) < 0.02  # float32 accumulation tolerance


def test_smoothing_reduces_small_recipe_bias(indexer, scorer, artifacts):
    if len(artifacts.recipes) < 1000:
        pytest.skip("needs the full Food.com corpus; the synthetic sample is too small to show the effect")
    ids = _ids(indexer, CHICKEN_PANTRY + ["onion", "parsley"])
    candidates = indexer.generate_candidates(ids)

    def mean_top_size(lam):
        sc = scorer.compute_proposed(candidates, ids, SolverWeights(), smoothing=lam)
        return float(np.mean(scorer.size[sc.top_rows(20)]))

    assert mean_top_size(3.0) > mean_top_size(0.0)


def test_ranking_is_deterministic(indexer, scorer):
    ids = _ids(indexer, ["garlic", "olive oil", "chicken breast"])
    sc = scorer.compute_proposed(indexer.generate_candidates(ids), ids, SolverWeights())
    full = sc.cand[sc.order(None)]
    assert np.array_equal(full[:25], sc.top_rows(25))
    for rank in (1, 7, 25):
        assert sc.rank_of_row(int(full[rank - 1])) == rank


def test_results_satisfy_all_constraints(indexer, scorer):
    ids = _ids(indexer, ["egg", "flour", "milk", "butter", "sugar"])
    cons = UserConstraints(max_minutes=45, max_calories=450.0, min_protein_pdv=5.0,
                           exclude_allergens=["nuts", "soy"])
    feasible = indexer.prune_candidates(indexer.generate_candidates(ids), cons)
    top = scorer.score_proposed_solver(feasible, ids, SolverWeights(), limit=20)
    assert top
    for t in top:
        r = t["recipe_row"]
        assert r["minutes"] <= 45 and r["calories"] <= 450.0 and r["protein_pdv"] >= 5.0
        assert not r["contains_nuts"] and not r["contains_soy"]


def test_explanation_ledger(indexer, scorer, explainer):
    ids = _ids(indexer, CHICKEN_PANTRY)
    top = scorer.score_proposed_solver(indexer.generate_candidates(ids), ids, SolverWeights())[0]
    ledger = explainer.build_ledger(
        recipe_row=top["recipe_row"],
        matched_ids=top["matched_ids"],
        missing_ids=top["missing_ids"],
        match_score=top["match_score"],
        weights=SolverWeights(),
        constraints=UserConstraints(max_minutes=45, max_calories=600.0, exclude_allergens=["dairy"]),
    )
    assert "% Match:" in ledger.summary_text
    assert [c.constraint for c in ledger.constraint_checks] == [
        "Prep Time", "Calories", "Protein PDV", "Allergens"]
    for item in ledger.missing_ingredients:
        assert item.tier in TIERS
        assert item.score_penalty_pct < 0.0

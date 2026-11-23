"""
Recommendation & Constraint Solver API Routes.
Matches Section 5.3 of the System Implementation Document.
"""

import time
from fastapi import APIRouter, Request, HTTPException
from backend.app.schemas import (
    RecommendationRequest,
    RecommendationResponse,
    RecommendationMetadata,
    RecipeRecommendation,
    NutritionInfo
)

router = APIRouter(tags=["Recommendation"])


@router.post("/recommend", response_model=RecommendationResponse)
async def recommend_recipes(
    payload: RecommendationRequest,
    request: Request
):
    """
    Executes candidate generation, hard constraint pruning, algorithm scoring,
    and deterministic explanation ledger generation.
    """
    t_start = time.perf_counter()

    indexer = request.app.state.indexer
    scorer = request.app.state.scorer
    explainer = request.app.state.explainer

    pantry_ids, unrecognized = indexer.resolve_pantry_ids(payload.pantry)

    # 1. Candidate Generation
    c_0 = indexer.generate_candidates(pantry_ids)
    total_indexed = int(c_0.size)

    # 2. Hard Constraint Pruning
    c_pruned = indexer.prune_candidates(c_0, payload.constraints)
    candidates_after_constraints = int(c_pruned.size)

    # 3. Algorithm Scoring
    algo = payload.algorithm.lower().strip()
    if algo == "proposed_idf_solver":
        ranked = scorer.score_proposed_solver(c_pruned, pantry_ids, payload.weights, limit=payload.top_k)
    elif algo == "tfidf_cosine":
        ranked = scorer.score_baseline_tfidf_cosine(c_pruned, pantry_ids, limit=payload.top_k)
    elif algo == "unweighted_jaccard":
        ranked = scorer.score_baseline_unweighted_jaccard(c_pruned, pantry_ids, limit=payload.top_k)
    elif algo == "popularity":
        ranked = scorer.score_baseline_popularity(c_pruned, pantry_ids, limit=payload.top_k)
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown algorithm '{payload.algorithm}'. Choose from: 'proposed_idf_solver', 'tfidf_cosine', 'unweighted_jaccard', 'popularity'."
        )

    # Slice top_k
    top_candidates = ranked[:payload.top_k]

    # 4. Deterministic Ledger Generation for Top Recommendations
    recommendations = []
    for item in top_candidates:
        row = item["recipe_row"]

        # If baseline was used, compute matched and missing IDs for the ledger
        matched_ids = item.get("matched_ids", [])
        missing_ids = item.get("missing_ids", [])
        if not matched_ids and not missing_ids and "ingredient_ids" in row:
            r_set = set(row["ingredient_ids"])
            p_set = set(pantry_ids)
            matched_ids = list(r_set.intersection(p_set))
            missing_ids = list(r_set - p_set)

        ledger = explainer.build_ledger(
            recipe_row=row,
            matched_ids=matched_ids,
            missing_ids=missing_ids,
            match_score=item["match_score"],
            weights=payload.weights,
            constraints=payload.constraints
        )

        nutrition = NutritionInfo(
            calories=float(row.get("calories", 0.0)),
            total_fat_pdv=float(row.get("total_fat_pdv", 0.0)),
            sugar_pdv=float(row.get("sugar_pdv", 0.0)),
            sodium_pdv=float(row.get("sodium_pdv", 0.0)),
            protein_pdv=float(row.get("protein_pdv", 0.0)),
            saturated_fat_pdv=float(row.get("saturated_fat_pdv", 0.0)),
            carbs_pdv=float(row.get("carbs_pdv", 0.0))
        )

        steps = row.get("steps", [])
        if isinstance(steps, str):
            steps = [steps]
        elif hasattr(steps, "tolist"):
            steps = steps.tolist()

        recommendations.append(RecipeRecommendation(
            recipe_id=item["recipe_id"],
            name=str(row.get("name", f"Recipe {item['recipe_id']}")),
            minutes=int(row.get("minutes", 0)),
            match_score=item["match_score"],
            score_breakdown=item["score_breakdown"],
            nutrition=nutrition,
            ledger=ledger,
            steps=list(steps)
        ))

    t_end = time.perf_counter()
    execution_time_ms = round((t_end - t_start) * 1000.0, 2)

    return RecommendationResponse(
        metadata=RecommendationMetadata(
            algorithm_used=payload.algorithm,
            total_candidates_indexed=total_indexed,
            candidates_after_constraints=candidates_after_constraints,
            execution_time_ms=execution_time_ms,
            unrecognized_ingredients=unrecognized
        ),
        recommendations=recommendations
    )

"""POST /recommend: candidate generation, pruning, scoring and ledgers in one call."""

import time

from fastapi import APIRouter, HTTPException, Request

from backend.app import config
from backend.app.schemas import (
    NutritionInfo,
    RecipeRecommendation,
    RecommendationMetadata,
    RecommendationRequest,
    RecommendationResponse,
)

router = APIRouter(tags=["Recommendation"])

NUTRITION_FIELDS = ("calories", "total_fat_pdv", "sugar_pdv", "sodium_pdv",
                    "protein_pdv", "saturated_fat_pdv", "carbs_pdv")


@router.post("/recommend", response_model=RecommendationResponse)
async def recommend_recipes(payload: RecommendationRequest, request: Request):
    t_start = time.perf_counter()
    state = request.app.state

    algo = payload.algorithm.lower().strip()
    if algo not in config.ALGORITHMS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown algorithm '{payload.algorithm}'. Choose from: {', '.join(config.ALGORITHMS)}.",
        )

    pantry_ids, unrecognized = state.indexer.resolve_pantry_ids(payload.pantry)
    candidates = state.indexer.generate_candidates(pantry_ids)
    feasible = state.indexer.prune_candidates(candidates, payload.constraints)
    ranked = state.scorer.rank(algo, feasible, pantry_ids, payload.weights, limit=payload.top_k)

    recommendations = []
    for item in ranked:
        row = item["recipe_row"]
        steps = row.get("steps", [])
        steps = [steps] if isinstance(steps, str) else list(steps)
        recommendations.append(RecipeRecommendation(
            recipe_id=item["recipe_id"],
            name=str(row.get("name", f"Recipe {item['recipe_id']}")),
            minutes=int(row.get("minutes", 0)),
            match_score=item["match_score"],
            score_breakdown=item["score_breakdown"],
            nutrition=NutritionInfo(**{f: float(row.get(f, 0.0)) for f in NUTRITION_FIELDS}),
            ledger=state.explainer.build_ledger(
                recipe_row=row,
                matched_ids=item["matched_ids"],
                missing_ids=item["missing_ids"],
                match_score=item["match_score"],
                weights=payload.weights,
                constraints=payload.constraints,
            ),
            steps=steps,
        ))

    return RecommendationResponse(
        metadata=RecommendationMetadata(
            algorithm_used=algo,
            total_candidates_indexed=int(candidates.size),
            candidates_after_constraints=int(feasible.size),
            execution_time_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            unrecognized_ingredients=unrecognized,
        ),
        recommendations=recommendations,
    )

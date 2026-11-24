"""GET /health and GET /evaluation/summary."""

import json

from fastapi import APIRouter, HTTPException, Request

from backend.app import config
from backend.app.schemas import EvaluationSummaryResponse, HealthResponse

router = APIRouter(tags=["Diagnostics & Evaluation"])


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    total_recipes = len(getattr(request.app.state, "recipes_df", []))
    total_vocab = len(getattr(request.app.state, "name_to_id", {}))
    return HealthResponse(
        status="healthy",
        total_recipes=total_recipes,
        total_vocabulary=total_vocab,
        artifacts_ready=total_recipes > 0 and total_vocab > 0,
    )


@router.get("/evaluation/summary", response_model=EvaluationSummaryResponse)
async def get_evaluation_summary():
    """Offline benchmark of the proposed solver against the three baselines."""
    if not config.EVALUATION_REPORT_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No evaluation report found. Run: python backend/scripts/run_evaluation.py",
        )
    with open(config.EVALUATION_REPORT_PATH, "r", encoding="utf-8") as f:
        return EvaluationSummaryResponse(**json.load(f))

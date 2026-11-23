"""
Evaluation and System Diagnostics API Routes.
Matches Section 5.1 and Section 5.4 of the System Implementation Document.
"""

import json
from pathlib import Path
from fastapi import APIRouter, Request, HTTPException
from backend.app.schemas import HealthResponse, EvaluationSummaryResponse
from backend.app import config

router = APIRouter(tags=["Diagnostics & Evaluation"])


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    """
    Section 5.1: Health check returning server status, loaded recipes, and vocabulary.
    """
    total_recipes = len(request.app.state.recipes_df) if hasattr(request.app.state, "recipes_df") else 0
    total_vocab = len(request.app.state.name_to_id) if hasattr(request.app.state, "name_to_id") else 0

    return HealthResponse(
        status="healthy",
        total_recipes=total_recipes,
        total_vocabulary=total_vocab,
        artifacts_ready=total_recipes > 0 and total_vocab > 0
    )


@router.get("/evaluation/summary", response_model=EvaluationSummaryResponse)
async def get_evaluation_summary():
    """
    Section 5.4: Returns offline evaluation benchmark metrics comparing the
    Proposed Solver against the 3 baselines across simulated sessions.
    """
    eval_path = config.EVALUATION_REPORT_PATH

    if not eval_path.exists():
        raise HTTPException(
            status_code=404,
            detail="No evaluation report found. Run: python backend/scripts/run_evaluation.py"
        )

    with open(eval_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return EvaluationSummaryResponse(**data)

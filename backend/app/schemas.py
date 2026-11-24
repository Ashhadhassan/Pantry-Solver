"""Pydantic request and response models for the REST API."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from backend.app import config


# ---------------------------------------------------------------------------
# Autocomplete Schemas
# ---------------------------------------------------------------------------

class AutocompleteIngredient(BaseModel):
    id: int
    name: str
    recipe_count: int
    idf: float
    tier: str


class AutocompleteResponse(BaseModel):
    query: str
    results: List[AutocompleteIngredient]


# ---------------------------------------------------------------------------
# Recommendation Request Schemas
# ---------------------------------------------------------------------------

class UserConstraints(BaseModel):
    max_minutes: Optional[int] = Field(default=None, description="Maximum preparation time in minutes")
    max_calories: Optional[float] = Field(default=None, description="Maximum calories per serving")
    min_protein_pdv: Optional[float] = Field(default=None, description="Minimum protein % Daily Value")
    exclude_allergens: List[str] = Field(
        default_factory=list,
        description="List of allergens to exclude: dairy, gluten, nuts, eggs, shellfish, soy"
    )


class SolverWeights(BaseModel):
    alpha_coverage: float = Field(default=config.DEFAULT_ALPHA_COVERAGE, ge=0.0, le=1.0,
                                  description="Pantry coverage weight")
    beta_jaccard: float = Field(default=config.DEFAULT_BETA_JACCARD, ge=0.0, le=1.0,
                                description="Jaccard similarity weight")
    gamma_idf: float = Field(default=config.DEFAULT_GAMMA_IDF, ge=0.0, le=1.0,
                             description="IDF retention weight")


class RecommendationRequest(BaseModel):
    pantry: List[str] = Field(..., description="Active session pantry items")
    constraints: Optional[UserConstraints] = Field(default_factory=UserConstraints)
    algorithm: str = Field(
        default="proposed_idf_solver",
        description="Algorithm choice: 'proposed_idf_solver', 'tfidf_cosine', 'unweighted_jaccard', 'popularity'"
    )
    weights: Optional[SolverWeights] = Field(default_factory=SolverWeights)
    top_k: int = Field(default=10, ge=1, le=100)


# ---------------------------------------------------------------------------
# Recommendation Response & Ledger Schemas
# ---------------------------------------------------------------------------

class ScoreBreakdown(BaseModel):
    coverage_ratio: float
    jaccard_similarity: float
    idf_retention_score: float
    popularity_bayesian: float
    pantry_idf_total: float = 0.0  # IDF summed over the whole pantry (used by the what-if simulator)
    smoothing_lambda: float = 0.0  # non-zero only for the proposed solver


class NutritionInfo(BaseModel):
    calories: float
    total_fat_pdv: float
    sugar_pdv: float
    sodium_pdv: float
    protein_pdv: float
    saturated_fat_pdv: float
    carbs_pdv: float


class MatchedIngredient(BaseModel):
    name: str
    idf: float


class MissingIngredient(BaseModel):
    name: str
    idf: float
    tier: str
    score_penalty_pct: float


class ConstraintCheck(BaseModel):
    constraint: str
    actual: str
    limit: str
    passed: bool


class RecipeLedger(BaseModel):
    summary_text: str
    matched_ingredients: List[MatchedIngredient]
    missing_ingredients: List[MissingIngredient]
    constraint_checks: List[ConstraintCheck]


class RecipeRecommendation(BaseModel):
    recipe_id: int
    name: str
    minutes: int
    match_score: float
    score_breakdown: ScoreBreakdown
    nutrition: NutritionInfo
    ledger: RecipeLedger
    steps: List[str]


class RecommendationMetadata(BaseModel):
    algorithm_used: str
    total_candidates_indexed: int
    candidates_after_constraints: int
    execution_time_ms: float
    unrecognized_ingredients: List[str] = Field(
        default_factory=list,
        description="Pantry items not recognized in the canonical vocabulary"
    )


class RecommendationResponse(BaseModel):
    metadata: RecommendationMetadata
    recommendations: List[RecipeRecommendation]


# ---------------------------------------------------------------------------
# Health & Evaluation Schemas
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    total_recipes: int
    total_vocabulary: int
    artifacts_ready: bool


class EvaluationMetricDetail(BaseModel):
    hit_at_5: float
    hit_at_10: float
    mrr: float
    mmic_at_5: float
    mmic_at_10: float
    cvr: float


class EvaluationSummaryResponse(BaseModel):
    total_simulated_sessions: int
    algorithms: Dict[str, EvaluationMetricDetail]
    parameters: Dict[str, Any]

/**
 * TypeScript interfaces matching backend FastAPI Pydantic schemas.
 * Corresponds to Section 5 of the System Implementation Document.
 */

export interface AutocompleteIngredient {
  id: number;
  name: string;
  recipe_count: number;
  idf: number;
  tier: "Common Staple" | "Standard Ingredient" | "Specialty Ingredient";
}

export interface AutocompleteResponse {
  query: string;
  results: AutocompleteIngredient[];
}

export interface UserConstraints {
  max_minutes?: number | null;
  max_calories?: number | null;
  min_protein_pdv?: number | null;
  exclude_allergens: string[];
}

export interface SolverWeights {
  alpha_coverage: number;
  beta_jaccard: number;
  gamma_idf: number;
}

export type AlgorithmType =
  | "proposed_idf_solver"
  | "tfidf_cosine"
  | "unweighted_jaccard"
  | "popularity";

export interface RecommendationRequest {
  pantry: string[];
  constraints?: UserConstraints;
  algorithm?: AlgorithmType;
  weights?: SolverWeights;
  top_k?: number;
}

export interface ScoreBreakdown {
  coverage_ratio: number;
  jaccard_similarity: number;
  idf_retention_score: number;
  popularity_bayesian: number;
  pantry_idf_total?: number;
  smoothing_lambda?: number;
}

export interface NutritionInfo {
  calories: number;
  total_fat_pdv: number;
  sugar_pdv: number;
  sodium_pdv: number;
  protein_pdv: number;
  saturated_fat_pdv: number;
  carbs_pdv: number;
}

export interface MatchedIngredient {
  name: string;
  idf: number;
}

export interface MissingIngredient {
  name: string;
  idf: number;
  tier: "Common Staple" | "Standard Ingredient" | "Specialty Ingredient";
  score_penalty_pct: number;
}

export interface ConstraintCheck {
  constraint: string;
  actual: string;
  limit: string;
  passed: boolean;
}

export interface RecipeLedger {
  summary_text: string;
  matched_ingredients: MatchedIngredient[];
  missing_ingredients: MissingIngredient[];
  constraint_checks: ConstraintCheck[];
}

export interface RecipeRecommendation {
  recipe_id: number;
  name: string;
  minutes: number;
  match_score: number;
  score_breakdown: ScoreBreakdown;
  nutrition: NutritionInfo;
  ledger: RecipeLedger;
  steps: string[];
}

export interface RecommendationMetadata {
  algorithm_used: AlgorithmType;
  total_candidates_indexed: number;
  candidates_after_constraints: number;
  execution_time_ms: number;
  unrecognized_ingredients?: string[];
}

export interface RecommendationResponse {
  metadata: RecommendationMetadata;
  recommendations: RecipeRecommendation[];
}

export interface HealthResponse {
  status: string;
  total_recipes: number;
  total_vocabulary: number;
  artifacts_ready: boolean;
}

export interface EvaluationMetricDetail {
  hit_at_5: number;
  hit_at_10: number;
  mrr: number;
  mmic_at_5: number;
  mmic_at_10: number;
  cvr: number;
}

export interface EvaluationSummaryResponse {
  total_simulated_sessions: number;
  algorithms: Record<string, EvaluationMetricDetail>;
  parameters: Record<string, any>;
}

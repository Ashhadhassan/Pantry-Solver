import { RecipeRecommendation, SolverWeights } from "../types/api";

export interface ScoreParts {
  score: number;
  coverage: number;
  jaccard: number;
  idfRetention: number;
}

/**
 * Client-side copy of the proposed solver's score, used by the what-if simulator.
 * Mirrors backend/app/engine/scorer.py::compute_proposed:
 *   C = |P n R| / (|R| + lambda)
 *   J = IDF(P n R) / IDF(P u R)
 *   W = IDF(P n R) / (IDF(R) + lambda * meanIDF(R))
 * `bought` are missing ingredients the user pretends to have bought.
 */
export function proposedScore(
  recipe: RecipeRecommendation,
  weights: SolverWeights,
  bought: Set<string>,
): ScoreParts {
  const { ledger, score_breakdown } = recipe;
  const all = [...ledger.matched_ingredients, ...ledger.missing_ingredients];
  const n = all.length;
  if (n === 0) return { score: 100, coverage: 1, jaccard: 1, idfRetention: 1 };

  const total = weights.alpha_coverage + weights.beta_jaccard + weights.gamma_idf;
  const [alpha, beta, gamma] =
    total > 0
      ? [weights.alpha_coverage / total, weights.beta_jaccard / total, weights.gamma_idf / total]
      : [0.35, 0.15, 0.5];

  const boughtItems = ledger.missing_ingredients.filter((m) => bought.has(m.name));
  const matchedCount = ledger.matched_ingredients.length + boughtItems.length;
  const recipeIdf = all.reduce((s, i) => s + (i.idf || 1), 0);
  const boughtIdf = boughtItems.reduce((s, i) => s + (i.idf || 1), 0);
  const matchedIdf = ledger.matched_ingredients.reduce((s, i) => s + (i.idf || 1), 0) + boughtIdf;

  // Bought items were all missing from the pantry, so the pantry's IDF mass grows by exactly their IDF
  const pantryIdf = (score_breakdown.pantry_idf_total ?? 0) + boughtIdf;
  const unionIdf = pantryIdf + recipeIdf - matchedIdf;
  const lam = score_breakdown.smoothing_lambda ?? 0;

  const coverageSmooth = matchedCount / (n + lam);
  const jaccard = unionIdf > 0 ? matchedIdf / unionIdf : 0;
  const retentionDen = recipeIdf + (lam * recipeIdf) / n;
  const retentionSmooth = retentionDen > 0 ? matchedIdf / retentionDen : 0;

  return {
    score: Math.min(100, 100 * (alpha * coverageSmooth + beta * jaccard + gamma * retentionSmooth)),
    coverage: matchedCount / n,
    jaccard,
    idfRetention: recipeIdf > 0 ? matchedIdf / recipeIdf : 0,
  };
}

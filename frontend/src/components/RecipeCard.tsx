import React from "react";
import { RecipeRecommendation, AlgorithmType } from "../types/api";

interface RecipeCardProps {
  recipe: RecipeRecommendation;
  rank: number;
  algorithm: AlgorithmType;
  onOpenLedger: (recipe: RecipeRecommendation) => void;
}

export const RecipeCard: React.FC<RecipeCardProps> = ({
  recipe,
  rank,
  algorithm,
  onOpenLedger,
}) => {
  const { match_score, score_breakdown, nutrition, ledger } = recipe;
  const missingCount = ledger.missing_ingredients.length;

  const getScoreColor = (score: number) => {
    if (score >= 80) return "text-emerald-700 bg-emerald-50 border-emerald-300";
    if (score >= 60) return "text-amber-700 bg-amber-50 border-amber-300";
    return "text-slate-700 bg-slate-100 border-slate-300";
  };

  const getCookabilityBadge = (count: number) => {
    if (count === 0) {
      return (
        <span className="inline-flex items-center gap-1 text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-emerald-100 text-emerald-800 border border-emerald-300">
          🎉 Ready to Cook (0 Missing)
        </span>
      );
    }
    if (count === 1) {
      return (
        <span className="inline-flex items-center gap-1 text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-amber-100 text-amber-900 border border-amber-300">
          🛒 Missing 1 Item
        </span>
      );
    }
    if (count === 2) {
      return (
        <span className="inline-flex items-center gap-1 text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-orange-100 text-orange-900 border border-orange-300">
          🛒 Missing 2 Items
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 text-[11px] font-semibold px-2.5 py-0.5 rounded-full bg-slate-100 text-slate-700 border border-slate-200">
        🛍️ Missing {count} Items
      </span>
    );
  };

  return (
    <div className="bg-white rounded-2xl shadow-sm border border-slate-200 p-5 hover:shadow-md transition-all space-y-4">
      {/* Top Header */}
      <div className="flex items-start justify-between gap-3">
        <div className="space-y-1.5 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-black px-2 py-0.5 rounded-md bg-slate-100 text-slate-700 font-mono">
              #{rank}
            </span>
            <h3 className="font-bold text-slate-900 text-base leading-snug">
              {recipe.name}
            </h3>
            {getCookabilityBadge(missingCount)}
          </div>

          {/* Quick Stat Badges */}
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 pt-0.5">
            <span className="inline-flex items-center gap-1 font-medium bg-slate-100 px-2 py-0.5 rounded-md">
              ⏱ {recipe.minutes} mins
            </span>
            <span className="inline-flex items-center gap-1 font-medium bg-slate-100 px-2 py-0.5 rounded-md">
              🔥 {nutrition.calories.toFixed(0)} kcal
            </span>
            <span className="inline-flex items-center gap-1 font-medium bg-slate-100 px-2 py-0.5 rounded-md">
              💪 {nutrition.protein_pdv.toFixed(0)}% Protein
            </span>
            <span className="inline-flex items-center gap-1 font-medium bg-slate-100 px-2 py-0.5 rounded-md">
              ★ {score_breakdown.popularity_bayesian.toFixed(1)}
            </span>
          </div>
        </div>

        {/* Match Score Display */}
        <div
          className={`px-3 py-2 rounded-2xl border text-center min-w-[82px] shadow-2xs ${getScoreColor(
            match_score
          )}`}
        >
          <div className="text-xl font-black leading-none tracking-tight">
            {algorithm === "popularity"
              ? `★ ${(match_score / 20.0).toFixed(1)}`
              : `${match_score.toFixed(1)}%`}
          </div>
          <div className="text-[10px] font-black uppercase tracking-tight mt-1 opacity-80">
            {algorithm === "proposed_idf_solver"
              ? "Match"
              : algorithm === "tfidf_cosine"
              ? "Cosine"
              : algorithm === "unweighted_jaccard"
              ? "Jaccard"
              : "Rating"}
          </div>
        </div>
      </div>

      {/* Algorithm-Aware Score Transparency */}
      {algorithm === "proposed_idf_solver" ? (
        <div className="p-2.5 rounded-xl bg-slate-50 border border-slate-200/80 text-xs flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1 text-slate-600">
            <span>Pantry Overlap:</span>
            <strong className="text-emerald-700">
              {ledger.matched_ingredients.length} of{" "}
              {ledger.matched_ingredients.length + missingCount}
            </strong>
          </div>
          <div className="flex items-center gap-3 text-[11px] text-slate-500 font-mono">
            <span>
              Cov:{" "}
              <strong className="text-slate-800">
                {(score_breakdown.coverage_ratio * 100).toFixed(0)}%
              </strong>
            </span>
            <span>
              Jac:{" "}
              <strong className="text-slate-800">
                {(score_breakdown.jaccard_similarity * 100).toFixed(0)}%
              </strong>
            </span>
            <span>
              IDF Ret:{" "}
              <strong className="text-slate-800">
                {(score_breakdown.idf_retention_score * 100).toFixed(0)}%
              </strong>
            </span>
          </div>
        </div>
      ) : (
        <div className="p-2 rounded-xl bg-slate-50 border border-slate-200 text-xs text-slate-600 flex items-center justify-between">
          <span className="font-semibold text-slate-700">
            {algorithm === "tfidf_cosine"
              ? "Vector Similarity Ranking"
              : algorithm === "unweighted_jaccard"
              ? "Symmetric Overlap Ranking"
              : "Historical Interaction Rating"}
          </span>
          <span className="text-[11px] font-mono text-slate-500">
            {ledger.matched_ingredients.length} pantry items matched
          </span>
        </div>
      )}

      {/* Missing Items Preview */}
      {missingCount > 0 && (
        <div className="space-y-1">
          <div className="text-[11px] font-bold uppercase text-slate-400 tracking-wider">
            Missing Shopping List:
          </div>
          <div className="flex flex-wrap gap-1.5">
            {ledger.missing_ingredients.slice(0, 4).map((item, idx) => (
              <span
                key={idx}
                className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded-md bg-amber-50 text-amber-900 border border-amber-200 capitalize font-medium"
              >
                {item.name}
                {algorithm === "proposed_idf_solver" && (
                  <span className="text-rose-600 font-bold font-mono">
                    {item.score_penalty_pct.toFixed(0)}%
                  </span>
                )}
              </span>
            ))}
            {missingCount > 4 && (
              <span className="text-[11px] text-slate-400 self-center">
                +{missingCount - 4} more
              </span>
            )}
          </div>
        </div>
      )}

      {/* Actions */}
      <div className="pt-2 border-t border-slate-100 flex items-center justify-between">
        <button
          type="button"
          onClick={() => onOpenLedger(recipe)}
          className="text-xs px-3.5 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 text-white font-bold transition-all flex items-center gap-1.5 shadow-xs"
        >
          <span>🧾</span> View Itemized Ledger
        </button>
      </div>
    </div>
  );
};

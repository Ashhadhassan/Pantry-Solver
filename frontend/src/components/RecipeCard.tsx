import React from "react";
import { RecipeRecommendation } from "../types/api";

interface RecipeCardProps {
  recipe: RecipeRecommendation;
  rank: number;
  onOpenLedger: (recipe: RecipeRecommendation) => void;
}

export const RecipeCard: React.FC<RecipeCardProps> = ({
  recipe,
  rank,
  onOpenLedger,
}) => {
  const { match_score, score_breakdown, nutrition, ledger } = recipe;

  const getScoreColor = (score: number) => {
    if (score >= 80) return "text-emerald-700 bg-emerald-50 border-emerald-200";
    if (score >= 60) return "text-amber-700 bg-amber-50 border-amber-200";
    return "text-slate-700 bg-slate-100 border-slate-300";
  };

  return (
    <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-5 hover:shadow-md transition-shadow space-y-4">
      {/* Top Header */}
      <div className="flex items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <span className="text-xs font-bold px-2 py-0.5 rounded-full bg-slate-100 text-slate-600">
              #{rank}
            </span>
            <h3 className="font-bold text-slate-900 text-base leading-snug">
              {recipe.name}
            </h3>
          </div>
          {/* Quick Badges */}
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 pt-0.5">
            <span className="inline-flex items-center gap-1 font-medium bg-slate-100 px-2 py-0.5 rounded">
              ⏱ {recipe.minutes} mins
            </span>
            <span className="inline-flex items-center gap-1 font-medium bg-slate-100 px-2 py-0.5 rounded">
              🔥 {nutrition.calories.toFixed(0)} kcal
            </span>
            <span className="inline-flex items-center gap-1 font-medium bg-slate-100 px-2 py-0.5 rounded">
              💪 {nutrition.protein_pdv.toFixed(0)}% Protein
            </span>
            <span className="inline-flex items-center gap-1 font-medium bg-slate-100 px-2 py-0.5 rounded">
              ★ {score_breakdown.popularity_bayesian.toFixed(1)}
            </span>
          </div>
        </div>

        {/* Match Score Gauge */}
        <div
          className={`px-3 py-2 rounded-xl border text-center min-w-[76px] ${getScoreColor(
            match_score
          )}`}
        >
          <div className="text-lg font-black leading-none">
            {match_score.toFixed(1)}%
          </div>
          <div className="text-[10px] font-bold uppercase tracking-tight mt-0.5">
            Match
          </div>
        </div>
      </div>

      {/* Ingredient Overlap Summary */}
      <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100 text-xs flex items-center justify-between">
        <span className="text-slate-600">
          Have{" "}
          <strong className="text-emerald-700">
            {ledger.matched_ingredients.length}
          </strong>{" "}
          of {ledger.matched_ingredients.length + ledger.missing_ingredients.length} items
        </span>
        <span className="text-slate-400">
          {(score_breakdown.coverage_ratio * 100).toFixed(0)}% coverage
        </span>
      </div>

      {/* Missing Items Preview */}
      {ledger.missing_ingredients.length > 0 && (
        <div className="space-y-1">
          <div className="text-[11px] font-bold uppercase text-slate-400 tracking-wider">
            Missing:
          </div>
          <div className="flex flex-wrap gap-1.5">
            {ledger.missing_ingredients.slice(0, 3).map((item, idx) => (
              <span
                key={idx}
                className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded-md bg-amber-50 text-amber-800 border border-amber-200 capitalize font-medium"
              >
                {item.name}
                <span className="text-rose-600 font-bold font-mono">
                  {item.score_penalty_pct.toFixed(0)}%
                </span>
              </span>
            ))}
            {ledger.missing_ingredients.length > 3 && (
              <span className="text-[11px] text-slate-400 self-center">
                +{ledger.missing_ingredients.length - 3} more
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
          className="text-xs px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white font-bold transition-colors flex items-center gap-1.5 shadow-sm"
        >
          <span>🧾</span> View Ingredient Receipt Ledger
        </button>
      </div>
    </div>
  );
};

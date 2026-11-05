import React from "react";
import { RecipeRecommendation } from "../types/api";

interface ReceiptLedgerProps {
  recipe: RecipeRecommendation | null;
  onClose: () => void;
}

export const ReceiptLedger: React.FC<ReceiptLedgerProps> = ({
  recipe,
  onClose,
}) => {
  if (!recipe) return null;

  const { ledger, score_breakdown, nutrition } = recipe;

  return (
    <div className="fixed inset-0 z-50 overflow-y-auto bg-slate-900/60 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="bg-white rounded-2xl shadow-2xl border border-slate-200 max-w-2xl w-full max-h-[90vh] flex flex-col overflow-hidden animate-in fade-in zoom-in-95 duration-200">
        {/* Modal Header */}
        <div className="px-6 py-4 bg-slate-900 text-white flex items-center justify-between">
          <div>
            <div className="text-xs uppercase font-bold text-emerald-400 tracking-wider">
              Itemized Explanation Ledger
            </div>
            <h3 className="text-xl font-bold">{recipe.name}</h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="w-8 h-8 rounded-full bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white flex items-center justify-center text-lg transition-colors"
          >
            &times;
          </button>
        </div>

        {/* Modal Content */}
        <div className="p-6 overflow-y-auto space-y-6 text-sm text-slate-700">
          {/* Top Score Banner */}
          <div className="p-4 rounded-xl bg-emerald-50 border border-emerald-200 flex items-center justify-between">
            <div>
              <div className="text-xs font-semibold text-emerald-800 uppercase">
                Unified Match Score
              </div>
              <div className="text-3xl font-black text-emerald-700">
                {recipe.match_score.toFixed(1)}%
              </div>
            </div>
            <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
              <div className="text-slate-600">
                Coverage:{" "}
                <span className="font-bold text-slate-900">
                  {(score_breakdown.coverage_ratio * 100).toFixed(0)}%
                </span>
              </div>
              <div className="text-slate-600">
                Jaccard:{" "}
                <span className="font-bold text-slate-900">
                  {score_breakdown.jaccard_similarity.toFixed(2)}
                </span>
              </div>
              <div className="text-slate-600">
                IDF Retention:{" "}
                <span className="font-bold text-slate-900">
                  {(score_breakdown.idf_retention_score * 100).toFixed(0)}%
                </span>
              </div>
              <div className="text-slate-600">
                Popularity:{" "}
                <span className="font-bold text-slate-900">
                  ★ {score_breakdown.popularity_bayesian.toFixed(1)}
                </span>
              </div>
            </div>
          </div>

          {/* Natural Language Summary Template */}
          <div className="p-3.5 bg-slate-50 rounded-lg border-l-4 border-emerald-500 text-xs italic text-slate-700 leading-relaxed">
            "{ledger.summary_text}"
          </div>

          {/* Matched vs Missing Ingredients */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Matched */}
            <div className="p-4 rounded-xl border border-emerald-100 bg-emerald-50/40 space-y-2">
              <div className="font-bold text-emerald-900 flex items-center gap-1.5 text-xs uppercase tracking-wide">
                <span>✓</span> Available in Pantry ({ledger.matched_ingredients.length})
              </div>
              <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
                {ledger.matched_ingredients.map((item, idx) => (
                  <div
                    key={idx}
                    className="flex items-center justify-between text-xs py-1 px-2 rounded bg-white/80 border border-emerald-200/60"
                  >
                    <span className="capitalize font-medium text-slate-800">
                      {item.name}
                    </span>
                    <span className="text-[10px] text-slate-400 font-mono">
                      IDF {item.idf.toFixed(2)}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            {/* Missing with Penalty Deductions */}
            <div className="p-4 rounded-xl border border-amber-100 bg-amber-50/40 space-y-2">
              <div className="font-bold text-amber-900 flex items-center gap-1.5 text-xs uppercase tracking-wide">
                <span>🛒</span> Missing Shopping List ({ledger.missing_ingredients.length})
              </div>
              <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
                {ledger.missing_ingredients.length === 0 ? (
                  <div className="text-xs text-emerald-700 italic py-2">
                    Zero missing items! Complete pantry match.
                  </div>
                ) : (
                  ledger.missing_ingredients.map((item, idx) => (
                    <div
                      key={idx}
                      className="text-xs py-1.5 px-2 rounded bg-white/80 border border-amber-200/60 space-y-0.5"
                    >
                      <div className="flex items-center justify-between">
                        <span className="capitalize font-medium text-slate-800">
                          {item.name}
                        </span>
                        <span className="text-rose-600 font-bold font-mono text-[11px]">
                          {item.score_penalty_pct.toFixed(1)}%
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5 text-[10px]">
                        <span
                          className={`px-1.5 py-0.2 rounded font-semibold ${
                            item.tier === "Common Staple"
                              ? "bg-slate-100 text-slate-600"
                              : item.tier === "Standard Ingredient"
                              ? "bg-blue-100 text-blue-700"
                              : "bg-purple-100 text-purple-700"
                          }`}
                        >
                          {item.tier}
                        </span>
                        <span className="text-slate-400">IDF {item.idf.toFixed(2)}</span>
                      </div>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>

          {/* Hard Constraint Verification Stamp */}
          <div className="space-y-2">
            <div className="font-bold text-slate-800 text-xs uppercase tracking-wide">
              Hard Constraint Verification Stamp
            </div>
            <div className="border border-slate-200 rounded-xl overflow-hidden">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-100 text-slate-700 font-semibold border-b border-slate-200">
                  <tr>
                    <th className="py-2 px-3">Constraint</th>
                    <th className="py-2 px-3">Recipe Value</th>
                    <th className="py-2 px-3">Active Limit</th>
                    <th className="py-2 px-3 text-right">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {ledger.constraint_checks.map((check, idx) => (
                    <tr key={idx} className="hover:bg-slate-50">
                      <td className="py-2 px-3 font-medium text-slate-800">
                        {check.constraint}
                      </td>
                      <td className="py-2 px-3 text-slate-600">{check.actual}</td>
                      <td className="py-2 px-3 text-slate-500">{check.limit}</td>
                      <td className="py-2 px-3 text-right">
                        {check.passed ? (
                          <span className="inline-flex items-center gap-1 text-[11px] font-bold text-emerald-700 bg-emerald-100 px-2 py-0.5 rounded-full">
                            ✓ Passed
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-[11px] font-bold text-rose-700 bg-rose-100 px-2 py-0.5 rounded-full">
                            ✗ Violated
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Preparation Steps */}
          {recipe.steps && recipe.steps.length > 0 && (
            <div className="space-y-2">
              <div className="font-bold text-slate-800 text-xs uppercase tracking-wide">
                Cooking Instructions
              </div>
              <ol className="list-decimal list-inside space-y-1.5 text-xs text-slate-600 bg-slate-50 p-4 rounded-xl border border-slate-200">
                {recipe.steps.map((step, idx) => (
                  <li key={idx} className="leading-relaxed">
                    <span className="text-slate-800">{step}</span>
                  </li>
                ))}
              </ol>
            </div>
          )}
        </div>

        {/* Modal Footer */}
        <div className="px-6 py-3 bg-slate-100 border-t border-slate-200 flex justify-end">
          <button
            type="button"
            onClick={onClose}
            className="px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-900 text-white text-xs font-bold transition-colors"
          >
            Close Ledger
          </button>
        </div>
      </div>
    </div>
  );
};

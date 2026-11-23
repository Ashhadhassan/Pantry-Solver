import React, { useState, useMemo } from "react";
import { RecipeRecommendation, SolverWeights, AlgorithmType } from "../types/api";

interface ReceiptLedgerProps {
  recipe: RecipeRecommendation | null;
  weights: SolverWeights;
  algorithm: AlgorithmType;
  pantry: string[];
  onClose: () => void;
}

export const ReceiptLedger: React.FC<ReceiptLedgerProps> = ({
  recipe,
  weights,
  algorithm,
  pantry,
  onClose,
}) => {
  if (!recipe) return null;

  const { ledger, score_breakdown, steps } = recipe;

  // Set of missing ingredient names currently simulated as purchased
  const [simulatedItems, setSimulatedItems] = useState<Set<string>>(new Set());
  // Step completion checklist
  const [completedSteps, setCompletedSteps] = useState<Set<number>>(new Set());

  // Reset simulation and steps whenever a new recipe is opened or closed
  React.useEffect(() => {
    setSimulatedItems(new Set());
    setCompletedSteps(new Set());
  }, [recipe?.recipe_id]);

  const handleClose = () => {
    setSimulatedItems(new Set());
    setCompletedSteps(new Set());
    onClose();
  };

  const toggleSimulateItem = (name: string) => {
    setSimulatedItems((prev) => {
      const next = new Set(prev);
      if (next.has(name)) {
        next.delete(name);
      } else {
        next.add(name);
      }
      return next;
    });
  };

  const toggleStep = (stepIdx: number) => {
    setCompletedSteps((prev) => {
      const next = new Set(prev);
      if (next.has(stepIdx)) {
        next.delete(stepIdx);
      } else {
        next.add(stepIdx);
      }
      return next;
    });
  };

  // Client-side exact recalculation of MatchScore under simulated additions
  const simulatedScoreData = useMemo(() => {
    if (simulatedItems.size === 0) {
      return {
        score: recipe.match_score,
        delta: 0,
        coverage: score_breakdown.coverage_ratio,
        jaccard: score_breakdown.jaccard_similarity,
        idfRetention: score_breakdown.idf_retention_score,
      };
    }

    // Normalized weights
    const totW = weights.alpha_coverage + weights.beta_jaccard + weights.gamma_idf;
    const alpha = totW > 0 ? weights.alpha_coverage / totW : 0.35;
    const beta = totW > 0 ? weights.beta_jaccard / totW : 0.15;
    const gamma = totW > 0 ? weights.gamma_idf / totW : 0.50;

    const allRecipeIngredients = [
      ...ledger.matched_ingredients,
      ...ledger.missing_ingredients,
    ];
    const totalCount = allRecipeIngredients.length;
    if (totalCount === 0) return { score: 100, delta: 0, coverage: 1, jaccard: 1, idfRetention: 1 };

    // Total IDF of the recipe
    const totalRecipeIDF = allRecipeIngredients.reduce(
      (sum, item) => sum + (item.idf || 1.0),
      0
    );

    // Active simulated pantry names
    const activePantrySet = new Set([
      ...pantry.map((p) => p.toLowerCase().trim()),
      ...Array.from(simulatedItems).map((s) => s.toLowerCase().trim()),
    ]);

    // Calculate simulated overlap
    let matchedCountSim = 0;
    let matchedIDFSim = 0;

    allRecipeIngredients.forEach((item) => {
      if (activePantrySet.has(item.name.toLowerCase().trim())) {
        matchedCountSim += 1;
        matchedIDFSim += item.idf || 1.0;
      }
    });

    const sCov = matchedCountSim / totalCount;
    // IDF-weighted Jaccard (proposed solver): IDF(P n R) / IDF(P u R).
    // Bought items are all recipe-missing items, so pantry IDF grows by exactly their IDF.
    let boughtIDF = 0;
    ledger.missing_ingredients.forEach((item) => {
      if (simulatedItems.has(item.name)) boughtIDF += item.idf || 1.0;
    });
    const pantryIDF = (score_breakdown.pantry_idf_total ?? 0) + boughtIDF;
    const idfUnion = pantryIDF + totalRecipeIDF - matchedIDFSim;
    const sJac = idfUnion > 0 ? matchedIDFSim / idfUnion : 0;
    const sIDF = totalRecipeIDF > 0 ? matchedIDFSim / totalRecipeIDF : 0;

    // Additive smoothing identical to the backend: matched / (|R| + lambda), IDF(P n R) / (IDF(R) + lambda * meanIDF(R))
    const lam = score_breakdown.smoothing_lambda ?? 0;
    const meanRecipeIDF = totalRecipeIDF / totalCount;
    const sCovSmooth = matchedCountSim / (totalCount + lam);
    const idfDen = totalRecipeIDF + lam * meanRecipeIDF;
    const sIDFSmooth = idfDen > 0 ? matchedIDFSim / idfDen : 0;

    const newScore = Math.min(
      100.0,
      parseFloat((100.0 * (alpha * sCovSmooth + beta * sJac + gamma * sIDFSmooth)).toFixed(1))
    );
    const delta = parseFloat((newScore - recipe.match_score).toFixed(1));

    return {
      score: newScore,
      delta,
      coverage: sCov,
      jaccard: sJac,
      idfRetention: sIDF,
    };
  }, [simulatedItems, recipe, weights, pantry, ledger, score_breakdown]);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="modal-recipe-title"
      className="fixed inset-0 z-50 overflow-y-auto bg-slate-900/60 backdrop-blur-sm flex items-center justify-center p-3 sm:p-4"
    >
      <div className="bg-white rounded-3xl shadow-2xl border border-slate-200 max-w-2xl w-full max-h-[92vh] flex flex-col overflow-hidden animate-in fade-in zoom-in-95 duration-150">
        {/* Receipt Header */}
        <div className="px-6 py-4 bg-slate-900 text-white flex items-center justify-between">
          <div>
            <div className="text-[10px] font-black uppercase text-emerald-400 tracking-wider">
              Itemized Explanation Ledger
            </div>
            <h3 id="modal-recipe-title" className="text-lg sm:text-xl font-bold leading-tight">
              {recipe.name}
            </h3>
          </div>
          <button
            type="button"
            onClick={handleClose}
            aria-label="Close modal"
            className="w-8 h-8 rounded-full bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white flex items-center justify-center text-lg transition-colors"
          >
            ×
          </button>
        </div>

        {/* Modal Scroll Content */}
        <div className="p-5 sm:p-6 overflow-y-auto space-y-6 text-xs sm:text-sm text-slate-700">
          {/* Dynamic Score & Simulator Banner */}
          <div className="p-4 rounded-2xl bg-gradient-to-br from-emerald-50 to-emerald-100/50 border border-emerald-200 space-y-3">
            <div className="flex items-center justify-between">
              <div>
                <span className="text-[11px] font-bold text-emerald-800 uppercase tracking-wide">
                  {simulatedItems.size > 0 ? "Simulated Match Score" : "Active Match Score"}
                </span>
                <div className="flex items-baseline gap-2">
                  <span className="text-3xl font-black text-emerald-800">
                    {simulatedScoreData.score.toFixed(1)}%
                  </span>
                  {simulatedScoreData.delta > 0 && (
                    <span className="text-xs font-bold text-emerald-700 bg-emerald-200/80 px-2 py-0.5 rounded-full">
                      +{simulatedScoreData.delta}% boost!
                    </span>
                  )}
                </div>
              </div>

              {simulatedItems.size > 0 && (
                <button
                  type="button"
                  onClick={() => setSimulatedItems(new Set())}
                  className="text-[11px] px-2.5 py-1 rounded-lg bg-emerald-200 text-emerald-900 hover:bg-emerald-300 font-bold transition-colors"
                >
                  Reset Simulation
                </button>
              )}
            </div>

            {/* Sub-terms breakdown */}
            <div className="grid grid-cols-3 gap-2 pt-2 border-t border-emerald-200/60 text-[11px] font-mono">
              <div className="text-slate-600">
                Coverage:{" "}
                <strong className="text-slate-900">
                  {(simulatedScoreData.coverage * 100).toFixed(0)}%
                </strong>
              </div>
              <div className="text-slate-600">
                Jaccard:{" "}
                <strong className="text-slate-900">
                  {(simulatedScoreData.jaccard * 100).toFixed(0)}%
                </strong>
              </div>
              <div className="text-slate-600">
                IDF Retention:{" "}
                <strong className="text-slate-900">
                  {(simulatedScoreData.idfRetention * 100).toFixed(0)}%
                </strong>
              </div>
            </div>

            {algorithm !== "proposed_idf_solver" && (
              <div className="text-[11px] italic text-slate-500 pt-1">
                ℹ️ What-if simulation projects prospective score using the Proposed IDF Solver formulation.
              </div>
            )}
          </div>

          {/* Natural Language Summary Template */}
          <div className="p-3.5 bg-slate-50 rounded-xl border-l-4 border-emerald-500 text-xs italic text-slate-700 leading-relaxed">
            "{ledger.summary_text}"
          </div>

          {/* Matched vs Missing Ingredients */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Matched Pantry Items */}
            <div className="p-4 rounded-2xl border border-emerald-100 bg-emerald-50/40 space-y-2">
              <div className="font-bold text-emerald-950 flex items-center gap-1.5 text-xs uppercase tracking-wide">
                <span>✓</span> In Pantry ({ledger.matched_ingredients.length})
              </div>
              <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
                {ledger.matched_ingredients.map((item, idx) => (
                  <div
                    key={idx}
                    className="flex items-center justify-between text-xs py-1.5 px-2.5 rounded-lg bg-white/90 border border-emerald-200/60 shadow-2xs"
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

            {/* Missing Ingredients with Live "What-If" Simulator */}
            <div className="p-4 rounded-2xl border border-amber-100 bg-amber-50/40 space-y-2">
              <div className="font-bold text-amber-950 flex items-center justify-between text-xs uppercase tracking-wide">
                <span className="flex items-center gap-1.5">
                  <span>🛒</span> Missing Items ({ledger.missing_ingredients.length})
                </span>
                <span className="text-[10px] font-normal text-amber-800 lowercase">
                  toggle to simulate buying
                </span>
              </div>

              <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
                {ledger.missing_ingredients.length === 0 ? (
                  <div className="text-xs text-emerald-700 italic py-3 text-center">
                    Zero missing items! Complete pantry match.
                  </div>
                ) : (
                  ledger.missing_ingredients.map((item, idx) => {
                    const isSimulated = simulatedItems.has(item.name);
                    return (
                      <div
                        key={idx}
                        className={`text-xs p-2 rounded-xl border transition-all ${
                          isSimulated
                            ? "bg-emerald-50 border-emerald-300 shadow-xs"
                            : "bg-white/90 border-amber-200/70"
                        }`}
                      >
                        <div className="flex items-center justify-between">
                          <label className="flex items-center gap-2 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={isSimulated}
                              onChange={() => toggleSimulateItem(item.name)}
                              className="rounded text-emerald-600 focus:ring-emerald-500 w-3.5 h-3.5"
                            />
                            <span
                              className={`capitalize font-semibold ${
                                isSimulated
                                  ? "text-emerald-900 line-through opacity-70"
                                  : "text-slate-800"
                              }`}
                            >
                              {item.name}
                            </span>
                          </label>
                          <span
                            className={`font-mono text-[11px] font-bold ${
                              isSimulated ? "text-emerald-700" : "text-rose-600"
                            }`}
                          >
                            {isSimulated ? "+ Simulated" : `${item.score_penalty_pct.toFixed(1)}%`}
                          </span>
                        </div>
                        <div className="flex items-center gap-2 text-[10px] pl-5.5 mt-0.5">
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
                          <span className="text-slate-400 font-mono">
                            IDF {item.idf.toFixed(2)}
                          </span>
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          </div>

          {/* Hard Constraint Verification Stamp */}
          <div className="space-y-2">
            <div className="font-bold text-slate-800 text-xs uppercase tracking-wide">
              Hard Constraint Verification Stamp
            </div>
            <div className="border border-slate-200 rounded-2xl overflow-hidden">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-100 text-slate-700 font-semibold border-b border-slate-200">
                  <tr>
                    <th className="py-2.5 px-3">Constraint</th>
                    <th className="py-2.5 px-3">Recipe Value</th>
                    <th className="py-2.5 px-3">Active Limit</th>
                    <th className="py-2.5 px-3 text-right">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {ledger.constraint_checks.map((check, idx) => (
                    <tr key={idx} className="hover:bg-slate-50">
                      <td className="py-2.5 px-3 font-medium text-slate-800">
                        {check.constraint}
                      </td>
                      <td className="py-2.5 px-3 text-slate-600">{check.actual}</td>
                      <td className="py-2.5 px-3 text-slate-500">{check.limit}</td>
                      <td className="py-2.5 px-3 text-right">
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

          {/* Step-by-Step Cooking Checklist */}
          {steps && steps.length > 0 && (
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-bold text-slate-800 uppercase tracking-wide">
                  Interactive Cooking Instructions ({completedSteps.size} of {steps.length} done)
                </span>
                {completedSteps.size > 0 && (
                  <button
                    type="button"
                    onClick={() => setCompletedSteps(new Set())}
                    className="text-slate-400 hover:text-slate-600 font-medium"
                  >
                    Reset Steps
                  </button>
                )}
              </div>
              <div className="space-y-2 bg-slate-50 p-4 rounded-2xl border border-slate-200">
                {steps.map((step, idx) => {
                  const isDone = completedSteps.has(idx);
                  return (
                    <label
                      key={idx}
                      className={`flex items-start gap-3 p-2 rounded-xl transition-all cursor-pointer ${
                        isDone
                          ? "bg-emerald-50/60 text-slate-400 line-through"
                          : "hover:bg-white text-slate-800"
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={isDone}
                        onChange={() => toggleStep(idx)}
                        className="mt-0.5 rounded text-emerald-600 focus:ring-emerald-500"
                      />
                      <span className="text-xs leading-relaxed">
                        <strong className="font-mono text-slate-500 mr-1.5">
                          Step {idx + 1}:
                        </strong>
                        {step}
                      </span>
                    </label>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* Modal Footer */}
        <div className="px-6 py-3.5 bg-slate-100 border-t border-slate-200 flex justify-between items-center">
          <span className="text-[11px] text-slate-500 font-mono">
            {recipe.recipe_id ? `Recipe ID: #${recipe.recipe_id}` : ""}
          </span>
          <button
            type="button"
            onClick={handleClose}
            className="px-5 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-xs font-bold transition-all shadow-xs"
          >
            Close Ledger
          </button>
        </div>
      </div>
    </div>
  );
};

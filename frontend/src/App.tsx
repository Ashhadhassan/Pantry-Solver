import React, { useState, useEffect } from "react";
import { solverClient } from "./api/solverClient";
import {
  UserConstraints,
  SolverWeights,
  AlgorithmType,
  RecipeRecommendation,
  HealthResponse,
} from "./types/api";
import { PantryBuilder } from "./components/PantryBuilder";
import { ConstraintPanel } from "./components/ConstraintPanel";
import { RecipeCard } from "./components/RecipeCard";
import { ReceiptLedger } from "./components/ReceiptLedger";
import { EvalDashboard } from "./components/EvalDashboard";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<"solver" | "benchmark">("solver");
  const [health, setHealth] = useState<HealthResponse | null>(null);

  // Active Session State
  const [pantry, setPantry] = useState<string[]>([
    "chicken breast",
    "garlic",
    "olive oil",
    "lemon juice",
    "salt",
    "black pepper",
  ]);

  const [constraints, setConstraints] = useState<UserConstraints>({
    max_minutes: 45,
    max_calories: 600,
    min_protein_pdv: 15,
    exclude_allergens: ["dairy"],
  });

  const [weights, setWeights] = useState<SolverWeights>({
    alpha_coverage: 0.35,
    beta_jaccard: 0.15,
    gamma_idf: 0.5,
  });

  const [algorithm, setAlgorithm] = useState<AlgorithmType>("proposed_idf_solver");

  const [recommendations, setRecommendations] = useState<RecipeRecommendation[]>([]);
  const [unrecognizedItems, setUnrecognizedItems] = useState<string[]>([]);
  const [meta, setMeta] = useState<{
    execution_time_ms: number;
    total_candidates_indexed: number;
    candidates_after_constraints: number;
  } | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Active Recipe for Receipt Ledger Modal
  const [activeLedgerRecipe, setActiveLedgerRecipe] = useState<RecipeRecommendation | null>(null);

  // Check Health on Mount
  useEffect(() => {
    solverClient
      .checkHealth()
      .then(setHealth)
      .catch((err) => console.error("Health check error:", err));
  }, []);

  // Solve recommendations whenever pantry, constraints, or algorithm changes
  const runSolver = async () => {
    if (pantry.length === 0) {
      setRecommendations([]);
      setMeta(null);
      setUnrecognizedItems([]);
      return;
    }

    setIsLoading(true);
    setError(null);
    try {
      const res = await solverClient.getRecommendations({
        pantry,
        constraints,
        weights,
        algorithm,
        top_k: 12,
      });
      setRecommendations(res.recommendations);
      setUnrecognizedItems(res.metadata.unrecognized_ingredients || []);
      setMeta({
        execution_time_ms: res.metadata.execution_time_ms,
        total_candidates_indexed: res.metadata.total_candidates_indexed,
        candidates_after_constraints: res.metadata.candidates_after_constraints,
      });
    } catch (err: any) {
      setError(err.message || "Failed to fetch recipe recommendations");
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    runSolver();
  }, [pantry, constraints, weights, algorithm]);

  const handleResetConstraints = () => {
    setConstraints({
      max_minutes: null,
      max_calories: null,
      min_protein_pdv: null,
      exclude_allergens: [],
    });
  };

  const hasActiveConstraints =
    constraints.max_minutes !== null ||
    constraints.max_calories !== null ||
    constraints.min_protein_pdv !== null ||
    constraints.exclude_allergens.length > 0;

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col font-sans">
      {/* Top Navbar */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-30 shadow-xs">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-2xl bg-emerald-600 text-white flex items-center justify-center text-xl font-black shadow-md shadow-emerald-200">
              🍳
            </div>
            <div>
              <h1 className="text-base font-black text-slate-900 tracking-tight leading-none">
                Pantry Constraint Solver
              </h1>
              <p className="text-[11px] font-medium text-slate-500 mt-0.5">
                Explainable Session-Based Recommendation Engine
              </p>
            </div>
          </div>

          {/* Navigation Tabs */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setActiveTab("solver")}
              className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all ${
                activeTab === "solver"
                  ? "bg-emerald-50 text-emerald-800 border border-emerald-300 shadow-xs"
                  : "text-slate-600 hover:text-slate-900 hover:bg-slate-100"
              }`}
            >
              🥘 Recipe Solver
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("benchmark")}
              className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all ${
                activeTab === "benchmark"
                  ? "bg-emerald-50 text-emerald-800 border border-emerald-300 shadow-xs"
                  : "text-slate-600 hover:text-slate-900 hover:bg-slate-100"
              }`}
            >
              📊 Evaluation Benchmark
            </button>
          </div>

          {/* Server Status Pill */}
          <div className="hidden sm:flex items-center gap-2 text-xs">
            <div
              className={`w-2 h-2 rounded-full ${
                health?.artifacts_ready ? "bg-emerald-500 animate-pulse" : "bg-amber-400"
              }`}
            />
            <span className="text-slate-500 font-medium">
              {health?.artifacts_ready
                ? `${health.total_recipes.toLocaleString()} Recipes Loaded`
                : "Connecting..."}
            </span>
          </div>
        </div>
      </header>

      {/* Main Body */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {activeTab === "benchmark" ? (
          <EvalDashboard />
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            {/* Left Column (Pantry Shelf & Constraint Presets) */}
            <div className="lg:col-span-5 space-y-6">
              <PantryBuilder
                pantry={pantry}
                onChange={setPantry}
                unrecognizedItems={unrecognizedItems}
                onSurpriseMe={runSolver}
              />
              <ConstraintPanel
                constraints={constraints}
                weights={weights}
                algorithm={algorithm}
                onConstraintsChange={setConstraints}
                onWeightsChange={setWeights}
                onAlgorithmChange={setAlgorithm}
              />
            </div>

            {/* Right Column (Recommendations Feed) */}
            <div className="lg:col-span-7 space-y-4">
              {/* Feed Header */}
              <div className="bg-white rounded-2xl shadow-xs border border-slate-200 px-5 py-3.5 flex items-center justify-between">
                <div>
                  <h2 className="text-sm font-bold text-slate-800">
                    Ranked Recipe Recommendations
                  </h2>
                  <p className="text-xs text-slate-400">
                    {meta
                      ? `${recommendations.length} recipes retrieved in ${meta.execution_time_ms} ms (${meta.total_candidates_indexed} candidates indexed, ${meta.candidates_after_constraints} passed limits)`
                      : "Awaiting search"}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={runSolver}
                  className="px-3 py-1.5 rounded-xl bg-emerald-50 text-emerald-700 hover:bg-emerald-100 border border-emerald-200 text-xs font-semibold transition-colors flex items-center gap-1.5"
                >
                  <span>🔄</span> Refresh
                </button>
              </div>

              {/* Error Alert */}
              {error && (
                <div className="p-4 rounded-2xl bg-rose-50 border border-rose-200 text-rose-800 text-xs">
                  {error}
                </div>
              )}

              {/* Loading State */}
              {isLoading && (
                <div className="bg-white rounded-2xl shadow-xs border border-slate-200 p-12 text-center space-y-3">
                  <div className="w-8 h-8 border-3 border-emerald-500 border-t-transparent rounded-full animate-spin mx-auto" />
                  <p className="text-xs text-slate-500">
                    Generating inverted index candidates and calculating penalties...
                  </p>
                </div>
              )}

              {/* Empty State with Explicit Constraint Relaxation Button */}
              {!isLoading && recommendations.length === 0 && (
                <div className="bg-white rounded-2xl shadow-xs border border-slate-200 p-12 text-center space-y-3">
                  <div className="text-4xl">🍳</div>
                  <h3 className="text-sm font-bold text-slate-800">
                    No Matching Recipes Found
                  </h3>
                  <p className="text-xs text-slate-500 max-w-sm mx-auto">
                    {hasActiveConstraints
                      ? "Your active limits (prep time, calorie cap, protein floor, or allergen exclusions) filtered out all candidate recipes."
                      : "No recipes share ingredients with your current pantry selection."}
                  </p>
                  {hasActiveConstraints && (
                    <button
                      type="button"
                      onClick={handleResetConstraints}
                      className="inline-flex items-center gap-1.5 text-xs font-bold px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white shadow-xs transition-colors"
                    >
                      <span>🔄</span> Reset Limits & View Dishes
                    </button>
                  )}
                </div>
              )}

              {/* Recipe Cards List */}
              {!isLoading && recommendations.length > 0 && (
                <div className="space-y-4">
                  {recommendations.map((rec, idx) => (
                    <RecipeCard
                      key={rec.recipe_id}
                      recipe={rec}
                      rank={idx + 1}
                      algorithm={algorithm}
                      onOpenLedger={setActiveLedgerRecipe}
                    />
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </main>

      {/* Itemized Receipt Ledger Modal with What-If Simulator */}
      <ReceiptLedger
        recipe={activeLedgerRecipe}
        weights={weights}
        algorithm={algorithm}
        pantry={pantry}
        onClose={() => setActiveLedgerRecipe(null)}
      />
    </div>
  );
};

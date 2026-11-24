import React, { useCallback, useEffect, useState } from "react";
import { solverClient } from "./api/solverClient";
import {
  AlgorithmType,
  HealthResponse,
  RecipeRecommendation,
  RecommendationMetadata,
  SolverWeights,
  UserConstraints,
} from "./types/api";
import { PantryBuilder } from "./components/PantryBuilder";
import { ConstraintPanel } from "./components/ConstraintPanel";
import { RecipeCard } from "./components/RecipeCard";
import { ReceiptLedger } from "./components/ReceiptLedger";
import { EvalDashboard } from "./components/EvalDashboard";
import { SAMPLE_PANTRIES } from "./lib/pantryData";

type Tab = "solver" | "benchmark";

const TOP_K = 12;

const DEFAULT_CONSTRAINTS: UserConstraints = {
  max_minutes: 45,
  max_calories: 600,
  min_protein_pdv: 15,
  exclude_allergens: ["dairy"],
};

const NO_CONSTRAINTS: UserConstraints = {
  max_minutes: null,
  max_calories: null,
  min_protein_pdv: null,
  exclude_allergens: [],
};

const DEFAULT_WEIGHTS: SolverWeights = { alpha_coverage: 0.35, beta_jaccard: 0.15, gamma_idf: 0.5 };

const TABS: { key: Tab; label: string; icon: string }[] = [
  { key: "solver", label: "Recipe solver", icon: "🥘" },
  { key: "benchmark", label: "Benchmark", icon: "📊" },
];

export const App: React.FC = () => {
  const [tab, setTab] = useState<Tab>("solver");
  const [health, setHealth] = useState<HealthResponse | null>(null);

  const [pantry, setPantry] = useState<string[]>(SAMPLE_PANTRIES[0].items);
  const [constraints, setConstraints] = useState<UserConstraints>(DEFAULT_CONSTRAINTS);
  const [weights, setWeights] = useState<SolverWeights>(DEFAULT_WEIGHTS);
  const [algorithm, setAlgorithm] = useState<AlgorithmType>("proposed_idf_solver");

  const [recommendations, setRecommendations] = useState<RecipeRecommendation[]>([]);
  const [meta, setMeta] = useState<RecommendationMetadata | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [ledgerRecipe, setLedgerRecipe] = useState<RecipeRecommendation | null>(null);

  useEffect(() => {
    solverClient.checkHealth().then(setHealth).catch((err) => console.error("Health check failed:", err));
  }, []);

  const runSolver = useCallback(async () => {
    if (pantry.length === 0) {
      setRecommendations([]);
      setMeta(null);
      return;
    }
    setIsLoading(true);
    setError(null);
    try {
      const res = await solverClient.getRecommendations({ pantry, constraints, weights, algorithm, top_k: TOP_K });
      setRecommendations(res.recommendations);
      setMeta(res.metadata);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch recommendations");
    } finally {
      setIsLoading(false);
    }
  }, [pantry, constraints, weights, algorithm]);

  useEffect(() => {
    runSolver();
  }, [runSolver]);

  const closeLedger = useCallback(() => setLedgerRecipe(null), []);

  const hasConstraints =
    constraints.max_minutes != null ||
    constraints.max_calories != null ||
    constraints.min_protein_pdv != null ||
    constraints.exclude_allergens.length > 0;
  const firstLoad = isLoading && recommendations.length === 0;
  // Cards describe the response they show, not the selector, which can be ahead during a refresh
  const shownAlgorithm = meta?.algorithm_used ?? algorithm;

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 font-sans">
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/90 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-3 px-4 sm:px-6 lg:px-8">
          <div className="flex min-w-0 items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-2xl bg-emerald-600 text-xl shadow-md shadow-emerald-200">
              🍳
            </div>
            <div className="min-w-0">
              <h1 className="truncate text-base font-black leading-none tracking-tight text-slate-900">
                <span className="sm:hidden">Pantry Solver</span>
                <span className="hidden sm:inline">Pantry Constraint Solver</span>
              </h1>
              <p className="mt-0.5 hidden truncate text-[11px] font-medium text-slate-500 sm:block">
                Explainable, session-based recipe recommendations
              </p>
            </div>
          </div>

          <nav className="flex items-center gap-1 rounded-xl bg-slate-100 p-1" aria-label="Main">
            {TABS.map((t) => (
              <button
                key={t.key}
                type="button"
                aria-current={tab === t.key ? "page" : undefined}
                onClick={() => setTab(t.key)}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-bold transition-colors ${
                  tab === t.key ? "bg-white text-emerald-800 shadow-xs" : "text-slate-600 hover:text-slate-900"
                }`}
              >
                <span aria-hidden>{t.icon}</span>
                <span className="hidden sm:inline">{t.label}</span>
              </button>
            ))}
          </nav>

          <div className="hidden items-center gap-2 text-xs md:flex">
            <span
              className={`h-2 w-2 rounded-full ${health?.artifacts_ready ? "bg-emerald-500" : "animate-pulse bg-amber-400"}`}
            />
            <span className="font-medium text-slate-500">
              {health?.artifacts_ready ? `${health.total_recipes.toLocaleString()} recipes` : "Connecting…"}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 sm:py-8 lg:px-8">
        {tab === "benchmark" ? (
          <EvalDashboard />
        ) : (
          <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12 lg:gap-8">
            <div className="space-y-6 lg:col-span-5">
              <PantryBuilder pantry={pantry} onChange={setPantry} unrecognizedItems={meta?.unrecognized_ingredients} />
              <ConstraintPanel
                constraints={constraints}
                weights={weights}
                algorithm={algorithm}
                onConstraintsChange={setConstraints}
                onWeightsChange={setWeights}
                onAlgorithmChange={setAlgorithm}
              />
            </div>

            <div className="space-y-4 lg:col-span-7">
              <div className="card flex items-center justify-between gap-3 px-5 py-3.5">
                <div className="min-w-0">
                  <h2 className="text-sm font-bold text-slate-800">Recommendations</h2>
                  <p className="text-xs text-slate-500">
                    {meta && pantry.length > 0
                      ? `${recommendations.length} shown · ${meta.candidates_after_constraints.toLocaleString()} of ${meta.total_candidates_indexed.toLocaleString()} candidates pass your limits · ${meta.execution_time_ms} ms`
                      : "Add ingredients to get recommendations"}
                  </p>
                </div>
                <button type="button" onClick={runSolver} disabled={isLoading} className="btn-soft shrink-0 disabled:opacity-60">
                  <span aria-hidden className={isLoading ? "inline-block animate-spin" : ""}>
                    ↻
                  </span>
                  Refresh
                </button>
              </div>

              {error && (
                <div className="rounded-2xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">{error}</div>
              )}

              {firstLoad && (
                <div className="card space-y-3 p-12 text-center">
                  <div className="mx-auto h-8 w-8 animate-spin rounded-full border-4 border-emerald-500 border-t-transparent" />
                  <p className="text-xs text-slate-500">Finding recipes…</p>
                </div>
              )}

              {!isLoading && !error && recommendations.length === 0 && (
                <div className="card space-y-3 p-12 text-center">
                  <div className="text-4xl" aria-hidden>
                    🍳
                  </div>
                  <h3 className="text-sm font-bold text-slate-800">No matching recipes</h3>
                  <p className="mx-auto max-w-sm text-xs text-slate-500">
                    {pantry.length === 0
                      ? "Your pantry is empty."
                      : hasConstraints
                      ? "Your limits (time, calories, protein or allergens) filtered out every candidate."
                      : "No recipe shares an ingredient with your pantry."}
                  </p>
                  {pantry.length > 0 && hasConstraints && (
                    <button
                      type="button"
                      onClick={() => setConstraints(NO_CONSTRAINTS)}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-bold text-white shadow-xs transition-colors hover:bg-emerald-700"
                    >
                      Clear limits
                    </button>
                  )}
                </div>
              )}

              {recommendations.length > 0 && (
                <div className={`space-y-4 transition-opacity ${isLoading ? "pointer-events-none opacity-50" : ""}`}>
                  {recommendations.map((rec, idx) => (
                    <RecipeCard
                      key={rec.recipe_id}
                      recipe={rec}
                      rank={idx + 1}
                      algorithm={shownAlgorithm}
                      onOpenLedger={setLedgerRecipe}
                    />
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white py-4 text-center text-[11px] text-slate-400">
        Food.com recipes and interactions (Kaggle) · scores are deterministic and fully itemized
      </footer>

      <ReceiptLedger recipe={ledgerRecipe} weights={weights} algorithm={shownAlgorithm} onClose={closeLedger} />
    </div>
  );
};

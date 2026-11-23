import React, { useState, useEffect, useCallback, useRef } from "react";
import { UserConstraints, SolverWeights, AlgorithmType } from "../types/api";

interface ConstraintPanelProps {
  constraints: UserConstraints;
  weights: SolverWeights;
  algorithm: AlgorithmType;
  onConstraintsChange: (c: UserConstraints) => void;
  onWeightsChange: (w: SolverWeights) => void;
  onAlgorithmChange: (a: AlgorithmType) => void;
}

const ALLERGEN_OPTIONS = [
  { id: "dairy", label: "Dairy" },
  { id: "gluten", label: "Gluten" },
  { id: "nuts", label: "Nuts" },
  { id: "eggs", label: "Eggs" },
  { id: "shellfish", label: "Shellfish" },
  { id: "soy", label: "Soy" },
];

export const ConstraintPanel: React.FC<ConstraintPanelProps> = ({
  constraints,
  weights,
  algorithm,
  onConstraintsChange,
  onWeightsChange,
  onAlgorithmChange,
}) => {
  const [showWeights, setShowWeights] = useState(false);

  // Local state for responsive slider UI
  const [localMinutes, setLocalMinutes] = useState<number>(
    constraints.max_minutes || 180
  );
  const [localCalories, setLocalCalories] = useState<number>(
    constraints.max_calories || 1500
  );
  const [localProtein, setLocalProtein] = useState<number>(
    constraints.min_protein_pdv || 0
  );

  // Keep latest constraints ref to prevent stale closures in debounce timers
  const constraintsRef = useRef<UserConstraints>(constraints);
  constraintsRef.current = constraints;

  // Track if local state was updated by user slider interaction
  const isUserDraggingRef = useRef<boolean>(false);

  // Sync from props when constraints change externally (e.g. from preset or reset)
  useEffect(() => {
    isUserDraggingRef.current = false;
    setLocalMinutes(constraints.max_minutes || 180);
    setLocalCalories(constraints.max_calories || 1500);
    setLocalProtein(constraints.min_protein_pdv || 0);
  }, [
    constraints.max_minutes,
    constraints.max_calories,
    constraints.min_protein_pdv,
  ]);

  // Debounced slider propagator (300 ms) - only fires when user drags
  useEffect(() => {
    if (!isUserDraggingRef.current) return;

    const timer = setTimeout(() => {
      const minsVal = localMinutes >= 180 ? null : localMinutes;
      const calsVal = localCalories >= 1500 ? null : localCalories;
      const protVal = localProtein <= 0 ? null : localProtein;

      const current = constraintsRef.current;
      if (
        minsVal !== current.max_minutes ||
        calsVal !== current.max_calories ||
        protVal !== current.min_protein_pdv
      ) {
        onConstraintsChange({
          ...current,
          max_minutes: minsVal,
          max_calories: calsVal,
          min_protein_pdv: protVal,
        });
      }
      isUserDraggingRef.current = false;
    }, 300);

    return () => clearTimeout(timer);
  }, [localMinutes, localCalories, localProtein, onConstraintsChange]);

  const applyPreset = useCallback(
    (presetKey: "quick" | "protein" | "light" | "allergen" | "reset") => {
      isUserDraggingRef.current = false;
      const current = constraintsRef.current;
      switch (presetKey) {
        case "quick":
          setLocalMinutes(20);
          onConstraintsChange({
            ...current,
            max_minutes: 20,
          });
          break;
        case "protein":
          setLocalProtein(30);
          setLocalCalories(650);
          onConstraintsChange({
            ...current,
            min_protein_pdv: 30,
            max_calories: 650,
          });
          break;
        case "light":
          setLocalCalories(400);
          onConstraintsChange({
            ...current,
            max_calories: 400,
          });
          break;
        case "allergen":
          onConstraintsChange({
            ...current,
            exclude_allergens: Array.from(
              new Set([...current.exclude_allergens, "dairy", "nuts"])
            ),
          });
          break;
        case "reset":
          setLocalMinutes(180);
          setLocalCalories(1500);
          setLocalProtein(0);
          onConstraintsChange({
            max_minutes: null,
            max_calories: null,
            min_protein_pdv: null,
            exclude_allergens: [],
          });
          break;
      }
    },
    [onConstraintsChange]
  );

  const toggleAllergen = (id: string) => {
    const active = constraints.exclude_allergens.includes(id);
    const updated = active
      ? constraints.exclude_allergens.filter((a) => a !== id)
      : [...constraints.exclude_allergens, id];
    onConstraintsChange({ ...constraints, exclude_allergens: updated });
  };

  const handleWeightChange = (key: keyof SolverWeights, val: number) => {
    const current = { ...weights, [key]: val };
    const total =
      current.alpha_coverage + current.beta_jaccard + current.gamma_idf;
    if (total > 0) {
      onWeightsChange({
        alpha_coverage: parseFloat((current.alpha_coverage / total).toFixed(2)),
        beta_jaccard: parseFloat((current.beta_jaccard / total).toFixed(2)),
        gamma_idf: parseFloat(
          (
            1 -
            current.alpha_coverage / total -
            current.beta_jaccard / total
          ).toFixed(2)
        ),
      });
    }
  };

  return (
    <div className="bg-white rounded-2xl shadow-sm border border-slate-200 p-5 space-y-5">
      <div>
        <h2 className="text-base font-black text-slate-800 flex items-center gap-2">
          <span>⚙️</span> Hard Limits & Solver Tuning
        </h2>
        <p className="text-xs text-slate-500">
          Enforce strict bounds on time, calories, allergens, and scoring
        </p>
      </div>

      {/* One-Click Hard Limit Presets */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-xs">
          <span className="font-bold text-slate-700 uppercase tracking-wide text-[11px]">
            Hard Constraint Presets
          </span>
          <button
            type="button"
            onClick={() => applyPreset("reset")}
            className="text-[11px] text-slate-500 hover:text-slate-800 font-semibold transition-colors"
          >
            Reset Limits
          </button>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
          <button
            type="button"
            onClick={() => applyPreset("quick")}
            className={`px-2.5 py-1.5 rounded-xl text-xs font-bold border transition-all text-left flex flex-col ${
              constraints.max_minutes === 20
                ? "bg-emerald-50 border-emerald-400 text-emerald-900 shadow-xs"
                : "bg-slate-50 border-slate-200 text-slate-700 hover:bg-slate-100"
            }`}
          >
            <span>⚡ Quick Prep</span>
            <span className="text-[10px] font-normal text-slate-500">≤ 20 mins</span>
          </button>
          <button
            type="button"
            onClick={() => applyPreset("protein")}
            className={`px-2.5 py-1.5 rounded-xl text-xs font-bold border transition-all text-left flex flex-col ${
              constraints.min_protein_pdv === 30
                ? "bg-emerald-50 border-emerald-400 text-emerald-900 shadow-xs"
                : "bg-slate-50 border-slate-200 text-slate-700 hover:bg-slate-100"
            }`}
          >
            <span>💪 High Protein</span>
            <span className="text-[10px] font-normal text-slate-500">≥ 30% PDV</span>
          </button>
          <button
            type="button"
            onClick={() => applyPreset("light")}
            className={`px-2.5 py-1.5 rounded-xl text-xs font-bold border transition-all text-left flex flex-col ${
              constraints.max_calories === 400
                ? "bg-emerald-50 border-emerald-400 text-emerald-900 shadow-xs"
                : "bg-slate-50 border-slate-200 text-slate-700 hover:bg-slate-100"
            }`}
          >
            <span>🥗 Calorie Cap</span>
            <span className="text-[10px] font-normal text-slate-500">≤ 400 kcal</span>
          </button>
          <button
            type="button"
            onClick={() => applyPreset("allergen")}
            className={`px-2.5 py-1.5 rounded-xl text-xs font-bold border transition-all text-left flex flex-col ${
              constraints.exclude_allergens.includes("dairy") &&
              constraints.exclude_allergens.includes("nuts")
                ? "bg-emerald-50 border-emerald-400 text-emerald-900 shadow-xs"
                : "bg-slate-50 border-slate-200 text-slate-700 hover:bg-slate-100"
            }`}
          >
            <span>🚫 Clean Allergen</span>
            <span className="text-[10px] font-normal text-slate-500">No Dairy/Nuts</span>
          </button>
        </div>
      </div>

      {/* Algorithm Selector */}
      <div className="space-y-1.5 pt-1">
        <label
          htmlFor="algorithm-select"
          className="text-xs font-bold text-slate-700 uppercase tracking-wide text-[11px]"
        >
          Scoring Formulation
        </label>
        <select
          id="algorithm-select"
          value={algorithm}
          onChange={(e) => onAlgorithmChange(e.target.value as AlgorithmType)}
          className="w-full px-3 py-2 text-xs sm:text-sm rounded-xl border border-slate-300 bg-white font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-emerald-500"
        >
          <option value="proposed_idf_solver">
            Proposed IDF Solver (Coverage + Jaccard + IDF Retention)
          </option>
          <option value="tfidf_cosine">Baseline 1: Standard TF-IDF + Cosine</option>
          <option value="unweighted_jaccard">Baseline 2: Unweighted Jaccard</option>
          <option value="popularity">Baseline 3: Bayesian Popularity</option>
        </select>
      </div>

      {/* Range Sliders with Debounced Values */}
      <div className="space-y-4 pt-1">
        {/* Max Minutes */}
        <div className="space-y-1">
          <div className="flex justify-between text-xs font-semibold text-slate-700">
            <span>Max Prep Time Limit:</span>
            <span className="text-emerald-700 font-bold">
              {localMinutes >= 180 ? "No Limit" : `${localMinutes} mins`}
            </span>
          </div>
          <input
            type="range"
            min="10"
            max="180"
            step="5"
            aria-label="Max Preparation Time Limit in minutes"
            aria-valuemin={10}
            aria-valuemax={180}
            aria-valuenow={localMinutes}
            value={localMinutes}
            onChange={(e) => {
              isUserDraggingRef.current = true;
              setLocalMinutes(parseInt(e.target.value));
            }}
            className="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-emerald-600"
          />
        </div>

        {/* Max Calories */}
        <div className="space-y-1">
          <div className="flex justify-between text-xs font-semibold text-slate-700">
            <span>Max Calories Limit:</span>
            <span className="text-emerald-700 font-bold">
              {localCalories >= 1500 ? "No Limit" : `${localCalories} kcal`}
            </span>
          </div>
          <input
            type="range"
            min="150"
            max="1500"
            step="25"
            aria-label="Max Calories Limit in kcal"
            aria-valuemin={150}
            aria-valuemax={1500}
            aria-valuenow={localCalories}
            value={localCalories}
            onChange={(e) => {
              isUserDraggingRef.current = true;
              setLocalCalories(parseFloat(e.target.value));
            }}
            className="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-emerald-600"
          />
        </div>

        {/* Min Protein */}
        <div className="space-y-1">
          <div className="flex justify-between text-xs font-semibold text-slate-700">
            <span>Min Protein Limit:</span>
            <span className="text-emerald-700 font-bold">
              {localProtein <= 0 ? "No Limit" : `${localProtein}% PDV`}
            </span>
          </div>
          <input
            type="range"
            min="0"
            max="80"
            step="5"
            aria-label="Minimum Protein PDV Limit"
            aria-valuemin={0}
            aria-valuemax={80}
            aria-valuenow={localProtein}
            value={localProtein}
            onChange={(e) => {
              isUserDraggingRef.current = true;
              setLocalProtein(parseFloat(e.target.value));
            }}
            className="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-emerald-600"
          />
        </div>
      </div>

      {/* Allergen Exclusions */}
      <div className="space-y-2 pt-2 border-t border-slate-100">
        <label className="text-xs font-bold text-slate-700 uppercase tracking-wide text-[11px]">
          Exclude Allergens (Strict Bitmask)
        </label>
        <div className="grid grid-cols-3 gap-1.5">
          {ALLERGEN_OPTIONS.map((item) => {
            const isExcluded = constraints.exclude_allergens.includes(item.id);
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => toggleAllergen(item.id)}
                className={`px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition-all text-center ${
                  isExcluded
                    ? "bg-rose-50 border-rose-300 text-rose-700 shadow-xs"
                    : "bg-slate-50 border-slate-200 text-slate-600 hover:bg-slate-100"
                }`}
                aria-pressed={isExcluded}
              >
                {isExcluded ? "🚫 " : ""}
                {item.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Advanced Solver Weights Tuner */}
      {algorithm === "proposed_idf_solver" && (
        <div className="pt-2 border-t border-slate-100">
          <button
            type="button"
            onClick={() => setShowWeights(!showWeights)}
            className="w-full flex items-center justify-between text-xs font-bold text-slate-600 hover:text-slate-800"
          >
            <span>⚖️ Advanced Solver Weights (&alpha;, &beta;, &gamma;)</span>
            <span>{showWeights ? "▲" : "▼"}</span>
          </button>

          {showWeights && (
            <div className="mt-3 p-3 bg-slate-50 rounded-xl border border-slate-200 space-y-3">
              <div className="space-y-1">
                <div className="flex justify-between text-xs text-slate-600">
                  <span>Pantry Coverage (&alpha;):</span>
                  <span className="font-bold">{weights.alpha_coverage}</span>
                </div>
                <input
                  type="range"
                  min="0.0"
                  max="1.0"
                  step="0.05"
                  value={weights.alpha_coverage}
                  onChange={(e) =>
                    handleWeightChange(
                      "alpha_coverage",
                      parseFloat(e.target.value)
                    )
                  }
                  className="w-full h-1 bg-slate-300 rounded appearance-none cursor-pointer accent-emerald-600"
                />
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-xs text-slate-600">
                  <span>Jaccard Similarity (&beta;):</span>
                  <span className="font-bold">{weights.beta_jaccard}</span>
                </div>
                <input
                  type="range"
                  min="0.0"
                  max="1.0"
                  step="0.05"
                  value={weights.beta_jaccard}
                  onChange={(e) =>
                    handleWeightChange(
                      "beta_jaccard",
                      parseFloat(e.target.value)
                    )
                  }
                  className="w-full h-1 bg-slate-300 rounded appearance-none cursor-pointer accent-emerald-600"
                />
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-xs text-slate-600">
                  <span>IDF Retention (&gamma;):</span>
                  <span className="font-bold">{weights.gamma_idf}</span>
                </div>
                <input
                  type="range"
                  min="0.0"
                  max="1.0"
                  step="0.05"
                  value={weights.gamma_idf}
                  onChange={(e) =>
                    handleWeightChange("gamma_idf", parseFloat(e.target.value))
                  }
                  className="w-full h-1 bg-slate-300 rounded appearance-none cursor-pointer accent-emerald-600"
                />
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};

import React, { useState } from "react";
import {
  UserConstraints,
  SolverWeights,
  AlgorithmType,
} from "../types/api";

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

  const toggleAllergen = (id: string) => {
    const active = constraints.exclude_allergens.includes(id);
    const updated = active
      ? constraints.exclude_allergens.filter((a) => a !== id)
      : [...constraints.exclude_allergens, id];
    onConstraintsChange({ ...constraints, exclude_allergens: updated });
  };

  const handleWeightChange = (
    key: keyof SolverWeights,
    val: number
  ) => {
    // Rebalance so alpha + beta + gamma = 1.0
    const current = { ...weights, [key]: val };
    const total = current.alpha_coverage + current.beta_jaccard + current.gamma_idf;
    if (total > 0) {
      onWeightsChange({
        alpha_coverage: parseFloat((current.alpha_coverage / total).toFixed(2)),
        beta_jaccard: parseFloat((current.beta_jaccard / total).toFixed(2)),
        gamma_idf: parseFloat((1 - (current.alpha_coverage / total) - (current.beta_jaccard / total)).toFixed(2)),
      });
    }
  };

  return (
    <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-5 space-y-5">
      <div>
        <h2 className="text-lg font-bold text-slate-800 flex items-center gap-2">
          <span>⚙️</span> Hard Constraints & Solver Tuning
        </h2>
        <p className="text-xs text-slate-500">
          Enforce strict bounds on time, calories, allergens, and scoring
        </p>
      </div>

      {/* Algorithm Selector */}
      <div className="space-y-1.5">
        <label className="text-xs font-bold text-slate-700 uppercase tracking-wide">
          Scoring Algorithm
        </label>
        <select
          value={algorithm}
          onChange={(e) => onAlgorithmChange(e.target.value as AlgorithmType)}
          className="w-full px-3 py-2 text-sm rounded-lg border border-slate-300 bg-white font-medium text-slate-700 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-emerald-500"
        >
          <option value="proposed_idf_solver">
            Proposed Solver (Coverage + Jaccard + IDF Retention)
          </option>
          <option value="tfidf_cosine">Baseline 1: Standard TF-IDF + Cosine</option>
          <option value="unweighted_jaccard">Baseline 2: Unweighted Jaccard</option>
          <option value="popularity">Baseline 3: Bayesian Popularity</option>
        </select>
      </div>

      {/* Range Sliders */}
      <div className="space-y-4 pt-1">
        {/* Max Minutes */}
        <div className="space-y-1">
          <div className="flex justify-between text-xs font-semibold text-slate-700">
            <span>Max Prep Time:</span>
            <span className="text-emerald-700 font-bold">
              {constraints.max_minutes ? `${constraints.max_minutes} mins` : "Any"}
            </span>
          </div>
          <input
            type="range"
            min="10"
            max="180"
            step="5"
            value={constraints.max_minutes || 180}
            onChange={(e) =>
              onConstraintsChange({
                ...constraints,
                max_minutes: parseInt(e.target.value),
              })
            }
            className="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-emerald-600"
          />
        </div>

        {/* Max Calories */}
        <div className="space-y-1">
          <div className="flex justify-between text-xs font-semibold text-slate-700">
            <span>Max Calories:</span>
            <span className="text-emerald-700 font-bold">
              {constraints.max_calories ? `${constraints.max_calories} kcal` : "Any"}
            </span>
          </div>
          <input
            type="range"
            min="150"
            max="1500"
            step="25"
            value={constraints.max_calories || 1500}
            onChange={(e) =>
              onConstraintsChange({
                ...constraints,
                max_calories: parseFloat(e.target.value),
              })
            }
            className="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-emerald-600"
          />
        </div>

        {/* Min Protein */}
        <div className="space-y-1">
          <div className="flex justify-between text-xs font-semibold text-slate-700">
            <span>Min Protein (% PDV):</span>
            <span className="text-emerald-700 font-bold">
              {constraints.min_protein_pdv ? `${constraints.min_protein_pdv}% PDV` : "0% PDV"}
            </span>
          </div>
          <input
            type="range"
            min="0"
            max="80"
            step="5"
            value={constraints.min_protein_pdv || 0}
            onChange={(e) =>
              onConstraintsChange({
                ...constraints,
                min_protein_pdv: parseFloat(e.target.value),
              })
            }
            className="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-emerald-600"
          />
        </div>
      </div>

      {/* Allergen Exclusions */}
      <div className="space-y-2 pt-2 border-t border-slate-100">
        <label className="text-xs font-bold text-slate-700 uppercase tracking-wide">
          Exclude Allergens (Strict Bitmask)
        </label>
        <div className="grid grid-cols-3 gap-2">
          {ALLERGEN_OPTIONS.map((item) => {
            const isExcluded = constraints.exclude_allergens.includes(item.id);
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => toggleAllergen(item.id)}
                className={`px-2.5 py-1.5 rounded-lg text-xs font-semibold border transition-all text-center ${
                  isExcluded
                    ? "bg-rose-50 border-rose-300 text-rose-700 shadow-sm"
                    : "bg-slate-50 border-slate-200 text-slate-600 hover:bg-slate-100"
                }`}
              >
                {isExcluded ? "🚫 " : ""}{item.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Advanced Weight Tuner Collapsible */}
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
            <div className="mt-3 p-3 bg-slate-50 rounded-lg border border-slate-200 space-y-3">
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
                    handleWeightChange("alpha_coverage", parseFloat(e.target.value))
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
                    handleWeightChange("beta_jaccard", parseFloat(e.target.value))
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

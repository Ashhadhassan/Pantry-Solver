import React, { useEffect, useRef, useState } from "react";
import { AlgorithmType, SolverWeights, UserConstraints } from "../types/api";
import { ALGORITHMS } from "../lib/algorithms";

interface ConstraintPanelProps {
  constraints: UserConstraints;
  weights: SolverWeights;
  algorithm: AlgorithmType;
  onConstraintsChange: (c: UserConstraints) => void;
  onWeightsChange: (w: SolverWeights) => void;
  onAlgorithmChange: (a: AlgorithmType) => void;
}

const ALLERGENS = ["dairy", "gluten", "nuts", "eggs", "shellfish", "soy"];

// Slider positions at these ends mean "no limit"
const NO_LIMIT = { minutes: 180, calories: 1500, protein: 0 };
const SLIDER_DEBOUNCE_MS = 300;

const PRESETS: {
  key: string;
  title: string;
  hint: string;
  apply: (c: UserConstraints) => UserConstraints;
  isActive: (c: UserConstraints) => boolean;
}[] = [
  {
    key: "quick",
    title: "⚡ Quick prep",
    hint: "≤ 20 min",
    apply: (c) => ({ ...c, max_minutes: 20 }),
    isActive: (c) => c.max_minutes === 20,
  },
  {
    key: "protein",
    title: "💪 High protein",
    hint: "≥ 30% PDV",
    apply: (c) => ({ ...c, min_protein_pdv: 30, max_calories: 650 }),
    isActive: (c) => c.min_protein_pdv === 30,
  },
  {
    key: "light",
    title: "🥗 Light",
    hint: "≤ 400 kcal",
    apply: (c) => ({ ...c, max_calories: 400 }),
    isActive: (c) => c.max_calories === 400,
  },
  {
    key: "allergen",
    title: "🚫 Allergy-safe",
    hint: "No dairy or nuts",
    apply: (c) => ({ ...c, exclude_allergens: Array.from(new Set([...c.exclude_allergens, "dairy", "nuts"])) }),
    isActive: (c) => c.exclude_allergens.includes("dairy") && c.exclude_allergens.includes("nuts"),
  },
];

const EMPTY_CONSTRAINTS: UserConstraints = {
  max_minutes: null,
  max_calories: null,
  min_protein_pdv: null,
  exclude_allergens: [],
};

interface SliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  display: string;
  onChange: (v: number) => void;
}

const Slider: React.FC<SliderProps> = ({ label, value, min, max, step, display, onChange }) => (
  <label className="block space-y-1.5">
    <span className="flex justify-between text-xs font-semibold text-slate-700">
      <span>{label}</span>
      <span className="font-bold text-emerald-700">{display}</span>
    </span>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
      className="range"
    />
  </label>
);

export const ConstraintPanel: React.FC<ConstraintPanelProps> = ({
  constraints,
  weights,
  algorithm,
  onConstraintsChange,
  onWeightsChange,
  onAlgorithmChange,
}) => {
  const [showWeights, setShowWeights] = useState(false);

  // Sliders update local state immediately and push to the parent after a short pause
  const [minutes, setMinutes] = useState(constraints.max_minutes || NO_LIMIT.minutes);
  const [calories, setCalories] = useState(constraints.max_calories || NO_LIMIT.calories);
  const [protein, setProtein] = useState(constraints.min_protein_pdv || NO_LIMIT.protein);
  const dragging = useRef(false);
  const latest = useRef(constraints);
  latest.current = constraints;

  // External changes (presets, reset) move the sliders
  useEffect(() => {
    dragging.current = false;
    setMinutes(constraints.max_minutes || NO_LIMIT.minutes);
    setCalories(constraints.max_calories || NO_LIMIT.calories);
    setProtein(constraints.min_protein_pdv || NO_LIMIT.protein);
  }, [constraints.max_minutes, constraints.max_calories, constraints.min_protein_pdv]);

  useEffect(() => {
    if (!dragging.current) return;
    const timer = setTimeout(() => {
      const next = {
        max_minutes: minutes >= NO_LIMIT.minutes ? null : minutes,
        max_calories: calories >= NO_LIMIT.calories ? null : calories,
        min_protein_pdv: protein <= NO_LIMIT.protein ? null : protein,
      };
      const cur = latest.current;
      if (
        next.max_minutes !== cur.max_minutes ||
        next.max_calories !== cur.max_calories ||
        next.min_protein_pdv !== cur.min_protein_pdv
      ) {
        onConstraintsChange({ ...cur, ...next });
      }
      dragging.current = false;
    }, SLIDER_DEBOUNCE_MS);
    return () => clearTimeout(timer);
  }, [minutes, calories, protein, onConstraintsChange]);

  const drag = (setter: (v: number) => void) => (v: number) => {
    dragging.current = true;
    setter(v);
  };

  const toggleAllergen = (id: string) => {
    const list = constraints.exclude_allergens;
    onConstraintsChange({
      ...constraints,
      exclude_allergens: list.includes(id) ? list.filter((a) => a !== id) : [...list, id],
    });
  };

  // Keep the three weights summing to 1 when one slider moves
  const setWeight = (key: keyof SolverWeights, value: number) => {
    const w = { ...weights, [key]: value };
    const total = w.alpha_coverage + w.beta_jaccard + w.gamma_idf;
    if (total <= 0) return;
    const alpha = Number((w.alpha_coverage / total).toFixed(2));
    const beta = Number((w.beta_jaccard / total).toFixed(2));
    onWeightsChange({ alpha_coverage: alpha, beta_jaccard: beta, gamma_idf: Number((1 - alpha - beta).toFixed(2)) });
  };

  return (
    <section className="card space-y-5 p-5">
      <div>
        <h2 className="flex items-center gap-2 text-base font-black text-slate-800">
          <span aria-hidden>⚙️</span> Limits & scoring
        </h2>
        <p className="text-xs text-slate-500">Hard limits remove recipes; the scoring method ranks what is left.</p>
      </div>

      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <span className="section-label">Presets</span>
          <button
            type="button"
            onClick={() => onConstraintsChange(EMPTY_CONSTRAINTS)}
            className="text-[11px] font-semibold text-slate-500 transition-colors hover:text-slate-800"
          >
            Clear limits
          </button>
        </div>
        <div className="grid grid-cols-2 gap-1.5">
          {PRESETS.map((p) => {
            const active = p.isActive(constraints);
            return (
              <button
                key={p.key}
                type="button"
                aria-pressed={active}
                onClick={() => onConstraintsChange(p.apply(constraints))}
                className={`flex flex-col rounded-xl border px-2.5 py-1.5 text-left text-xs font-bold transition-colors ${
                  active
                    ? "border-emerald-400 bg-emerald-50 text-emerald-900 shadow-xs"
                    : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
                }`}
              >
                <span>{p.title}</span>
                <span className="text-[10px] font-normal text-slate-500">{p.hint}</span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="space-y-1.5">
        <label htmlFor="algorithm-select" className="section-label">
          Scoring method
        </label>
        <select
          id="algorithm-select"
          value={algorithm}
          onChange={(e) => onAlgorithmChange(e.target.value as AlgorithmType)}
          className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 focus:border-emerald-500 focus:outline-none focus:ring-2 focus:ring-emerald-500 sm:text-sm"
        >
          {ALGORITHMS.map((a) => (
            <option key={a.key} value={a.key}>
              {a.name}
            </option>
          ))}
        </select>
        <p className="text-[11px] text-slate-500">{ALGORITHMS.find((a) => a.key === algorithm)?.summary}</p>
      </div>

      <div className="space-y-4">
        <Slider
          label="Max prep time"
          value={minutes}
          min={10}
          max={NO_LIMIT.minutes}
          step={5}
          display={minutes >= NO_LIMIT.minutes ? "No limit" : `${minutes} min`}
          onChange={drag(setMinutes)}
        />
        <Slider
          label="Max calories"
          value={calories}
          min={150}
          max={NO_LIMIT.calories}
          step={25}
          display={calories >= NO_LIMIT.calories ? "No limit" : `${calories} kcal`}
          onChange={drag(setCalories)}
        />
        <Slider
          label="Min protein"
          value={protein}
          min={0}
          max={80}
          step={5}
          display={protein <= NO_LIMIT.protein ? "No limit" : `${protein}% PDV`}
          onChange={drag(setProtein)}
        />
      </div>

      <fieldset className="space-y-2">
        <legend className="section-label">Exclude allergens</legend>
        <div className="grid grid-cols-3 gap-1.5">
          {ALLERGENS.map((id) => {
            const excluded = constraints.exclude_allergens.includes(id);
            return (
              <button
                key={id}
                type="button"
                aria-pressed={excluded}
                onClick={() => toggleAllergen(id)}
                className={`rounded-xl border px-2.5 py-1.5 text-center text-xs font-semibold capitalize transition-colors ${
                  excluded
                    ? "border-rose-300 bg-rose-50 text-rose-700 shadow-xs"
                    : "border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100"
                }`}
              >
                {excluded && "🚫 "}
                {id}
              </button>
            );
          })}
        </div>
      </fieldset>

      {algorithm === "proposed_idf_solver" && (
        <div className="border-t border-slate-100 pt-4">
          <button
            type="button"
            aria-expanded={showWeights}
            onClick={() => setShowWeights(!showWeights)}
            className="flex w-full items-center justify-between text-xs font-bold text-slate-600 hover:text-slate-800"
          >
            <span>⚖️ Solver weights (&alpha;, &beta;, &gamma;)</span>
            <span aria-hidden>{showWeights ? "▲" : "▼"}</span>
          </button>
          {showWeights && (
            <div className="mt-3 space-y-3 rounded-xl border border-slate-200 bg-slate-50 p-3">
              <Slider label="Coverage (α)" value={weights.alpha_coverage} min={0} max={1} step={0.05}
                display={weights.alpha_coverage.toFixed(2)} onChange={(v) => setWeight("alpha_coverage", v)} />
              <Slider label="IDF Jaccard (β)" value={weights.beta_jaccard} min={0} max={1} step={0.05}
                display={weights.beta_jaccard.toFixed(2)} onChange={(v) => setWeight("beta_jaccard", v)} />
              <Slider label="IDF retention (γ)" value={weights.gamma_idf} min={0} max={1} step={0.05}
                display={weights.gamma_idf.toFixed(2)} onChange={(v) => setWeight("gamma_idf", v)} />
            </div>
          )}
        </div>
      )}
    </section>
  );
};

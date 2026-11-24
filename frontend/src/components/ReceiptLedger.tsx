import React, { useEffect, useMemo, useRef, useState } from "react";
import { AlgorithmType, RecipeRecommendation, SolverWeights } from "../types/api";
import { proposedScore } from "../lib/score";
import { TierBadge } from "./ui/TierBadge";

interface ReceiptLedgerProps {
  recipe: RecipeRecommendation | null;
  weights: SolverWeights;
  algorithm: AlgorithmType;
  onClose: () => void;
}

/** Modal ledger for one recipe. Keyed by recipe id so simulator and checklist state reset per recipe. */
export const ReceiptLedger: React.FC<ReceiptLedgerProps> = ({ recipe, ...rest }) =>
  recipe ? <LedgerDialog key={recipe.recipe_id} recipe={recipe} {...rest} /> : null;

const toggleIn = <T,>(set: Set<T>, value: T): Set<T> => {
  const next = new Set(set);
  if (next.has(value)) next.delete(value);
  else next.add(value);
  return next;
};

const LedgerDialog: React.FC<Omit<ReceiptLedgerProps, "recipe"> & { recipe: RecipeRecommendation }> = ({
  recipe,
  weights,
  algorithm,
  onClose,
}) => {
  const { ledger, steps } = recipe;
  const [bought, setBought] = useState<Set<string>>(new Set());
  const [doneSteps, setDoneSteps] = useState<Set<number>>(new Set());
  const closeRef = useRef<HTMLButtonElement>(null);

  // Escape closes, the page behind does not scroll, focus starts on the close button
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    document.addEventListener("keydown", onKey);
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeRef.current?.focus();
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = overflow;
    };
  }, [onClose]);

  const isProposed = algorithm === "proposed_idf_solver";
  // The simulator always uses the proposed formula; compare against its own no-purchase score
  const base = useMemo(() => proposedScore(recipe, weights, new Set()), [recipe, weights]);
  const sim = useMemo(() => proposedScore(recipe, weights, bought), [recipe, weights, bought]);
  const shownScore = bought.size === 0 && isProposed ? recipe.match_score : sim.score;
  const delta = sim.score - base.score;

  return (
    <div
      className="fixed inset-0 z-50 flex animate-fade-in items-center justify-center overflow-y-auto bg-slate-900/60 p-3 backdrop-blur-sm sm:p-4"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="ledger-title"
        className="flex max-h-[92vh] w-full max-w-2xl animate-pop-in flex-col overflow-hidden rounded-3xl border border-slate-200 bg-white shadow-2xl"
      >
        <header className="flex items-start justify-between gap-4 bg-slate-900 px-6 py-4 text-white">
          <div>
            <p className="text-[10px] font-black uppercase tracking-wider text-emerald-400">
              Itemized explanation ledger
            </p>
            <h3 id="ledger-title" className="text-lg font-bold leading-tight sm:text-xl">
              {recipe.name}
            </h3>
          </div>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label="Close ledger"
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-800 text-lg text-slate-300 transition-colors hover:bg-slate-700 hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400"
          >
            ×
          </button>
        </header>

        <div className="space-y-6 overflow-y-auto p-5 text-xs text-slate-700 sm:p-6 sm:text-sm">
          {/* Score and what-if simulator */}
          <section className="space-y-3 rounded-2xl border border-emerald-200 bg-gradient-to-br from-emerald-50 to-emerald-100/50 p-4">
            <div className="flex items-center justify-between gap-3">
              <div>
                <span className="text-[11px] font-bold uppercase tracking-wide text-emerald-800">
                  {bought.size > 0 ? "Simulated match score" : isProposed ? "Match score" : "Proposed-solver score"}
                </span>
                <div className="flex items-baseline gap-2">
                  <span className="text-3xl font-black text-emerald-800">{shownScore.toFixed(1)}%</span>
                  {delta > 0.05 && (
                    <span className="rounded-full bg-emerald-200/80 px-2 py-0.5 text-xs font-bold text-emerald-700">
                      +{delta.toFixed(1)} pts
                    </span>
                  )}
                </div>
              </div>
              {bought.size > 0 && (
                <button
                  type="button"
                  onClick={() => setBought(new Set())}
                  className="rounded-lg bg-emerald-200 px-2.5 py-1 text-[11px] font-bold text-emerald-900 transition-colors hover:bg-emerald-300"
                >
                  Reset simulation
                </button>
              )}
            </div>
            <dl className="grid grid-cols-3 gap-2 border-t border-emerald-200/60 pt-2 font-mono text-[11px]">
              {([
                ["Coverage", sim.coverage],
                ["IDF Jaccard", sim.jaccard],
                ["IDF retention", sim.idfRetention],
              ] as const).map(([label, value]) => (
                <div key={label} className="text-slate-600">
                  <dt className="inline">{label}: </dt>
                  <dd className="inline font-bold text-slate-900">{(value * 100).toFixed(0)}%</dd>
                </div>
              ))}
            </dl>
            {!isProposed && (
              <p className="pt-1 text-[11px] italic text-slate-500">
                The what-if simulator always uses the proposed solver's formula, so this score differs from the
                baseline score on the card.
              </p>
            )}
          </section>

          <blockquote className="rounded-xl border-l-4 border-emerald-500 bg-slate-50 p-3.5 text-xs italic leading-relaxed text-slate-700">
            {ledger.summary_text}
          </blockquote>

          {/* Matched and missing ingredients */}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <section className="space-y-2 rounded-2xl border border-emerald-100 bg-emerald-50/40 p-4">
              <h4 className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wide text-emerald-950">
                <span aria-hidden>✓</span> In pantry ({ledger.matched_ingredients.length})
              </h4>
              <ul className="max-h-48 space-y-1.5 overflow-y-auto pr-1">
                {ledger.matched_ingredients.map((item) => (
                  <li
                    key={item.name}
                    className="flex items-center justify-between rounded-lg border border-emerald-200/60 bg-white/90 px-2.5 py-1.5 text-xs shadow-2xs"
                  >
                    <span className="font-medium capitalize text-slate-800">{item.name}</span>
                    <span className="font-mono text-[10px] text-slate-400">IDF {item.idf.toFixed(2)}</span>
                  </li>
                ))}
              </ul>
            </section>

            <section className="space-y-2 rounded-2xl border border-amber-100 bg-amber-50/40 p-4">
              <h4 className="flex items-center justify-between text-xs font-bold uppercase tracking-wide text-amber-950">
                <span className="flex items-center gap-1.5">
                  <span aria-hidden>🛒</span> Missing ({ledger.missing_ingredients.length})
                </span>
                {ledger.missing_ingredients.length > 0 && (
                  <span className="text-[10px] font-normal normal-case text-amber-800">tick to simulate buying</span>
                )}
              </h4>
              {ledger.missing_ingredients.length === 0 ? (
                <p className="py-3 text-center text-xs italic text-emerald-700">Nothing missing: you can cook this now.</p>
              ) : (
                <ul className="max-h-48 space-y-1.5 overflow-y-auto pr-1">
                  {ledger.missing_ingredients.map((item) => {
                    const isBought = bought.has(item.name);
                    return (
                      <li
                        key={item.name}
                        className={`rounded-xl border p-2 text-xs transition-colors ${
                          isBought ? "border-emerald-300 bg-emerald-50 shadow-xs" : "border-amber-200/70 bg-white/90"
                        }`}
                      >
                        <label className="flex cursor-pointer items-center justify-between gap-2">
                          <span className="flex items-center gap-2">
                            <input
                              type="checkbox"
                              checked={isBought}
                              onChange={() => setBought((s) => toggleIn(s, item.name))}
                              className="h-3.5 w-3.5 rounded accent-emerald-600"
                            />
                            <span
                              className={`font-semibold capitalize ${
                                isBought ? "text-emerald-900 line-through opacity-70" : "text-slate-800"
                              }`}
                            >
                              {item.name}
                            </span>
                          </span>
                          <span className={`font-mono text-[11px] font-bold ${isBought ? "text-emerald-700" : "text-rose-600"}`}>
                            {isBought ? "bought" : `${item.score_penalty_pct.toFixed(1)}%`}
                          </span>
                        </label>
                        <div className="mt-1 flex items-center gap-2 pl-[22px] text-[10px]">
                          <TierBadge tier={item.tier} />
                          <span className="font-mono text-slate-400">IDF {item.idf.toFixed(2)}</span>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              )}
            </section>
          </div>

          {/* Constraint checks */}
          <section className="space-y-2">
            <h4 className="text-xs font-bold uppercase tracking-wide text-slate-800">Hard constraint checks</h4>
            <div className="overflow-x-auto rounded-2xl border border-slate-200">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 bg-slate-100 font-semibold text-slate-700">
                  <tr>
                    <th className="px-3 py-2.5">Constraint</th>
                    <th className="px-3 py-2.5">Recipe</th>
                    <th className="px-3 py-2.5">Limit</th>
                    <th className="px-3 py-2.5 text-right">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {ledger.constraint_checks.map((check) => (
                    <tr key={check.constraint}>
                      <td className="px-3 py-2.5 font-medium text-slate-800">{check.constraint}</td>
                      <td className="px-3 py-2.5 text-slate-600">{check.actual}</td>
                      <td className="px-3 py-2.5 text-slate-500">{check.limit}</td>
                      <td className="px-3 py-2.5 text-right">
                        <span
                          className={`inline-flex items-center gap-1 whitespace-nowrap rounded-full px-2 py-0.5 text-[11px] font-bold ${
                            check.passed ? "bg-emerald-100 text-emerald-700" : "bg-rose-100 text-rose-700"
                          }`}
                        >
                          {check.passed ? "✓ Passed" : "✗ Violated"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Cooking checklist */}
          {steps.length > 0 && (
            <section className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <h4 className="font-bold uppercase tracking-wide text-slate-800">
                  Steps ({doneSteps.size} of {steps.length} done)
                </h4>
                {doneSteps.size > 0 && (
                  <button
                    type="button"
                    onClick={() => setDoneSteps(new Set())}
                    className="font-medium text-slate-400 hover:text-slate-600"
                  >
                    Reset
                  </button>
                )}
              </div>
              <ol className="space-y-1 rounded-2xl border border-slate-200 bg-slate-50 p-3">
                {steps.map((step, idx) => {
                  const isDone = doneSteps.has(idx);
                  return (
                    <li key={idx}>
                      <label
                        className={`flex cursor-pointer items-start gap-3 rounded-xl p-2 transition-colors ${
                          isDone ? "bg-emerald-50/60 text-slate-400 line-through" : "text-slate-800 hover:bg-white"
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={isDone}
                          onChange={() => setDoneSteps((s) => toggleIn(s, idx))}
                          className="mt-0.5 accent-emerald-600"
                        />
                        <span className="text-xs leading-relaxed">
                          <strong className="mr-1.5 font-mono text-slate-500">{idx + 1}.</strong>
                          {step}
                        </span>
                      </label>
                    </li>
                  );
                })}
              </ol>
            </section>
          )}
        </div>

        <footer className="flex items-center justify-between border-t border-slate-200 bg-slate-100 px-6 py-3.5">
          <span className="font-mono text-[11px] text-slate-500">Recipe #{recipe.recipe_id}</span>
          <button type="button" onClick={onClose} className="btn-primary px-5 py-2">
            Close
          </button>
        </footer>
      </div>
    </div>
  );
};

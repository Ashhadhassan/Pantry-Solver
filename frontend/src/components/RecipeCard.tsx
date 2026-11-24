import React from "react";
import { AlgorithmType, RecipeRecommendation } from "../types/api";
import { algorithmInfo } from "../lib/algorithms";

interface RecipeCardProps {
  recipe: RecipeRecommendation;
  rank: number;
  algorithm: AlgorithmType;
  onOpenLedger: (recipe: RecipeRecommendation) => void;
}

const MAX_MISSING_SHOWN = 4;

function scoreTone(score: number): string {
  if (score >= 80) return "border-emerald-300 bg-emerald-50 text-emerald-700";
  if (score >= 60) return "border-amber-300 bg-amber-50 text-amber-700";
  return "border-slate-300 bg-slate-100 text-slate-700";
}

const ReadyBadge: React.FC = () => (
  <span className="inline-flex items-center rounded-full border border-emerald-300 bg-emerald-100 px-2.5 py-0.5 text-[11px] font-bold text-emerald-800">
    ✓ Ready to cook: nothing missing
  </span>
);

const Stat: React.FC<{ icon: string; children: React.ReactNode }> = ({ icon, children }) => (
  <span className="chip bg-slate-100 text-slate-600">
    <span aria-hidden>{icon}</span> {children}
  </span>
);

export const RecipeCard: React.FC<RecipeCardProps> = ({ recipe, rank, algorithm, onOpenLedger }) => {
  const { match_score, score_breakdown, nutrition, ledger } = recipe;
  const missing = ledger.missing_ingredients;
  const total = ledger.matched_ingredients.length + missing.length;
  const info = algorithmInfo(algorithm);
  const isProposed = algorithm === "proposed_idf_solver";

  return (
    <article className="card space-y-4 p-5 transition-shadow hover:shadow-md">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 flex-1 space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-xs font-black text-slate-600">#{rank}</span>
            <h3 className="text-base font-bold leading-snug text-slate-900">{recipe.name}</h3>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <Stat icon="⏱">{recipe.minutes} min</Stat>
            <Stat icon="🔥">{nutrition.calories.toFixed(0)} kcal</Stat>
            <Stat icon="💪">{nutrition.protein_pdv.toFixed(0)}% protein</Stat>
            <Stat icon="★">{score_breakdown.popularity_bayesian.toFixed(1)}</Stat>
          </div>
        </div>

        <div className={`min-w-[84px] rounded-2xl border px-3 py-2 text-center shadow-2xs ${scoreTone(match_score)}`}>
          <div className="text-xl font-black leading-none tracking-tight">
            {algorithm === "popularity" ? `★ ${(match_score / 20).toFixed(1)}` : `${match_score.toFixed(1)}%`}
          </div>
          <div className="mt-1 text-[10px] font-black uppercase tracking-tight opacity-80">{info.scoreLabel}</div>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200/80 bg-slate-50 p-2.5 text-xs">
        <span className="text-slate-600">
          {isProposed ? "Pantry overlap: " : `${info.summary} · `}
          <strong className="text-emerald-700">
            {ledger.matched_ingredients.length} of {total}
          </strong>
          {!isProposed && " ingredients in pantry"}
        </span>
        {isProposed && (
          <span className="flex items-center gap-3 font-mono text-[11px] text-slate-500">
            <span>
              Cov <strong className="text-slate-800">{(score_breakdown.coverage_ratio * 100).toFixed(0)}%</strong>
            </span>
            <span>
              Jac <strong className="text-slate-800">{(score_breakdown.jaccard_similarity * 100).toFixed(0)}%</strong>
            </span>
            <span>
              IDF <strong className="text-slate-800">{(score_breakdown.idf_retention_score * 100).toFixed(0)}%</strong>
            </span>
          </span>
        )}
      </div>

      {missing.length === 0 ? (
        <ReadyBadge />
      ) : (
        <div className="space-y-1.5">
          <div className="section-label text-slate-400">
            Shopping list · {missing.length} item{missing.length > 1 ? "s" : ""}
          </div>
          <div className="flex flex-wrap gap-1.5">
            {missing.slice(0, MAX_MISSING_SHOWN).map((item) => (
              <span key={item.name} className="chip border border-amber-200 bg-amber-50 capitalize text-amber-900">
                {item.name}
                {isProposed && (
                  <span className="font-mono font-bold text-rose-600">{item.score_penalty_pct.toFixed(0)}%</span>
                )}
              </span>
            ))}
            {missing.length > MAX_MISSING_SHOWN && (
              <span className="self-center text-[11px] text-slate-400">+{missing.length - MAX_MISSING_SHOWN} more</span>
            )}
          </div>
        </div>
      )}

      <div className="border-t border-slate-100 pt-3">
        <button type="button" onClick={() => onOpenLedger(recipe)} className="btn-primary">
          <span aria-hidden>🧾</span> View itemized ledger
        </button>
      </div>
    </article>
  );
};

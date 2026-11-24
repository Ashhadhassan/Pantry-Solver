import React, { useEffect, useState } from "react";
import { solverClient } from "../api/solverClient";
import { EvaluationMetricDetail, EvaluationSummaryResponse } from "../types/api";
import { ALGORITHMS } from "../lib/algorithms";

type MetricKey = keyof EvaluationMetricDetail;

const COLUMNS: { key: MetricKey; label: string; better: "high" | "low"; format: (v: number) => string }[] = [
  { key: "hit_at_5", label: "Hit@5", better: "high", format: (v) => `${(v * 100).toFixed(1)}%` },
  { key: "hit_at_10", label: "Hit@10", better: "high", format: (v) => `${(v * 100).toFixed(1)}%` },
  { key: "mrr", label: "MRR", better: "high", format: (v) => v.toFixed(3) },
  { key: "mmic_at_5", label: "MMIC@5", better: "low", format: (v) => v.toFixed(2) },
  { key: "mmic_at_10", label: "MMIC@10", better: "low", format: (v) => v.toFixed(2) },
  { key: "cvr", label: "CVR", better: "high", format: (v) => `${(v * 100).toFixed(0)}%` },
];

const PROPOSED = "proposed_idf_solver";

function bestValue(data: EvaluationSummaryResponse, col: (typeof COLUMNS)[number]): number {
  const values = ALGORITHMS.map((a) => data.algorithms[a.key]?.[col.key]).filter((v): v is number => v != null);
  return col.better === "high" ? Math.max(...values) : Math.min(...values);
}

const BarChart: React.FC<{
  title: string;
  note: string;
  data: EvaluationSummaryResponse;
  metric: MetricKey;
  scale: number;
  format: (v: number) => string;
  barClass: string;
}> = ({ title, note, data, metric, scale, format, barClass }) => (
  <div className="card space-y-4 p-5">
    <div className="flex items-baseline justify-between gap-2">
      <h4 className="text-xs font-bold uppercase tracking-wide text-slate-800">{title}</h4>
      <span className="text-[11px] text-slate-400">{note}</span>
    </div>
    <div className="space-y-3">
      {ALGORITHMS.map((algo) => {
        const value = data.algorithms[algo.key]?.[metric] ?? 0;
        return (
          <div key={algo.key} className="space-y-1">
            <div className="flex justify-between text-xs">
              <span className={algo.key === PROPOSED ? "font-bold text-slate-900" : "font-medium text-slate-600"}>
                {algo.name}
              </span>
              <span className="font-mono font-bold text-slate-900">{format(value)}</span>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
              <div
                className={`h-full rounded-full ${algo.key === PROPOSED ? "bg-emerald-500" : barClass}`}
                style={{ width: `${Math.min(100, Math.max(0, (value / scale) * 100))}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  </div>
);

export const EvalDashboard: React.FC = () => {
  const [data, setData] = useState<EvaluationSummaryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    solverClient
      .getEvaluationSummary()
      .then(setData)
      .catch((err: Error) => setError(err.message || "Failed to load the evaluation report"));
  }, []);

  if (error) {
    return <div className="rounded-2xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800">{error}</div>;
  }
  if (!data) {
    return (
      <div className="card space-y-3 p-10 text-center">
        <div className="mx-auto h-8 w-8 animate-spin rounded-full border-4 border-emerald-500 border-t-transparent" />
        <p className="text-sm text-slate-500">Loading benchmark…</p>
      </div>
    );
  }

  const params = data.parameters ?? {};
  const maxMmic = Math.max(...ALGORITHMS.map((a) => data.algorithms[a.key]?.mmic_at_5 ?? 0), 1);

  return (
    <div className="space-y-6">
      <div className="card flex flex-wrap items-center justify-between gap-3 p-6">
        <div>
          <h2 className="flex items-center gap-2 text-xl font-bold text-slate-900">
            <span aria-hidden>📊</span> Offline benchmark
          </h2>
          <p className="text-xs text-slate-500">
            {data.total_simulated_sessions.toLocaleString()} sessions
            {params.corpus_recipes ? ` · ${Number(params.corpus_recipes).toLocaleString()} recipes` : ""}
            {params.history_source === "real_user_interactions" ? " · real Food.com user histories" : ""}
          </p>
        </div>
        <span className="rounded-full bg-sky-100 px-3 py-1 text-xs font-bold text-sky-800">
          Seed {params.seed ?? "–"} · reproducible
        </span>
      </div>

      <div className="card overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/50 px-6 py-4">
          <h3 className="text-sm font-bold uppercase tracking-wide text-slate-800">Results</h3>
          <span className="text-xs text-slate-500">
            <span className="rounded bg-emerald-100 px-1.5 py-0.5 font-semibold text-emerald-800">Best</span> per column ·
            higher is better except MMIC
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 bg-slate-100 font-semibold text-slate-700">
              <tr>
                <th className="px-4 py-3">Algorithm</th>
                {COLUMNS.map((c) => (
                  <th key={c.key} className="whitespace-nowrap px-4 py-3 text-center">
                    {c.label} {c.better === "high" ? "↑" : "↓"}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {ALGORITHMS.map((algo) => {
                const metrics = data.algorithms[algo.key];
                if (!metrics) return null;
                return (
                  <tr key={algo.key} className={algo.key === PROPOSED ? "bg-emerald-50/40" : ""}>
                    <td className="whitespace-nowrap px-4 py-3 font-bold text-slate-900">
                      {algo.key === PROPOSED && <span className="mr-1.5 text-emerald-600">★</span>}
                      {algo.name}
                    </td>
                    {COLUMNS.map((col) => {
                      const isBest = metrics[col.key] === bestValue(data, col) && col.key !== "cvr";
                      return (
                        <td key={col.key} className="px-4 py-3 text-center font-mono">
                          <span className={isBest ? "rounded bg-emerald-100 px-1.5 py-0.5 font-bold text-emerald-800" : ""}>
                            {col.format(metrics[col.key])}
                          </span>
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
        <BarChart
          title="Held-out recipe in top 10 (Hit@10)"
          note="Higher is better"
          data={data}
          metric="hit_at_10"
          scale={1}
          format={(v) => `${(v * 100).toFixed(1)}%`}
          barClass="bg-slate-400"
        />
        <BarChart
          title="Missing ingredients, top 5 (MMIC@5)"
          note="Lower is better"
          data={data}
          metric="mmic_at_5"
          scale={maxMmic}
          format={(v) => `${v.toFixed(2)} items`}
          barClass="bg-amber-400"
        />
      </div>

      <div className="space-y-2 rounded-2xl border border-slate-200 bg-slate-100 p-5 text-xs text-slate-600">
        <h4 className="font-bold text-slate-800">How sessions are built</h4>
        <p className="leading-relaxed">
          Each session holds out a user's most recent liked recipe (rated 4 or 5) as the target. The pantry is the
          ingredients of that user's two previous liked recipes plus a random 70–85% of the target's ingredients.
          Hit@K and MRR measure how often each method recovers the held-out recipe. MMIC is the mean number of missing
          ingredients in the top results, so lower means easier to cook. CVR re-checks every recommendation against
          all constraints and is 100% by construction, so it is not highlighted.
        </p>
      </div>
    </div>
  );
};

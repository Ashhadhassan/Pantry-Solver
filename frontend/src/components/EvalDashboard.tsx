import React, { useEffect, useState } from "react";
import { solverClient } from "../api/solverClient";
import { EvaluationSummaryResponse } from "../types/api";

export const EvalDashboard: React.FC = () => {
  const [data, setData] = useState<EvaluationSummaryResponse | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchEval = async () => {
      try {
        setIsLoading(true);
        const res = await solverClient.getEvaluationSummary();
        setData(res);
      } catch (err: any) {
        setError(err.message || "Failed to load evaluation benchmark");
      } finally {
        setIsLoading(false);
      }
    };
    fetchEval();
  }, []);

  if (isLoading) {
    return (
      <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-8 text-center space-y-3">
        <div className="w-8 h-8 border-4 border-emerald-500 border-t-transparent rounded-full animate-spin mx-auto" />
        <p className="text-sm text-slate-500">Loading offline simulation benchmark metrics...</p>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="bg-rose-50 rounded-xl border border-rose-200 p-6 text-rose-800 text-sm">
        Failed to load evaluation metrics: {error}
      </div>
    );
  }

  const algos = [
    { key: "proposed_idf_solver", name: "Proposed IDF Solver", highlight: true },
    { key: "tfidf_cosine", name: "Baseline 1: TF-IDF Cosine", highlight: false },
    { key: "unweighted_jaccard", name: "Baseline 2: Unweighted Jaccard", highlight: false },
    { key: "popularity", name: "Baseline 3: Bayesian Popularity", highlight: false },
  ];

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-6 space-y-2">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-xl font-bold text-slate-900 flex items-center gap-2">
              <span>📊</span> Offline Benchmark & Simulation Dashboard
            </h2>
            <p className="text-xs text-slate-500">
              Temporal leave-one-out on real Food.com user histories across {data.total_simulated_sessions.toLocaleString()} sessions
            </p>
          </div>
          <span className="text-xs px-3 py-1 bg-blue-100 text-blue-800 font-bold rounded-full">
            Reproducible Benchmark
          </span>
        </div>
      </div>

      {/* Main Benchmark Comparison Table */}
      <div className="bg-white rounded-xl shadow-sm border border-slate-200 overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 bg-slate-50/50 flex items-center justify-between">
          <h3 className="text-sm font-bold text-slate-800 uppercase tracking-wide">
            Comparative Performance Metrics
          </h3>
          <span className="text-xs text-slate-400">
            Higher is better for Hit and MRR; Lower is better for Missing Items (MMIC)
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-100 text-slate-700 font-semibold border-b border-slate-200">
              <tr>
                <th className="py-3 px-4">Algorithm</th>
                <th className="py-3 px-4 text-center">Hit@5 ↑</th>
                <th className="py-3 px-4 text-center">Hit@10 ↑</th>
                <th className="py-3 px-4 text-center">MRR ↑</th>
                <th className="py-3 px-4 text-center">MMIC@5 ↓</th>
                <th className="py-3 px-4 text-center">MMIC@10 ↓</th>
                <th className="py-3 px-4 text-center">CVR (%)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {algos.map((algo) => {
                const metrics = data.algorithms[algo.key];
                if (!metrics) return null;
                return (
                  <tr
                    key={algo.key}
                    className={`hover:bg-slate-50 transition-colors ${
                      algo.highlight ? "bg-emerald-50/50 font-semibold" : ""
                    }`}
                  >
                    <td className="py-3 px-4 font-bold text-slate-900 flex items-center gap-2">
                      {algo.highlight && <span className="text-emerald-600">★</span>}
                      {algo.name}
                    </td>
                    <td className="py-3 px-4 text-center font-mono">
                      {(metrics.hit_at_5 * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-4 text-center font-mono">
                      {(metrics.hit_at_10 * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-4 text-center font-mono text-indigo-700 font-bold">
                      {metrics.mrr.toFixed(3)}
                    </td>
                    <td className="py-3 px-4 text-center font-mono text-emerald-700 font-bold">
                      {metrics.mmic_at_5.toFixed(2)} items
                    </td>
                    <td className="py-3 px-4 text-center font-mono">
                      {metrics.mmic_at_10.toFixed(2)} items
                    </td>
                    <td className="py-3 px-4 text-center font-mono text-slate-700">
                      {(metrics.cvr * 100).toFixed(0)}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Visual Bar Comparison Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {/* Hit@10 Comparison */}
        <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-5 space-y-4">
          <div className="flex justify-between items-center">
            <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wide">
              Hit Rate at Top-10 (Hit@10)
            </h4>
            <span className="text-xs text-slate-400">Target Recipe Retained</span>
          </div>
          <div className="space-y-3">
            {algos.map((algo) => {
              const val = (data.algorithms[algo.key]?.hit_at_10 || 0) * 100;
              return (
                <div key={algo.key} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="font-medium text-slate-700">{algo.name}</span>
                    <span className="font-bold text-slate-900">{val.toFixed(1)}%</span>
                  </div>
                  <div className="w-full bg-slate-100 rounded-full h-2.5 overflow-hidden">
                    <div
                      className={`h-2.5 rounded-full ${
                        algo.highlight ? "bg-emerald-500" : "bg-slate-400"
                      }`}
                      style={{ width: `${Math.min(100, Math.max(0, val))}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Missing Ingredients Comparison */}
        <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-5 space-y-4">
          <div className="flex justify-between items-center">
            <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wide">
              Mean Missing Ingredients at Top-5 (MMIC@5)
            </h4>
            <span className="text-xs text-slate-400">Lower is better</span>
          </div>
          <div className="space-y-3">
            {algos.map((algo) => {
              const val = data.algorithms[algo.key]?.mmic_at_5 || 0;
              // Max scale around 5 items
              const pct = (val / 5.0) * 100;
              return (
                <div key={algo.key} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="font-medium text-slate-700">{algo.name}</span>
                    <span className="font-bold text-slate-900">{val.toFixed(2)} items</span>
                  </div>
                  <div className="w-full bg-slate-100 rounded-full h-2.5 overflow-hidden">
                    <div
                      className={`h-2.5 rounded-full ${
                        algo.highlight ? "bg-emerald-500" : "bg-amber-500"
                      }`}
                      style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Protocol Notes Banner */}
      <div className="bg-slate-100 rounded-xl p-5 border border-slate-200 text-xs text-slate-600 space-y-2">
        <div className="font-bold text-slate-800">
          Simulation Methodology (Section 7.1)
        </div>
        <p className="leading-relaxed">
          Each session holds out a user's most recent liked recipe (rating 4+) as the target. The simulated pantry is the ingredients of the user's two previous liked recipes plus a random 70-85% of the target's ingredients. Hit@K and MRR measure how well each method recovers the held-out recipe; MMIC is the mean number of missing ingredients in the top results (lower is easier to cook). CVR re-checks every recommendation against all constraints and is 100% by construction.
        </p>
      </div>
    </div>
  );
};

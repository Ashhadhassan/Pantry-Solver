import { AlgorithmType } from "../types/api";

export interface AlgorithmInfo {
  key: AlgorithmType;
  /** Long name, used in the selector and the benchmark tables */
  name: string;
  /** One-word label shown under a recipe's score */
  scoreLabel: string;
  /** Short description shown on recipe cards for baselines */
  summary: string;
}

export const ALGORITHMS: AlgorithmInfo[] = [
  {
    key: "proposed_idf_solver",
    name: "Proposed IDF Solver",
    scoreLabel: "Match",
    summary: "Coverage + IDF-weighted Jaccard + IDF retention",
  },
  {
    key: "tfidf_cosine",
    name: "Baseline 1: TF-IDF Cosine",
    scoreLabel: "Cosine",
    summary: "Vector similarity ranking",
  },
  {
    key: "unweighted_jaccard",
    name: "Baseline 2: Unweighted Jaccard",
    scoreLabel: "Jaccard",
    summary: "Symmetric overlap ranking",
  },
  {
    key: "popularity",
    name: "Baseline 3: Bayesian Popularity",
    scoreLabel: "Rating",
    summary: "Historical rating ranking",
  },
];

export const algorithmInfo = (key: AlgorithmType): AlgorithmInfo =>
  ALGORITHMS.find((a) => a.key === key) ?? ALGORITHMS[0];

"""
Core Scoring Engine implementing the Proposed Set-Theoretic & IDF Solver
and the Three Benchmark Baselines (TF-IDF Cosine, Unweighted Jaccard, Bayesian Popularity).
Implements Section 3.2 and Section 3.3 of the System Implementation Document.
"""

from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from backend.app.schemas import SolverWeights, ScoreBreakdown


class RecipeScorer:
    """
    Ranks candidate recipes using the Proposed IDF-weighted solver or
    one of the three benchmark baselines, breaking ties with Bayesian popularity.
    """

    def __init__(
        self,
        recipes_df: pd.DataFrame,
        idf_dict: Dict[int, float],
        tfidf_artifact: Dict[str, Any]
    ):
        self.df = recipes_df
        self.idf_dict = idf_dict
        self.tfidf_vectorizer = tfidf_artifact.get("vectorizer")
        self.tfidf_matrix = tfidf_artifact.get("tfidf_matrix")

    def score_proposed_solver(
        self,
        candidate_indices: np.ndarray,
        pantry_ids: List[int],
        weights: SolverWeights
    ) -> List[Dict[str, Any]]:
        """
        Step 3.2: Proposed Set-Theoretic & IDF Scoring Engine.
        MatchScore(P, R) = 100 * (alpha * S_cov + beta * S_jac + gamma * S_idf)
        """
        if candidate_indices.size == 0 or not pantry_ids:
            return []

        # Normalize weights so alpha + beta + gamma = 1.0
        tot_w = weights.alpha_coverage + weights.beta_jaccard + weights.gamma_idf
        if tot_w <= 0:
            alpha, beta, gamma = 0.35, 0.15, 0.50
        else:
            alpha = weights.alpha_coverage / tot_w
            beta = weights.beta_jaccard / tot_w
            gamma = weights.gamma_idf / tot_w

        P_set = set(pantry_ids)
        scored_candidates = []

        cand_df = self.df.iloc[candidate_indices]

        for cand_idx, (_, row) in zip(candidate_indices, cand_df.iterrows()):
            recipe_ing_ids = row["ingredient_ids"]
            R_set = set(recipe_ing_ids)
            if not R_set:
                continue

            intersection = P_set.intersection(R_set)
            union = P_set.union(R_set)

            # 1. Pantry Coverage Ratio S_cov = |P intersect R| / |R|
            s_cov = len(intersection) / len(R_set)

            # 2. Jaccard Similarity S_jac = |P intersect R| / |P union R|
            s_jac = len(intersection) / len(union) if union else 0.0

            # 3. Normalized IDF Retention Score S_IDF = sum(IDF(intersection)) / sum(IDF(R))
            total_recipe_idf = sum(self.idf_dict.get(i, 1.0) for i in R_set)
            matched_idf = sum(self.idf_dict.get(i, 1.0) for i in intersection)
            s_idf = (matched_idf / total_recipe_idf) if total_recipe_idf > 0 else 0.0

            # 4. Unified Match Score (0 - 100%)
            match_score = 100.0 * (alpha * s_cov + beta * s_jac + gamma * s_idf)
            pop_score = float(row.get("popularity_score", 4.5))

            scored_candidates.append({
                "candidate_row_idx": cand_idx,
                "recipe_id": int(row["id"]),
                "match_score": round(match_score, 2),
                "popularity_score": pop_score,
                "score_breakdown": ScoreBreakdown(
                    coverage_ratio=round(s_cov, 3),
                    jaccard_similarity=round(s_jac, 3),
                    idf_retention_score=round(s_idf, 3),
                    popularity_bayesian=round(pop_score, 2)
                ),
                "matched_ids": list(intersection),
                "missing_ids": list(R_set - P_set),
                "recipe_row": row
            })

        # Sort descending by match_score, then break ties deterministically by popularity_score
        scored_candidates.sort(
            key=lambda x: (x["match_score"], x["popularity_score"]),
            reverse=True
        )
        return scored_candidates

    def score_baseline_tfidf_cosine(
        self,
        candidate_indices: np.ndarray,
        pantry_names: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Step 3.3 - Baseline 1: Standard TF-IDF + Cosine Similarity.
        Score_Cosine(P, R) = 100 * (v_P . v_R) / (||v_P||_2 * ||v_R||_2)
        """
        if candidate_indices.size == 0 or not pantry_names or self.tfidf_vectorizer is None:
            return []

        # Vectorize user session pantry string
        pantry_text = " ".join([p.lower().strip() for p in pantry_names])
        v_P = self.tfidf_vectorizer.transform([pantry_text])

        # Candidate sub-matrix
        v_R = self.tfidf_matrix[candidate_indices]
        cosine_sims = cosine_similarity(v_P, v_R).flatten()

        cand_df = self.df.iloc[candidate_indices]
        scored_candidates = []

        for cand_idx, sim, (_, row) in zip(candidate_indices, cosine_sims, cand_df.iterrows()):
            score = float(np.clip(sim * 100.0, 0.0, 100.0))
            pop_score = float(row.get("popularity_score", 4.5))
            scored_candidates.append({
                "candidate_row_idx": cand_idx,
                "recipe_id": int(row["id"]),
                "match_score": round(score, 2),
                "popularity_score": pop_score,
                "score_breakdown": ScoreBreakdown(
                    coverage_ratio=round(sim, 3),
                    jaccard_similarity=round(sim, 3),
                    idf_retention_score=round(sim, 3),
                    popularity_bayesian=round(pop_score, 2)
                ),
                "matched_ids": [],
                "missing_ids": [],
                "recipe_row": row
            })

        scored_candidates.sort(
            key=lambda x: (x["match_score"], x["popularity_score"]),
            reverse=True
        )
        return scored_candidates

    def score_baseline_unweighted_jaccard(
        self,
        candidate_indices: np.ndarray,
        pantry_ids: List[int]
    ) -> List[Dict[str, Any]]:
        """
        Step 3.3 - Baseline 2: Unweighted Jaccard Similarity.
        Score_Jaccard(P, R) = 100 * (|P intersect R| / |P union R|)
        """
        if candidate_indices.size == 0 or not pantry_ids:
            return []

        P_set = set(pantry_ids)
        cand_df = self.df.iloc[candidate_indices]
        scored_candidates = []

        for cand_idx, (_, row) in zip(candidate_indices, cand_df.iterrows()):
            R_set = set(row["ingredient_ids"])
            if not R_set:
                continue

            intersection = P_set.intersection(R_set)
            union = P_set.union(R_set)
            jaccard = (len(intersection) / len(union)) if union else 0.0
            score = round(jaccard * 100.0, 2)
            pop_score = float(row.get("popularity_score", 4.5))

            scored_candidates.append({
                "candidate_row_idx": cand_idx,
                "recipe_id": int(row["id"]),
                "match_score": score,
                "popularity_score": pop_score,
                "score_breakdown": ScoreBreakdown(
                    coverage_ratio=round(len(intersection) / len(R_set), 3),
                    jaccard_similarity=round(jaccard, 3),
                    idf_retention_score=round(jaccard, 3),
                    popularity_bayesian=round(pop_score, 2)
                ),
                "matched_ids": list(intersection),
                "missing_ids": list(R_set - P_set),
                "recipe_row": row
            })

        scored_candidates.sort(
            key=lambda x: (x["match_score"], x["popularity_score"]),
            reverse=True
        )
        return scored_candidates

    def score_baseline_popularity(
        self,
        candidate_indices: np.ndarray,
        pantry_ids: List[int]
    ) -> List[Dict[str, Any]]:
        """
        Step 3.3 - Baseline 3: Interaction-Based Popularity Filtering.
        Filters candidate recipes having at least one overlap (|P intersect R| >= 1)
        and ranks strictly by PopScore(R) scaled to [0, 100].
        """
        if candidate_indices.size == 0 or not pantry_ids:
            return []

        P_set = set(pantry_ids)
        cand_df = self.df.iloc[candidate_indices]
        scored_candidates = []

        for cand_idx, (_, row) in zip(candidate_indices, cand_df.iterrows()):
            R_set = set(row["ingredient_ids"])
            intersection = P_set.intersection(R_set)
            if not intersection:
                continue

            pop_score = float(row.get("popularity_score", 4.5))
            # Scale 0-5 rating to 0-100 score
            scaled_score = round(min(100.0, (pop_score / 5.0) * 100.0), 2)

            scored_candidates.append({
                "candidate_row_idx": cand_idx,
                "recipe_id": int(row["id"]),
                "match_score": scaled_score,
                "popularity_score": pop_score,
                "score_breakdown": ScoreBreakdown(
                    coverage_ratio=round(len(intersection) / len(R_set), 3),
                    jaccard_similarity=round(len(intersection) / len(P_set.union(R_set)), 3),
                    idf_retention_score=round(scaled_score / 100.0, 3),
                    popularity_bayesian=round(pop_score, 2)
                ),
                "matched_ids": list(intersection),
                "missing_ids": list(R_set - P_set),
                "recipe_row": row
            })

        scored_candidates.sort(
            key=lambda x: (x["match_score"], x["popularity_score"]),
            reverse=True
        )
        return scored_candidates

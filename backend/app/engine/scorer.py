"""
Core Scoring Engine implementing the Proposed Set-Theoretic & IDF Solver
and the Three Benchmark Baselines (TF-IDF Cosine, Unweighted Jaccard, Bayesian Popularity).

All scoring is fully vectorized over a sparse recipe x ingredient incidence matrix so a
query against ~227k recipes costs a few sparse mat-vecs instead of a Python loop per
candidate. Ranking is deterministic: score (2 d.p.) descending, then Bayesian popularity
descending, then candidate order (ascending recipe row index).
"""

from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd
from scipy import sparse

from backend.app import config
from backend.app.schemas import SolverWeights, ScoreBreakdown

DEFAULT_LIMIT = 100


class Scored:
    """Scores for a filtered candidate set, with deterministic ordering helpers."""

    def __init__(self, cand, scores, pop, inter, size, s_cov, s_jac, s_idf, smoothing=0.0, pantry_idf=0.0):
        self.cand = cand          # recipe row indices
        self.scores = scores      # final 0-100 score (rounded to 2 d.p.)
        self.inter = inter        # |P intersect R|
        self.size = size          # |R|
        self.s_cov = s_cov
        self.s_jac = s_jac
        self.s_idf = s_idf
        self.pop = pop
        self.smoothing = smoothing
        self.pantry_idf = pantry_idf
        # Single integer sort key: score (2 d.p.) major, popularity (4 d.p.) minor.
        self.key = (
            np.round(scores * 100.0).astype(np.int64) * 1_000_000
            + np.round(pop * 10_000.0).astype(np.int64)
        )

    def __len__(self) -> int:
        return int(self.cand.size)

    def order(self, limit: Optional[int] = None) -> np.ndarray:
        """Positions (into self.cand) in rank order; top `limit` only when given."""
        n = len(self)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        neg = -self.key
        if limit is None or limit >= n:
            return np.argsort(neg, kind="stable")
        kth = np.partition(neg, limit - 1)[limit - 1]
        sel = np.flatnonzero(neg <= kth)  # ascending position => deterministic ties
        sel = sel[np.argsort(neg[sel], kind="stable")]
        return sel[:limit]

    def top_rows(self, k: int) -> np.ndarray:
        """Recipe row indices of the top-k ranked candidates."""
        return self.cand[self.order(k)]

    def rank_of_row(self, row_idx: int) -> Optional[int]:
        """1-based rank of a recipe row, or None if it is not in the candidate set."""
        pos = np.flatnonzero(self.cand == row_idx)
        if pos.size == 0:
            return None
        p = int(pos[0])
        k = self.key[p]
        ahead = int(np.count_nonzero(self.key > k))
        ties_before = int(np.count_nonzero(self.key[:p] == k))
        return ahead + ties_before + 1


class RecipeScorer:
    """
    Ranks candidate recipes using the Proposed IDF-weighted solver or
    one of the three benchmark baselines, breaking ties with Bayesian popularity.
    """

    def __init__(
        self,
        recipes_df: pd.DataFrame,
        idf_dict: Dict[int, float],
        tfidf_artifact: Optional[Dict[str, Any]] = None
    ):
        self.df = recipes_df
        self.idf_dict = idf_dict
        n = len(recipes_df)
        self.V = (max(idf_dict) + 1) if idf_dict else 1

        # Binary recipe x ingredient incidence matrix (set semantics).
        id_lists = recipes_df["ingredient_ids"].tolist()
        lens = np.fromiter((len(set(x)) for x in id_lists), dtype=np.int64, count=n)
        rows = np.repeat(np.arange(n), [len(x) for x in id_lists])
        cols = np.concatenate([np.asarray(x, dtype=np.int64) for x in id_lists]) if n else np.empty(0, np.int64)
        m = sparse.csr_matrix((np.ones(cols.size, dtype=np.float32), (rows, cols)), shape=(n, self.V))
        m.sum_duplicates()
        m.data[:] = 1.0
        self.M = m
        self.size = np.diff(m.indptr).astype(np.int64)
        del lens

        self.idf_vec = np.ones(self.V, dtype=np.float32)
        for k, v in idf_dict.items():
            self.idf_vec[k] = v
        self.recipe_idf_sum = np.asarray(m @ self.idf_vec).ravel()
        self.pop = recipes_df["popularity_score"].to_numpy(dtype=np.float64) \
            if "popularity_score" in recipes_df.columns else np.full(n, 4.5)

        # TF-IDF baseline matrix (l2-normalized) over ingredient-level terms.
        tfidf_artifact = tfidf_artifact or {}
        self.tfidf_matrix = tfidf_artifact.get("tfidf_matrix")
        self.tfidf_idf = tfidf_artifact.get("idf")
        if self.tfidf_matrix is None or self.tfidf_idf is None or self.tfidf_matrix.shape[0] != n:
            from sklearn.feature_extraction.text import TfidfTransformer
            tr = TfidfTransformer(norm="l2", smooth_idf=True)
            self.tfidf_matrix = tr.fit_transform(m).tocsr()
            self.tfidf_idf = tr.idf_

    # ------------------------------------------------------------------ helpers
    def _pantry_vec(self, pantry_ids: List[int]) -> np.ndarray:
        v = np.zeros(self.V, dtype=np.float32)
        ids = [i for i in set(pantry_ids) if 0 <= i < self.V]
        v[ids] = 1.0
        return v

    def _mask_valid(self, cand: np.ndarray) -> np.ndarray:
        return cand[self.size[cand] > 0]

    # ------------------------------------------------------------- vectorized API
    def compute_proposed(self, cand: np.ndarray, pantry_ids: List[int], weights: SolverWeights,
                         smoothing: Optional[float] = None, idf_jaccard: Optional[bool] = None) -> Scored:
        """
        MatchScore(P, R) = 100 * (alpha*C + beta*J + gamma*W) with additive smoothing lambda:
          C = |P n R| / (|R| + lambda)                      (smoothed pantry coverage)
          J = IDF(P n R) / IDF(P u R)                       (IDF-weighted Jaccard; plain |P n R|/|P u R| if disabled)
          W = IDF(P n R) / (IDF(R) + lambda * mean_IDF(R))  (smoothed IDF retention)
        lambda = 0 recovers the unsmoothed formula. The breakdown reports the plain ratios.
        """
        lam = config.SMOOTHING_LAMBDA if smoothing is None else float(smoothing)
        use_idf_j = config.IDF_WEIGHTED_JACCARD if idf_jaccard is None else bool(idf_jaccard)
        cand = self._mask_valid(np.asarray(cand, dtype=np.int64))
        pv = self._pantry_vec(pantry_ids)
        if cand.size == 0 or pv.sum() == 0:
            return self._empty()

        tot_w = weights.alpha_coverage + weights.beta_jaccard + weights.gamma_idf
        if tot_w <= 0:
            alpha, beta, gamma = 0.35, 0.15, 0.50
        else:
            alpha = weights.alpha_coverage / tot_w
            beta = weights.beta_jaccard / tot_w
            gamma = weights.gamma_idf / tot_w

        both = self.M @ np.stack([pv, pv * self.idf_vec], axis=1)  # one pass over the matrix
        inter_all, idf_inter_all = both[:, 0], both[:, 1]
        inter = inter_all[cand].astype(np.float64)
        size = self.size[cand].astype(np.float64)
        n_p = float(pv.sum())
        union = n_p + size - inter

        s_cov = inter / size
        rec_idf = self.recipe_idf_sum[cand].astype(np.float64)
        idf_inter = idf_inter_all[cand].astype(np.float64)
        pantry_idf = float((pv * self.idf_vec).sum())
        if use_idf_j:
            idf_union = pantry_idf + rec_idf - idf_inter
            s_jac = np.divide(idf_inter, idf_union, out=np.zeros_like(inter), where=idf_union > 0)
        else:
            s_jac = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        s_idf = np.divide(idf_inter, rec_idf, out=np.zeros_like(inter), where=rec_idf > 0)

        mean_idf = rec_idf / size
        c_smooth = inter / (size + lam)
        w_smooth = np.divide(idf_inter, rec_idf + lam * mean_idf,
                             out=np.zeros_like(inter), where=(rec_idf + lam * mean_idf) > 0)
        scores = np.round(100.0 * (alpha * c_smooth + beta * s_jac + gamma * w_smooth), 2)
        return Scored(cand, scores, self.pop[cand], inter, size, s_cov, s_jac, s_idf, smoothing=lam, pantry_idf=pantry_idf)

    def compute_jaccard(self, cand: np.ndarray, pantry_ids: List[int]) -> Scored:
        """Score_Jaccard(P, R) = 100 * |P n R| / |P u R|."""
        cand = self._mask_valid(np.asarray(cand, dtype=np.int64))
        pv = self._pantry_vec(pantry_ids)
        if cand.size == 0 or pv.sum() == 0:
            return self._empty()
        inter = (self.M @ pv)[cand].astype(np.float64)
        size = self.size[cand].astype(np.float64)
        union = float(pv.sum()) + size - inter
        s_jac = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        scores = np.round(s_jac * 100.0, 2)
        s_cov = inter / size
        return Scored(cand, scores, self.pop[cand], inter, size, s_cov, s_jac, s_jac)

    def compute_popularity(self, cand: np.ndarray, pantry_ids: List[int]) -> Scored:
        """Bayesian popularity over candidates with at least one overlapping ingredient."""
        cand = self._mask_valid(np.asarray(cand, dtype=np.int64))
        pv = self._pantry_vec(pantry_ids)
        if cand.size == 0 or pv.sum() == 0:
            return self._empty()
        inter_all = self.M @ pv
        cand = cand[inter_all[cand] > 0]
        if cand.size == 0:
            return self._empty()
        inter = inter_all[cand].astype(np.float64)
        size = self.size[cand].astype(np.float64)
        union = float(pv.sum()) + size - inter
        pop = self.pop[cand]
        scores = np.round(np.minimum(100.0, pop / 5.0 * 100.0), 2)
        return Scored(cand, scores, pop, inter, size, inter / size, inter / union, scores / 100.0)

    def compute_tfidf(self, cand: np.ndarray, pantry_ids: List[int]) -> Scored:
        """Score_Cosine(P, R) = 100 * cos(v_P, v_R) in ingredient-level TF-IDF space."""
        cand = self._mask_valid(np.asarray(cand, dtype=np.int64))
        pv = self._pantry_vec(pantry_ids)
        if cand.size == 0 or pv.sum() == 0:
            return self._empty()
        v = pv * np.asarray(self.tfidf_idf, dtype=np.float32)
        nrm = float(np.linalg.norm(v))
        if nrm == 0:
            return self._empty()
        v = v / nrm
        cos = np.asarray(self.tfidf_matrix @ v).ravel()[cand].astype(np.float64)
        scores = np.round(np.clip(cos * 100.0, 0.0, 100.0), 2)
        inter = (self.M @ pv)[cand].astype(np.float64)
        size = self.size[cand].astype(np.float64)
        union = float(pv.sum()) + size - inter
        return Scored(cand, scores, self.pop[cand], inter, size, inter / size,
                      np.divide(inter, union, out=np.zeros_like(inter), where=union > 0),
                      np.clip(cos, 0.0, 1.0))

    def compute(self, algo: str, cand: np.ndarray, pantry_ids: List[int],
                weights: Optional[SolverWeights] = None) -> Scored:
        weights = weights or SolverWeights()
        if algo == "proposed_idf_solver":
            return self.compute_proposed(cand, pantry_ids, weights)
        if algo == "tfidf_cosine":
            return self.compute_tfidf(cand, pantry_ids)
        if algo == "unweighted_jaccard":
            return self.compute_jaccard(cand, pantry_ids)
        if algo == "popularity":
            return self.compute_popularity(cand, pantry_ids)
        raise ValueError(f"Unknown algorithm '{algo}'")

    @staticmethod
    def _empty() -> Scored:
        z = np.empty(0)
        return Scored(np.empty(0, dtype=np.int64), z, z, z, z, z, z, z)

    # ---------------------------------------------------- list-of-dict (API) form
    def materialize(self, sc: Scored, pantry_ids: List[int], limit: Optional[int] = DEFAULT_LIMIT) -> List[Dict[str, Any]]:
        """Build ranked result dicts (recipe rows + matched/missing ids) for the top `limit`."""
        if len(sc) == 0:
            return []
        p_set = set(pantry_ids)
        out = []
        for pos in sc.order(limit):
            row_idx = int(sc.cand[pos])
            row = self.df.iloc[row_idx]
            r_set = set(row["ingredient_ids"])
            pop = float(sc.pop[pos])
            out.append({
                "candidate_row_idx": row_idx,
                "recipe_id": int(row["id"]),
                "match_score": float(sc.scores[pos]),
                "popularity_score": pop,
                "score_breakdown": ScoreBreakdown(
                    coverage_ratio=round(float(sc.s_cov[pos]), 3),
                    jaccard_similarity=round(float(sc.s_jac[pos]), 3),
                    idf_retention_score=round(float(sc.s_idf[pos]), 3),
                    popularity_bayesian=round(pop, 2),
                    pantry_idf_total=round(float(sc.pantry_idf), 4),
                    smoothing_lambda=float(sc.smoothing)
                ),
                "matched_ids": list(r_set & p_set),
                "missing_ids": list(r_set - p_set),
                "recipe_row": row
            })
        return out

    def score_proposed_solver(self, candidate_indices: np.ndarray, pantry_ids: List[int],
                              weights: SolverWeights, limit: Optional[int] = DEFAULT_LIMIT) -> List[Dict[str, Any]]:
        return self.materialize(self.compute_proposed(candidate_indices, pantry_ids, weights), pantry_ids, limit)

    def score_baseline_tfidf_cosine(self, candidate_indices: np.ndarray, pantry_names_or_ids,
                                    limit: Optional[int] = DEFAULT_LIMIT,
                                    name_to_id: Optional[Dict[str, int]] = None) -> List[Dict[str, Any]]:
        """Accepts pantry ingredient IDs (preferred) or canonical names (with name_to_id)."""
        ids = self._to_ids(pantry_names_or_ids, name_to_id)
        return self.materialize(self.compute_tfidf(candidate_indices, ids), ids, limit)

    def score_baseline_unweighted_jaccard(self, candidate_indices: np.ndarray, pantry_ids: List[int],
                                          limit: Optional[int] = DEFAULT_LIMIT) -> List[Dict[str, Any]]:
        return self.materialize(self.compute_jaccard(candidate_indices, pantry_ids), pantry_ids, limit)

    def score_baseline_popularity(self, candidate_indices: np.ndarray, pantry_ids: List[int],
                                  limit: Optional[int] = DEFAULT_LIMIT) -> List[Dict[str, Any]]:
        return self.materialize(self.compute_popularity(candidate_indices, pantry_ids), pantry_ids, limit)

    def _to_ids(self, items, name_to_id: Optional[Dict[str, int]]) -> List[int]:
        ids = []
        for it in items:
            if isinstance(it, (int, np.integer)):
                ids.append(int(it))
            elif name_to_id is not None and it.lower().strip() in name_to_id:
                ids.append(name_to_id[it.lower().strip()])
        return ids

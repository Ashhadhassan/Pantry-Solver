"""
Scoring for the proposed set-theoretic IDF solver and the three baselines
(TF-IDF cosine, unweighted Jaccard, Bayesian popularity).

All scoring is vectorized over a sparse recipe x ingredient incidence matrix, so one query
against ~227k recipes costs a couple of sparse mat-vecs rather than a Python loop.

Ranking is deterministic: score (2 d.p.) descending, then Bayesian popularity descending,
then recipe row index ascending.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from backend.app import config
from backend.app.schemas import ScoreBreakdown, SolverWeights

DEFAULT_LIMIT = 100


def build_incidence_matrix(id_lists: Sequence[Sequence[int]], n_vocab: int) -> sparse.csr_matrix:
    """Binary recipe x ingredient matrix (duplicate ingredients in a recipe count once)."""
    n = len(id_lists)
    rows = np.repeat(np.arange(n), [len(x) for x in id_lists])
    cols = (np.concatenate([np.asarray(x, dtype=np.int64) for x in id_lists])
            if n else np.empty(0, dtype=np.int64))
    m = sparse.csr_matrix((np.ones(cols.size, dtype=np.float32), (rows, cols)), shape=(n, n_vocab))
    m.sum_duplicates()
    m.data[:] = 1.0
    return m


def normalize_weights(weights: SolverWeights) -> Tuple[float, float, float]:
    """Scale (alpha, beta, gamma) to sum to 1; fall back to the defaults if all are zero."""
    total = weights.alpha_coverage + weights.beta_jaccard + weights.gamma_idf
    if total <= 0:
        total = config.DEFAULT_ALPHA_COVERAGE + config.DEFAULT_BETA_JACCARD + config.DEFAULT_GAMMA_IDF
        return (config.DEFAULT_ALPHA_COVERAGE / total, config.DEFAULT_BETA_JACCARD / total,
                config.DEFAULT_GAMMA_IDF / total)
    return weights.alpha_coverage / total, weights.beta_jaccard / total, weights.gamma_idf / total


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.divide(num, den, out=np.zeros_like(num, dtype=np.float64), where=den > 0)


class Scored:
    """Scores for one candidate set, plus deterministic ordering helpers."""

    def __init__(self, cand, scores, pop, inter, size, s_cov, s_jac, s_idf,
                 smoothing: float = 0.0, pantry_idf: float = 0.0):
        self.cand = cand            # recipe row indices
        self.scores = scores        # final 0-100 score, rounded to 2 d.p.
        self.pop = pop              # Bayesian popularity (tie-break)
        self.inter = inter          # |P n R|
        self.size = size            # |R|
        self.s_cov = s_cov          # plain ratios, reported in the score breakdown
        self.s_jac = s_jac
        self.s_idf = s_idf
        self.smoothing = smoothing
        self.pantry_idf = pantry_idf
        # Single integer sort key: score (2 d.p.) major, popularity (4 d.p.) minor
        self.key = (np.round(scores * 100.0).astype(np.int64) * 1_000_000
                    + np.round(pop * 10_000.0).astype(np.int64))

    @classmethod
    def empty(cls) -> "Scored":
        z = np.empty(0)
        return cls(np.empty(0, dtype=np.int64), z, z, z, z, z, z, z)

    def __len__(self) -> int:
        return int(self.cand.size)

    def order(self, limit: Optional[int] = None) -> np.ndarray:
        """Positions into `cand` in rank order (only the top `limit` when given)."""
        n = len(self)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        neg = -self.key
        if limit is None or limit >= n:
            return np.argsort(neg, kind="stable")
        kth = np.partition(neg, limit - 1)[limit - 1]
        sel = np.flatnonzero(neg <= kth)  # ascending position keeps ties deterministic
        return sel[np.argsort(neg[sel], kind="stable")][:limit]

    def top_rows(self, k: int) -> np.ndarray:
        """Recipe row indices of the top-k candidates."""
        return self.cand[self.order(k)]

    def rank_of_row(self, row_idx: int) -> Optional[int]:
        """1-based rank of a recipe row, or None if it is not a candidate."""
        pos = np.flatnonzero(self.cand == row_idx)
        if pos.size == 0:
            return None
        p = int(pos[0])
        k = self.key[p]
        return int(np.count_nonzero(self.key > k)) + int(np.count_nonzero(self.key[:p] == k)) + 1


class RecipeScorer:
    """Ranks candidate recipes with the proposed solver or one of the baselines."""

    def __init__(self, recipes_df: pd.DataFrame, idf_dict: Dict[int, float],
                 tfidf_artifact: Optional[Dict[str, Any]] = None):
        self.df = recipes_df
        self.idf_dict = idf_dict
        n = len(recipes_df)
        self.V = (max(idf_dict) + 1) if idf_dict else 1

        self.M = build_incidence_matrix(recipes_df["ingredient_ids"].tolist(), self.V)
        self.size = np.diff(self.M.indptr).astype(np.int64)

        self.idf_vec = np.ones(self.V, dtype=np.float32)
        for ing_id, idf in idf_dict.items():
            self.idf_vec[ing_id] = idf
        self.recipe_idf_sum = np.asarray(self.M @ self.idf_vec).ravel()
        self.pop = (recipes_df["popularity_score"].to_numpy(dtype=np.float64)
                    if "popularity_score" in recipes_df.columns else np.full(n, 4.5))

        # TF-IDF baseline (l2-normalized, one term per canonical ingredient)
        tfidf_artifact = tfidf_artifact or {}
        self.tfidf_matrix = tfidf_artifact.get("tfidf_matrix")
        self.tfidf_idf = tfidf_artifact.get("idf")
        if self.tfidf_matrix is None or self.tfidf_idf is None or self.tfidf_matrix.shape[0] != n:
            from sklearn.feature_extraction.text import TfidfTransformer
            transformer = TfidfTransformer(norm="l2", smooth_idf=True)
            self.tfidf_matrix = transformer.fit_transform(self.M).tocsr()
            self.tfidf_idf = transformer.idf_

    # ---------------------------------------------------------------- helpers
    def _prepare(self, cand, pantry_ids: List[int]):
        """Drop empty recipes and build the binary pantry vector."""
        cand = np.asarray(cand, dtype=np.int64)
        cand = cand[self.size[cand] > 0]
        pv = np.zeros(self.V, dtype=np.float32)
        pv[[i for i in set(pantry_ids) if 0 <= i < self.V]] = 1.0
        return cand, pv

    def _overlap(self, cand: np.ndarray, pv: np.ndarray, inter_all: Optional[np.ndarray] = None):
        """|P n R|, |R| and |P u R| for each candidate (pass `inter_all` to reuse M @ pv)."""
        if inter_all is None:
            inter_all = self.M @ pv
        inter = inter_all[cand].astype(np.float64)
        size = self.size[cand].astype(np.float64)
        return inter, size, float(pv.sum()) + size - inter

    # --------------------------------------------------------- vectorized API
    def compute_proposed(self, cand, pantry_ids: List[int], weights: SolverWeights,
                         smoothing: Optional[float] = None,
                         idf_jaccard: Optional[bool] = None) -> Scored:
        """
        MatchScore = 100 * (alpha*C + beta*J + gamma*W), with smoothing lambda:
          C = |P n R| / (|R| + lambda)                       smoothed coverage
          J = IDF(P n R) / IDF(P u R)                        IDF-weighted Jaccard
              (or |P n R| / |P u R| when idf_jaccard is off)
          W = IDF(P n R) / (IDF(R) + lambda * meanIDF(R))    smoothed IDF retention
        lambda = 0 gives the unsmoothed formula. The breakdown reports the plain ratios.
        """
        lam = config.SMOOTHING_LAMBDA if smoothing is None else float(smoothing)
        use_idf_jaccard = config.IDF_WEIGHTED_JACCARD if idf_jaccard is None else bool(idf_jaccard)
        cand, pv = self._prepare(cand, pantry_ids)
        if cand.size == 0 or pv.sum() == 0:
            return Scored.empty()
        alpha, beta, gamma = normalize_weights(weights)

        # One pass over the matrix gives both |P n R| and IDF(P n R)
        both = self.M @ np.stack([pv, pv * self.idf_vec], axis=1)
        inter = both[cand, 0].astype(np.float64)
        idf_inter = both[cand, 1].astype(np.float64)
        size = self.size[cand].astype(np.float64)
        rec_idf = self.recipe_idf_sum[cand].astype(np.float64)
        pantry_idf = float((pv * self.idf_vec).sum())

        if use_idf_jaccard:
            s_jac = _safe_div(idf_inter, pantry_idf + rec_idf - idf_inter)
        else:
            s_jac = _safe_div(inter, float(pv.sum()) + size - inter)
        s_cov = inter / size
        s_idf = _safe_div(idf_inter, rec_idf)

        c_smooth = inter / (size + lam)
        w_smooth = _safe_div(idf_inter, rec_idf + lam * rec_idf / size)
        scores = np.round(100.0 * (alpha * c_smooth + beta * s_jac + gamma * w_smooth), 2)
        return Scored(cand, scores, self.pop[cand], inter, size, s_cov, s_jac, s_idf,
                      smoothing=lam, pantry_idf=pantry_idf)

    def compute_jaccard(self, cand, pantry_ids: List[int]) -> Scored:
        """Score = 100 * |P n R| / |P u R|."""
        cand, pv = self._prepare(cand, pantry_ids)
        if cand.size == 0 or pv.sum() == 0:
            return Scored.empty()
        inter, size, union = self._overlap(cand, pv)
        s_jac = _safe_div(inter, union)
        return Scored(cand, np.round(s_jac * 100.0, 2), self.pop[cand], inter, size,
                      inter / size, s_jac, s_jac)

    def compute_popularity(self, cand, pantry_ids: List[int]) -> Scored:
        """Bayesian popularity, over candidates sharing at least one pantry ingredient."""
        cand, pv = self._prepare(cand, pantry_ids)
        if cand.size == 0 or pv.sum() == 0:
            return Scored.empty()
        inter_all = self.M @ pv
        cand = cand[inter_all[cand] > 0]
        if cand.size == 0:
            return Scored.empty()
        inter, size, union = self._overlap(cand, pv, inter_all)
        pop = self.pop[cand]
        scores = np.round(np.minimum(100.0, pop / 5.0 * 100.0), 2)
        return Scored(cand, scores, pop, inter, size, inter / size, inter / union, scores / 100.0)

    def compute_tfidf(self, cand, pantry_ids: List[int]) -> Scored:
        """Score = 100 * cosine(v_P, v_R) in ingredient-level TF-IDF space."""
        cand, pv = self._prepare(cand, pantry_ids)
        if cand.size == 0 or pv.sum() == 0:
            return Scored.empty()
        v = pv * np.asarray(self.tfidf_idf, dtype=np.float32)
        norm = float(np.linalg.norm(v))
        if norm == 0:
            return Scored.empty()
        cos = np.asarray(self.tfidf_matrix @ (v / norm)).ravel()[cand].astype(np.float64)
        inter, size, union = self._overlap(cand, pv)
        return Scored(cand, np.round(np.clip(cos * 100.0, 0.0, 100.0), 2), self.pop[cand],
                      inter, size, inter / size, _safe_div(inter, union), np.clip(cos, 0.0, 1.0))

    def compute(self, algo: str, cand, pantry_ids: List[int],
                weights: Optional[SolverWeights] = None) -> Scored:
        """Dispatch to one algorithm by name (see config.ALGORITHMS)."""
        if algo == "proposed_idf_solver":
            return self.compute_proposed(cand, pantry_ids, weights or SolverWeights())
        if algo == "tfidf_cosine":
            return self.compute_tfidf(cand, pantry_ids)
        if algo == "unweighted_jaccard":
            return self.compute_jaccard(cand, pantry_ids)
        if algo == "popularity":
            return self.compute_popularity(cand, pantry_ids)
        raise ValueError(f"Unknown algorithm '{algo}'. Choose from: {', '.join(config.ALGORITHMS)}")

    # ------------------------------------------------------------- API form
    def materialize(self, sc: Scored, pantry_ids: List[int],
                    limit: Optional[int] = DEFAULT_LIMIT) -> List[Dict[str, Any]]:
        """Ranked result dicts (recipe row, breakdown, matched/missing ids) for the top `limit`."""
        p_set = set(pantry_ids)
        results = []
        for pos in sc.order(limit):
            row_idx = int(sc.cand[pos])
            row = self.df.iloc[row_idx]
            r_set = set(row["ingredient_ids"])
            pop = float(sc.pop[pos])
            results.append({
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
                    smoothing_lambda=float(sc.smoothing),
                ),
                "matched_ids": list(r_set & p_set),
                "missing_ids": list(r_set - p_set),
                "recipe_row": row,
            })
        return results

    def rank(self, algo: str, cand, pantry_ids: List[int], weights: Optional[SolverWeights] = None,
             limit: Optional[int] = DEFAULT_LIMIT) -> List[Dict[str, Any]]:
        """Score with `algo` and return the top `limit` result dicts."""
        return self.materialize(self.compute(algo, cand, pantry_ids, weights), pantry_ids, limit)

    # Named wrappers kept for readability in tests and notebooks
    def score_proposed_solver(self, cand, pantry_ids, weights, limit=DEFAULT_LIMIT):
        return self.rank("proposed_idf_solver", cand, pantry_ids, weights, limit)

    def score_baseline_tfidf_cosine(self, cand, pantry_ids, limit=DEFAULT_LIMIT):
        return self.rank("tfidf_cosine", cand, pantry_ids, limit=limit)

    def score_baseline_unweighted_jaccard(self, cand, pantry_ids, limit=DEFAULT_LIMIT):
        return self.rank("unweighted_jaccard", cand, pantry_ids, limit=limit)

    def score_baseline_popularity(self, cand, pantry_ids, limit=DEFAULT_LIMIT):
        return self.rank("popularity", cand, pantry_ids, limit=limit)

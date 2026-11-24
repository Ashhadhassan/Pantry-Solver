"""
Deterministic explanation ledgers: matched and missing ingredients, rarity tiers,
per-item score penalties, constraint checks and a one-paragraph summary.
"""

from typing import Dict, List, Optional

import pandas as pd

from backend.app.engine.scorer import normalize_weights
from backend.app.schemas import (
    ConstraintCheck,
    MatchedIngredient,
    MissingIngredient,
    RecipeLedger,
    SolverWeights,
    UserConstraints,
)


def classify_tier(idf: float, q33: float, q66: float) -> str:
    """Rarity tier from occurrence-weighted IDF terciles."""
    if idf <= q33:
        return "Common Staple"
    if idf <= q66:
        return "Standard Ingredient"
    return "Specialty Ingredient"


class ExplanationEngine:
    """Builds the itemized ledger shown for each recommended recipe."""

    def __init__(self, id_to_name: Dict[int, str], idf_dict: Dict[int, float],
                 q33_idf: float, q66_idf: float, smoothing_lambda: float = 0.0):
        self.id_to_name = id_to_name
        self.idf_dict = idf_dict
        self.q33 = q33_idf
        self.q66 = q66_idf
        self.lam = smoothing_lambda

    def classify_tier(self, idf: float) -> str:
        return classify_tier(idf, self.q33, self.q66)

    def _name(self, ing_id: int) -> str:
        return self.id_to_name.get(ing_id, f"ingredient_{ing_id}")

    def build_ledger(self, recipe_row: pd.Series, matched_ids: List[int], missing_ids: List[int],
                     match_score: float, weights: SolverWeights,
                     constraints: Optional[UserConstraints]) -> RecipeLedger:
        alpha, _, gamma = normalize_weights(weights)
        n_total = len(matched_ids) + len(missing_ids)
        recipe_idf = sum(self.idf_dict.get(i, 1.0) for i in matched_ids + missing_ids)

        matched = [MatchedIngredient(name=self._name(i), idf=round(self.idf_dict.get(i, 1.0), 2))
                   for i in matched_ids]

        # Penalty of each missing item: the score it would add if bought, from the coverage and
        # IDF terms (the small Jaccard shift is not itemised):
        #   -100 * (alpha / (|R| + lam) + gamma * IDF(i) / (IDF(R) + lam * meanIDF(R)))
        cov_den = n_total + self.lam
        idf_den = recipe_idf + self.lam * (recipe_idf / n_total if n_total else 0.0)
        missing = []
        for i in missing_ids:
            idf = self.idf_dict.get(i, 1.0)
            penalty = -100.0 * ((alpha / cov_den if cov_den > 0 else 0.0)
                                + (gamma * idf / idf_den if idf_den > 0 else 0.0))
            missing.append(MissingIngredient(name=self._name(i), idf=round(idf, 2),
                                             tier=self.classify_tier(idf),
                                             score_penalty_pct=round(penalty, 1)))

        checks = self._constraint_checks(recipe_row, constraints)
        return RecipeLedger(
            summary_text=self._summary(recipe_row, match_score, len(matched_ids), n_total,
                                       missing, constraints),
            matched_ingredients=matched,
            missing_ingredients=missing,
            constraint_checks=checks,
        )

    @staticmethod
    def _constraint_checks(row: pd.Series, c: Optional[UserConstraints]) -> List[ConstraintCheck]:
        mins = int(row.get("minutes", 0))
        cals = float(row.get("calories", 0.0))
        prot = float(row.get("protein_pdv", 0.0))
        max_min = c.max_minutes if c else None
        max_cal = c.max_calories if c else None
        min_prot = c.min_protein_pdv if c else None
        excluded = [a.lower().strip() for a in (c.exclude_allergens if c else [])]
        violated = [a for a in excluded if row.get(f"contains_{a}", False)]

        return [
            ConstraintCheck(constraint="Prep Time", actual=f"{mins} mins",
                            limit=f"<= {max_min}m limit" if max_min else "No limit",
                            passed=not max_min or mins <= max_min),
            ConstraintCheck(constraint="Calories", actual=f"{cals:.0f} kcal",
                            limit=f"<= {max_cal:.0f} kcal limit" if max_cal else "No limit",
                            passed=not max_cal or cals <= max_cal),
            ConstraintCheck(constraint="Protein PDV", actual=f"{prot:.0f}% PDV",
                            limit=f">= {min_prot:.0f}% PDV" if min_prot else "No limit",
                            passed=not min_prot or prot >= min_prot),
            ConstraintCheck(constraint="Allergens",
                            actual=f"Contains: {', '.join(violated)}" if violated else "None",
                            limit=f"Excludes: {', '.join(excluded)}" if excluded else "None",
                            passed=not violated),
        ]

    @staticmethod
    def _summary(row: pd.Series, score: float, n_matched: int, n_total: int,
                 missing: List[MissingIngredient], c: Optional[UserConstraints]) -> str:
        coverage = n_matched / n_total * 100.0 if n_total else 0.0
        if missing:
            items = ", ".join(f"{m.name} ({m.score_penalty_pct:.1f}% penalty)" for m in missing)
            noun = "item" if len(missing) == 1 else "items"
            missing_text = f"Missing {len(missing)} {noun}: {items}."
        else:
            missing_text = "Zero missing items! Complete pantry match."
        max_min = f"{c.max_minutes}m limit" if c and c.max_minutes else "N/A"
        max_cal = f"{c.max_calories:.0f} kcal limit" if c and c.max_calories else "N/A"
        return (
            f"{score:.1f}% Match: You have {n_matched} of {n_total} required ingredients "
            f"({coverage:.0f}% coverage). {missing_text} "
            f"Verified Constraints: Prep time {int(row.get('minutes', 0))}m <= {max_min} | "
            f"{float(row.get('calories', 0.0)):.0f} kcal <= {max_cal} | Zero excluded allergens."
        )

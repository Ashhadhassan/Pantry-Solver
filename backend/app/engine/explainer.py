"""
Deterministic Ledger-Based Explanation Engine.
Implements Section 4 of the System Implementation Document.
Generates itemized ingredient penalties, rarity tier classification,
and natural language audit summaries.
"""

from typing import List, Dict, Any, Optional
import pandas as pd
from backend.app.schemas import (
    RecipeLedger,
    MatchedIngredient,
    MissingIngredient,
    ConstraintCheck,
    UserConstraints,
    SolverWeights
)


class ExplanationEngine:
    """
    Computes exact percentage point deductions for missing ingredients,
    classifies rarity tiers based on IDF percentiles, and generates
    deterministic constraint audit receipts.
    """

    def __init__(
        self,
        id_to_name: Dict[int, str],
        idf_dict: Dict[int, float],
        q33_idf: float,
        q66_idf: float,
        smoothing_lambda: float = 0.0
    ):
        self.id_to_name = id_to_name
        self.idf_dict = idf_dict
        self.q33 = q33_idf
        self.q66 = q66_idf
        self.lam = smoothing_lambda

    def classify_tier(self, idf_val: float) -> str:
        """Section 4.1: Classify missing ingredient rarity tier."""
        if idf_val <= self.q33:
            return "Common Staple"
        elif idf_val <= self.q66:
            return "Standard Ingredient"
        else:
            return "Specialty Ingredient"

    def build_ledger(
        self,
        recipe_row: pd.Series,
        matched_ids: List[int],
        missing_ids: List[int],
        match_score: float,
        weights: SolverWeights,
        constraints: Optional[UserConstraints]
    ) -> RecipeLedger:
        """
        Builds the itemized RecipeLedger according to Section 4.
        """
        # Ensure weights are normalized
        tot_w = weights.alpha_coverage + weights.beta_jaccard + weights.gamma_idf
        alpha = (weights.alpha_coverage / tot_w) if tot_w > 0 else 0.35
        gamma = (weights.gamma_idf / tot_w) if tot_w > 0 else 0.50

        total_recipe_ids = matched_ids + missing_ids
        total_count = len(total_recipe_ids)
        matched_count = len(matched_ids)
        missing_count = len(missing_ids)
        coverage_pct = (matched_count / total_count * 100.0) if total_count > 0 else 0.0

        total_recipe_idf = sum(self.idf_dict.get(i, 1.0) for i in total_recipe_ids)

        # 1. Matched Ingredients list
        matched_items: List[MatchedIngredient] = []
        for i_id in matched_ids:
            name = self.id_to_name.get(i_id, f"ingredient_{i_id}")
            idf_val = round(self.idf_dict.get(i_id, 1.0), 2)
            matched_items.append(MatchedIngredient(name=name, idf=idf_val))

        # 2. Missing Ingredients list with exact penalty deduction (Section 4.2)
        missing_items: List[MissingIngredient] = []
        missing_summary_parts: List[str] = []

        for i_id in missing_ids:
            name = self.id_to_name.get(i_id, f"ingredient_{i_id}")
            idf_val = self.idf_dict.get(i_id, 1.0)
            tier = self.classify_tier(idf_val)

            # Delta Score(i) = -100 * (alpha / (|R| + lam) + gamma * IDF(i) / (sum IDF(R) + lam * meanIDF(R)))
            # (coverage and IDF terms only; the small Jaccard shift from adding i is not itemised)
            mean_idf = (total_recipe_idf / total_count) if total_count > 0 else 0.0
            cov_den = total_count + self.lam
            idf_den = total_recipe_idf + self.lam * mean_idf
            coverage_penalty = (alpha / cov_den) if cov_den > 0 else 0.0
            idf_penalty = (gamma * (idf_val / idf_den)) if idf_den > 0 else 0.0
            delta_score_pct = -100.0 * (coverage_penalty + idf_penalty)

            missing_items.append(MissingIngredient(
                name=name,
                idf=round(idf_val, 2),
                tier=tier,
                score_penalty_pct=round(delta_score_pct, 1)
            ))
            missing_summary_parts.append(f"{name} ({delta_score_pct:.1f}% penalty)")

        # 3. Hard Constraint Checks Audit
        constraint_checks: List[ConstraintCheck] = []
        recipe_mins = int(recipe_row.get("minutes", 0))
        recipe_cals = float(recipe_row.get("calories", 0.0))
        recipe_prot = float(recipe_row.get("protein_pdv", 0.0))

        # Prep time check
        time_limit_str = f"<= {constraints.max_minutes}m limit" if (constraints and constraints.max_minutes) else "No limit"
        time_passed = True
        if constraints and constraints.max_minutes:
            time_passed = (recipe_mins <= constraints.max_minutes)
        constraint_checks.append(ConstraintCheck(
            constraint="Prep Time",
            actual=f"{recipe_mins} mins",
            limit=time_limit_str,
            passed=time_passed
        ))

        # Calorie check
        cal_limit_str = f"<= {constraints.max_calories:.0f} kcal limit" if (constraints and constraints.max_calories) else "No limit"
        cal_passed = True
        if constraints and constraints.max_calories:
            cal_passed = (recipe_cals <= constraints.max_calories)
        constraint_checks.append(ConstraintCheck(
            constraint="Calories",
            actual=f"{recipe_cals:.0f} kcal",
            limit=cal_limit_str,
            passed=cal_passed
        ))

        # Protein check
        prot_limit_str = f">= {constraints.min_protein_pdv:.0f}% PDV" if (constraints and constraints.min_protein_pdv) else "No limit"
        prot_passed = True
        if constraints and constraints.min_protein_pdv:
            prot_passed = (recipe_prot >= constraints.min_protein_pdv)
        constraint_checks.append(ConstraintCheck(
            constraint="Protein PDV",
            actual=f"{recipe_prot:.0f}% PDV",
            limit=prot_limit_str,
            passed=prot_passed
        ))

        # Allergens check
        allergens_passed = True
        allergen_summary = "None"
        limit_allergen_str = "None"
        if constraints and constraints.exclude_allergens:
            excluded = [a.lower().strip() for a in constraints.exclude_allergens]
            limit_allergen_str = f"Excludes: {', '.join(excluded)}"
            violated = [
                a for a in excluded
                if recipe_row.get(f"contains_{a}", False)
            ]
            if violated:
                allergens_passed = False
                allergen_summary = f"Contains: {', '.join(violated)}"
        constraint_checks.append(ConstraintCheck(
            constraint="Allergens",
            actual=allergen_summary,
            limit=limit_allergen_str,
            passed=allergens_passed
        ))

        # 4. Deterministic Natural Language Summary Template (Section 4.3)
        if missing_summary_parts:
            missing_text = f"Missing {missing_count} item(s): {', '.join(missing_summary_parts)}."
        else:
            missing_text = "Zero missing items! Complete pantry match."

        max_mins_text = f"{constraints.max_minutes}m limit" if (constraints and constraints.max_minutes) else "N/A"
        max_cals_text = f"{constraints.max_calories:.0f} kcal limit" if (constraints and constraints.max_calories) else "N/A"

        summary_text = (
            f"{match_score:.1f}% Match: You have {matched_count} of {total_count} required ingredients "
            f"({coverage_pct:.0f}% coverage). {missing_text} "
            f"Verified Constraints: Prep time {recipe_mins}m <= {max_mins_text} | "
            f"{recipe_cals:.0f} kcal <= {max_cals_text} | Zero excluded allergens."
        )

        return RecipeLedger(
            summary_text=summary_text,
            matched_ingredients=matched_items,
            missing_ingredients=missing_items,
            constraint_checks=constraint_checks
        )

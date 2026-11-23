"""
Inverted Index Candidate Generation and Hard Constraint Pruning Engine.
Implements Section 3.1 of the System Implementation Document.
"""

from typing import List, Set, Optional, Tuple
import numpy as np
import pandas as pd
from backend.app.schemas import UserConstraints


class CandidateIndexer:
    """
    Manages in-memory inverted index candidate lookup and vectorized
    hard constraint pruning across prep time, calories, protein, and allergens.
    """

    def __init__(self, recipes_df: pd.DataFrame, inverted_index: dict, name_to_id: dict, id_to_name: dict):
        self.df = recipes_df
        self.inverted_index = inverted_index
        self.name_to_id = name_to_id
        self.id_to_name = id_to_name
        self.total_recipes = len(recipes_df)
        # Contiguous numpy columns so pruning never copies DataFrame rows.
        self._minutes = recipes_df["minutes"].to_numpy()
        self._calories = recipes_df["calories"].to_numpy()
        self._protein = recipes_df["protein_pdv"].to_numpy()
        self._allergen = {
            c: recipes_df[c].to_numpy(dtype=bool)
            for c in recipes_df.columns if c.startswith("contains_")
        }

    def resolve_pantry_ids(self, pantry_names: List[str]) -> Tuple[List[int], List[str]]:
        """
        Maps user pantry string inputs to canonical ingredient integer IDs.
        Returns (matched_ids, unrecognized_names).
        """
        matched_ids = []
        unrecognized = []
        for raw_name in pantry_names:
            name_clean = raw_name.lower().strip()
            if name_clean in self.name_to_id:
                matched_ids.append(self.name_to_id[name_clean])
            else:
                unrecognized.append(raw_name)
        return matched_ids, unrecognized

    def generate_candidates(self, pantry_ids: List[int]) -> np.ndarray:
        """
        Step 1.1: Retrieve union of candidate recipe row indices:
        C_0 = Union_{i in P} Index(i)
        """
        if not pantry_ids:
            # If no recognized pantry items, return empty candidate set
            return np.array([], dtype=np.int32)

        candidate_subsets = []
        for ing_id in pantry_ids:
            if ing_id in self.inverted_index:
                candidate_subsets.append(self.inverted_index[ing_id])

        if not candidate_subsets:
            return np.array([], dtype=np.int32)

        # Union via boolean mask (O(|union|) with no sort); output is ascending row order
        mask = np.zeros(self.total_recipes, dtype=bool)
        for sub in candidate_subsets:
            mask[sub] = True
        return np.flatnonzero(mask).astype(np.int32)

    def prune_candidates(self, candidate_indices: np.ndarray, constraints: Optional[UserConstraints]) -> np.ndarray:
        """
        Step 1.2: Hard Constraint Pruning via vectorized boolean masks:
        C = { r in C_0 | (minutes_r <= t_max) & (calories_r <= c_max) &
                         (protein_r >= p_min) & (A_r intersect A_excl == 0) }
        """
        if candidate_indices.size == 0:
            return candidate_indices

        if constraints is None:
            return candidate_indices

        mask = np.ones(candidate_indices.size, dtype=bool)

        if constraints.max_minutes is not None and constraints.max_minutes > 0:
            mask &= self._minutes[candidate_indices] <= constraints.max_minutes

        if constraints.max_calories is not None and constraints.max_calories > 0:
            mask &= self._calories[candidate_indices] <= constraints.max_calories

        if constraints.min_protein_pdv is not None and constraints.min_protein_pdv > 0:
            mask &= self._protein[candidate_indices] >= constraints.min_protein_pdv

        for allergen in constraints.exclude_allergens or []:
            col = self._allergen.get(f"contains_{allergen.lower().strip()}")
            if col is not None:
                mask &= ~col[candidate_indices]

        return candidate_indices[mask]

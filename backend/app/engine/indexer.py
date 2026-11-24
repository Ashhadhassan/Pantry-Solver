"""Candidate generation from the inverted ingredient index, and hard-constraint pruning."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.app.schemas import UserConstraints


class CandidateIndexer:
    """Resolves pantry names, unions posting lists and prunes by time, calories, protein, allergens."""

    def __init__(self, recipes_df: pd.DataFrame, inverted_index: Dict[int, np.ndarray],
                 name_to_id: Dict[str, int], id_to_name: Dict[int, str]):
        self.df = recipes_df
        self.inverted_index = inverted_index
        self.name_to_id = name_to_id
        self.id_to_name = id_to_name
        self.total_recipes = len(recipes_df)
        # Contiguous numpy columns, so pruning never copies DataFrame rows
        self._minutes = recipes_df["minutes"].to_numpy()
        self._calories = recipes_df["calories"].to_numpy()
        self._protein = recipes_df["protein_pdv"].to_numpy()
        self._allergen = {
            col: recipes_df[col].to_numpy(dtype=bool)
            for col in recipes_df.columns if col.startswith("contains_")
        }

    def resolve_pantry_ids(self, pantry_names: List[str]) -> Tuple[List[int], List[str]]:
        """Map pantry strings to ingredient ids. Returns (ids, unrecognized names)."""
        ids, unrecognized = [], []
        for raw_name in pantry_names:
            ing_id = self.name_to_id.get(raw_name.lower().strip())
            if ing_id is None:
                unrecognized.append(raw_name)
            else:
                ids.append(ing_id)
        return ids, unrecognized

    def generate_candidates(self, pantry_ids: List[int]) -> np.ndarray:
        """Row indices of every recipe sharing at least one pantry ingredient, ascending."""
        postings = [self.inverted_index[i] for i in pantry_ids if i in self.inverted_index]
        if not postings:
            return np.array([], dtype=np.int32)
        mask = np.zeros(self.total_recipes, dtype=bool)  # union in O(|union|), no sort needed
        for rows in postings:
            mask[rows] = True
        return np.flatnonzero(mask).astype(np.int32)

    def prune_candidates(self, candidate_indices: np.ndarray,
                         constraints: Optional[UserConstraints]) -> np.ndarray:
        """Keep the candidates that satisfy every hard constraint (non-positive limits are ignored)."""
        if candidate_indices.size == 0 or constraints is None:
            return candidate_indices

        c = candidate_indices
        mask = np.ones(c.size, dtype=bool)
        if constraints.max_minutes and constraints.max_minutes > 0:
            mask &= self._minutes[c] <= constraints.max_minutes
        if constraints.max_calories and constraints.max_calories > 0:
            mask &= self._calories[c] <= constraints.max_calories
        if constraints.min_protein_pdv and constraints.min_protein_pdv > 0:
            mask &= self._protein[c] >= constraints.min_protein_pdv
        for allergen in constraints.exclude_allergens or []:
            col = self._allergen.get(f"contains_{allergen.lower().strip()}")
            if col is not None:
                mask &= ~col[c]
        return c[mask]

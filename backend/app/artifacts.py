"""Loads the precomputed artifacts and wires up the indexer, scorer and explainer."""

import json
import pickle
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from backend.app import config
from backend.app.engine.explainer import ExplanationEngine
from backend.app.engine.indexer import CandidateIndexer
from backend.app.engine.scorer import RecipeScorer

REQUIRED_PATHS = (
    config.INVERTED_INDEX_PATH,
    config.IDF_DICT_PATH,
    config.TFIDF_BASELINE_PATH,
    config.INGREDIENT_VOCAB_PATH,
)


@dataclass
class Artifacts:
    recipes: pd.DataFrame
    inverted_index: Dict[int, np.ndarray]
    idf_dict: Dict[int, float]
    tfidf: Dict[str, Any]
    vocab: Dict[str, Any]

    @property
    def name_to_id(self) -> Dict[str, int]:
        return self.vocab["name_to_id"]

    @property
    def id_to_name(self) -> Dict[int, str]:
        return {int(k): v for k, v in self.vocab["id_to_name"].items()}

    @property
    def q33(self) -> float:
        return float(self.vocab["metadata"]["q33_idf"])

    @property
    def q66(self) -> float:
        return float(self.vocab["metadata"]["q66_idf"])


@dataclass
class Engines:
    indexer: CandidateIndexer
    scorer: RecipeScorer
    explainer: ExplanationEngine


def artifacts_present() -> bool:
    recipes_ok = config.RECIPES_CLEAN_PKL_PATH.exists() or config.RECIPES_CLEAN_PATH.exists()
    return recipes_ok and all(p.exists() for p in REQUIRED_PATHS)


def _load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_artifacts(columns: Optional[Sequence[str]] = None) -> Artifacts:
    """Load everything from config.ARTIFACTS_DIR. `columns` keeps only those recipe columns."""
    if config.RECIPES_CLEAN_PKL_PATH.exists():
        recipes = pd.read_pickle(config.RECIPES_CLEAN_PKL_PATH)  # fastest to load
    else:
        recipes = pd.read_parquet(config.RECIPES_CLEAN_PATH)
    if columns is not None:
        recipes = recipes[list(columns)].copy()
    with open(config.INGREDIENT_VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    return Artifacts(
        recipes=recipes,
        inverted_index=_load_pickle(config.INVERTED_INDEX_PATH),
        idf_dict=_load_pickle(config.IDF_DICT_PATH),
        tfidf=_load_pickle(config.TFIDF_BASELINE_PATH),
        vocab=vocab,
    )


def build_engines(art: Artifacts) -> Engines:
    id_to_name = art.id_to_name
    return Engines(
        indexer=CandidateIndexer(art.recipes, art.inverted_index, art.name_to_id, id_to_name),
        scorer=RecipeScorer(art.recipes, art.idf_dict, art.tfidf),
        explainer=ExplanationEngine(id_to_name, art.idf_dict, art.q33, art.q66,
                                    smoothing_lambda=config.SMOOTHING_LAMBDA),
    )

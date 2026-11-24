"""Paths, solver defaults and server settings for the Pantry Constraint Solver."""

from pathlib import Path

# Repository root (backend/app/config.py -> repo root)
BASE_DIR = Path(__file__).resolve().parent.parent.parent

ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATA_RAW_DIR = BASE_DIR / "data_raw"

# Precomputed artifacts (built by backend/scripts/build_artifacts.py)
RECIPES_CLEAN_PATH = ARTIFACTS_DIR / "recipes_clean.parquet"
RECIPES_CLEAN_PKL_PATH = ARTIFACTS_DIR / "recipes_clean.pkl"
INVERTED_INDEX_PATH = ARTIFACTS_DIR / "inverted_index.pkl"
IDF_DICT_PATH = ARTIFACTS_DIR / "idf_dictionary.pkl"
TFIDF_BASELINE_PATH = ARTIFACTS_DIR / "tfidf_baseline.pkl"
INGREDIENT_VOCAB_PATH = ARTIFACTS_DIR / "ingredient_vocab.json"

# Reports (written by the evaluation scripts)
EVALUATION_REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.json"
LATENCY_REPORT_PATH = ARTIFACTS_DIR / "latency_report.json"
TUNED_WEIGHTS_PATH = ARTIFACTS_DIR / "tuned_weights.json"

# Raw Food.com Kaggle files
RAW_RECIPES_PATH = DATA_RAW_DIR / "RAW_recipes.csv"
RAW_INTERACTIONS_PATH = DATA_RAW_DIR / "RAW_interactions.csv"

# Default solver weights (normalized at scoring time, so they need not sum to 1)
DEFAULT_ALPHA_COVERAGE = 0.35
DEFAULT_BETA_JACCARD = 0.15
DEFAULT_GAMMA_IDF = 0.50

# Additive smoothing, in pseudo-ingredients, on the coverage and IDF-retention terms of the
# proposed score: matched / (|R| + lambda). Stops 2-4 ingredient recipes from winning just
# because they are trivially "100% covered". Chosen on a validation split.
SMOOTHING_LAMBDA = 3.0

# Use IDF(P n R) / IDF(P u R) as the Jaccard term of the proposed score, so a shared rare
# ingredient counts for more than a shared staple. The unweighted Jaccard baseline is unaffected.
IDF_WEIGHTED_JACCARD = True

# Bayesian average prior strength (number of pseudo-ratings at the global mean)
BAYESIAN_M = 10.0

ALGORITHMS = ("proposed_idf_solver", "tfidf_cosine", "unweighted_jaccard", "popularity")
ALLERGENS = ("dairy", "gluten", "nuts", "eggs", "shellfish", "soy")

API_V1_PREFIX = "/api/v1"
CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "*",
]

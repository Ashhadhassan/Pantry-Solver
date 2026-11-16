"""Global configuration and paths for the Pantry Constraint Solver."""
from pathlib import Path
import os

# Root directory of the repository
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Core directory paths
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATA_RAW_DIR = BASE_DIR / "data_raw"

# Artifact file paths
RECIPES_CLEAN_PATH = ARTIFACTS_DIR / "recipes_clean.parquet"
RECIPES_CLEAN_PKL_PATH = ARTIFACTS_DIR / "recipes_clean.pkl"
INVERTED_INDEX_PATH = ARTIFACTS_DIR / "inverted_index.pkl"
IDF_DICT_PATH = ARTIFACTS_DIR / "idf_dictionary.pkl"
TFIDF_BASELINE_PATH = ARTIFACTS_DIR / "tfidf_baseline.pkl"
INGREDIENT_VOCAB_PATH = ARTIFACTS_DIR / "ingredient_vocab.json"
EVALUATION_REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.json"

# Raw Food.com Kaggle file paths
RAW_RECIPES_PATH = DATA_RAW_DIR / "RAW_recipes.csv"
RAW_INTERACTIONS_PATH = DATA_RAW_DIR / "RAW_interactions.csv"

# Solver default parameter weights (alpha + beta + gamma = 1.0)
DEFAULT_ALPHA_COVERAGE = 0.35
DEFAULT_BETA_JACCARD = 0.15
DEFAULT_GAMMA_IDF = 0.50

# Bayesian rating smoothing constant m
BAYESIAN_M = 10.0

# Server configurations
API_V1_PREFIX = "/api/v1"
CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "*"
]

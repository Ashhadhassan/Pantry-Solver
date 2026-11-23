"""
FastAPI Server Entry Point, Lifespan Artifact Loader, and Router Registration.
Matches Section 1.2 and Section 5 of the System Implementation Document.
"""

import json
import pickle
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from backend.app import config
from backend.app.api.routes_recommend import router as recommend_router
from backend.app.api.routes_pantry import router as pantry_router
from backend.app.api.routes_eval import router as eval_router
from backend.app.engine.indexer import CandidateIndexer
from backend.app.engine.scorer import RecipeScorer
from backend.app.engine.explainer import ExplanationEngine
from backend.scripts.build_artifacts import build_artifacts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("pantry-solver-api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Loads all precomputed artifacts into memory on startup and initializes engines.
    """
    logger.info("Initializing Pantry Constraint Solver API...")

    # Ensure artifacts exist; if missing, trigger build_artifacts automatically
    if not (
        config.RECIPES_CLEAN_PATH.exists() and
        config.INVERTED_INDEX_PATH.exists() and
        config.IDF_DICT_PATH.exists() and
        config.TFIDF_BASELINE_PATH.exists() and
        config.INGREDIENT_VOCAB_PATH.exists()
    ):
        logger.warning("Artifacts missing. Triggering automated build pipeline...")
        build_artifacts(
            raw_recipes_path=config.RAW_RECIPES_PATH,
            raw_interactions_path=config.RAW_INTERACTIONS_PATH,
            artifacts_dir=config.ARTIFACTS_DIR
        )

    # 1. Load Cleaned Recipes Dataset
    logger.info("Loading cleaned recipes dataset...")
    if config.RECIPES_CLEAN_PKL_PATH.exists():
        df_recipes = pd.read_pickle(config.RECIPES_CLEAN_PKL_PATH)
    else:
        df_recipes = pd.read_parquet(config.RECIPES_CLEAN_PATH)
    app.state.recipes_df = df_recipes

    # 2. Load Inverted Index
    logger.info(f"Loading inverted index from {config.INVERTED_INDEX_PATH}...")
    with open(config.INVERTED_INDEX_PATH, "rb") as f:
        inverted_index = pickle.load(f)
    app.state.inverted_index = inverted_index

    # 3. Load IDF Dictionary
    logger.info(f"Loading IDF dictionary from {config.IDF_DICT_PATH}...")
    with open(config.IDF_DICT_PATH, "rb") as f:
        idf_dict = pickle.load(f)
    app.state.idf_dict = idf_dict

    # 4. Load TF-IDF Baseline Vectorizer & Matrix
    logger.info(f"Loading TF-IDF baseline model from {config.TFIDF_BASELINE_PATH}...")
    with open(config.TFIDF_BASELINE_PATH, "rb") as f:
        tfidf_artifact = pickle.load(f)
    app.state.tfidf_artifact = tfidf_artifact

    # 5. Load Ingredient Vocabulary & Autocomplete Index
    logger.info(f"Loading ingredient vocabulary from {config.INGREDIENT_VOCAB_PATH}...")
    with open(config.INGREDIENT_VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab_data = json.load(f)
    app.state.vocab_data = vocab_data
    app.state.name_to_id = vocab_data.get("name_to_id", {})
    # Convert string keys back to int for id_to_name
    app.state.id_to_name = {int(k): v for k, v in vocab_data.get("id_to_name", {}).items()}

    q33_idf = float(vocab_data.get("metadata", {}).get("q33_idf", 2.5))
    q66_idf = float(vocab_data.get("metadata", {}).get("q66_idf", 4.5))

    # 6. Initialize Computational Engines
    logger.info("Initializing Inverted Indexer, Scorer, and Explanation Engines...")
    app.state.indexer = CandidateIndexer(
        recipes_df=df_recipes,
        inverted_index=inverted_index,
        name_to_id=app.state.name_to_id,
        id_to_name=app.state.id_to_name
    )

    app.state.scorer = RecipeScorer(
        recipes_df=df_recipes,
        idf_dict=idf_dict,
        tfidf_artifact=tfidf_artifact
    )

    app.state.explainer = ExplanationEngine(
        id_to_name=app.state.id_to_name,
        idf_dict=idf_dict,
        q33_idf=q33_idf,
        q66_idf=q66_idf,
        smoothing_lambda=config.SMOOTHING_LAMBDA
    )

    logger.info(f"Pantry Constraint Solver Backend ready with {len(df_recipes):,} recipes!")
    yield
    logger.info("Shutting down Pantry Constraint Solver API...")


app = FastAPI(
    title="Explainable Session-Based Pantry Constraint Solver API",
    description="REST backend powering session-based pantry recipe constraint solving with deterministic ledgers.",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register route handlers under /api/v1 prefix
app.include_router(eval_router, prefix=config.API_V1_PREFIX)
app.include_router(pantry_router, prefix=config.API_V1_PREFIX)
app.include_router(recommend_router, prefix=config.API_V1_PREFIX)


@app.get("/")
async def root():
    return {
        "service": "Explainable Session-Based Pantry Constraint Solver API",
        "version": "1.0.0",
        "docs_url": "/docs",
        "health_url": f"{config.API_V1_PREFIX}/health"
    }

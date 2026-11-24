"""FastAPI entry point: loads artifacts at startup and registers the routers."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app import config
from backend.app.api.routes_eval import router as eval_router
from backend.app.api.routes_pantry import router as pantry_router
from backend.app.api.routes_recommend import router as recommend_router
from backend.app.artifacts import artifacts_present, build_engines, load_artifacts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("pantry-solver-api")

API_TITLE = "Explainable Session-Based Pantry Constraint Solver API"
API_VERSION = "2.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not artifacts_present():
        logger.warning("Artifacts missing; running the build pipeline first...")
        from backend.scripts.build_artifacts import build_artifacts
        build_artifacts(config.RAW_RECIPES_PATH, config.RAW_INTERACTIONS_PATH, config.ARTIFACTS_DIR)

    logger.info("Loading artifacts from %s ...", config.ARTIFACTS_DIR)
    art = load_artifacts()
    engines = build_engines(art)

    app.state.recipes_df = art.recipes
    app.state.vocab_data = art.vocab
    app.state.name_to_id = art.name_to_id
    app.state.indexer = engines.indexer
    app.state.scorer = engines.scorer
    app.state.explainer = engines.explainer

    logger.info("Ready: %s recipes, %s ingredients", f"{len(art.recipes):,}", f"{len(art.name_to_id):,}")
    yield


app = FastAPI(
    title=API_TITLE,
    description="Session-based pantry recipe recommendation with deterministic explanation ledgers.",
    version=API_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for router in (eval_router, pantry_router, recommend_router):
    app.include_router(router, prefix=config.API_V1_PREFIX)


@app.get("/")
async def root():
    return {
        "service": API_TITLE,
        "version": API_VERSION,
        "docs_url": "/docs",
        "health_url": f"{config.API_V1_PREFIX}/health",
    }

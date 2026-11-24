"""Shared fixtures: artifacts and engines are loaded once per test session."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.artifacts import build_engines, load_artifacts  # noqa: E402


@pytest.fixture(scope="session")
def artifacts():
    return load_artifacts()


@pytest.fixture(scope="session")
def engines(artifacts):
    return build_engines(artifacts)


@pytest.fixture(scope="session")
def indexer(engines):
    return engines.indexer


@pytest.fixture(scope="session")
def scorer(engines):
    return engines.scorer


@pytest.fixture(scope="session")
def explainer(engines):
    return engines.explainer

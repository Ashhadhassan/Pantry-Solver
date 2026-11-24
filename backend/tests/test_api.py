"""HTTP-level tests of the FastAPI app (artifacts loaded through the real startup hook)."""

import pytest
from fastapi.testclient import TestClient

from backend.app import config
from backend.app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/api/v1/health").json()
    assert body["status"] == "healthy"
    assert body["artifacts_ready"] and body["total_recipes"] > 0


def test_autocomplete_puts_prefix_matches_first(client):
    res = client.get("/api/v1/ingredients/autocomplete", params={"q": "garl", "limit": 5})
    results = res.json()["results"]
    assert results and results[0]["name"].startswith("garl")


@pytest.mark.parametrize("algorithm", config.ALGORITHMS)
def test_recommend_with_every_algorithm(client, algorithm):
    res = client.post("/api/v1/recommend", json={
        "pantry": ["chicken breast", "garlic", "olive oil", "dragonfruit_xyz"],
        "constraints": {"max_minutes": 60, "exclude_allergens": ["dairy"]},
        "algorithm": algorithm,
        "top_k": 5,
    })
    assert res.status_code == 200
    body = res.json()
    assert body["metadata"]["unrecognized_ingredients"] == ["dragonfruit_xyz"]
    assert 0 < len(body["recommendations"]) <= 5
    for rec in body["recommendations"]:
        assert rec["minutes"] <= 60
        assert all(check["passed"] for check in rec["ledger"]["constraint_checks"])


def test_recommend_rejects_unknown_algorithm(client):
    res = client.post("/api/v1/recommend", json={"pantry": ["garlic"], "algorithm": "magic"})
    assert res.status_code == 400


def test_evaluation_summary_lists_all_algorithms(client):
    body = client.get("/api/v1/evaluation/summary").json()
    assert set(body["algorithms"]) == set(config.ALGORITHMS)

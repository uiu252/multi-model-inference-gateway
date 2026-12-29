import pytest
from fastapi.testclient import TestClient

from src.main import app
from src.router import score_complexity


@pytest.mark.parametrize(
    ("prompt", "score", "tier"),
    [
        ("hello", 0, "small"),
        ("word " * 20, 0, "small"),
        ("word " * 21, 20, "small"),
        ("word " * 50, 20, "small"),
        ("word " * 51, 40, "medium"),
        ("EXPLAIN trade-off", 30, "medium"),
        ("One? Two?", 20, "small"),
        ("word " * 21 + "One? Two?", 40, "medium"),
    ],
)
def test_score_complexity(prompt, score, tier):
    result = score_complexity(prompt)
    assert result["score"] == score
    assert result["model"] == tier
    assert result["reasons"]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("MOCK_BACKENDS", "true")
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize(
    ("body", "tier", "score"),
    [
        ({"prompt": "Hello"}, "small", 0),
        ({"prompt": "Explain caches"}, "medium", 30),
        ({"prompt": "Explain caches", "force_model": "small", "max_tokens": 2}, "small", 30),
    ],
)
def test_generate(client, body, tier, score):
    result = client.post("/generate", json=body)
    assert result.status_code == 200
    data = result.json()
    assert data["model_used"] == tier
    assert data["score"] == score
    assert data["reasons"]
    assert data["latency_ms"] >= 0
    assert data["estimated_cost_usd"] == 0
    assert 0 < data["completion_tokens"] <= body.get("max_tokens", 128)


def test_invalid_request(client):
    assert client.post("/generate", json={"prompt": "Hi", "force_model": "large"}).status_code == 422


def test_health_and_metrics(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "mock": True, "backends": {"small": True, "medium": True}}
    assert client.post("/generate", json={"prompt": "Hi"}).status_code == 200
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    for name in (
        "generation_requests_total",
        "generation_latency_seconds_bucket",
        "generation_completion_tokens_total",
        "generation_estimated_cost_usd_total",
    ):
        assert name in metrics.text

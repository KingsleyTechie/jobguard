import pytest
from fastapi.testclient import TestClient

from jobguard.api import create_app


@pytest.fixture
def client(guard):
    return TestClient(create_app(guard))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_loaded"] is True


def test_model_info(client):
    assert client.get("/model").json()["labels"] == ["Fake", "Invalid", "Real"]


def test_predict_text(client):
    r = client.post("/predict", json={"text": "Send the registration fee via WhatsApp today please"})
    body = r.json()
    assert r.status_code == 200
    assert body["label"] == "Fake"
    assert "upfront_payment" in body["red_flags"]


def test_predict_fields(client, guard):
    r = client.post("/predict", json={"title": "Data Analyst", "description": "SQL and Python daily"})
    assert r.status_code == 200
    assert "Data Analyst SQL and Python daily" in guard.seen[-1]


@pytest.mark.parametrize("payload", [{}, {"text": "   "}, {"title": ""}, {"text": "", "description": "  "}])
def test_predict_rejects_empty(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json={"texts": ["Hiring now", "a long and normal job advert for a nurse"]})
    assert [p["label"] for p in r.json()] == ["Invalid", "Real"]


@pytest.mark.parametrize("texts", [[], ["ok text", " "], ["x"] * 65])
def test_batch_validation(client, texts):
    assert client.post("/predict/batch", json={"texts": texts}).status_code == 422


def test_health_before_model_is_loaded():
    client = TestClient(create_app())
    assert client.get("/health").json()["model_loaded"] is False

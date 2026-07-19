"""
Minimal smoke tests for the /health and /predict endpoints.
Run with: pytest tests/test_api.py
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "ok"
    assert body["n_features"] == 43


def test_predict_minimal_fields(client):
    resp = client.post("/predict", json={"Hour": 9, "Temperature_C": 21.7, "Humidity_pct": 40.6})
    assert resp.status_code == 200
    body = resp.get_json()
    assert "predicted_rentals" in body
    assert body["predicted_rentals"] >= 0


def test_predict_full_fields(client):
    resp = client.post("/predict", json={
        "Date": "15/07/2026",
        "Hour": 18,
        "Temperature_C": 38,
        "Humidity_pct": 30,
        "Library_Branch": "Al Hamra Branch",
        "Top_Category": "Non-Fiction",
        "Season": "Summer",
        "Membership_Type": "Student",
        "Holiday": "No",
    })
    assert resp.status_code == 200
    assert resp.get_json()["predicted_rentals"] >= 0


def test_predict_missing_fields(client):
    resp = client.post("/predict", json={"Temperature_C": 21.7})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_predict_no_body(client):
    resp = client.post("/predict")
    assert resp.status_code == 400

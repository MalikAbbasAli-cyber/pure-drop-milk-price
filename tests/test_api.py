"""Run with: pytest -q  (from the project root)"""
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app, MODEL, FEATURES

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    body = r.json()
    assert body["model_loaded"] is True          # the model file loaded at startup
    assert body["n_features"] == len(FEATURES)


def test_predict_matches_training_features():
    """The API must rebuild exactly the features the notebook produced."""
    df = pd.read_csv("data/milk_features.csv", parse_dates=["date"])
    prices = pd.read_csv("data/milk_prices.csv", parse_dates=["date"])
    row = df.iloc[500]
    hist = prices[prices["date"] < row["date"]]["price"].tolist()[-30:]
    r = client.post("/predict", json={"date": str(row["date"].date()), "recent_prices": hist})
    assert r.status_code == 200
    expected = float(MODEL.predict(row[FEATURES].to_frame().T.astype(float))[0])
    assert abs(r.json()["predicted_price"] - expected) < 1e-4


def test_too_few_prices():
    r = client.post("/predict", json={"date": "2026-11-01", "recent_prices": [0.6] * 10})
    assert r.status_code == 422


def test_bad_date():
    r = client.post("/predict", json={"date": "not-a-date", "recent_prices": [0.6] * 30})
    assert r.status_code == 422


def test_predict_features_endpoint():
    """/predict/features must give the same price as calling the model on that row."""
    df = pd.read_csv("data/milk_features.csv")
    row = df.iloc[500]
    body = {k: (int(row[k]) if k in ("day_num", "month", "dayofweek", "dayofyear") else float(row[k]))
            for k in FEATURES}
    r = client.post("/predict/features", json=body)
    assert r.status_code == 200
    expected = float(MODEL.predict(row[FEATURES].to_frame().T.astype(float))[0])
    assert abs(r.json()["predicted_price"] - expected) < 1e-4


def test_predict_features_validation():
    body = {"day_num": 10, "month": 13, "dayofweek": 1, "dayofyear": 10, "sin_year": 0.1, "cos_year": 0.9,
            "lag_1": 0.6, "lag_7": 0.6, "lag_30": 0.6, "roll_mean_7": 0.6, "roll_mean_30": 0.6}
    assert client.post("/predict/features", json=body).status_code == 422   # month 13 is invalid
    del body["month"]
    assert client.post("/predict/features", json=body).status_code == 422   # missing field

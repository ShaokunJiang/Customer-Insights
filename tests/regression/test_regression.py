'''Tests for Aaron's spend prediction feature. Run: python -m pytest tests/regression'''
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from data_pipeline.regression import api as regression_api
from data_pipeline.regression.spend_model import clean_data, load_model, predict_spend, train

GOOD_CUSTOMER = {"Age": 45, "Income": 60000, "Education": "Graduation",
                 "Marital_Status": "Married", "Kidhome": 0, "Teenhome": 1}


@pytest.fixture
def customers():
    """200 fake customers where spending clearly depends on income and kids."""
    rng = np.random.default_rng(0)
    n = 200
    income = rng.uniform(20_000, 120_000, n)
    kids = rng.integers(0, 3, n)
    total = np.clip(0.02 * income - 150 * kids + rng.normal(0, 50, n), 0, None)
    return pd.DataFrame({
        "Year_Birth": rng.integers(1950, 1995, n),
        "Dt_Customer": "2013-06-01",
        "Education": rng.choice(["Graduation", "PhD", "Master"], n),
        "Marital_Status": rng.choice(["Married", "Single", "Together"], n),
        "Income": income,
        "Kidhome": kids,
        "Teenhome": rng.integers(0, 2, n),
        "MntWines": total * 0.5, "MntFruits": total * 0.1, "MntMeatProducts": total * 0.2,
        "MntFishProducts": total * 0.1, "MntSweetProducts": total * 0.05, "MntGoldProds": total * 0.05,
    })


@pytest.fixture
def model_path(customers, tmp_path):
    """Train on the fake customers and save to a temporary file."""
    path = tmp_path / "spend_model.joblib"
    train(customers, model_path=path)
    return path


def test_clean_data_removes_bad_rows(customers):
    bad = customers.head(3).copy()
    bad.loc[bad.index[0], "Income"] = None             # missing income
    bad.loc[bad.index[1], "Year_Birth"] = 1893          # impossible age
    bad.loc[bad.index[2], "Marital_Status"] = "YOLO"    # junk value
    cleaned = clean_data(pd.concat([customers, bad], ignore_index=True))
    assert len(cleaned) == len(customers)
    assert "TotalSpend" in cleaned.columns


def test_linear_regression_beats_baseline(model_path):
    metrics = load_model(model_path)["metrics"]
    assert metrics["linear_regression"]["mae"] < metrics["baseline"]["mae"]
 

def test_predict_spend_returns_non_negative_number(model_path):
    spend = predict_spend(GOOD_CUSTOMER, load_model(model_path))
    assert isinstance(spend, float)
    assert spend > 0

@pytest.fixture
def client(model_path, tmp_path, monkeypatch):
    """A fake API client using the fake model and a temporary database."""
    monkeypatch.setattr(regression_api, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(regression_api, "get_model", lambda: load_model(model_path))
    regression_api.metrics_cache.invalidate()   # start each test with an empty cache
    app = FastAPI()
    app.include_router(regression_api.router)
    return TestClient(app)


def test_api_predict_saves_to_history(client):
    r = client.post("/regression/predict", json=GOOD_CUSTOMER)
    # BLANK 1: the status code for a successful request
    assert r.status_code == 200
    history = client.get("/regression/history").json()["predictions"]
    # BLANK 2: we made exactly one prediction, so how many rows should history have?
    assert len(history) == 1
    assert history[0]["predicted_spend"] == r.json()["predicted_spend"]


def test_api_rejects_bad_education(client):
    # GOOD_CUSTOMER | {...} makes a copy of the customer with one value replaced
    r = client.post("/regression/predict", json=GOOD_CUSTOMER | {"Education": "banana"})
    assert r.status_code == 422


def test_api_rejects_negative_income(client):
    # BLANK 4: same as the test above, but replace Income with -5
    r = client.post("/regression/predict", json=GOOD_CUSTOMER | {"Income": -5})
    assert r.status_code == 422


def test_api_metrics(client):
    r = client.get("/regression/metrics")
    assert r.status_code == 200
    assert "linear_regression" in r.json()["metrics"]


def test_api_without_model_returns_503(monkeypatch):
    def missing():
        raise FileNotFoundError
    monkeypatch.setattr(regression_api, "get_model", missing)
    regression_api.metrics_cache.invalidate()
    app = FastAPI()
    app.include_router(regression_api.router)
    assert TestClient(app).get("/regression/metrics").status_code == 503
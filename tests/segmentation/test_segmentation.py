"""Tests for the customer segmentation feature (storage, clustering, API).
"""
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from data_pipeline.segmentation import api
from data_pipeline.segmentation.clustering import (
    FEATURE_COLUMNS,
    build_features,
    predict_ad,
    remove_outliers,
    train,
)
from data_pipeline.segmentation.storage import USER_ID_START, CustomerStorage
from main import app

ROOT = Path(__file__).resolve().parents[2]
CUSTOMERS_CSV = ROOT / "fixtures" / "customer_segmentation.csv"
ADS_CSV = ROOT / "fixtures" / "grocery_advertisements_dataset.csv"

# A typical budget shopper: young, low income, low spend, lots of site visits
BUDGET_CUSTOMER = {
    "Year_Birth": 1998, "Education": "Graduation", "Marital_Status": "Single",
    "Income": 28000, "Kidhome": 0, "Teenhome": 0, "Dt_Customer": None, "Recency": 10,
    "MntWines": 20, "MntFruits": 30, "MntMeatProducts": 25, "MntFishProducts": 30,
    "MntSweetProducts": 20, "MntGoldProds": 10, "NumDealsPurchases": 2,
    "NumWebPurchases": 4, "NumCatalogPurchases": 0, "NumStorePurchases": 3,
    "NumWebVisitsMonth": 8,
}


# --- Fixtures ---------------------------------------------------------------
@pytest.fixture(scope="module")
def training_csv():
    return pd.read_csv(CUSTOMERS_CSV, sep=None, engine="python")


@pytest.fixture
def storage(tmp_path, training_csv):
    """A fresh database in a temp folder, loaded with the training data."""
    store = CustomerStorage(db_path=str(tmp_path / "test.db"))
    store.save(training_csv)
    return store


@pytest.fixture(scope="module")
def model(tmp_path_factory, training_csv):
    """Train once for the whole file, since training takes a few seconds."""
    store = CustomerStorage(db_path=str(tmp_path_factory.mktemp("db") / "train.db"))
    store.save(training_csv)
    model_path = tmp_path_factory.mktemp("model") / "model.joblib"
    return train(store.get(source="training"), model_path=str(model_path), ads_path=str(ADS_CSV))


@pytest.fixture
def client(storage, model, monkeypatch):
    """API client that uses the temp database and the trained test model."""
    monkeypatch.setattr(api, "storage", storage)
    monkeypatch.setattr(api, "get_model", lambda: model)
    api.customer_cache.invalidate()
    return TestClient(app)


# --- Storage ----------------------------------------------------------------
def test_training_data_loads(storage, training_csv):
    assert storage.count_customers("training") == len(training_csv)
    assert storage.count_customers("user") == 0


def test_dates_stored_as_iso(storage):
    dates = storage.get(source="training")["Dt_Customer"]
    assert dates.str.match(r"^\d{4}-\d{2}-\d{2}$").all()


def test_new_customers_get_generated_ids(storage):
    first = storage.add_customer(BUDGET_CUSTOMER)
    second = storage.add_customer(BUDGET_CUSTOMER)
    assert first == USER_ID_START
    assert second == USER_ID_START + 1


def test_reloading_training_keeps_user_rows(storage, training_csv):
    storage.add_customer(BUDGET_CUSTOMER)
    storage.save(training_csv)
    assert storage.count_customers("user") == 1


def test_missing_signup_date_defaults_to_today(storage):
    new_id = storage.add_customer(BUDGET_CUSTOMER)
    assert storage.get_customer(new_id)["Dt_Customer"] == pd.Timestamp.today().strftime("%Y-%m-%d")


def test_get_unknown_customer_returns_none(storage):
    assert storage.get_customer(-1) is None


def test_select_unsupported_column_raises(storage):
    with pytest.raises(ValueError):
        storage.select_columns(["NotAColumn"])


# --- Features ---------------------------------------------------------------
def test_features_have_expected_columns(training_csv):
    features = build_features(training_csv)
    assert list(features.columns) == FEATURE_COLUMNS
    assert len(features) == len(training_csv)


def test_shares_add_up_to_one():
    features = build_features(pd.DataFrame([BUDGET_CUSTOMER])).iloc[0]
    spend_total = sum(features[c] for c in FEATURE_COLUMNS if c.startswith("Share_"))
    channel_total = sum(features[c] for c in FEATURE_COLUMNS if c.startswith("Channel_"))
    assert spend_total == pytest.approx(1)
    assert channel_total == pytest.approx(1)


def test_zero_spend_does_not_break_shares():
    customer = {**BUDGET_CUSTOMER, **{c: 0 for c in BUDGET_CUSTOMER if c.startswith("Mnt")}}
    features = build_features(pd.DataFrame([customer]))
    assert not features.isna().any().any()


def test_outliers_removed():
    features = pd.DataFrame({"Age": [40, 120, 30], "Income": [50000, 50000, 900000]})
    assert len(remove_outliers(features)) == 1


# --- Clustering -------------------------------------------------------------
def test_every_ad_gets_a_segment(model):
    assert len(model["segment_to_ad"]) == 3
    assert set(model["segment_to_ad"].values()) == {"AD001", "AD002", "AD003"}


def test_budget_customer_gets_budget_ad(model):
    assert predict_ad(BUDGET_CUSTOMER, model)["id"] == "AD003"


def test_premium_customer_gets_premium_ad(model):
    premium = {
        **BUDGET_CUSTOMER, "Year_Birth": 1965, "Income": 95000,
        "MntWines": 900, "MntMeatProducts": 600, "MntGoldProds": 80,
        "NumDealsPurchases": 1, "NumCatalogPurchases": 6, "NumStorePurchases": 8,
        "NumWebPurchases": 2, "NumWebVisitsMonth": 2,
    }
    assert predict_ad(premium, model)["id"] == "AD001"


# --- API --------------------------------------------------------------------
def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_recommend_does_not_save(client, storage):
    response = client.post("/recommend", json=BUDGET_CUSTOMER)
    assert response.status_code == 200
    assert response.json()["ad_id"] == "AD003"
    assert storage.count_customers("user") == 0


def test_add_customer_saves_and_recommends(client, storage):
    response = client.post("/customers", json=BUDGET_CUSTOMER)
    assert response.status_code == 201
    body = response.json()
    assert body["ID"] == USER_ID_START
    assert body["recommendation"]["ad_id"] == "AD003"
    assert storage.count_customers("user") == 1


def test_invalid_customer_rejected(client):
    response = client.post("/recommend", json={**BUDGET_CUSTOMER, "Income": -5})
    assert response.status_code == 422


def test_unknown_customer_404(client):
    assert client.get("/customers/999999999").status_code == 404


def test_segments_and_training_details(client):
    assert len(client.get("/segments").json()) == 3
    details = client.get("/segments/training").json()
    assert details["summary"]["n_clusters"] == 3
    assert len(details["k_evaluation"]) > 0
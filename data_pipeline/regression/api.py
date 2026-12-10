'''
Spend Prediction Endpoints (Aaron)

'''
import logging
from functools import lru_cache
from typing import Literal
from pydantic import BaseModel, Field
from .spend_model import load_model, predict_spend
from datetime import datetime
from core.database import get_connection
from data_pipeline.segmentation import DEFAULT_DB_PATH
from fastapi import APIRouter, HTTPException, Query
from core.cache import Cache


logger = logging.getLogger(__name__)

# All endpoints in this file start with /regression, e.g. /regression/predict
router = APIRouter(prefix="/regression", tags=["regression"])
DB_PATH = DEFAULT_DB_PATH
metrics_cache = Cache("regression", ttl=300)   # cached results expire after 5 minutes

# Only these exact values are allowed. Anything else -> 422 error.
Education = Literal["Basic", "2n Cycle", "Graduation", "Master", "PhD"]
MaritalStatus = Literal["Single", "Together", "Married", "Divorced", "Widow"]


class SpendInput(BaseModel):
    """What the user sends: one customer's info."""
    # ge = "greater than or equal to", le = "less than or equal to"
    Age: int = Field(ge=16, le=100)
    Income: float = Field(ge=0, le=200000)
    Education: Education
    Marital_Status: MaritalStatus
    Kidhome: int = Field(default=0, ge=0, le=5)
    Teenhome: int = Field(default=0, ge=0,le=5 )


class SpendPrediction(BaseModel):
    """What the API sends back."""
    id: int
    predicted_spend: float


@lru_cache  # load the model file once, then reuse it for every request (faster)
def get_model():
    return load_model()


def require_model():
    """Return the model, or a clear error if it hasn't been trained yet."""
    try:
        return get_model()
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Spend model not trained. Run: python -m data_pipeline.regression.spend_model",
        )


def create_prediction_table():
    """Make the spend_predictions table if it doesn't exist yet."""
    connection = get_connection(DB_PATH)
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS spend_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                Age INTEGER, Income REAL, Education TEXT, Marital_Status TEXT,
                Kidhome INTEGER, Teenhome INTEGER,
                predicted_spend REAL NOT NULL
            )
            """
        )
        connection.commit()
    finally:
        connection.close()


def save_prediction(customer, predicted_spend):
    """Save one prediction and return its new id."""
    create_prediction_table()
    connection = get_connection(DB_PATH)
    try:
        cursor = connection.execute(
            "INSERT INTO spend_predictions (created_at, Age, Income, Education, Marital_Status, "
            "Kidhome, Teenhome, predicted_spend) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                datetime.now().isoformat(timespec="seconds"),
                customer["Age"],
                customer["Income"],
                customer["Education"],
                customer["Marital_Status"],
                customer["Kidhome"],
                customer["Teenhome"],
                "predicted_spend",
            ),
        )
        connection.commit()
        return cursor.lastrowid
    finally:
        connection.close()

@router.post("/predict", response_model=SpendPrediction)
def predict(customer: SpendInput):
    """Customer info in -> predicted 2-year spend out (also saved to the database)."""
    model = require_model()
    data = customer.model_dump()  # turn the SpendInput into a plain dictionary
    spend = predict_spend(data, model)
    new_id = save_prediction(data, spend)
    logger.info("Predicted spend %.2f for prediction id=%d", spend, new_id)
    return SpendPrediction(id=new_id, predicted_spend=spend)


@router.get("/history")
def history(limit: int = Query(20, ge=1, le=500)):
    """The most recent predictions, newest first."""
    create_prediction_table()
    connection = get_connection(DB_PATH)
    try:
        rows = connection.execute(
            "SELECT * FROM spend_predictions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        connection.close()
    return {"predictions": [dict(row) for row in rows]}


@router.get("/metrics")
def metrics():
    """Model accuracy and coefficients. Cached, since they only change when you retrain."""
    cached = metrics_cache.get("metrics")
    if cached is not None:
        return cached          # fast path: already have it

    model = require_model()
    response = {
        "metrics": model["metrics"],
        "coefficients": model["coefficients"],
        "n_train": model["n_train"],
        "n_test": model["n_test"],
    }
    # BLANK 4: store response in the cache under the key "metrics" (the opposite of .get)
    metrics_cache.set("metrics", response)
    return response
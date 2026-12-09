"""Segmentation endpoints. Included in main.py with app.include_router(router)."""
from functools import lru_cache

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from core.cache import Cache

from .clustering import FEATURE_COLUMNS, ad_mismatch, build_features, load_model, predict_segment
from .models import CustomerCount, CustomerInput
from .storage import CustomerStorage

router = APIRouter(tags=["segmentation"])

storage = CustomerStorage()
customer_cache = Cache("customers")

SOURCE_PATTERN = "^(training|user)$"


# --- Response models --------------------------------------------------------
class Recommendation(BaseModel):
    segment: int
    ad_id: str
    ad_name: str
    featured_products: str
    offer: str
    channel: str
    ad_fit: dict[str, float]         # mismatch with every ad, lower is better
    features: dict[str, float]       # the customer's numbers the model used


class SavedCustomer(BaseModel):
    ID: int
    recommendation: Recommendation


# --- Helpers ----------------------------------------------------------------
@lru_cache
def get_model():
    """Load the trained model once and reuse it."""
    return load_model()


def require_model():
    try:
        return get_model()
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model not trained. Run: python scripts/load_data.py",
        )


def recommend(customer):
    """Score one customer dict and return a Recommendation."""
    model = require_model()
    segment = predict_segment(customer, model)
    ad = model["ads"][model["segment_to_ad"][segment]]
    features = build_features(pd.DataFrame([customer])).iloc[0]

    return Recommendation(
        segment=segment,
        ad_id=ad["id"],
        ad_name=ad["name"],
        featured_products=ad["products"],
        offer=ad["offer"],
        channel=ad["channel"],
        ad_fit={a["id"]: round(float(ad_mismatch(features, a)), 2) for a in model["ads"].values()},
        features={name: round(float(features[name]), 3) for name in FEATURE_COLUMNS},
    )


def to_records(df):
    """DataFrame -> list of dicts with NaN turned into None (valid JSON)."""
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")


# --- Endpoints --------------------------------------------------------------
@router.get("/customers")
def list_customers(
    limit: int = Query(5, ge=1, le=500),
    source: str | None = Query(None, pattern=SOURCE_PATTERN),
):
    """Return the first `limit` customers, optionally only training or user rows."""
    key = f"limit:{limit}:source:{source}"
    cached = customer_cache.get(key)
    if cached is not None:
        return cached

    response = {"customers": to_records(storage.get(source=source).head(limit))}
    customer_cache.set(key, response)
    return response


@router.get("/customers/count", response_model=CustomerCount)
def count_customers(source: str | None = Query(None, pattern=SOURCE_PATTERN)):
    return CustomerCount(count=storage.count_customers(source))


@router.get("/customers/{customer_id}")
def get_customer(customer_id: int):
    customer = storage.get_customer(customer_id)
    if customer is None:
        raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found")
    return customer


@router.post("/customers", response_model=SavedCustomer, status_code=201)
def add_customer(customer: CustomerInput):
    """Save a new customer (ID is generated) and return their recommended ad."""
    data = customer.model_dump()
    result = recommend(data)  # score first, so a missing model doesn't save a half-done row
    new_id = storage.add_customer(data)
    customer_cache.invalidate()
    return SavedCustomer(ID=new_id, recommendation=result)


@router.post("/recommend", response_model=Recommendation)
def recommend_ad(customer: CustomerInput):
    """Score a customer profile without saving it."""
    return recommend(customer.model_dump())


@router.get("/segments/training")
def training_details():
    """How the model was built: k comparison, profiles, ad matching, and 2-D plot points."""
    model = require_model()
    if "training_summary" not in model:
        raise HTTPException(
            status_code=503,
            detail="Model was trained with an older version. Retrain: python scripts/load_data.py",
        )

    scores = model["ad_scores"]
    return {
        "summary": model["training_summary"],
        "features": model["features"],
        "k_evaluation": model["k_evaluation"].to_dict(orient="records"),
        "profiles": {
            str(segment): {name: float(value) for name, value in row.items()}
            for segment, row in model["profile"].round(3).iterrows()
        },
        "ad_scores": {
            str(segment): {ad_id: float(value) for ad_id, value in row.items()}
            for segment, row in scores.iterrows()
        },
        "segment_to_ad": {str(k): v for k, v in model["segment_to_ad"].items()},
        "ad_names": {ad_id: ad["name"] for ad_id, ad in model["ads"].items()},
        "plot_points": model["plot_points"].round(3).to_dict(orient="list"),
        "plot_variance_explained": model["plot_variance_explained"],
    }


@router.get("/segments")
def segments():
    """Each segment's average customer and its matched ad."""
    model = require_model()
    result = {}
    for segment, row in model["profile"].round(3).iterrows():
        ad_id = model["segment_to_ad"][int(segment)]
        result[int(segment)] = {
            "ad_id": ad_id,
            "ad_name": model["ads"][ad_id]["name"],
            "profile": {name: float(value) for name, value in row.items()},
        }
    return result


@router.get("/ads")
def ads():
    """All ads and their parsed targets."""
    model = require_model()
    results = []
    for ad in model["ads"].values():
        targets = {
            name: [float(low), None if high == float("inf") else float(high)]
            for name, (low, high) in ad["targets"].items()
        }
        info = {key: value for key, value in ad.items() if key != "targets"}
        results.append(info | {"targets": targets})
    return results

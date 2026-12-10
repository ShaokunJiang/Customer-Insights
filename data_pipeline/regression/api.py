'''
Spend Prediction Endpoints (Aaron)

'''
import logging
from functools import lru_cache
from typing import Literal
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from .spend_model import load_model, predict_spend

logger = logging.getLogger(__name__)

# All endpoints in this file start with /regression, e.g. /regression/predict
router = APIRouter(prefix="/regression", tags=["regression"])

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


@lru_cache   # load the model file once, then reuse it for every request (faster)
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

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field

from data_pipeline.models import ValidationSettings

from .schema import CUSTOMER_COLUMNS, NUMERIC_COLUMNS

# Values found in the training data, handy for Streamlit dropdowns.
EDUCATION_LEVELS = ["Basic", "2n Cycle", "Graduation", "Master", "PhD"]
MARITAL_STATUSES = ["Single", "Together", "Married", "Divorced", "Widow"]

# Validation rules to pass to the data pipeline for this feature's CSV.
CUSTOMER_VALIDATION = ValidationSettings(
    required_columns=["ID"] + CUSTOMER_COLUMNS,
    numeric_columns=["ID"] + NUMERIC_COLUMNS,
)


class CustomerInput(BaseModel):
    """What a user fills in on the form. The ID is generated on save."""
    Year_Birth: int = Field(ge=1900, le=date.today().year)
    Education: str
    Marital_Status: str
    Income: Optional[float] = Field(default=None, ge=0)
    Kidhome: int = Field(default=0, ge=0)
    Teenhome: int = Field(default=0, ge=0)
    Dt_Customer: Optional[str] = None  # YYYY-MM-DD; defaults to today when saved
    Recency: int = Field(default=0, ge=0)
    MntWines: int = Field(default=0, ge=0)
    MntFruits: int = Field(default=0, ge=0)
    MntMeatProducts: int = Field(default=0, ge=0)
    MntFishProducts: int = Field(default=0, ge=0)
    MntSweetProducts: int = Field(default=0, ge=0)
    MntGoldProds: int = Field(default=0, ge=0)
    NumDealsPurchases: int = Field(default=0, ge=0)
    NumWebPurchases: int = Field(default=0, ge=0)
    NumCatalogPurchases: int = Field(default=0, ge=0)
    NumStorePurchases: int = Field(default=0, ge=0)
    NumWebVisitsMonth: int = Field(default=0, ge=0)


class Customer(BaseModel):
    """One customer row as stored in the database."""
    ID: int
    source: Literal["training", "user"]
    Year_Birth: Optional[int] = None
    Education: Optional[str] = None
    Marital_Status: Optional[str] = None
    Income: Optional[float] = None
    Kidhome: Optional[int] = None
    Teenhome: Optional[int] = None
    Dt_Customer: Optional[str] = None
    Recency: Optional[int] = None
    MntWines: Optional[int] = None
    MntFruits: Optional[int] = None
    MntMeatProducts: Optional[int] = None
    MntFishProducts: Optional[int] = None
    MntSweetProducts: Optional[int] = None
    MntGoldProds: Optional[int] = None
    NumDealsPurchases: Optional[int] = None
    NumWebPurchases: Optional[int] = None
    NumCatalogPurchases: Optional[int] = None
    NumStorePurchases: Optional[int] = None
    NumWebVisitsMonth: Optional[int] = None


class CustomerCount(BaseModel):
    count: int
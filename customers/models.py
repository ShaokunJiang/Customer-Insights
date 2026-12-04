from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field

from .storage import CUSTOMER_COLUMNS

TEXT_COLUMNS = ["Education", "Marital_Status", "Dt_Customer"]
NUMERIC_COLUMNS = [column for column in CUSTOMER_COLUMNS if column not in TEXT_COLUMNS]

# Values found in the training data, handy for Streamlit dropdowns.
EDUCATION_LEVELS = ["Basic", "2n Cycle", "Graduation", "Master", "PhD"]
MARITAL_STATUSES = ["Single", "Together", "Married", "Divorced", "Widow"]


class HealthResponse(BaseModel):
    status: str
    version: str


class DatasetInfo(BaseModel):
    id: int
    filename: str
    rows: int
    columns: int
    column_names: list[str]


class ValidationSettings(BaseModel):
    required_columns: list[str] = Field(default_factory=lambda: list(CUSTOMER_COLUMNS))
    numeric_columns: list[str] = Field(default_factory=lambda: list(NUMERIC_COLUMNS))


class MissingSettings(BaseModel):
    enabled: bool = True
    axis: Literal["rows", "columns"] = "rows"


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
from typing import Literal

from pydantic import BaseModel, Field


class DatasetInfo(BaseModel):
    id: int
    filename: str
    rows: int
    columns: int
    column_names: list[str]


class ValidationSettings(BaseModel):
    """Each feature passes its own columns; nothing is assumed by default."""
    required_columns: list[str] = Field(default_factory=list)
    numeric_columns: list[str] = Field(default_factory=list)


class MissingSettings(BaseModel):
    enabled: bool = True
    axis: Literal["rows", "columns"] = "rows"
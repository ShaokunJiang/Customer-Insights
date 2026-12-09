"""FastAPI server. Run from the project root with:

    uvicorn main:app --reload

Interactive docs: http://localhost:8000/docs

Each feature keeps its endpoints in its own router file and is added below
with app.include_router(...).
"""
from fastapi import FastAPI

from core.middleware import log_requests
from core.models import HealthResponse
from core.utils import setup_logging
from data_pipeline.segmentation.api import router as segmentation_router
from data_pipeline.visualization.api import router as visualization_router
# Add each teammate's router here once it exists, e.g.:
# from data_pipeline.stats.api import router as stats_router

VERSION = "1.0.0"

setup_logging()

app = FastAPI(title="Customer Insights API", version=VERSION)
app.middleware("http")(log_requests)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", version=VERSION)


app.include_router(segmentation_router)
app.include_router(visualization_router)
# app.include_router(stats_router, prefix="/stats")
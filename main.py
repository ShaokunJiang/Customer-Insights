import io
import logging
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from data_pipeline import (
    create_cleaning_report,
    process_data,
    validate_dataframe,
)


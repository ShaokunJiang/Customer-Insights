"""Load the training CSV into the database and train the segmentation model.

Run from the project root:
    python scripts/load_data.py
"""
import sys
from pathlib import Path

# Let this script import core/ and features/ when run from scripts/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from core.utils import setup_logging, validate_input
from data_pipeline.segmentation.clustering import train
from data_pipeline.segmentation.storage import CustomerStorage


CSV_PATH = "fixtures/customer_segmentation.csv"


def main():
    setup_logging()
    if not validate_input(CSV_PATH):
        sys.exit(1)

    df = pd.read_csv(CSV_PATH, sep=None, engine="python")  # detects comma or tab
    storage = CustomerStorage()
    storage.save(df)
    print(f"Loaded {storage.count_customers('training')} training customers")

    model = train(storage.get(source="training"))
    print("Segment profiles:")
    print(model["profile"].to_string())


if __name__ == "__main__":
    main()
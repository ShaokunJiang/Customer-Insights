import sqlite3
from pathlib import Path


def get_connection(db_path):
    """Return a fresh connection with rows accessible by column name."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(db_path):
    """Create the customer table if it does not exist.

    source is 'training' for rows loaded from the dataset and
    'user' for rows entered through the app.
    """
    connection = get_connection(db_path)
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS customer (
                ID INTEGER PRIMARY KEY,
                Year_Birth INTEGER,
                Education TEXT,
                Marital_Status TEXT,
                Income REAL,
                Kidhome INTEGER,
                Teenhome INTEGER,
                Dt_Customer TEXT,
                Recency INTEGER,
                MntWines INTEGER,
                MntFruits INTEGER,
                MntMeatProducts INTEGER,
                MntFishProducts INTEGER,
                MntSweetProducts INTEGER,
                MntGoldProds INTEGER,
                NumDealsPurchases INTEGER,
                NumWebPurchases INTEGER,
                NumCatalogPurchases INTEGER,
                NumStorePurchases INTEGER,
                NumWebVisitsMonth INTEGER,
                source TEXT NOT NULL DEFAULT 'user'
            )
            """
        )
        connection.commit()
    finally:
        connection.close()
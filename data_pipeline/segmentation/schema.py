"""Customer table definition. Edit columns here and nowhere else."""
from core.database import get_connection

DEFAULT_DB_PATH = "data/segmentation.db"

# Column name -> SQLite type, in table order.
CUSTOMER_SCHEMA = {
    "Year_Birth": "INTEGER",
    "Education": "TEXT",
    "Marital_Status": "TEXT",
    "Income": "REAL",
    "Kidhome": "INTEGER",
    "Teenhome": "INTEGER",
    "Dt_Customer": "TEXT",  # stored as YYYY-MM-DD
    "Recency": "INTEGER",
    "MntWines": "INTEGER",
    "MntFruits": "INTEGER",
    "MntMeatProducts": "INTEGER",
    "MntFishProducts": "INTEGER",
    "MntSweetProducts": "INTEGER",
    "MntGoldProds": "INTEGER",
    "NumDealsPurchases": "INTEGER",
    "NumWebPurchases": "INTEGER",
    "NumCatalogPurchases": "INTEGER",
    "NumStorePurchases": "INTEGER",
    "NumWebVisitsMonth": "INTEGER",
}

CUSTOMER_COLUMNS = list(CUSTOMER_SCHEMA)

TEXT_COLUMNS = [name for name, sql_type in CUSTOMER_SCHEMA.items() if sql_type == "TEXT"]
NUMERIC_COLUMNS = [name for name in CUSTOMER_COLUMNS if name not in TEXT_COLUMNS]


def create_customer_table(db_path=DEFAULT_DB_PATH):
    """Create the customer table if it does not exist.

    source is 'training' for rows loaded from the dataset and
    'user' for rows entered through the app.
    """
    column_sql = ",\n    ".join(f"{name} {sql_type}" for name, sql_type in CUSTOMER_SCHEMA.items())
    connection = get_connection(db_path)
    try:
        connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS customer (
                ID INTEGER PRIMARY KEY,
                {column_sql},
                source TEXT NOT NULL DEFAULT 'user'
            )
            """
        )
        connection.commit()
    finally:
        connection.close()
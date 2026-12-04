import logging
from datetime import date

import pandas as pd

from .database import get_connection, initialize_database

logger = logging.getLogger(__name__)

CUSTOMER_COLUMNS = [
    "Year_Birth", "Education", "Marital_Status", "Income", "Kidhome", "Teenhome",
    "Dt_Customer", "Recency", "MntWines", "MntFruits", "MntMeatProducts",
    "MntFishProducts", "MntSweetProducts", "MntGoldProds", "NumDealsPurchases",
    "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth",
]

# New users get IDs from here up, so they never collide with training IDs.
USER_ID_START = 100000

TRAINING_DATE_FORMAT = "%d-%m-%Y"


class CustomerStorage:
    def __init__(self, db_path="data/customer-data.db"):
        self.db_path = db_path
        initialize_database(self.db_path)

    @staticmethod
    def _validate_columns(columns):
        """Make sure every requested column is a known customer column."""
        if not columns:
            logger.error("Select at least one column")
            raise ValueError("Select at least one column")

        for column in columns:
            if column not in CUSTOMER_COLUMNS:
                logger.error(f"Unsupported column: {column}")
                raise ValueError(f"Unsupported column: {column}")

    def save(self, df):
        """Replace all training rows in one transaction. User rows are kept."""
        clean_df = df[["ID"] + CUSTOMER_COLUMNS].copy()
        # Store dates as ISO (YYYY-MM-DD) so they sort and compare correctly.
        clean_df["Dt_Customer"] = pd.to_datetime(
            clean_df["Dt_Customer"], format=TRAINING_DATE_FORMAT
        ).dt.strftime("%Y-%m-%d")
        # Convert missing values to Python None for SQL NULL.
        clean_df = clean_df.astype(object).where(clean_df.notna(), None)
        rows = [row + ("training",) for row in clean_df.itertuples(index=False, name=None)]

        columns = ", ".join(["ID"] + CUSTOMER_COLUMNS + ["source"])
        placeholders = ", ".join("?" for _ in range(len(CUSTOMER_COLUMNS) + 2))

        connection = get_connection(self.db_path)
        try:
            connection.execute("DELETE FROM customer WHERE source = 'training'")
            connection.executemany(
                f"INSERT INTO customer ({columns}) VALUES ({placeholders})",
                rows,
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        logger.debug("Stored training customers in SQLite: rows=%d", len(rows))

    def add_customer(self, customer):
        """Insert one user-entered customer and return its new ID.

        customer is a dict with keys from CUSTOMER_COLUMNS. Dt_Customer
        defaults to today if missing.
        """
        values = {column: customer.get(column) for column in CUSTOMER_COLUMNS}
        if not values["Dt_Customer"]:
            values["Dt_Customer"] = date.today().isoformat()

        columns = ", ".join(["ID"] + CUSTOMER_COLUMNS + ["source"])
        placeholders = ", ".join("?" for _ in range(len(CUSTOMER_COLUMNS) + 2))

        connection = get_connection(self.db_path)
        try:
            # BEGIN IMMEDIATE locks the database so two inserts can't pick the same ID.
            connection.execute("BEGIN IMMEDIATE")
            last_id = connection.execute(
                "SELECT MAX(ID) FROM customer WHERE source = 'user'"
            ).fetchone()[0]
            new_id = (last_id or USER_ID_START - 1) + 1

            connection.execute(
                f"INSERT INTO customer ({columns}) VALUES ({placeholders})",
                (new_id, *values.values(), "user"),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

        logger.debug("Added user customer: ID=%d", new_id)
        return new_id

    def get(self, source=None):
        """Return customers as a DataFrame, ordered by ID.

        source can be 'training', 'user', or None for all rows.
        """
        columns = ", ".join(["ID"] + CUSTOMER_COLUMNS + ["source"])
        query = f"SELECT {columns} FROM customer"
        params = ()
        if source is not None:
            query += " WHERE source = ?"
            params = (source,)
        query += " ORDER BY ID"

        connection = get_connection(self.db_path)
        try:
            rows = connection.execute(query, params).fetchall()
        finally:
            connection.close()

        return pd.DataFrame(
            [tuple(row) for row in rows],
            columns=["ID"] + CUSTOMER_COLUMNS + ["source"],
        )

    def get_customer(self, customer_id):
        """Return one customer as a dict, or None if the ID doesn't exist."""
        connection = get_connection(self.db_path)
        try:
            row = connection.execute(
                "SELECT * FROM customer WHERE ID = ?", (customer_id,)
            ).fetchone()
        finally:
            connection.close()
        return dict(row) if row else None

    def select_columns(self, columns, limit=5):
        """Return ID plus the requested customer columns, ordered by ID."""
        self._validate_columns(columns)

        selected_columns = ", ".join(["ID"] + columns)
        connection = get_connection(self.db_path)
        try:
            rows = connection.execute(
                f"SELECT {selected_columns} FROM customer ORDER BY ID LIMIT ?",
                (limit,),
            ).fetchall()
            results = [dict(row) for row in rows]
            logger.debug("Selected customers: columns=%s, rows=%d", columns, len(results))
            return results
        finally:
            connection.close()

    def count_customers(self, source=None):
        """Return the number of stored customers, optionally by source."""
        connection = get_connection(self.db_path)
        try:
            if source is None:
                return connection.execute("SELECT COUNT(*) FROM customer").fetchone()[0]
            return connection.execute(
                "SELECT COUNT(*) FROM customer WHERE source = ?", (source,)
            ).fetchone()[0]
        finally:
            connection.close()

    def query_customers(self, columns, min_income, limit):
        """Return selected fields for customers with Income >= min_income."""
        self._validate_columns(columns)

        selected_columns = ", ".join(["ID"] + columns)
        connection = get_connection(self.db_path)
        try:
            rows = connection.execute(
                f"SELECT {selected_columns} FROM customer "
                "WHERE Income >= ? ORDER BY Income DESC, ID ASC LIMIT ?",
                (min_income, limit),
            ).fetchall()
            results = [dict(row) for row in rows]
            logger.debug("Queried customers: columns=%s, rows=%d", columns, len(results))
            return results
        finally:
            connection.close()
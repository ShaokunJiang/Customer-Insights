"""Spend prediction: estimate a customer's 2-year spending from demographics.(Aaron)"""
import logging
from datetime import date
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

from data_pipeline.segmentation.models import EDUCATION_LEVELS, MARITAL_STATUSES

logger = logging.getLogger(__name__)

# The six spending columns. Their total is what we predict.
SPEND_COLUMNS = ["MntWines", "MntFruits", "MntMeatProducts",
                 "MntFishProducts", "MntSweetProducts", "MntGoldProds"]

# The inputs (X): what a user types into the form.
NUMERIC_FEATURES = ["Age", "Income", "Kidhome", "Teenhome"]
CATEGORICAL_FEATURES = ["Education", "Marital_Status"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# The output (y): what we predict.
TARGET = "TotalSpend"

# Rows outside these limits are data errors.
MIN_AGE, MAX_AGE = 16, 100
MAX_INCOME = 200_000



def clean_data(df):
    """Add Age and TotalSpend, drop bad rows, and keep only the columns we need."""
    df = df.copy()

    # Age when the customer signed up, so old and new customers compare fairly.
    signup_year = pd.to_datetime(df["Dt_Customer"], errors="coerce").dt.year.fillna(date.today().year)
    df["Age"] = signup_year - df["Year_Birth"]
    df[TARGET] = df[SPEND_COLUMNS].sum(axis=1)

    # One True/False per row. A row is kept only if it passes every rule.
    keep = (
        df["Income"].notna()
        & df["Age"].between(MIN_AGE, MAX_AGE)
        & (df["Income"] <= MAX_INCOME)
        & df["Education"].isin(EDUCATION_LEVELS)
        & df["Marital_Status"].isin(MARITAL_STATUSES)
    )
    logger.info("Cleaning removed %d of %d rows", int((~keep).sum()), len(df))
    return df.loc[keep, FEATURES + [TARGET]].drop_duplicates().reset_index(drop=True)


def split_data(df, test_size=0.2, random_state=42):
    """Return X_train, X_test, y_train, y_test. The test set is 20% the model never sees."""
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def make_pipeline(model):
    """Turn text columns into numbers, then run the model."""
    preprocess = ColumnTransformer([
        # Number columns go in unchanged.
        ("numbers", "passthrough", NUMERIC_FEATURES),
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocess), ("model", model)])

def evaluate(pipeline, X_test, y_test):
    """How good is a trained model on the test customers?"""
    # BLANK 1: the method that makes predictions (the "use the model" step)
    predictions = pipeline.predict(X_test)
    return {
        "mae": round(float(mean_absolute_error(y_test, predictions)), 2),
        # BLANK 2: same pattern as the line above, but with r2_score
        "r2": round(float(r2_score(y_test, predictions)), 3),
    }


def train(training_df):
    """Train three models and compare them on the test set."""
    clean = clean_data(training_df)
    X_train, X_test, y_train, y_test = split_data(clean)

    candidates = {
        "baseline": DummyRegressor(strategy="mean"),
        # BLANK 3: create a linear regression model (look at the imports)
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42),
    }

    metrics = {}
    fitted = {}
    for name, estimator in candidates.items():
        # BLANK 4: the method that trains a model on data (the "learn" step)
        pipeline = make_pipeline(estimator).fit(X_train, y_train)
        fitted[name] = pipeline
        # BLANK 5: evaluate on the TEST data. Which two variables hold it?
        metrics[name] = evaluate(pipeline, X_test, y_test)
        logger.info("%s: %s", name, metrics[name])

    return {"metrics": metrics, "fitted": fitted}
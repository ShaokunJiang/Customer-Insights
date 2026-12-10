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
from pathlib import Path
import joblib

logger = logging.getLogger(__name__)

# The six spending columns. Their total is what we predict.
SPEND_COLUMNS = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]

# The inputs (X): what a user types into the form.
NUMERIC_FEATURES = ["Age", "Income", "Kidhome", "Teenhome"]
CATEGORICAL_FEATURES = ["Education", "Marital_Status"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# The output (y): what we predict.
TARGET = "TotalSpend"

# Rows outside these limits are data errors.
MIN_AGE, MAX_AGE = 16,100
MAX_INCOME = 200_000

#This where the model gets trained
DEFAULT_MODEL_PATH = "data/spend_model.joblib"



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
    predictions = pipeline.predict(X_test)
    return {
        "mae": round(float(mean_absolute_error(y_test, predictions)), 2),
        "r2": round(float(r2_score(y_test, predictions)), 3),
    }

def get_coefficients(pipeline):
    """How much each input changes predicted spend, e.g. Kidhome = -238 means
    each young kid at home lowers predicted spend by about $238."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    names = [name.split("__", 1)[1] for name in names]  
    values = pipeline.named_steps["model"].coef_
    return {name: round(float(value), 4) for name, value in zip(names, values)}


def train(training_df, model_path=DEFAULT_MODEL_PATH):
    """Train three models and compare them on the test set."""
    clean = clean_data(training_df)
    X_train, X_test, y_train, y_test = split_data(clean)

    candidates = {
        "baseline": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42)
    }
    metrics = {}
    fitted = {}


    for name, estimator in candidates.items():
        pipeline = make_pipeline(estimator).fit(X_train, y_train)
        fitted[name] = pipeline
        metrics[name] = evaluate(pipeline, X_test, y_test)
        logger.info("%s: %s", name, metrics[name])

    # Everything the API and page need, saved together in one file.
    model = {
        "pipeline": fitted["linear_regression"],
        "metrics": metrics,
        "coefficients": get_coefficients(fitted["linear_regression"]),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)   # make data/ if needed
    joblib.dump(model, model_path)
    return model


def load_model(model_path=DEFAULT_MODEL_PATH):
    if not Path(model_path).is_file():
        raise FileNotFoundError(
            f"No trained model at {model_path}. Run: python -m data_pipeline.regression.spend_model"
        )
    return joblib.load(model_path)


def predict_spend(customer, model):
    """customer is a dict like {"Age": 45, "Income": 60000, "Education": "PhD", ...}.
    Returns predicted 2-year spend in dollars (never below 0)."""
    row = pd.DataFrame([customer])[FEATURES]    # one-row table, columns in training order
    prediction = model["pipeline"].predict(row)[0]
    return round(max(float(prediction), 0.0), 2)


if __name__ == "__main__":
    from data_pipeline.segmentation.storage import CustomerStorage

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    training = CustomerStorage().get(source="training")
    model = train(training)

    print("\nTest-set results:")
    for name, m in model["metrics"].items():
        print(f"{name:>18}: avg error ${m['mae']:,.0f}   R² {m['r2']}")
    print("\nCoefficients:", model["coefficients"])
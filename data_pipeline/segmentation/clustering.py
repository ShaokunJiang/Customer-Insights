"""Customer segmentation: cluster customers, then match each cluster to an ad.

Train from the project root with:

    python -m data_pipeline.segmentation.clustering

That loads the training customers from the database, prints how well
different numbers of clusters fit, trains the model, prints each cluster's
profile and its matched ad, and saves everything to DEFAULT_MODEL_PATH.
"""
import logging
import math
import re
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = "data/segmentation_model.joblib"
DEFAULT_ADS_PATH = "fixtures/grocery_advertisements_dataset.csv"
DEFAULT_N_CLUSTERS = 3

# ---------------------------------------------------------------------------
# Column groups
# ---------------------------------------------------------------------------
# Category name (as written in the ads file) -> customer spend column
SPEND_COLUMNS = {
    "Wines": "MntWines",
    "Fruits": "MntFruits",
    "Meat": "MntMeatProducts",
    "Fish": "MntFishProducts",
    "Sweets": "MntSweetProducts",
    "Gold": "MntGoldProds",
}

# Channel name (as written in the ads file) -> customer purchase column
CHANNEL_COLUMNS = {
    "Web": "NumWebPurchases",
    "Catalog": "NumCatalogPurchases",
    "Store": "NumStorePurchases",
}

CHILDREN_COLUMNS = ["Kidhome", "Teenhome"]

SPEND_SHARE_FEATURES = [f"Share_{name}" for name in SPEND_COLUMNS]
CHANNEL_SHARE_FEATURES = [f"Channel_{name}" for name in CHANNEL_COLUMNS]

FEATURE_COLUMNS = (
    ["Age", "Income", "Children", "TotalSpend", "NumDealsPurchases", "NumWebVisitsMonth"]
    + SPEND_SHARE_FEATURES
    + CHANNEL_SHARE_FEATURES
)

# Limits for removing impossible or extreme training rows
MIN_AGE, MAX_AGE = 16, 100
MAX_INCOME = 200_000


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def _shares(df, columns):
    """Each column as a fraction of the row's total. Rows with a 0 total get 0s."""
    totals = df[columns].sum(axis=1)
    return df[columns].div(totals.replace(0, np.nan), axis=0).fillna(0)


def build_features(df):
    """Turn raw customer rows into numeric features for clustering.

    Age is measured at the sign-up date (Dt_Customer), so customers who
    joined in 2013 and app users who join today are compared fairly.
    Spend and channel features are shares (0 to 1), which capture what a
    customer *mostly* buys and *where*, separately from how much.
    """
    signup = pd.to_datetime(df["Dt_Customer"], errors="coerce").fillna(pd.Timestamp(date.today()))
    spend = df[list(SPEND_COLUMNS.values())].apply(pd.to_numeric, errors="coerce").fillna(0)
    channels = df[list(CHANNEL_COLUMNS.values())].apply(pd.to_numeric, errors="coerce").fillna(0)

    features = pd.DataFrame(index=df.index)
    features["Age"] = signup.dt.year - pd.to_numeric(df["Year_Birth"], errors="coerce")
    features["Income"] = pd.to_numeric(df["Income"], errors="coerce")
    features["Children"] = df[CHILDREN_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
    features["TotalSpend"] = spend.sum(axis=1)
    features["NumDealsPurchases"] = pd.to_numeric(df["NumDealsPurchases"], errors="coerce").fillna(0)
    features["NumWebVisitsMonth"] = pd.to_numeric(df["NumWebVisitsMonth"], errors="coerce").fillna(0)

    spend_shares = _shares(spend, list(spend.columns))
    spend_shares.columns = SPEND_SHARE_FEATURES
    channel_shares = _shares(channels, list(channels.columns))
    channel_shares.columns = CHANNEL_SHARE_FEATURES

    features = pd.concat([features, spend_shares, channel_shares], axis=1)
    return features[FEATURE_COLUMNS].astype(float)


def remove_outliers(features):
    """Drop rows with impossible ages or extreme incomes. Missing incomes are
    kept; the pipeline's imputer fills them in."""
    keep = features["Age"].between(MIN_AGE, MAX_AGE) & (
        features["Income"].isna() | (features["Income"] <= MAX_INCOME)
    )
    dropped = int((~keep).sum())
    if dropped:
        logger.info("Dropped %d outlier rows before training", dropped)
    return features[keep]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def make_pipeline(n_clusters=DEFAULT_N_CLUSTERS, random_state=42):
    """Fill missing values -> scale -> cluster.

    Scaling matters because k-means uses distances: without it, Income
    (tens of thousands) would swamp every share feature (0 to 1).
    """
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("cluster", KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)),
    ])


def evaluate_k(features, k_values=range(2, 9)):
    """Fit one model per k and report inertia and silhouette score.

    Inertia always falls as k grows; look for the "elbow" where it stops
    falling quickly. Silhouette is higher when clusters are well separated.
    """
    rows = []
    for k in k_values:
        pipeline = make_pipeline(k)
        labels = pipeline.fit_predict(features)
        scaled = pipeline[:-1].transform(features)
        rows.append({
            "k": k,
            "inertia": round(pipeline.named_steps["cluster"].inertia_, 1),
            "silhouette": round(silhouette_score(scaled, labels), 3),
        })
    return pd.DataFrame(rows)


def profile_clusters(features, labels):
    """One row per cluster: the average of every feature, plus its size."""
    profile = features.assign(Segment=labels).groupby("Segment").mean()
    profile["Customers"] = pd.Series(labels).value_counts().sort_index()
    return profile


# ---------------------------------------------------------------------------
# Ads
# ---------------------------------------------------------------------------
def _parse_range(text):
    """'1000-2500' -> (1000, 2500), '4+' -> (4, inf), '0' -> (0, 0),
    '1-3 (mostly teens)' -> (1, 3)."""
    text = str(text)
    numbers = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)]
    if "+" in text and len(numbers) == 1:
        return numbers[0], math.inf
    if len(numbers) == 1:
        return numbers[0], numbers[0]
    return numbers[0], numbers[1]


def _parse_list(text):
    """'Wines; Meat' -> ['Wines', 'Meat'];  'Web (high site visits); Store' -> ['Web', 'Store']."""
    return [re.sub(r"\s*\(.*\)", "", part).strip() for part in str(text).split(";") if part.strip()]


def load_ads(ads_path=DEFAULT_ADS_PATH):
    """Read the ads file into a list of dicts with parsed targets."""
    ads = []
    for _, row in pd.read_csv(ads_path).iterrows():
        ads.append({
            "id": row["Ad_ID"],
            "name": row["Ad_Name"],
            "products": row["Featured_Products"],
            "offer": row["Offer_Type"],
            "channel": row["Ad_Channel"],
            "targets": {
                "Age": (row["Target_Age_Min"], row["Target_Age_Max"]),
                "Income": (row["Target_Income_Min"], row["Target_Income_Max"]),
                "Children": _parse_range(row["Target_Children_At_Home"]),
                "TotalSpend": _parse_range(row["Target_Total_Spend_2yr"]),
                "NumDealsPurchases": _parse_range(row["Target_Deal_Purchases"]),
            },
            "categories": [c for c in _parse_list(row["Target_Top_Spend_Category"]) if c in SPEND_COLUMNS],
            "channels": [c for c in _parse_list(row["Target_Preferred_Purchase_Channel"]) if c in CHANNEL_COLUMNS],
        })
    return ads


def ad_mismatch(cluster, ad):
    """How badly one cluster's average customer misses an ad's targets.

    0 means a perfect fit. Each numeric target adds how far the cluster
    average falls outside the target range, relative to the range's size.
    Category and channel targets add 1 minus the share of spending or
    purchases that goes to the ad's categories or channels.
    """
    score = 0.0
    for feature, (low, high) in ad["targets"].items():
        value = cluster[feature]
        width = (high - low) if math.isfinite(high) and high > low else max(low, 1)
        if value < low:
            score += (low - value) / width
        elif value > high:
            score += (value - high) / width
    if ad["categories"]:
        score += 1 - sum(cluster[f"Share_{c}"] for c in ad["categories"])
    if ad["channels"]:
        score += 1 - sum(cluster[f"Channel_{c}"] for c in ad["channels"])
    return score


def assign_ads(profile, ads):
    """Map each cluster number to the best-fitting ad ID.

    When there are at least as many clusters as ads, every ad gets at least
    one cluster (the closest one), and any extra clusters go to their own
    best fit. With fewer clusters than ads, each cluster takes its best fit.
    """
    scores = pd.DataFrame(
        [[ad_mismatch(cluster, ad) for ad in ads] for _, cluster in profile.iterrows()],
        index=profile.index,
        columns=[ad["id"] for ad in ads],
    )

    mapping = {}
    if len(profile) >= len(ads):
        rows, cols = linear_sum_assignment(scores.values)
        for r, c in zip(rows, cols):
            mapping[int(scores.index[r])] = scores.columns[c]
    for segment in scores.index:
        mapping.setdefault(int(segment), scores.loc[segment].idxmin())
    return mapping, scores.round(2)


# ---------------------------------------------------------------------------
# Train and predict
# ---------------------------------------------------------------------------
def train(training_df, n_clusters=DEFAULT_N_CLUSTERS, model_path=DEFAULT_MODEL_PATH,
          ads_path=DEFAULT_ADS_PATH):
    """Fit on training customers, match clusters to ads, save and return the model."""
    all_features = build_features(training_df)
    features = remove_outliers(all_features)

    pipeline = make_pipeline(n_clusters)
    labels = pipeline.fit_predict(features)

    profile = profile_clusters(features, labels)
    ads = load_ads(ads_path)
    mapping, scores = assign_ads(profile, ads)

    # Squash the scaled features down to 2 dimensions so the clusters can be plotted.
    scaled = pipeline[:-1].transform(features)
    pca = PCA(n_components=2, random_state=42)
    points = pca.fit_transform(scaled)
    plot_points = pd.DataFrame({"x": points[:, 0], "y": points[:, 1], "segment": labels})

    model = {
        "pipeline": pipeline,
        "features": FEATURE_COLUMNS,
        "profile": profile,
        "ads": {ad["id"]: ad for ad in ads},
        "segment_to_ad": mapping,
        "ad_scores": scores,
        # Saved so the app can show how the model was built
        "training_summary": {
            "n_customers": int(len(all_features)),
            "n_dropped": int(len(all_features) - len(features)),
            "n_used": int(len(features)),
            "n_clusters": int(n_clusters),
        },
        "k_evaluation": evaluate_k(features),
        "plot_points": plot_points,
        "plot_variance_explained": [float(v) for v in pca.explained_variance_ratio_],
    }
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    logger.info("Trained %d segments on %d customers, saved to %s", n_clusters, len(features), model_path)
    return model


def load_model(model_path=DEFAULT_MODEL_PATH):
    """Load the model saved by train()."""
    if not Path(model_path).is_file():
        raise FileNotFoundError(
            f"No trained model at {model_path}. Run: python -m data_pipeline.segmentation.clustering"
        )
    return joblib.load(model_path)


def predict_segments(df, model):
    """Return the cluster number for every row of a customer DataFrame.

    New customers are not outlier-filtered: everyone who signs up should
    still get an ad, even if their numbers are unusual.
    """
    features = build_features(df)
    return pd.Series(model["pipeline"].predict(features), index=df.index, name="Segment")


def predict_segment(customer, model):
    """Return the cluster number for one customer dict."""
    return int(predict_segments(pd.DataFrame([customer]), model).iloc[0])


def predict_ad(customer, model):
    """Return the full ad dict (id, name, products, offer, channel, ...) for one customer."""
    segment = predict_segment(customer, model)
    return model["ads"][model["segment_to_ad"][segment]]


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from .storage import CustomerStorage

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    pd.set_option("display.width", 200)

    training = CustomerStorage().get(source="training")
    print(f"Training customers: {len(training)}\n")

    if training.empty:
        raise SystemExit("No training data. Run: python scripts/load_data.py")

    model = train(training)
    print("How well each number of clusters fits:")
    print(model["k_evaluation"].to_string(index=False), "\n")
    print("Cluster profiles:")
    print(model["profile"].round(2).T.to_string(), "\n")
    print("Mismatch with each ad (lower is better):")
    print(model["ad_scores"].to_string(), "\n")
    for segment, ad_id in sorted(model["segment_to_ad"].items()):
        size = int(model["profile"].loc[segment, "Customers"])
        print(f"Cluster {segment} ({size} customers) -> {ad_id}: {model['ads'][ad_id]['name']}")
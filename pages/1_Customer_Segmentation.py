"""Customer Segmentation page: enter a customer profile, get a recommended ad.

Needs the API running:  uvicorn main:app --reload
"""
from datetime import date

import pandas as pd
import streamlit as st

from core.api_client import api_get, api_post
from data_pipeline.segmentation.models import EDUCATION_LEVELS, MARITAL_STATUSES

st.set_page_config(page_title="Customer Segmentation", page_icon="🎯", layout="wide")
st.title("🎯 Customer Segmentation")

tab_recommend, tab_model = st.tabs(["🎯 Recommend an ad", "🔬 How the model was built"])

COMPARE_FEATURES = ["Age", "Income", "Children", "TotalSpend", "NumDealsPurchases", "NumWebVisitsMonth"]


@st.cache_data(ttl=300)
def get_segments():
    return api_get("/segments")



@st.cache_data(ttl=300)
def get_training_details():
    return api_get("/segments/training")


# =============================================================================
# Tab 2: how the model was built
# (filled in first, because the recommend tab stops early until the form is submitted)
# =============================================================================
with tab_model:
    details = get_training_details()
    if details:
        summary = details["summary"]
        ad_names = details["ad_names"]
        segment_to_ad = details["segment_to_ad"]

        def segment_label(segment):
            ad_id = segment_to_ad[str(segment)]
            return f"Segment {segment}: {ad_names[ad_id]}"

        st.markdown(
            "Customers were grouped with **k-means clustering**, then each group "
            "was matched to the ad whose target customer it fits best."
        )

        # --- Step 1: data -------------------------------------------------
        st.subheader("1. Training data")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Customers loaded", f"{summary['n_customers']:,}")
        c2.metric("Outliers removed", summary["n_dropped"])
        c3.metric("Used for training", f"{summary['n_used']:,}")
        c4.metric("Segments", summary["n_clusters"])
        st.caption(
            "Outliers are impossible ages (outside 16–100) or incomes above $200k, "
            "which would pull clusters toward a handful of unusual customers."
        )

        # --- Step 2: features ---------------------------------------------
        st.subheader("2. Features")
        st.write(
            "Each customer is described by these numbers. Missing incomes are filled "
            "with the median, then every feature is scaled so large numbers like "
            "income don't outweigh small ones like spending shares."
        )
        st.code(", ".join(details["features"]), language=None)

        # --- Step 3: choosing k -------------------------------------------
        st.subheader("3. Choosing the number of segments")
        k_eval = pd.DataFrame(details["k_evaluation"]).set_index("k")
        left, right = st.columns(2)
        with left:
            st.markdown("**Inertia** (lower = tighter groups)")
            st.line_chart(k_eval["inertia"])
        with right:
            st.markdown("**Silhouette score** (higher = better separated)")
            st.line_chart(k_eval["silhouette"])
        best_k = int(k_eval["silhouette"].idxmax())
        st.caption(
            f"Inertia always falls as k grows, so it's read for an 'elbow'. "
            f"The silhouette score peaks at k = {best_k}, and there are "
            f"{len(ad_names)} ads, so {summary['n_clusters']} segments were used."
        )

        # --- Step 4: the clusters -----------------------------------------
        st.subheader("4. The segments")
        points = pd.DataFrame(details["plot_points"])
        points["Segment"] = points["segment"].map(segment_label)
        variance = sum(details["plot_variance_explained"])
        st.scatter_chart(points, x="x", y="y", color="Segment", height=450)
        st.caption(
            f"Every training customer, flattened from {len(details['features'])} features "
            f"to 2 with PCA so they can be drawn. This view keeps about {variance:.0%} of "
            "the variation, so some overlap here is normal: the groups are better "
            "separated in the full feature space."
        )

        profiles = pd.DataFrame(details["profiles"])
        profiles.columns = [segment_label(segment) for segment in profiles.columns]
        st.markdown("**Average customer in each segment**")
        st.dataframe(profiles.round(2), use_container_width=True)

        # --- Step 5: matching to ads --------------------------------------
        st.subheader("5. Matching segments to ads")
        st.write(
            "Each segment's average customer is compared with each ad's targets "
            "(age, income, children, spend, deals, top categories and channels). "
            "The mismatch score adds up how far off it is: lower is a better fit."
        )
        scores = pd.DataFrame(details["ad_scores"]).T
        scores.index = [segment_label(segment) for segment in scores.index]
        scores.columns = [f"{ad_id}: {ad_names[ad_id]}" for ad_id in scores.columns]
        st.dataframe(
            scores.style.highlight_min(axis=1, props="background-color: #2e7d32; color: white;").format("{:.2f}"),
            use_container_width=True,
        )

# =============================================================================
# Tab 1: recommend an ad
# =============================================================================
with tab_recommend:
    st.write("Enter a customer's profile to see which segment they belong to and which ad fits them best.")

    # --- Form -------------------------------------------------------------------
    with st.form("customer_form"):
        st.subheader("About the customer")
        c1, c2, c3 = st.columns(3)
        year_birth = c1.number_input("Birth year", 1900, date.today().year, 1985)
        education = c2.selectbox("Education", EDUCATION_LEVELS, index=EDUCATION_LEVELS.index("Graduation"))
        marital = c3.selectbox("Marital status", MARITAL_STATUSES)

        c1, c2, c3 = st.columns(3)
        income = c1.number_input("Yearly income ($)", 0, 1_000_000, 50_000, step=1_000)
        kids = c2.number_input("Young children at home", 0, 10, 0)
        teens = c3.number_input("Teenagers at home", 0, 10, 0)

        st.subheader("Spending over the last 2 years ($)")
        c1, c2, c3 = st.columns(3)
        wines = c1.number_input("Wine", 0, 10_000, 200)
        fruits = c2.number_input("Fruit", 0, 10_000, 20)
        meat = c3.number_input("Meat", 0, 10_000, 150)
        c1, c2, c3 = st.columns(3)
        fish = c1.number_input("Fish", 0, 10_000, 30)
        sweets = c2.number_input("Sweets", 0, 10_000, 20)
        gold = c3.number_input("Gold / premium products", 0, 10_000, 30)

        st.subheader("Shopping habits")
        c1, c2, c3 = st.columns(3)
        web = c1.number_input("Web purchases", 0, 100, 4)
        catalog = c2.number_input("Catalog purchases", 0, 100, 2)
        store = c3.number_input("In-store purchases", 0, 100, 5)
        c1, c2, c3 = st.columns(3)
        deals = c1.number_input("Purchases made with a discount", 0, 100, 2)
        visits = c2.number_input("Website visits last month", 0, 100, 5)
        recency = c3.number_input("Days since last purchase", 0, 365, 30)

        save = st.checkbox("Save this customer to the database", value=True)
        submitted = st.form_submit_button("Recommend an ad", type="primary")

    if not submitted:
        st.stop()

    # --- Call the API -----------------------------------------------------------
    customer = {
        "Year_Birth": year_birth, "Education": education, "Marital_Status": marital,
        "Income": income, "Kidhome": kids, "Teenhome": teens, "Recency": recency,
        "MntWines": wines, "MntFruits": fruits, "MntMeatProducts": meat,
        "MntFishProducts": fish, "MntSweetProducts": sweets, "MntGoldProds": gold,
        "NumDealsPurchases": deals, "NumWebPurchases": web,
        "NumCatalogPurchases": catalog, "NumStorePurchases": store, "NumWebVisitsMonth": visits,
    }

    if save:
        saved = api_post("/customers", json=customer)
        if saved is None:
            st.stop()
        st.success(f"Saved as customer #{saved['ID']}")
        rec = saved["recommendation"]
    else:
        rec = api_post("/recommend", json=customer)
        if rec is None:
            st.stop()

    # --- Results ----------------------------------------------------------------
    st.divider()
    left, right = st.columns([3, 2])

    fit = (
        pd.DataFrame({"Ad": list(rec["ad_fit"]), "Mismatch": list(rec["ad_fit"].values())})
        .sort_values("Mismatch")
    )

    with left:
        st.subheader(f"Recommended ad: {rec['ad_name']}")
        st.caption(f"{rec['ad_id']} · Customer is in segment {rec['segment']}")
        st.markdown(f"**Featured products:** {rec['featured_products']}")
        st.markdown(f"**Offer:** {rec['offer']}")
        st.markdown(f"**Channel:** {rec['channel']}")

        best_ad = fit.iloc[0]["Ad"]
        if best_ad != rec["ad_id"]:
            st.info(
                f"This customer sits near the edge of their segment. On their own numbers, "
                f"**{best_ad}** is also a strong fit, so consider it as an alternative."
            )

    with right:
        st.subheader("Fit with each ad")
        st.caption("Lower mismatch = closer to the ad's target customer.")
        st.dataframe(fit, hide_index=True, use_container_width=True)

    segments = get_segments()
    if segments:
        # JSON turns the integer segment keys into strings
        average = segments[str(rec["segment"])]["profile"]
        st.subheader("This customer vs. their segment's average")
        compare = pd.DataFrame({
            "This customer": [rec["features"][name] for name in COMPARE_FEATURES],
            "Segment average": [average[name] for name in COMPARE_FEATURES],
        }, index=COMPARE_FEATURES).round(1)
        st.dataframe(compare, use_container_width=True)
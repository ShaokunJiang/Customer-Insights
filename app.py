"""Streamlit home page. Run from the project root with:

    streamlit run app.py

Each file in pages/ shows up automatically in the sidebar.
"""
from pathlib import Path

import streamlit as st

from data_pipeline.segmentation.clustering import DEFAULT_MODEL_PATH
from data_pipeline.segmentation.storage import CustomerStorage

st.set_page_config(page_title="Customer Insights", page_icon="🛒", layout="wide")

st.title("🛒 Customer Insights")
st.write(
    "Explore grocery customer data, segment customers into groups, "
    "and find the ad that best fits each one."
)

# --- Setup status -----------------------------------------------------------
st.subheader("Setup")

try:
    storage = CustomerStorage()
    training_count = storage.count_customers("training")
    user_count = storage.count_customers("user")
except Exception as error:
    st.error(f"Could not open the database: {error}")
    st.stop()

model_ready = Path(DEFAULT_MODEL_PATH).is_file()

col1, col2, col3 = st.columns(3)
col1.metric("Training customers", training_count)
col2.metric("Customers added in the app", user_count)
col3.metric("Segmentation model", "Ready" if model_ready else "Not trained")

if training_count == 0:
    st.warning("No training data yet. From the project root, run: `python scripts/load_data.py`")
elif not model_ready:
    st.warning("Model not trained yet. Run: `python -m data_pipeline.segmentation.clustering`")

# --- Features ---------------------------------------------------------------
st.subheader("Features")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### 🎯 Customer Segmentation")
    st.write("Enter a customer's details to see their segment and the ad that fits them best.")
    st.page_link("pages/1_Customer_Segmentation.py", label="Open", icon="➡️")

with col2:
    st.markdown("#### 📊 Visualization")
    st.write("Explore the customer data with charts.")
    st.page_link("pages/2_Visualization.py", label="Open", icon="➡️")

with col3:
    st.markdown("#### 📈 Linear Regression")
    st.write("Model and predict customer behavior.")
    st.page_link("pages/3_Linear_Regression.py", label="Open", icon="➡️")
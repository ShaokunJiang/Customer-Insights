'''
Spend prediction page (Aaron). API must be running: uvicorn main:app --reload
'''

import pandas as pd
import streamlit as st

# Shared helpers from Tori: they call the API and show friendly errors if something fails.
from core.api_client import api_get, api_post
from data_pipeline.segmentation.models import EDUCATION_LEVELS, MARITAL_STATUSES

st.set_page_config(page_title="Spend Prediction", page_icon="📈", layout="wide")
st.title("📈 Spend Prediction")
st.write("Estimate how much a customer will spend over 2 years, using linear regression.")

tab_predict, tab_model, tab_history = st.tabs(["Predict", "How good is the model?", "History"])

# Tab 1: the form 
with tab_predict:
    with st.form("spend_form"):
        left, right = st.columns(2)
        age = left.number_input("Age", min_value=16, max_value=100, value=40)
        income = left.number_input("Yearly income ($)", min_value=0, max_value=200_000,
                                   value=50_000, step=1_000)
        education = left.selectbox("Education", EDUCATION_LEVELS, index=2)
        # BLANK 1: a dropdown labeled "Marital status" using MARITAL_STATUSES, on the right
        #          (copy the education line, but change left -> right and the label and list)
        marital_status = right.selectbox("Marital status", MARITAL_STATUSES, index=2)
        kidhome = right.number_input("Young kids at home", min_value=0, max_value=5, value=0)
        teenhome = right.number_input("Teens at home", min_value=0, max_value=5, value=0)
        submitted = st.form_submit_button("Predict spending")

    if submitted:
        # The keys must match the field names in SpendInput (api.py).
        result = api_post("/regression/predict", json={
            "Age": age,
            "Income": income,
            "Education": education,
            "Marital_Status": marital_status,
            "Kidhome": kidhome,
            "Teenhome": teenhome,
        })
        if result:   # None means the request failed (api_post already showed the error)
            # BLANK 3: the key in the API's response that holds the prediction
            #          (look at SpendPrediction in api.py)
            st.metric("Predicted 2-year spend", f"${result['predicted_spend']:,.0f}")

# Tab 2: model results 
with tab_model:
    # BLANK 4: the endpoint path for model results (starts with /regression/)
    info = api_get("/regression/metrics")
    if info:
        st.caption(f"Trained on {info['n_train']:,} customers, tested on {info['n_test']:,} it never saw.")
        table = pd.DataFrame(info["metrics"]).T.rename(columns={"mae": "Avg error ($)", "r2": "R²"})
        st.dataframe(table)

        st.subheader("What drives spending? (linear regression coefficients)")
        coefficients = pd.Series(info["coefficients"])
        # Income's coefficient is per $1, which is tiny, so show it per $1,000 instead.
        coefficients["Income"] = coefficients["Income"] * 1000
        coefficients = coefficients.rename({"Income": "Income (per $1k)"})
        st.bar_chart(coefficients.sort_values(), horizontal=True)

#  Tab 3: history from SQLite 
with tab_history:
    data = api_get("/regression/history", limit=50)
    if data:
        if data["predictions"]:
            st.dataframe(pd.DataFrame(data["predictions"]), hide_index=True)
        else:
            st.info("No predictions yet.")
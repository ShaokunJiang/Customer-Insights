# DS3500 Final Project: Customer Insights & Ad Recommendation

A grocery marketing application built on customer data. It has three features:

| Feature | Owner | What it does |
|---|---|---|
| Customer segmentation + ad recommendation | Tori | Groups customers into segments with k-means and recommends the best-fitting grocery ad |
| Customer statistics and visualization | Ryan | Shows who the customers are, what they buy, how they respond to campaigns, and complaints |
| Spend prediction | Aaron | Predicts how much a customer will spend over 2 years with linear regression |

## How the pieces connect

```
Streamlit pages (pages/)  --HTTP-->  FastAPI (main.py)  -->  SQLite + saved models
   app.py (home)                     one router per feature:
   1_Customer_Segmentation.py        data_pipeline/segmentation/api.py
   2_Visualization.py                data_pipeline/visualization/api.py
   3_Linear_Regression.py            data_pipeline/regression/api.py
```

The Streamlit pages send HTTP requests to the FastAPI server. The server runs the
feature code, reads and writes SQLite, loads trained models from files, and returns
JSON that Streamlit displays.

## Team features, code, tests, and pull requests

| Member | Feature | Code | Tests | Pull request |
|---|---|---|---|---|
| Tori | Customer segmentation + ad recommendation | `data_pipeline/segmentation/`, `pages/1_Customer_Segmentation.py` | `tests/segmentation/test_segmentation.py` | [TORI PR LINK] |
| Ryan | Customer statistics and visualization | `data_pipeline/visualization/api.py`, `pages/2_Visualization.py` | `tests/visualization/test_visualization.py` | [RYAN PR LINK] |
| Aaron | Spend prediction | `data_pipeline/regression/`, `pages/3_Linear_Regression.py` | `tests/regression/test_regression.py` | [AARON PR LINK] |

Each feature was developed on its own branch and merged into `main` through a pull
request that was reviewed by another team member.

## Setup and run

Requires Python 3.11 or newer.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. One-time data and model setup
python scripts/load_data.py                       # Tori: load customers and train segments
python -m data_pipeline.regression.spend_model    # Aaron: train the spend model

# 4. Start the API (terminal 1). Interactive docs: http://localhost:8000/docs
python -m uvicorn main:app --reload

# 5. Start the interface (terminal 2)
streamlit run app.py
```

Ryan's page needs customer data: open the **Visualization** page and upload
`fixtures/customer_segmentation.csv` in the sidebar under **Load data**. This
creates `customers.db` automatically.

## Data and model files

| File | Where it comes from |
|---|---|
| `fixtures/customer_segmentation.csv` | Customer data (included in the repo) |
| `fixtures/grocery_advertisements_dataset.csv` | Three ad profiles used for ad matching (included in the repo) |
| SQLite databases (`*.db`) | Generated, not committed. Created by `scripts/load_data.py` (segmentation) and by the upload on the Visualization page (`customers.db`) |
| Trained models (`*.joblib`) | Generated, not committed. Created by `scripts/load_data.py` and `python -m data_pipeline.regression.spend_model` |

If a page shows **API error (503): model not trained**, run the matching one-time
setup command above, then reload the page.

## Tests

```bash
python -m pytest
```

Run one feature's tests with, for example, `python -m pytest tests/visualization`
(or `tests/segmentation`, `tests/regression`).

## Repository layout

```
core/            shared code: logging, middleware, models, database helper
data_pipeline/   one folder per feature (segmentation/, visualization/, regression/)
fixtures/        source CSV data
pages/           Streamlit pages, one per feature
scripts/         one-time setup scripts
tests/           one folder of tests per feature
app.py           Streamlit home page
main.py          FastAPI app; registers each feature's router
requirements.txt Python dependencies
```

# Customer Segmentation (Tori)

Groups customers into segments with k-means clustering and recommends the grocery ad that best fits each one.

## How it works
1. Each customer is described by 15 features: age, income, children, total spend, deal purchases, web visits, share of spend per product category, and share of purchases per channel.
2. Outliers are removed, missing incomes are filled with the median, and features are scaled.
3. K-means splits customers into 3 segments (k = 3 had the best silhouette score).
4. Each segment is matched to the ad whose target customer it fits best:

| Segment | Ad |
|---|---|
| High income, no kids, high spend | AD001 Premium Wine & Gourmet |
| Families, many deal purchases | AD002 Family Value Pack |
| Younger, lower income, low spend | AD003 Fresh & Easy Budget |

## Files
- `schema.py`: customer table definition
- `storage.py`: saves and reads customers (new users get IDs from 100000)
- `models.py`: input validation
- `clustering.py`: features, training, ad matching, predictions
- `api.py`: FastAPI endpoints
- `pages/1_Customer_Segmentation.py`: Streamlit page

## Run it
```
python scripts/load_data.py      # load data + train (once)
uvicorn main:app --reload        # terminal 1
streamlit run app.py             # terminal 2
```

## API endpoints
`POST /recommend` scores a profile · `POST /customers` saves one and recommends an ad · `GET /segments` · `GET /segments/training` · `GET /ads` · `GET /customers`

# Customer Statistics and Visualization (Ryan)

Shows who the customers are (age and income groups), what they buy (average spend
per product category), how many campaigns each customer accepted, and complaints,
with a "Group by" filter (education or marital status).

## How it works
1. On the Visualization page, the user uploads a customer CSV. The API validates it
   (must be a CSV, not empty, with the spending and complaint columns) and stores it
   in SQLite (`customers.db`, table `customers`). Invalid files get a clear 400 error.
2. The page requests statistics from the API. The API computes them with pandas and
   returns JSON, which Streamlit draws as charts and metrics.
3. If the API is not running, the page shows a message instead of crashing.

## Caching
Responses are cached by endpoint name and request parameters, so `group_by=Education`
and no `group_by` are cached separately. Entries expire after 90 seconds and are all
cleared when new data is uploaded or `POST /visualization/refresh` is called.
Repeating the same request is served from the cache, which shows in the server log.

## Files
- `data_pipeline/visualization/api.py`: statistics functions, cache, and endpoints
- `pages/2_Visualization.py`: Streamlit page
- `tests/visualization/test_visualization.py`: tests for the statistics, endpoints, cache, and upload

## Run it
Start the API and Streamlit as above, open **Visualization**, and upload
`fixtures/customer_segmentation.csv` in the sidebar.

## API endpoints
| Endpoint | Purpose |
|---|---|
| `GET /visualization/overview` | Customer count, average income, average total spend |
| `GET /visualization/spending?group_by=` | Average spend per category, optionally by Education or Marital_Status |
| `GET /visualization/campaigns` | Acceptance rate per campaign and customers by number of campaigns accepted |
| `GET /visualization/complaints?group_by=` | Complaint count and rate, optionally by group |
| `GET /visualization/demographics` | Age groups, income groups, education and marital status counts |
| `POST /visualization/upload` | Load a customer CSV into SQLite (replaces the table) and clear the cache |
| `POST /visualization/refresh` | Clear cached responses |

## Limitations
- Ages are computed from birth year and the current year, but the data is from
  around 2014, so ages are about a decade too high.
- The data is a static snapshot. The charts describe the customers; they do not
  predict anything or show cause and effect.
- Customers with missing income are left out of the average income.
- Uploading replaces the whole table, so it only accepts this customer file format.

# Spend Prediction (Aaron)

Estimates how much a customer will spend over 2 years using linear regression.

## How it works
1. The user enters age, marital status, yearly income, education, young kids at home,
   and teens at home on the **Linear Regression** page.
2. The API loads the saved model (trained once, not on every request) and returns the
   predicted spend. Predictions are saved so they can be viewed in the History tab.
3. The page has three tabs: **Predict**, **How good is the model?** (evaluation
   metrics), and **History** (past predictions).

## Files
[AARON: list your files, for example `data_pipeline/regression/spend_model.py`,
`api.py`, `pages/3_Linear_Regression.py`, and `tests/regression/test_regression.py`]

## Run it
```
python -m data_pipeline.regression.spend_model    # train the model (once)
```
Then start the API and Streamlit as above and open **Linear Regression**.

## API endpoints
`POST /regression/predict` · `GET /regression/history` · `GET /regression/metrics`

## Limitations
[AARON: add the held-out evaluation results and the main limitations of the model]
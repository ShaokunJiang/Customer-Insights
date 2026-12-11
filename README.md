## Team Features

- **Ryan: Customer statistics and visualization.** Shows how customers
  spend (by product category), who they are (age and income groups),
  how many campaigns they accepted, and complaints, with a "Group by"
  filter for education and marital status.
  - Customer data is uploaded through the API (`POST /visualization/upload`)
    and stored in SQLite (`customers.db`, table `customers`).
  - Caching: responses are cached by endpoint name and request parameters,
    expire after 90 seconds, and are cleared when new data is uploaded or
    `POST /visualization/refresh` is called.
  - Code: `data_pipeline/visualization/api.py`, `pages/2_Visualization.py`
  - Tests: `tests/test_visualization.py`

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
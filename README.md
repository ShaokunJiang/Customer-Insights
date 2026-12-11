## Spend Prediction (Linear Regression) — Aaron

Predicts how much a customer will spend over 2 years from six demographic inputs:
age, income, education, marital status, young kids at home, and teens at home.
Tori's segmentation picks *which* ad to show; this feature estimates *how much* the customer is likely to spend.

### How it works
1. **Data:** reads the training customers from the SQLite database (`data/segmentation.db`, loaded by `scripts/load_data.py`).
2. **Cleaning:** computes `Age` (at signup) and `TotalSpend` (sum of the six `Mnt*` columns), then removes rows with missing income, ages outside 16–100, incomes over $200k, invalid education/marital values (e.g. "YOLO"), and duplicate customers. 2,240 rows → 2,005.
3. **Training:** 80/20 train/test split. Compares a baseline (always predicts the average), linear regression, and a random forest. Linear regression is saved and used by the app.
4. **Serving:** FastAPI endpoints validate input, predict, save each prediction to SQLite, and return JSON. The Streamlit page calls the API over HTTP.

### Files
| File | Purpose |
|---|---|
| `data_pipeline/regression/spend_model.py` | Cleaning, training, evaluation, saving, `predict_spend()` |
| `data_pipeline/regression/api.py` | FastAPI router: validation, SQLite history, cached metrics |
| `pages/3_Linear_Regression.py` | Streamlit page: prediction form, model results, history |
| `tests/regression/test_regression.py` | 8 tests for the model and the API |

### Setup and running
```bash
pip install -r requirements.txt
python scripts/load_data.py                    # load customers into SQLite (once)
python -m data_pipeline.regression.spend_model # train and save the model
uvicorn main:app --reload                      # terminal 1: start the API
streamlit run app.py                           # terminal 2: start the app
```
The trained model is saved to `data/spend_model.joblib`, which is gitignored, so each person runs the training command once. If the model hasn't been trained, the endpoints return **503** with instructions.

### API endpoints
| Method | Endpoint | Description |
|---|---|---|
| POST | `/regression/predict` | Customer info → predicted 2-year spend. Saved to the `spend_predictions` table. |
| GET | `/regression/history?limit=20` | Most recent predictions, newest first |
| GET | `/regression/metrics` | Model accuracy and coefficients (cached for 5 minutes) |

Example request for `/regression/predict`:
```json
{"Age": 45, "Income": 80000, "Education": "PhD", "Marital_Status": "Married", "Kidhome": 0, "Teenhome": 0}
```
Response: `{"id": 1, "predicted_spend": 1333.37}`

**Validation:** Age 16–100, Income 0–200,000, Kidhome/Teenhome 0–5, and Education/Marital_Status must be one of the dataset's valid values. Invalid input returns **422**.

### Results (401 test customers the model never saw)
| Model | Avg error (MAE) | R² |
|---|---|---|
| Baseline (predicts the average) | $511 | 0.00 |
| **Linear regression (used in app)** | **$245** | **0.68** |
| Random forest | $213 | 0.73 |

Linear regression cuts the error by more than half compared to guessing. The random forest is slightly more accurate, but linear regression was chosen because its coefficients are easy to interpret:
- Each extra **$1,000 of income** adds about **$19** in predicted spend
- Each **young kid at home** lowers it by about **$238**; each **teen** by about **$182**
- Age, education, and marital status have small effects in comparison

### Testing
```bash
python -m pytest tests/regression -v
```
Tests use small synthetic data and a temporary database, so they never touch the real model or data. They cover: cleaning removes bad rows, linear regression beats the baseline, predictions are non-negative, predictions are saved to history, bad education and negative income return 422, the metrics endpoint works, and a missing model returns 503.

### Limitations
- The data is from 2012–2014 and from a single store's customers, so predictions may not generalize to other stores or today's prices.
- The model only uses demographics, so it can't capture individual shopping habits; about 32% of the variation in spending is unexplained.
- Linear regression assumes each input has a straight-line effect; the random forest's better score suggests some effects aren't perfectly linear.
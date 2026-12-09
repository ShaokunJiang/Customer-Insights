# ds3500-final-project
- **Ryan:** Customer statistics and visualization (spending by category,
  campaign acceptance, complaints, demographics). Data is uploaded through
  the API into SQLite. Responses are cached by endpoint and parameters,
  expire after 90 seconds, and are cleared on upload or POST /stats/refresh.
  Code: `src/customer_stats.py`, `pages/2_Visualization.py`.
  Tests: `tests/test_customer_stats.py`.
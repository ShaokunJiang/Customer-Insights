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
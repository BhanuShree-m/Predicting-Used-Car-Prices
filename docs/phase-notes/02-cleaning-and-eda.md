# Phase 2 — Cleaning and exploratory analysis

- Cleaning is reproducible through `python -m src.data`.
- Original raw CSV is preserved under `data/raw/`.
- `Price` strings such as `5.75 Lakhs` are converted to INR.
- Invalid target, mileage and model-year rows are removed; exact duplicate rows are dropped.
- Inspect the generated cleaned data and add EDA plots only when generated from the actual dataset.
- **Checkpoint:** verify row counts and unusual values before interpreting charts.

# Phase 3 — Feature engineering and candidate models

- Inputs: company, model, fuel, transmission, owner, kilometres and model year.
- Derived feature: vehicle age using a fixed 2026 reference year.
- Numeric missing values use median imputation; categorical missing values use most-frequent imputation and one-hot encoding.
- Candidates: Random Forest, Extra Trees and Histogram-based Gradient Boosting.
- Target uses log1p during fit and inverse expm1 for price predictions.
- **Checkpoint:** all learned preprocessing must be fitted on training data only.

# Phase 4 — Evaluation and error analysis

- Split: 70% train, 15% validation and 15% held-out test, fixed random seed 42.
- Model selection: validation MAE only.
- Final model refit: training + validation data.
- Final metrics: MAE, RMSE, R² and MAPE on held-out test data.
- Outputs: `reports/tables/` and `reports/figures/`.
- **Checkpoint:** report only generated metrics; random split performance is not proof of future-market performance.

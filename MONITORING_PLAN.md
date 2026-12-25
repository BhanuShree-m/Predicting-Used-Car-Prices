# Monitoring and Retraining Plan

## On each release
- Run `python -m pytest`.
- Train from the documented source dataset and confirm the model artifact loads.
- Inspect final test metrics, residual plots and error-by-price-band table.
- Keep the previous model artifact available for rollback.

## Routine checks
- Check application errors and invalid inputs weekly after deployment.
- Check missingness, unseen categories, mileage/year ranges and prediction distributions monthly.
- When reliable comparable listing-price labels become available, evaluate MAE, RMSE, R² and errors by price band, brand and age.
- Do not treat the model's own predictions as ground truth.

## Retraining triggers
Investigate sustained increases in labelled-data error, major changes in feature distributions, frequent unseen categories, or repeated app failures. Set numeric thresholds only after establishing a baseline and adequate sample size.

## Retraining procedure
1. Version the source data and record source/licence information.
2. Validate schema, duplicates, target units and missingness.
3. Use a time-based split if reliable listing dates exist; otherwise document the limitations of a random split.
4. Fit preprocessing only on training data and select models on validation data.
5. Evaluate the chosen model on a held-out test set once.
6. Run automated tests and a Streamlit smoke test.
7. Record dependency versions and metrics; deploy only if results and tests are acceptable.
8. Retain the prior artifact for rollback.

## Privacy and data governance
Avoid collecting personal information. Confirm that any external listing feed is permitted for the intended use. Do not publish source data unless its licence permits redistribution.

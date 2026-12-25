# Used Car Price Prediction

**End-to-end machine learning project estimating used-car listing prices in Indian rupees.**

- **Live demo:** [Add Streamlit URL after deployment]
- **Repository:** [Add GitHub URL]
- **Model card:** [`MODEL_CARD.md`](MODEL_CARD.md)
- **Monitoring plan:** [`MONITORING_PLAN.md`](MONITORING_PLAN.md)
- **Phase notes:** [`docs/phase-notes/`](docs/phase-notes/)

![Streamlit demo GIF placeholder](docs/images/DEMO_GIF_PLACEHOLDER.md)

## Problem
Used-car asking prices vary with brand, model, age, mileage, fuel type, transmission and ownership. This project builds a reproducible regression pipeline and small Streamlit interface to estimate a listing price. It is a preliminary comparison aid, not a professional appraisal or a guarantee of transaction value.

## Dataset
The supplied `data/raw/usedCars.csv` has **1,064 rows and 19 source columns**. The data dictionary supplied with the project is in `docs/data_dictionary.docx`. The source `Price` values are strings such as `5.75 Lakhs`; the cleaning script parses them to INR in `Price_INR`.

**Important:** verify the original source URL, licence and redistribution terms before publishing the repository publicly. The dataset is included here because it was supplied for this project; do not redistribute it if its terms prohibit that.

## Approach
1. Validate schema, parse listing prices, clean text fields, reject invalid target/mileage/year records and remove exact duplicate rows.
2. Explore prices and inspect data quality.
3. Engineer vehicle age from model year and a documented reference year.
4. Compare Random Forest, Extra Trees and Histogram-based Gradient Boosting using a reproducible 70/15/15 train/validation/test split.
5. Choose by validation MAE, refit on train+validation, and report held-out test MAE, RMSE, R² and MAPE.
6. Review actual-vs-predicted and residual plots plus error by price band.
7. Serve the saved pipeline with Streamlit.

All preprocessing is fitted within the model pipeline. Model selection is performed on validation data; the test set is reserved for final evaluation. This starter package does not claim a calibrated prediction interval or verified SHAP results.

## Results
The reproducible results are written after training to `reports/tables/final_test_metrics.json` and `final_test_metrics.csv`.

| Metric | Final held-out test result |
|---|---:|
| MAE | ₹144,969.14 |
| RMSE | ₹233,147.39 |
| R² | 0.7399 |
| MAPE | 18.88% |
| Selected model | Extra Trees Regressor |

The current reproducible run selected Extra Trees on validation MAE and scored it once on the held-out test set (160 rows, random seed 42). See `reports/tables/validation_model_comparison.csv`, `reports/tables/error_by_price_band.csv` and the charts in `reports/figures/`. Do not compare these results with results from another project or a different split.

## Key insights
Use the generated tables and plots to add only verified findings. Suggested items to document after running the project:
- Best validation candidate and its validation MAE.
- Held-out test MAE/RMSE/R²/MAPE.
- Price band with the largest MAE, with its sample size.
- Error patterns that warrant caution (rare models, high-value vehicles or missing attributes).

## Screenshots
Add genuine screenshots after running the app:
- `docs/images/app-form.png`
- `docs/images/app-result.png`
- `docs/images/actual_vs_predicted.png` (generated automatically in reports)
- `docs/images/residual_distribution.png` (generated automatically in reports)

## How to run on Windows PowerShell
Use Python 3.11–3.13 and a fresh virtual environment. The dependencies in `requirements.txt` are pinned to the package versions used for this build; if you change Python or packages, rerun training and tests.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m src.data
python -m src.train
python -m pytest
python -m streamlit run app/app.py
```

If Python 3.11 is not installed, use `py -3.12` or `py -3.13` for the virtual environment. Run commands from the repository root. If PowerShell blocks activation, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again.

## Project structure
```text
used-car-price-prediction/
├── app/app.py
├── src/                 # data cleaning, features, training, evaluation, prediction
├── tests/               # unit and pipeline tests
├── notebooks/           # guided EDA notebook
├── data/raw/             # supplied source CSV
├── data/processed/       # generated cleaned data
├── models/               # trained model and metadata
├── reports/figures/      # generated charts
├── reports/tables/       # metrics, predictions and diagnostics
├── docs/phase-notes/     # project stage notes
├── MODEL_CARD.md
├── MONITORING_PLAN.md
├── requirements.txt
└── .gitignore
```

## Tech stack
Python, pandas, NumPy, scikit-learn, Matplotlib, joblib, Streamlit and pytest.

## Limitations
- Listing price may differ from final sale price.
- Exact variant, condition, accident/service history and local demand may be missing.
- Rare models and brands may have limited training examples.
- Random splitting does not prove future-market performance; use time-based validation if trustworthy listing dates are available.
- The feature pipeline uses reference year 2026, which should be reviewed and updated when retraining.
- The app's asking-price comparison is a simple 10% heuristic, not a formal deal assessment.

## Future work
MLflow experiment tracking; time-based validation; regional error analysis and potentially regional calibration/models; price-drop alerts based on permitted listing-history data; GitHub Actions CI; drift and performance monitoring.

## Author
Bhanu Shree M. · [LinkedIn](YOUR_LINKEDIN_URL) · [GitHub](YOUR_GITHUB_PROFILE_URL)

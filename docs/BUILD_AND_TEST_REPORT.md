# Build and Test Report

## Verified in this package build

- Source dataset loaded: 1,064 rows × 19 source columns.
- Cleaned dataset generated: 1,064 rows × 20 columns (including `Price_INR`).
- Training completed from a fresh extraction using the available Python environment.
- Validation selection chose Extra Trees Regressor by MAE.
- Held-out test metrics: MAE ₹144,969.14; RMSE ₹233,147.39; R² 0.7399; MAPE 18.88%.
- Automated tests: 9 passed from a fresh extraction.
- ZIP archive was extracted and its training/test commands were run successfully.
- Python compilation checks cover the source and app files.

## Environment limitation

A clean virtual environment was created, but installing `requirements.txt` could not complete because this build environment had no DNS/network access to the package index. Streamlit is not installed in the available base environment, so the Streamlit server could not be launched here. The application launch command is included below for execution on a computer with package-index access. Do not interpret this as a successful Streamlit launch test.

## Exact local verification commands (Windows PowerShell)

Run these commands from the extracted project folder:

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

If Python 3.11 is unavailable, use `py -3.12` or `py -3.13` consistently for environment creation. Training writes the cleaned data, selected model, test metrics, error tables and charts. `python -m pytest` should pass before starting the app.

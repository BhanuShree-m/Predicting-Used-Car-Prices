# Phase 5 — App, tests and release

- Streamlit app accepts brand, model, model year, mileage, fuel, transmission and ownership.
- Displays one price estimate and optional asking-price comparison.
- Asking-price heuristic is ±10% around the estimate; it is not a calibrated interval or guaranteed value label.
- Run `python -m pytest` before release.
- Keep `.venv`, caches and secrets out of version control. Include model artifacts required by the app.
- Verify dataset licensing and test the app from a fresh environment before publishing.

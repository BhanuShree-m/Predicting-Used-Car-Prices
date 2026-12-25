"""Train, compare and save the final used-car price model."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from src.data import load_clean_data, DEFAULT_INPUT
from src.features import FeatureEngineer, make_preprocessor, MODEL_FEATURES

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "used_car_price_model.joblib"
RANDOM_STATE = 42


def build_model(estimator=None):
    if estimator is None:
        estimator = HistGradientBoostingRegressor(max_iter=180, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0, random_state=RANDOM_STATE)
    pipeline = Pipeline([
        ("features", FeatureEngineer(reference_year=2026)),
        ("preprocessor", make_preprocessor()),
        ("model", estimator),
    ])
    return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1, check_inverse=False)


def metrics(y_true, y_pred):
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), 0)
    y_true = np.asarray(y_true, dtype=float)
    return {
        "MAE_INR": float(mean_absolute_error(y_true, y_pred)),
        "RMSE_INR": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_percent": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
    }


def main(data_path: str | Path = DEFAULT_INPUT):
    ROOT.joinpath("models").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "figures").mkdir(parents=True, exist_ok=True)
    df = load_clean_data(data_path)
    df.to_csv(ROOT / "data" / "processed" / "usedCars_cleaned.csv", index=False)
    X = df[MODEL_FEATURES].copy()
    y = df["Price_INR"].astype(float)
    # 70% train, 15% validation, 15% test. Validation chooses a candidate;
    # test is used once for the selected model's final report.
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=RANDOM_STATE)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE)
    candidates = {
        "RandomForest": RandomForestRegressor(n_estimators=160, min_samples_leaf=2, max_features=0.9, n_jobs=-1, random_state=RANDOM_STATE),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=180, min_samples_leaf=2, max_features=0.9, n_jobs=-1, random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=180, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0, random_state=RANDOM_STATE),
    }
    fitted = {}
    validation_rows = []
    for name, estimator in candidates.items():
        model = build_model(estimator)
        model.fit(X_train, y_train)
        pred = np.maximum(model.predict(X_val), 0)
        row = {"Model": name, **metrics(y_val, pred)}
        validation_rows.append(row)
        fitted[name] = model
        print(f"Validation {name}: MAE ₹{row['MAE_INR']:,.0f}; R² {row['R2']:.3f}")
    validation = pd.DataFrame(validation_rows).sort_values("MAE_INR")
    validation.to_csv(ROOT / "reports" / "tables" / "validation_model_comparison.csv", index=False)
    selected_name = str(validation.iloc[0]["Model"])
    selected_estimator = candidates[selected_name]
    # Refit selected model on train + validation, then score test exactly once.
    X_dev = pd.concat([X_train, X_val], axis=0)
    y_dev = pd.concat([y_train, y_val], axis=0)
    final_model = build_model(selected_estimator)
    final_model.fit(X_dev, y_dev)
    test_pred = np.maximum(final_model.predict(X_test), 0)
    test_metrics = metrics(y_test, test_pred)
    test_metrics.update({"Selected_model": selected_name, "Test_rows": int(len(y_test)), "Random_state": RANDOM_STATE, "Split": "70/15/15; selected on validation; refit on train+validation"})
    with open(ROOT / "reports" / "tables" / "final_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    pd.DataFrame([test_metrics]).to_csv(ROOT / "reports" / "tables" / "final_test_metrics.csv", index=False)
    errors = pd.DataFrame({"actual_INR": y_test.to_numpy(), "predicted_INR": test_pred})
    errors["residual_INR"] = errors["actual_INR"] - errors["predicted_INR"]
    errors.to_csv(ROOT / "reports" / "tables" / "test_predictions.csv", index=False)
    # Residual and actual-vs-predicted charts from the final held-out test set.
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(errors["actual_INR"], errors["predicted_INR"], alpha=0.7)
    max_v = float(max(errors["actual_INR"].max(), errors["predicted_INR"].max()))
    ax.plot([0, max_v], [0, max_v], linestyle="--")
    ax.set(xlabel="Actual price (INR)", ylabel="Predicted price (INR)", title="Actual vs predicted — held-out test set")
    fig.tight_layout(); fig.savefig(ROOT / "reports" / "figures" / "actual_vs_predicted.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(errors["residual_INR"], bins=24, edgecolor="white")
    ax.axvline(0, linestyle="--")
    ax.set(xlabel="Residual (actual − predicted, INR)", ylabel="Number of cars", title="Test residual distribution")
    fig.tight_layout(); fig.savefig(ROOT / "reports" / "figures" / "residual_distribution.png", dpi=150); plt.close(fig)
    # Error bands for the price ranges. The report is diagnostic, not model selection.
    eval_df = df.loc[X_test.index, ["Company", "ModelYear"]].copy()
    eval_df["actual_INR"] = y_test
    eval_df["predicted_INR"] = test_pred
    eval_df["absolute_error_INR"] = np.abs(eval_df["actual_INR"] - eval_df["predicted_INR"])
    eval_df["price_band"] = pd.cut(eval_df["actual_INR"], bins=[0, 300000, 600000, 1000000, np.inf], labels=["≤₹3L", "₹3L–₹6L", "₹6L–₹10L", ">₹10L"])
    band = eval_df.groupby("price_band", observed=False).agg(rows=("actual_INR", "size"), MAE_INR=("absolute_error_INR", "mean")).reset_index()
    band.to_csv(ROOT / "reports" / "tables" / "error_by_price_band.csv", index=False)
    joblib.dump(final_model, MODEL_PATH)
    metadata = {"selected_model": selected_name, "features": MODEL_FEATURES, "target": "Price_INR", "reference_year": 2026, "nominal_interval_coverage": None, "metrics": test_metrics}
    joblib.dump(metadata, ROOT / "models" / "model_metadata.joblib")
    print("\nFINAL HELD-OUT TEST METRICS")
    for key in ["MAE_INR", "RMSE_INR", "R2", "MAPE_percent"]:
        value = test_metrics[key]
        print(f"{key}: {value:,.4f}")
    print(f"Selected model: {selected_name}")
    print(f"Saved model: {MODEL_PATH}")
    print("Note: no prediction interval is claimed by this training script.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default=str(DEFAULT_INPUT))
    args = parser.parse_args()
    main(args.data_path)

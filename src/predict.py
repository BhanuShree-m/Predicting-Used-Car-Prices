"""Load the trained model and predict a listing price."""
from pathlib import Path
import joblib
import pandas as pd
from src.features import MODEL_FEATURES
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "used_car_price_model.joblib"

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run `python -m src.train` first.")
    return joblib.load(MODEL_PATH)

def predict_price(inputs: dict, model=None) -> float:
    model = model or load_model()
    row = pd.DataFrame([{k: inputs.get(k) for k in MODEL_FEATURES}])
    price = float(model.predict(row)[0])
    if not pd.notna(price):
        raise ValueError("The model returned a non-finite prediction.")
    return max(price, 0.0)

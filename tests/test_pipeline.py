import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from src.train import build_model
from src.features import MODEL_FEATURES

def test_small_pipeline_fit_and_predict():
    rows = []
    for i in range(36):
        rows.append({"Company":"BRAND A" if i%2 else "BRAND B", "Model":"MODEL X" if i%3 else "MODEL Y", "FuelType":"PETROL", "TransmissionType":"Manual" if i%2 else None, "Owner":"1st Owner", "Kilometer":10000+i*1200, "ModelYear":2015+i%9})
    X = pd.DataFrame(rows, columns=MODEL_FEATURES)
    y = np.array([300000 + i*25000 for i in range(len(rows))], dtype=float)
    model = build_model(HistGradientBoostingRegressor(max_iter=5, random_state=42))
    model.fit(X, y)
    predictions = model.predict(X.iloc[:3])
    assert len(predictions) == 3
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()

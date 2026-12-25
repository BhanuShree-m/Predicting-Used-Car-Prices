import numpy as np
import pandas as pd
from src.predict import predict_price
from src.features import MODEL_FEATURES

class DummyModel:
    def predict(self, X):
        assert list(X.columns) == MODEL_FEATURES
        return np.array([650000.0])

def test_predict_price_uses_expected_schema():
    payload = {"Company":"MARUTI SUZUKI", "Model":"CELERIO", "FuelType":"PETROL", "TransmissionType":"Manual", "Owner":"1st Owner", "Kilometer":30000, "ModelYear":2020}
    assert predict_price(payload, model=DummyModel()) == 650000.0

def test_prediction_is_non_negative():
    class NegativeModel:
        def predict(self, X): return np.array([-100.0])
    payload = {key: "test" for key in MODEL_FEATURES}
    assert predict_price(payload, model=NegativeModel()) == 0.0

"""Feature engineering and model preprocessing."""
from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC_FEATURES = ["Kilometer", "car_age"]
CATEGORICAL_FEATURES = ["Company", "Model", "FuelType", "TransmissionType", "Owner"]
MODEL_FEATURES = CATEGORICAL_FEATURES + ["Kilometer", "ModelYear"]


def parse_owner_count(value):
    if pd.isna(value):
        return float("nan")
    text = str(value).lower()
    for n, word in [(1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th")]:
        if word in text:
            return n
    if "first" in text:
        return 1
    if "second" in text:
        return 2
    if "third" in text:
        return 3
    return float("nan")


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Accept raw DataFrame fields and derive stable model features."""
    def __init__(self, reference_year: int = 2026):
        self.reference_year = reference_year

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=MODEL_FEATURES)
        result = pd.DataFrame(index=frame.index)
        for col in CATEGORICAL_FEATURES:
            result[col] = frame[col].astype(object).where(frame[col].notna(), np.nan) if col in frame else np.nan
        result["Kilometer"] = pd.to_numeric(frame.get("Kilometer"), errors="coerce")
        year = pd.to_numeric(frame.get("ModelYear"), errors="coerce")
        result["car_age"] = (self.reference_year - year).clip(lower=0)
        return result[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=3, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])

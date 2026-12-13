from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn"

NUMERIC_FEATURES = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "avg_monthly_spend", "services_count",
]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "tenure_group",
]
RAW_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Clean raw Telco fields and create churn-relevant features."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        for column in ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

        tenure = frame["tenure"].fillna(0)
        total = frame["TotalCharges"]
        frame["avg_monthly_spend"] = total / tenure.replace(0, np.nan)
        frame["avg_monthly_spend"] = frame["avg_monthly_spend"].fillna(
            frame["MonthlyCharges"]
        )

        service_columns = [
            "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        ]
        frame["services_count"] = sum(
            frame[col].astype(str).isin(["Yes", "Yes"]).astype(int)
            for col in service_columns
        )

        frame["tenure_group"] = pd.cut(
            tenure,
            bins=[-1, 12, 24, 48, 60, np.inf],
            labels=["0-12", "13-24", "25-48", "49-60", "61+"],
        ).astype("object")
        return frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def build_pipeline(classifier) -> Pipeline:
    return Pipeline([
        ("features", ChurnFeatureEngineer()),
        ("preprocess", build_preprocessor()),
        ("classifier", classifier),
    ])

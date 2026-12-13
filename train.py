from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
    precision_recall_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.churn_pipeline import TARGET, RAW_COLUMNS, build_pipeline


def load_dataset(path: str) -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(path)
    data.columns = data.columns.str.strip()
    if TARGET not in data:
        raise ValueError(f"Dataset must contain a '{TARGET}' target column.")
    data = data.drop(columns=["customerID"], errors="ignore")
    y = data.pop(TARGET).astype(str).str.strip().map({"Yes": 1, "No": 0})
    valid = y.notna()
    X, y = data.loc[valid].copy(), y.loc[valid].astype(int)
    missing = [column for column in RAW_COLUMNS if column not in X.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return X[RAW_COLUMNS], y


def best_f2_threshold(y_true, probabilities) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    p, r = precision[:-1], recall[:-1]
    f2 = (5 * p * r) / (4 * p + r + 1e-12)
    return float(thresholds[int(np.nanargmax(f2))])


def main():
    parser = argparse.ArgumentParser(description="Train a customer churn model.")
    parser.add_argument("--data", default="data/Telco-Customer-Churn.csv")
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()

    X, y = load_dataset(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"classifier__C": [0.1, 1.0, 10.0]},
        ),
        "random_forest": (
            RandomForestClassifier(
                random_state=42, class_weight="balanced", n_jobs=-1
            ),
            {
                "classifier__n_estimators": [200, 400],
                "classifier__max_depth": [None, 10, 20],
                "classifier__min_samples_leaf": [1, 3],
            },
        ),
        "extra_trees": (
            ExtraTreesClassifier(
                random_state=42, class_weight="balanced", n_jobs=-1
            ),
            {
                "classifier__n_estimators": [200, 400],
                "classifier__max_depth": [None, 20],
                "classifier__min_samples_leaf": [1, 3],
            },
        ),
    }

    results = {}
    best_name, best_search, best_auc = None, None, -np.inf
    for name, (model, grid) in candidates.items():
        search = GridSearchCV(
            build_pipeline(model), grid, scoring="roc_auc",
            cv=cv, n_jobs=-1, refit=True, verbose=1,
        )
        search.fit(X_train, y_train)
        results[name] = {
            "cv_auc": float(search.best_score_),
            "best_params": search.best_params_,
        }
        print(f"{name}: CV ROC-AUC={search.best_score_:.4f}")
        if search.best_score_ > best_auc:
            best_name, best_search, best_auc = name, search, search.best_score_

    best_model = best_search.best_estimator_
    # Choose an operating threshold using out-of-fold predictions on training data,
    # rather than tuning the threshold on the final test set.
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_predict
    oof_probabilities = cross_val_predict(
        clone(best_model), X_train, y_train, cv=cv,
        method="predict_proba", n_jobs=-1,
    )[:, 1]
    threshold = best_f2_threshold(y_train, oof_probabilities)

    probabilities = best_model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "selected_model": best_name,
        "threshold": threshold,
        "test_roc_auc": float(roc_auc_score(y_test, probabilities)),
        "test_precision": float(precision_score(y_test, predictions, zero_division=0)),
        "test_recall": float(recall_score(y_test, predictions, zero_division=0)),
        "test_f1": float(f1_score(y_test, predictions, zero_division=0)),
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "model_comparison": results,
    }
    print("\nSelected:", best_name)
    print(json.dumps(metrics, indent=2))

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, output / "churn_model.joblib")
    with (output / "metadata.json").open("w") as file:
        json.dump(metrics, file, indent=2)
    print(f"\nSaved model and metadata to: {output.resolve()}")


if __name__ == "__main__":
    main()

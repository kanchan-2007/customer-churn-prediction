from pathlib import Path
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "churn_model.joblib"
METADATA_PATH = ROOT / "artifacts" / "metadata.json"

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts churn probability for a subscription customer.",
    version="1.0.0",
)

model = None
metadata = {"threshold": 0.5}


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: str | float


@app.on_event("startup")
def load_model():
    global model, metadata
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text())


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(customer: CustomerFeatures):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Run `python train.py` first.",
        )
    row = pd.DataFrame([customer.model_dump()])
    probability = float(model.predict_proba(row)[0, 1])
    threshold = float(metadata.get("threshold", 0.5))
    prediction = int(probability >= threshold)
    return {
        "churn_probability": round(probability, 6),
        "churn_prediction": prediction,
        "prediction_label": "Churn" if prediction else "No churn",
        "decision_threshold": round(threshold, 6),
    }

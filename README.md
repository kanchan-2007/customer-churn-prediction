# Customer Churn Prediction Pipeline

An end-to-end supervised learning project for telecom/subscription churn:
cleaning, feature engineering, preprocessing, cross-validated model tuning,
business-oriented threshold selection, evaluation, and a FastAPI REST service.

## 1. Project structure

```text
customer-churn-pipeline/
├── app/
│   └── main.py
├── src/
│   └── churn_pipeline.py
├── data/
│   └── Telco-Customer-Churn.csv   # add dataset here
├── artifacts/                     # created by training
├── train.py
├── requirements.txt
└── Dockerfile
```

## 2. Dataset

Use the IBM Telco Customer Churn CSV (`Telco-Customer-Churn.csv`). Place it at
`data/Telco-Customer-Churn.csv`. The CSV should include the standard Telco
columns and a `Churn` target with `Yes` / `No` values. The `customerID` field
is discarded because it is an identifier, not a predictive feature.

## 3. Setup and train

Python 3.10+ is recommended.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv\\Scripts\\Activate.ps1

pip install -r requirements.txt
python train.py --data data/Telco-Customer-Churn.csv
```

Training performs a stratified 80/20 train-test split and 5-fold
`GridSearchCV` for logistic regression, random forest, and histogram gradient
boosting. ROC-AUC selects the model. The final classification threshold is
chosen using out-of-fold training predictions to maximize F2, giving recall
more weight when missed churners are costly. The untouched test split is
reported using ROC-AUC, precision, recall, F1, accuracy, and a confusion
matrix.

The trained pipeline and metrics are saved to `artifacts/`.

## 4. Run the REST API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- Health check: `GET http://localhost:8000/health`
- Prediction: `POST http://localhost:8000/predict`
- Interactive API docs: `http://localhost:8000/docs`

Example request body (use realistic values from your dataset):

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "DSL",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 65.5,
  "TotalCharges": "786.0"
}
```

Example response:

```json
{
  "churn_probability": 0.7132,
  "churn_prediction": 1,
  "prediction_label": "Churn",
  "decision_threshold": 0.42
}
```

The numbers above are illustrative; actual output depends on the trained model.

## 5. Docker

Build after training has created `artifacts/`:

```bash
docker build -t churn-api .
docker run --rm -p 8000:8000 churn-api
```

## 6. Engineered features

1. `tenure_group`: tenure bands to capture lifecycle differences.
2. `avg_monthly_spend`: `TotalCharges / tenure` (falls back to `MonthlyCharges`
   for zero tenure or missing totals).
3. `services_count`: count of subscribed services across phone, line, security,
   backup, protection, support, and streaming fields.

Numeric fields are median-imputed and standardized. Categorical fields are
mode-imputed and one-hot encoded with unknown categories safely ignored.

## 7. Business interpretation

Use the probability as a prioritization signal, not an automatic decision.
A retention team can rank customers by probability and test targeted offers.
The F2 threshold emphasizes recall, but the actual operating threshold should
be recalibrated against intervention cost, offer cost, customer lifetime value,
and campaign capacity. Monitor precision, recall, ROC-AUC, calibration, and
drift after deployment. Do not treat a prediction as a guarantee that a
customer will churn.

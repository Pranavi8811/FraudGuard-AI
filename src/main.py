
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json

app = FastAPI(
    title="FraudGuard AI",
    description="Credit Card Fraud Detection API",
    version="1.0"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

model = joblib.load(MODEL_DIR / "best_fraud_model.joblib")
scaler = joblib.load(MODEL_DIR / "scaler.joblib")

with open(MODEL_DIR / "model_metadata.json", "r") as file:
    metadata = json.load(file)

FEATURES = metadata["features"]
REQUIRES_SCALING = metadata["requires_scaling"]
THRESHOLD = metadata["threshold"]


class TransactionRequest(BaseModel):
    transaction: dict


@app.get("/")
def home():
    return {
        "message": "Welcome to FraudGuard AI API",
        "status": "Running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict_fraud(request: TransactionRequest):

    transaction = request.transaction

    missing = [f for f in FEATURES if f not in transaction]
    extra = [f for f in transaction if f not in FEATURES]

    if missing or extra:
        raise HTTPException(
            status_code=400,
            detail={
                "missing_features": missing,
                "unexpected_features": extra
            }
        )

    try:
        input_df = pd.DataFrame(
            [[float(transaction[f]) for f in FEATURES]],
            columns=FEATURES
        )

        if not np.isfinite(input_df.to_numpy()).all():
            raise ValueError("Values must be finite numbers.")

        model_input = (
            scaler.transform(input_df)
            if REQUIRES_SCALING
            else input_df
        )

        probability = float(
            model.predict_proba(model_input)[0, 1]
        )

        prediction = int(probability >= THRESHOLD)

        return {
            "prediction": prediction,
            "result": "Fraud" if prediction == 1 else "Normal",
            "fraud_probability": round(probability, 4),
            "threshold": THRESHOLD
        }

    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error))

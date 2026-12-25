"""FastAPI backend for FraudGuard AI.

Serves the upgraded realistic-feature fraud detection pipeline, persists analyzed
transactions in SQLite, exposes model evaluation metadata and dataset analytics,
and preserves `/predict/baseline` for the untouched baseline PCA XGBoost model.
"""

from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import CATEGORY_INFO, build_inference_frame, extract_risk_signals
from src.schemas import (
    BaselineTransactionRequest,
    PredictionResponse,
    RealisticTransactionInput,
    ReviewUpdateRequest,
)
from src.storage import (
    clear_history,
    get_history_summary,
    init_db,
    list_transactions,
    save_transaction,
    update_review_status,
)

MODEL_DIR = BASE_DIR / "models"
REALISTIC_MODEL_DIR = MODEL_DIR / "realistic"

# Load upgraded realistic pipeline and metadata
realistic_pipeline = joblib.load(REALISTIC_MODEL_DIR / "realistic_fraud_pipeline.joblib")
with open(REALISTIC_MODEL_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
    realistic_metadata: dict[str, Any] = json.load(f)
with open(REALISTIC_MODEL_DIR / "dataset_analytics.json", "r", encoding="utf-8") as f:
    dataset_analytics: dict[str, Any] = json.load(f)

THRESHOLD = float(realistic_metadata["threshold"])
RISK_TIERS = realistic_metadata.get("risk_tiers", {"low_max": 0.38, "medium_max": THRESHOLD})

# Load untouched baseline PCA model artifacts safely (for /predict/baseline & comparison)
baseline_model = joblib.load(MODEL_DIR / "best_fraud_model.joblib")
baseline_scaler = joblib.load(MODEL_DIR / "scaler.joblib")
with open(MODEL_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
    baseline_metadata: dict[str, Any] = json.load(f)

init_db()

app = FastAPI(
    title="FraudGuard AI API",
    description="AI-powered credit card transaction risk scoring and fraud analytics backend.",
    version="2.0.0",
)


def classify_risk_level(probability: float) -> str:
    """Map predicted probability into Low, Medium, or High risk tiers."""
    low_max = float(RISK_TIERS.get("low_max", 0.38))
    if probability >= THRESHOLD:
        return "High Risk"
    if probability >= low_max:
        return "Medium Risk"
    return "Low Risk"


@app.get("/")
def home() -> dict[str, Any]:
    return {
        "application": "FraudGuard AI",
        "version": "2.0.0",
        "status": "Running",
        "active_model": realistic_metadata["model_name"],
        "threshold": THRESHOLD,
        "endpoints": [
            "/health",
            "/predict",
            "/explain",
            "/history",
            "/analytics",
            "/model-info",
            "/predict/baseline",
        ],
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "active_model": realistic_metadata["model_name"],
        "baseline_model_available": baseline_model is not None,
        "threshold": THRESHOLD,
    }


@app.get("/model-info")
def get_model_info() -> dict[str, Any]:
    return {
        "realistic_model": realistic_metadata,
        "baseline_model": {
            "model_name": baseline_metadata.get("model_name", "XGBoost"),
            "dataset": "Kaggle Credit Card Fraud (PCA V1-V28, Time, Amount)",
            "num_features": len(baseline_metadata.get("features", [])),
            "threshold": baseline_metadata.get("threshold", 0.5),
            "status": "Preserved untouched as baseline",
        },
        "category_catalog": CATEGORY_INFO,
    }


@app.get("/analytics")
def get_analytics() -> dict[str, Any]:
    return {
        "dataset_analytics": dataset_analytics,
        "live_history_summary": get_history_summary(),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_realistic(request: RealisticTransactionInput) -> PredictionResponse:
    """Score a realistic transaction payload and persist the analysis record."""
    payload = request.model_dump()
    payload["transaction_datetime"] = request.transaction_datetime.isoformat()

    try:
        input_df = build_inference_frame(payload)
        probability = float(realistic_pipeline.predict_proba(input_df)[0, 1])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    prediction = int(probability >= THRESHOLD)
    result_label = "Suspicious" if prediction == 1 else "Legitimate"
    risk_level = classify_risk_level(probability)
    review_status = "Pending Review" if prediction == 1 else "Auto-Cleared (Model)"
    risk_signals = extract_risk_signals(payload, probability)

    cat_meta = CATEGORY_INFO.get(
        request.category, {"label": request.category, "channel": "In-Store"}
    )
    transaction_id = f"TXN-{uuid.uuid4().hex[:10].upper()}"
    created_at = datetime.now(timezone.utc).isoformat()

    summary = {
        "transaction_id": transaction_id,
        "amount": round(float(request.amount), 2),
        "category": request.category,
        "category_label": cat_meta["label"],
        "payment_channel": cat_meta["channel"],
        "merchant_label": request.merchant_label or cat_meta["label"],
        "transaction_datetime": payload["transaction_datetime"],
        "state": request.state,
        "city_pop": request.city_pop,
        "distance_km": round(float(request.distance_km), 2),
        "age": request.age,
        "gender": request.gender,
    }

    db_record = {
        "id": transaction_id,
        "created_at": created_at,
        "transaction_datetime": payload["transaction_datetime"],
        "amount": summary["amount"],
        "category": request.category,
        "category_label": cat_meta["label"],
        "payment_channel": cat_meta["channel"],
        "merchant_label": summary["merchant_label"],
        "state": request.state,
        "city_pop": request.city_pop,
        "distance_km": summary["distance_km"],
        "age": request.age,
        "gender": request.gender,
        "prediction": prediction,
        "result": result_label,
        "risk_level": risk_level,
        "fraud_probability": round(probability, 4),
        "threshold": THRESHOLD,
        "risk_signals": risk_signals,
        "review_status": review_status,
        "reviewer_notes": "",
        "reviewed_at": None,
    }
    save_transaction(db_record)

    return PredictionResponse(
        transaction_id=transaction_id,
        prediction=prediction,
        result=result_label,
        risk_level=risk_level,
        fraud_probability=round(probability, 4),
        threshold=THRESHOLD,
        review_status=review_status,
        disclaimer=(
            "Automated ML risk assessment only — a 'Suspicious' prediction requires human "
            "verification and is not a confirmed fraud determination."
        ),
        risk_signals=risk_signals,
        transaction_summary=summary,
    )


@app.get("/history")
def get_history(limit: int = Query(default=200, ge=1, le=1000)) -> dict[str, Any]:
    return {
        "summary": get_history_summary(),
        "transactions": list_transactions(limit=limit),
    }


@app.post("/history/{transaction_id}/review")
@app.patch("/history/{transaction_id}/review")
def review_transaction(transaction_id: str, body: ReviewUpdateRequest) -> dict[str, Any]:
    updated = update_review_status(
        transaction_id=transaction_id,
        review_status=body.review_status,
        reviewer_notes=body.reviewer_notes,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Transaction '{transaction_id}' not found.")
    return {"status": "updated", "transaction": updated}


@app.delete("/history")
def delete_history() -> dict[str, Any]:
    removed = clear_history()
    return {"status": "cleared", "deleted_records": removed}


@app.post("/predict/baseline")
def predict_baseline(request: BaselineTransactionRequest) -> dict[str, Any]:
    """Preserve inference support for the untouched PCA baseline XGBoost model."""
    features = baseline_metadata["features"]
    requires_scaling = bool(baseline_metadata["requires_scaling"])
    base_threshold = float(baseline_metadata["threshold"])
    transaction = request.transaction

    missing = [f for f in features if f not in transaction]
    extra = [f for f in transaction if f not in features]
    if missing or extra:
        raise HTTPException(
            status_code=400,
            detail={"missing_features": missing, "unexpected_features": extra},
        )

    try:
        input_df = pd.DataFrame(
            [[float(transaction[f]) for f in features]],
            columns=features,
        )
        if not np.isfinite(input_df.to_numpy()).all():
            raise ValueError("Values must be finite numbers.")

        model_input = baseline_scaler.transform(input_df) if requires_scaling else input_df
        probability = float(baseline_model.predict_proba(model_input)[0, 1])
        prediction = int(probability >= base_threshold)

        return {
            "model": "Baseline XGBoost (PCA)",
            "prediction": prediction,
            "result": "Suspicious" if prediction == 1 else "Legitimate",
            "fraud_probability": round(probability, 4),
            "threshold": base_threshold,
        }
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/explain")
def explain_realistic_transaction(
    request: RealisticTransactionInput
) -> dict[str, Any]:
    payload = request.model_dump()
    payload["transaction_datetime"] = request.transaction_datetime.isoformat()

    try:
        from src.shap_explainer import explain_transaction

        explanation = explain_transaction(payload)

        explanation_records = explanation.to_dict(orient="records")

        return {
            "model": realistic_metadata["model_name"],
            "explanation": explanation_records,
            "note": (
                "SHAP values show how features influence the model's "
                "fraud prediction. They are not proof of fraud."
            ),
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Explanation error: {exc}",
        ) from exc

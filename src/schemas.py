"""Pydantic request and response schemas for FraudGuard AI FastAPI backend."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.features import US_STATES, VALID_CATEGORIES, VALID_GENDERS


class RealisticTransactionInput(BaseModel):
    """Validated realistic transaction payload (no sensitive payment credentials)."""

    model_config = ConfigDict(extra="forbid")

    amount: float = Field(
        ...,
        gt=0.0,
        le=100_000.0,
        description="Transaction amount in USD (must be > 0 and <= 100,000).",
    )
    category: str = Field(
        ...,
        description="Merchant category supported by the Sparkov dataset.",
    )
    transaction_datetime: datetime = Field(
        ...,
        description="Transaction date and time in ISO 8601 format.",
    )
    state: str = Field(
        ...,
        min_length=2,
        max_length=2,
        description="Two-letter US state code.",
    )
    city_pop: int = Field(
        ...,
        ge=1,
        le=20_000_000,
        description="Cardholder city population.",
    )
    distance_km: float = Field(
        ...,
        ge=0.0,
        le=500.0,
        description="Estimated distance between cardholder location and merchant (km).",
    )
    age: int = Field(
        ...,
        ge=18,
        le=100,
        description="Cardholder age in years (18-100).",
    )
    gender: str = Field(
        ...,
        description="Cardholder gender (F or M).",
    )
    merchant_label: str | None = Field(
        default=None,
        max_length=120,
        description="Optional merchant display label for summary and audit history.",
    )

    @field_validator("amount", "distance_km")
    @classmethod
    def check_finite_float(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Numeric value must be finite.")
        return float(value)

    @field_validator("category")
    @classmethod
    def validate_category(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in VALID_CATEGORIES:
            raise ValueError(
                f"Unsupported category '{value}'. Must be one of: {', '.join(VALID_CATEGORIES)}."
            )
        return cleaned

    @field_validator("state")
    @classmethod
    def validate_state(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if cleaned not in US_STATES:
            raise ValueError(f"Unsupported US state code '{value}'.")
        return cleaned

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if cleaned not in VALID_GENDERS:
            raise ValueError("Gender must be 'F' or 'M'.")
        return cleaned

    @field_validator("transaction_datetime")
    @classmethod
    def normalize_datetime(cls, value: datetime) -> datetime:
        return value.replace(tzinfo=None)

    @field_validator("merchant_label")
    @classmethod
    def sanitize_merchant_label(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped if stripped else None


class PredictionResponse(BaseModel):
    transaction_id: str
    prediction: int
    result: str
    risk_level: str
    fraud_probability: float
    threshold: float
    review_status: str
    disclaimer: str
    risk_signals: list[str]
    transaction_summary: dict[str, Any]


class ReviewUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_status: Literal[
        "Pending Review",
        "Auto-Cleared (Model)",
        "Cleared as Legitimate",
        "Escalated for Investigation",
        "Confirmed Fraud",
    ]
    reviewer_notes: str = Field(default="", max_length=500)


class BaselineTransactionRequest(BaseModel):
    """Legacy schema for the untouched baseline PCA XGBoost model."""

    transaction: dict[str, Any]

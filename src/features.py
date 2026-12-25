"""Shared feature definitions and deterministic feature engineering for FraudGuard AI.

This module guarantees identical feature preprocessing during offline model training
and online FastAPI inference. All features are strictly derived from columns present
in the Sparkov realistic credit card transactions dataset (`credit_card_transactions.parquet`).
Sensitive credentials (card numbers, CVV, PIN, OTP) and unsupported fields (device info)
are intentionally excluded.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

CATEGORY_INFO: dict[str, dict[str, str]] = {
    "shopping_net": {"label": "Shopping (Online)", "group": "Shopping", "channel": "Online"},
    "shopping_pos": {"label": "Shopping (In-Store)", "group": "Shopping", "channel": "In-Store"},
    "grocery_net": {"label": "Grocery (Online)", "group": "Grocery", "channel": "Online"},
    "grocery_pos": {"label": "Grocery (In-Store)", "group": "Grocery", "channel": "In-Store"},
    "misc_net": {"label": "Miscellaneous (Online)", "group": "Miscellaneous", "channel": "Online"},
    "misc_pos": {"label": "Miscellaneous (In-Store)", "group": "Miscellaneous", "channel": "In-Store"},
    "gas_transport": {"label": "Gas & Transport", "group": "Gas & Transport", "channel": "In-Store"},
    "food_dining": {"label": "Food & Dining", "group": "Food & Dining", "channel": "In-Store"},
    "travel": {"label": "Travel", "group": "Travel", "channel": "In-Store"},
    "entertainment": {"label": "Entertainment", "group": "Entertainment", "channel": "In-Store"},
    "home": {"label": "Home & Furnishings", "group": "Home & Furnishings", "channel": "In-Store"},
    "kids_pets": {"label": "Kids & Pets", "group": "Kids & Pets", "channel": "In-Store"},
    "personal_care": {"label": "Personal Care", "group": "Personal Care", "channel": "In-Store"},
    "health_fitness": {"label": "Health & Fitness", "group": "Health & Fitness", "channel": "In-Store"},
}

VALID_CATEGORIES: tuple[str, ...] = tuple(CATEGORY_INFO.keys())
VALID_GENDERS: tuple[str, ...] = ("F", "M")
US_STATES: tuple[str, ...] = (
    "AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL",
    "GA", "HI", "IA", "ID", "IL", "IN", "KS", "KY", "LA", "MA",
    "MD", "ME", "MI", "MN", "MO", "MS", "MT", "NC", "ND", "NE",
    "NH", "NJ", "NM", "NV", "NY", "OH", "OK", "OR", "PA", "RI",
    "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA", "WI", "WV",
    "WY",
)

NUMERIC_FEATURES: list[str] = [
    "amt",
    "log_amt",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_late_night",
    "hour_sin",
    "hour_cos",
    "is_online",
    "age",
    "log_city_pop",
    "distance_km",
]

CATEGORICAL_FEATURES: list[str] = ["category", "gender", "state"]
MODEL_INPUT_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def haversine_km(
    lat1: np.ndarray | pd.Series | float,
    lon1: np.ndarray | pd.Series | float,
    lat2: np.ndarray | pd.Series | float,
    lon2: np.ndarray | pd.Series | float,
) -> np.ndarray | float:
    """Compute great-circle distance in kilometers between coordinate pairs."""
    earth_radius_km = 6371.0
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * earth_radius_km * np.arcsin(np.sqrt(a))


def engineer_features_from_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw Sparkov credit card transaction rows into model features."""
    dt = pd.to_datetime(df["trans_date_trans_time"], errors="raise")
    dob = pd.to_datetime(df["dob"], errors="raise")

    hour = dt.dt.hour.astype(int)
    day_of_week = dt.dt.day_of_week.astype(int)
    month = dt.dt.month.astype(int)
    age = ((dt - dob).dt.days / 365.25).clip(lower=18.0, upper=100.0)
    distance_km = haversine_km(
        df["lat"].to_numpy(dtype=float),
        df["long"].to_numpy(dtype=float),
        df["merch_lat"].to_numpy(dtype=float),
        df["merch_long"].to_numpy(dtype=float),
    )

    amt = df["amt"].astype(float).clip(lower=0.01)
    city_pop = df["city_pop"].astype(float).clip(lower=0.0)
    category = df["category"].astype(str)

    features = pd.DataFrame(
        {
            "amt": amt,
            "log_amt": np.log1p(amt),
            "hour": hour,
            "day_of_week": day_of_week,
            "month": month,
            "is_weekend": (day_of_week >= 5).astype(int),
            "is_late_night": hour.isin([22, 23, 0, 1, 2, 3]).astype(int),
            "hour_sin": np.sin(2.0 * math.pi * hour / 24.0),
            "hour_cos": np.cos(2.0 * math.pi * hour / 24.0),
            "is_online": category.str.endswith("_net").astype(int),
            "age": age,
            "log_city_pop": np.log1p(city_pop),
            "distance_km": distance_km,
            "category": category,
            "gender": df["gender"].astype(str),
            "state": df["state"].astype(str),
        }
    )
    return features[MODEL_INPUT_FEATURES]


def build_inference_frame(payload: dict[str, Any]) -> pd.DataFrame:
    """Build a single-row DataFrame matching training feature schema from validated input."""
    trans_dt = datetime.fromisoformat(str(payload["transaction_datetime"]))
    hour = int(trans_dt.hour)
    day_of_week = int(trans_dt.weekday())
    month = int(trans_dt.month)

    amt = float(payload["amount"])
    city_pop = float(payload["city_pop"])
    age = float(payload["age"])
    distance_km = float(payload["distance_km"])
    category = str(payload["category"])
    gender = str(payload["gender"]).upper()
    state = str(payload["state"]).upper()

    row = {
        "amt": amt,
        "log_amt": float(np.log1p(amt)),
        "hour": hour,
        "day_of_week": day_of_week,
        "month": month,
        "is_weekend": int(day_of_week >= 5),
        "is_late_night": int(hour in {22, 23, 0, 1, 2, 3}),
        "hour_sin": float(math.sin(2.0 * math.pi * hour / 24.0)),
        "hour_cos": float(math.cos(2.0 * math.pi * hour / 24.0)),
        "is_online": int(category.endswith("_net")),
        "age": age,
        "log_city_pop": float(np.log1p(city_pop)),
        "distance_km": distance_km,
        "category": category,
        "gender": gender,
        "state": state,
    }
    return pd.DataFrame([row], columns=MODEL_INPUT_FEATURES)


def extract_risk_signals(payload: dict[str, Any], probability: float) -> list[str]:
    """Identify transparent, data-grounded transaction risk factors for UI display."""
    signals: list[str] = []
    trans_dt = datetime.fromisoformat(str(payload["transaction_datetime"]))
    hour = trans_dt.hour
    amt = float(payload["amount"])
    category = str(payload["category"])
    distance_km = float(payload["distance_km"])

    if hour in {22, 23, 0, 1, 2, 3}:
        signals.append(
            f"Late-night transaction window ({hour:02d}:00), which has elevated fraud incidence in training data"
        )
    if category.endswith("_net"):
        signals.append("Online / card-not-present merchant channel")
    if amt >= 300.0:
        signals.append(f"Elevated transaction amount (${amt:,.2f} vs. $47.28 legitimate median)")
    elif amt <= 15.0:
        signals.append(f"Low-value transaction (${amt:,.2f})")
    if distance_km >= 100.0:
        signals.append(f"Long distance between cardholder and merchant ({distance_km:.1f} km)")
    if category in {"shopping_net", "misc_net", "grocery_pos"}:
        label = CATEGORY_INFO.get(category, {}).get("label", category)
        signals.append(f"Higher-risk merchant category ({label})")

    if not signals:
        if probability < 0.2:
            signals.append("Amount, merchant category, and transaction hour align with typical legitimate activity")
        else:
            signals.append("Combined feature interactions contributed to the predicted risk score")
    return signals

"""Train, compare, and export the realistic-feature FraudGuard AI model.

Dataset: Sparkov simulated credit card transactions (`datasets/credit_card_transactions.parquet`).
Baseline models in `models/best_fraud_model.joblib` remain completely untouched.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import (
    CATEGORICAL_FEATURES,
    CATEGORY_INFO,
    MODEL_INPUT_FEATURES,
    NUMERIC_FEATURES,
    US_STATES,
    VALID_CATEGORIES,
    VALID_GENDERS,
    engineer_features_from_dataset,
)

DATASET_PATH = BASE_DIR / "datasets" / "credit_card_transactions.parquet"
REALISTIC_MODEL_DIR = BASE_DIR / "models" / "realistic"


def compute_dataset_analytics(df: pd.DataFrame, features_df: pd.DataFrame) -> dict[str, Any]:
    """Compute exact aggregate statistics from the cleaned dataset."""
    total = int(len(df))
    fraud = int((df["is_fraud"] == 1).sum())
    normal = total - fraud
    fraud_rate_pct = round(fraud / total * 100.0, 4) if total else 0.0

    work = pd.DataFrame(
        {
            "is_fraud": df["is_fraud"].to_numpy(dtype=int),
            "amt": features_df["amt"].to_numpy(dtype=float),
            "category": features_df["category"].to_numpy(dtype=str),
            "hour": features_df["hour"].to_numpy(dtype=int),
            "day_of_week": features_df["day_of_week"].to_numpy(dtype=int),
            "is_online": features_df["is_online"].to_numpy(dtype=int),
            "age": features_df["age"].to_numpy(dtype=float),
            "state": features_df["state"].to_numpy(dtype=str),
        }
    )

    # Amount statistics by class
    amount_stats: dict[str, dict[str, float]] = {}
    for cls_val, cls_name in [(0, "Legitimate"), (1, "Fraud")]:
        sub = work.loc[work["is_fraud"] == cls_val, "amt"]
        amount_stats[cls_name] = {
            "mean": round(float(sub.mean()), 2),
            "median": round(float(sub.median()), 2),
            "p75": round(float(sub.quantile(0.75)), 2),
            "p95": round(float(sub.quantile(0.95)), 2),
            "max": round(float(sub.max()), 2),
        }

    # Fraud by category
    cat_grp = (
        work.groupby("category")
        .agg(
            total=("is_fraud", "count"),
            fraud=("is_fraud", "sum"),
            avg_amount=("amt", "mean"),
        )
        .reset_index()
    )
    cat_grp["fraud_rate_pct"] = (cat_grp["fraud"] / cat_grp["total"] * 100.0).round(3)
    cat_grp["label"] = cat_grp["category"].map(
        lambda c: CATEGORY_INFO.get(c, {}).get("label", c)
    )
    cat_grp["channel"] = cat_grp["category"].map(
        lambda c: CATEGORY_INFO.get(c, {}).get("channel", "In-Store")
    )
    cat_grp["avg_amount"] = cat_grp["avg_amount"].round(2)
    cat_grp = cat_grp.sort_values("fraud_rate_pct", ascending=False)

    # Fraud by hour
    hour_grp = (
        work.groupby("hour")
        .agg(total=("is_fraud", "count"), fraud=("is_fraud", "sum"))
        .reset_index()
    )
    hour_grp["fraud_rate_pct"] = (hour_grp["fraud"] / hour_grp["total"] * 100.0).round(3)

    # Fraud by day of week
    day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_grp = (
        work.groupby("day_of_week")
        .agg(total=("is_fraud", "count"), fraud=("is_fraud", "sum"))
        .reset_index()
    )
    dow_grp["day_name"] = dow_grp["day_of_week"].map(lambda d: day_names[int(d)])
    dow_grp["fraud_rate_pct"] = (dow_grp["fraud"] / dow_grp["total"] * 100.0).round(3)

    # Online vs In-Store
    chan_grp = (
        work.groupby("is_online")
        .agg(total=("is_fraud", "count"), fraud=("is_fraud", "sum"), avg_amount=("amt", "mean"))
        .reset_index()
    )
    chan_grp["channel"] = chan_grp["is_online"].map({1: "Online", 0: "In-Store"})
    chan_grp["fraud_rate_pct"] = (chan_grp["fraud"] / chan_grp["total"] * 100.0).round(3)
    chan_grp["avg_amount"] = chan_grp["avg_amount"].round(2)

    # Top states (minimum 1,000 transactions to avoid tiny-sample outliers)
    state_grp = (
        work.groupby("state")
        .agg(total=("is_fraud", "count"), fraud=("is_fraud", "sum"))
        .reset_index()
    )
    state_grp = state_grp[state_grp["total"] >= 1000].copy()
    state_grp["fraud_rate_pct"] = (state_grp["fraud"] / state_grp["total"] * 100.0).round(3)
    state_grp = state_grp.sort_values("fraud_rate_pct", ascending=False).head(15)

    return {
        "dataset_name": "Sparkov Credit Card Transactions (credit_card_transactions.parquet)",
        "total_transactions": total,
        "fraud_transactions": fraud,
        "normal_transactions": normal,
        "fraud_rate_pct": fraud_rate_pct,
        "date_range": {
            "start": str(df["trans_date_trans_time"].min()),
            "end": str(df["trans_date_trans_time"].max()),
        },
        "amount_stats": amount_stats,
        "fraud_by_category": cat_grp.to_dict(orient="records"),
        "fraud_by_hour": hour_grp.to_dict(orient="records"),
        "fraud_by_day": dow_grp.to_dict(orient="records"),
        "online_vs_instore": chan_grp[["channel", "total", "fraud", "fraud_rate_pct", "avg_amount"]].to_dict(
            orient="records"
        ),
        "top_states": state_grp.to_dict(orient="records"),
    }


def downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 60) -> list[dict[str, float]]:
    """Downsample curve coordinates cleanly for JSON storage and charting."""
    if len(x) <= max_points:
        indices = np.arange(len(x))
    else:
        indices = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [{"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)} for i in indices]


def find_optimal_threshold(y_true: pd.Series, y_prob: np.ndarray) -> float:
    """Select classification threshold maximizing F1-score on the validation split."""
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.arange(0.10, 0.96, 0.05):
        preds = (y_prob >= thresh).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(round(thresh, 2))
    return best_thresh


def evaluate_predictions(y_true: pd.Series, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    """Compute full classification and ranking metrics on the held-out test set."""
    preds_opt = (y_prob >= threshold).astype(int)
    preds_default = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds_opt).ravel()

    return {
        "threshold": round(float(threshold), 2),
        "precision": round(float(precision_score(y_true, preds_opt, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds_opt, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, preds_opt, zero_division=0)), 4),
        "precision_at_0_5": round(float(precision_score(y_true, preds_default, zero_division=0)), 4),
        "recall_at_0_5": round(float(recall_score(y_true, preds_default, zero_division=0)), 4),
        "f1_at_0_5": round(float(f1_score(y_true, preds_default, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def build_preprocessor() -> ColumnTransformer:
    """Build deterministic ColumnTransformer for numeric and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def extract_feature_importances(
    preprocessor: ColumnTransformer, estimator: Any, top_n: int = 15
) -> list[dict[str, Any]]:
    """Extract top feature importances or absolute coefficients from a fitted model."""
    feature_names = list(preprocessor.get_feature_names_out())
    cleaned_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]

    if hasattr(estimator, "feature_importances_"):
        raw_imp = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        raw_imp = np.abs(np.asarray(estimator.coef_, dtype=float).ravel())
    else:
        return []

    total = raw_imp.sum() or 1.0
    norm_imp = raw_imp / total
    order = np.argsort(norm_imp)[::-1][:top_n]
    return [
        {"feature": cleaned_names[i], "importance": round(float(norm_imp[i]), 4)}
        for i in order
    ]


def main() -> None:
    t0 = time.perf_counter()
    print(f"Loading dataset from {DATASET_PATH}...")
    df = pd.read_parquet(DATASET_PATH)
    print(f"Raw dataset shape: {df.shape}")

    required_cols = [
        "amt",
        "category",
        "trans_date_trans_time",
        "dob",
        "gender",
        "state",
        "city_pop",
        "lat",
        "long",
        "merch_lat",
        "merch_long",
        "is_fraud",
    ]
    df = df.dropna(subset=required_cols).drop_duplicates().reset_index(drop=True)
    print(f"Cleaned dataset shape: {df.shape}")

    X = engineer_features_from_dataset(df)
    y = df["is_fraud"].astype(int)

    REALISTIC_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("Computing dataset analytics...")
    analytics = compute_dataset_analytics(df, X)
    with open(REALISTIC_MODEL_DIR / "dataset_analytics.json", "w", encoding="utf-8") as f:
        json.dump(analytics, f, indent=2)

    # Stratified train / val / test split (64% / 16% / 20%)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.20, random_state=42, stratify=y_train_full
    )
    print(
        f"Splits -> Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,} "
        f"(Test fraud count: {int(y_test.sum()):,})"
    )

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    model_results: list[dict[str, Any]] = []
    fitted_estimators: dict[str, Any] = {}
    roc_curves: dict[str, list[dict[str, float]]] = {}
    pr_curves: dict[str, list[dict[str, float]]] = {}

    # 1. Logistic Regression (Class-Weighted)
    print("\n[1/5] Training Logistic Regression (Class-Weighted)...")
    lr_balanced = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
    lr_balanced.fit(X_train_t, y_train)
    fitted_estimators["Logistic Regression (Balanced)"] = lr_balanced

    # 2. Logistic Regression (SMOTE)
    print("[2/5] Training Logistic Regression (SMOTE)...")
    smote = SMOTE(sampling_strategy=0.10, random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_t, y_train)
    lr_smote = LogisticRegression(max_iter=500, random_state=42)
    lr_smote.fit(X_train_smote, y_train_smote)
    fitted_estimators["Logistic Regression (SMOTE)"] = lr_smote

    # 3. Random Forest (Class-Weighted)
    print("[3/5] Training Random Forest (Class-Weighted)...")
    rf_model = RandomForestClassifier(
        n_estimators=120,
        max_depth=16,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train_t, y_train)
    fitted_estimators["Random Forest"] = rf_model

    # 4. HistGradientBoosting (Class-Weighted)
    print("[4/5] Training HistGradientBoosting (Class-Weighted)...")
    hgb_model = HistGradientBoostingClassifier(
        max_iter=250,
        max_depth=8,
        learning_rate=0.08,
        class_weight="balanced",
        random_state=42,
    )
    hgb_model.fit(X_train_t, y_train)
    fitted_estimators["HistGradientBoosting"] = hgb_model

    # 5. XGBoost (Scale-Pos-Weighted)
    print("[5/5] Training XGBoost (Scale-Pos-Weighted)...")
    xgb_model = XGBClassifier(
        n_estimators=350,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_train_t, y_train)
    fitted_estimators["XGBoost"] = xgb_model

    print("\nComparing all models using validation data...")

    for name, est in fitted_estimators.items():
        val_prob = est.predict_proba(X_val_t)[:, 1]
        opt_thresh = find_optimal_threshold(y_val, val_prob)

        metrics = evaluate_predictions(y_val, val_prob, opt_thresh)
        metrics["model_name"] = name
        model_results.append(metrics)

        fpr, tpr, _ = roc_curve(y_val, val_prob)
        prec, rec, _ = precision_recall_curve(y_val, val_prob)

        roc_curves[name] = downsample_curve(fpr, tpr, max_points=60)
        pr_curves[name] = downsample_curve(rec, prec, max_points=60)

        print(
            f"  {name:32s} | Validation PR-AUC={metrics['pr_auc']:.4f} "
            f"| ROC-AUC={metrics['roc_auc']:.4f} "
            f"| F1={metrics['f1_score']:.4f}"
        )

    # Select the best model using validation metrics only
    best_entry = sorted(
        model_results,
        key=lambda m: (m["pr_auc"], m["f1_score"]),
        reverse=True,
    )[0]

    best_name = best_entry["model_name"]
    best_estimator = fitted_estimators[best_name]
    opt_t = float(best_entry["threshold"])

    print(
        f"\nSelected best model: {best_name} "
        f"(Validation PR-AUC={best_entry['pr_auc']:.4f}, "
        f"F1={best_entry['f1_score']:.4f})"
    )

    # Evaluate only the winning model on the untouched test set
    test_prob = best_estimator.predict_proba(X_test_t)[:, 1]
    test_metrics = evaluate_predictions(y_test, test_prob, opt_t)
    test_metrics["model_name"] = best_name

    print("\nFinal held-out test results:")
    print(
        f"  PR-AUC={test_metrics['pr_auc']:.4f} "
        f"| ROC-AUC={test_metrics['roc_auc']:.4f} "
        f"| F1={test_metrics['f1_score']:.4f} "
        f"| Precision={test_metrics['precision']:.4f} "
        f"| Recall={test_metrics['recall']:.4f} "
        f"| Threshold={opt_t:.2f}"
    )
        # Bundle preprocessor + winning estimator into a single scikit-learn Pipeline
    full_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", best_estimator),
        ]
    )

    pipeline_path = REALISTIC_MODEL_DIR / "realistic_fraud_pipeline.joblib"
    joblib.dump(full_pipeline, pipeline_path)

    feature_importances = extract_feature_importances(preprocessor, best_estimator, top_n=15)
    # Fallback permutation-free info if HistGradientBoosting lacks feature_importances_
    if not feature_importances and "XGBoost" in fitted_estimators:
        feature_importances = extract_feature_importances(
            preprocessor, fitted_estimators["XGBoost"], top_n=15
        )

    opt_t = float(best_entry["threshold"])
    low_cutoff = round(max(0.15, opt_t * 0.4), 2)
    metadata = {
        "model_name": best_name,
        "dataset": "Sparkov Credit Card Transactions (credit_card_transactions.parquet)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "class_imbalance": {
            "train_legitimate": neg_count,
            "train_fraud": pos_count,
            "scale_pos_weight": round(scale_pos_weight, 2),
        },
            "threshold": opt_t,
            "risk_tiers": {
                "low_max": low_cutoff,
                "medium_max": opt_t,
            },
            "input_features": MODEL_INPUT_FEATURES,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "valid_categories": list(VALID_CATEGORIES),
            "valid_genders": list(VALID_GENDERS),
            "valid_states": list(US_STATES),
            "excluded_sensitive_or_unsupported": [
                "card_number (cc_num) - sensitive credential excluded",
                "cvv / pin / otp - never collected",
                "device_type / payment_method - not present in dataset",
            ],
            "selected_metrics": test_metrics,
            "model_comparison": model_results,
            "roc_curves": roc_curves,
            "pr_curves": pr_curves,
            "feature_importances": feature_importances,
        }

    with open(REALISTIC_MODEL_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    elapsed = time.perf_counter() - t0
    print(f"\nSaved pipeline to {pipeline_path}")
    print(f"Saved metadata and analytics to {REALISTIC_MODEL_DIR}")
    print(f"Total training & evaluation time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()

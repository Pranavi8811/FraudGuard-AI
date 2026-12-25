"""Automated unit and integration tests for FraudGuard AI."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Isolate test DB before importing storage/main
_TMP_DIR = tempfile.TemporaryDirectory()
os.environ["FRAUDGUARD_DB_PATH"] = str(Path(_TMP_DIR.name) / "test_history.db")

from src.features import MODEL_INPUT_FEATURES, build_inference_frame, haversine_km  # noqa: E402
from src.main import (  # noqa: E402
    delete_history,
    explain_realistic_transaction,
    get_analytics,
    get_history,
    get_model_info,
    health,
    predict_baseline,
    predict_realistic,
    review_transaction,
)
from src.schemas import (  # noqa: E402
    BaselineTransactionRequest,
    RealisticTransactionInput,
    ReviewUpdateRequest,
)


class TestFeaturesAndSchemas(unittest.TestCase):
    def test_haversine_zero_and_positive(self) -> None:
        self.assertAlmostEqual(float(haversine_km(40.0, -74.0, 40.0, -74.0)), 0.0, places=5)
        dist = float(haversine_km(40.7128, -74.0060, 34.0522, -118.2437))
        self.assertTrue(3900.0 < dist < 4000.0)

    def test_build_inference_frame_columns_and_flags(self) -> None:
        frame = build_inference_frame(
            {
                "amount": 920.0,
                "category": "shopping_net",
                "transaction_datetime": "2024-06-15T23:40:00",
                "state": "NY",
                "city_pop": 110000,
                "distance_km": 78.0,
                "age": 49,
                "gender": "M",
            }
        )
        self.assertEqual(list(frame.columns), MODEL_INPUT_FEATURES)
        self.assertEqual(int(frame.loc[0, "is_online"]), 1)
        self.assertEqual(int(frame.loc[0, "is_late_night"]), 1)
        self.assertEqual(int(frame.loc[0, "is_weekend"]), 1)

    def test_rejects_sensitive_extra_fields_and_invalid_values(self) -> None:
        valid = {
            "amount": 50.0,
            "category": "grocery_pos",
            "transaction_datetime": "2024-06-12T14:30:00",
            "state": "TX",
            "city_pop": 45000,
            "distance_km": 5.0,
            "age": 35,
            "gender": "F",
        }
        # Reject extra sensitive fields
        with self.assertRaises(ValidationError):
            RealisticTransactionInput(**{**valid, "cc_num": "4111111111111111"})
        with self.assertRaises(ValidationError):
            RealisticTransactionInput(**{**valid, "cvv": "123"})
        # Reject non-positive amount
        with self.assertRaises(ValidationError):
            RealisticTransactionInput(**{**valid, "amount": -10.0})
        # Reject unsupported category
        with self.assertRaises(ValidationError):
            RealisticTransactionInput(**{**valid, "category": "crypto_wallet"})
        # Reject invalid state
        with self.assertRaises(ValidationError):
            RealisticTransactionInput(**{**valid, "state": "XX"})


class TestBackendAndPersistence(unittest.TestCase):
    def setUp(self) -> None:
        delete_history()

    def test_health_model_info_and_analytics(self) -> None:
        h = health()
        self.assertEqual(h["status"], "healthy")
        self.assertTrue(h["baseline_model_available"])

        info = get_model_info()
        self.assertIn("realistic_model", info)
        self.assertGreaterEqual(len(info["realistic_model"]["model_comparison"]), 5)

        ana = get_analytics()
        self.assertGreater(ana["dataset_analytics"]["total_transactions"], 1_000_000)

    def test_predict_persist_and_review_workflow(self) -> None:
        normal_req = RealisticTransactionInput(
            amount=48.75,
            category="grocery_pos",
            transaction_datetime="2024-06-12T14:30:00",
            state="TX",
            city_pop=65000,
            distance_km=6.5,
            age=38,
            gender="F",
            merchant_label="Neighborhood Market",
        )
        res_normal = predict_realistic(normal_req)
        self.assertEqual(res_normal.result, "Legitimate")
        self.assertEqual(res_normal.review_status, "Auto-Cleared (Model)")
        self.assertLess(res_normal.fraud_probability, 0.2)

        suspicious_req = RealisticTransactionInput(
            amount=945.00,
            category="shopping_net",
            transaction_datetime="2024-06-15T23:40:00",
            state="NY",
            city_pop=110000,
            distance_km=78.0,
            age=49,
            gender="M",
            merchant_label="Electronics Express Online",
        )
        res_susp = predict_realistic(suspicious_req)
        self.assertEqual(res_susp.result, "Suspicious")
        self.assertEqual(res_susp.review_status, "Pending Review")
        self.assertGreaterEqual(res_susp.fraud_probability, res_susp.threshold)

        hist = get_history(limit=50)
        self.assertEqual(hist["summary"]["total_analyzed"], 2)
        self.assertEqual(hist["summary"]["suspicious_count"], 1)
        self.assertEqual(hist["summary"]["legitimate_count"], 1)
        self.assertEqual(hist["summary"]["confirmed_fraud_count"], 0)

        updated = review_transaction(
            res_susp.transaction_id,
            ReviewUpdateRequest(
                review_status="Cleared as Legitimate",
                reviewer_notes="Verified with cardholder by phone.",
            ),
        )
        self.assertEqual(updated["transaction"]["review_status"], "Cleared as Legitimate")

    def test_baseline_endpoint_preserved(self) -> None:
        info = get_model_info()
        self.assertEqual(info["baseline_model"]["status"], "Preserved untouched as baseline")
        # Construct zeroed 30-feature baseline payload
        sample = {"Time": 0.0, "Amount": 149.62}
        for i in range(1, 29):
            sample[f"V{i}"] = 0.0
        res = predict_baseline(BaselineTransactionRequest(transaction=sample))
        self.assertIn("fraud_probability", res)
        self.assertEqual(res["model"], "Baseline XGBoost (PCA)")

    def test_explain_endpoint_returns_top_five_impacts(self) -> None:
        request = RealisticTransactionInput(
            amount=945.00,
            category="shopping_net",
            transaction_datetime="2024-06-15T23:40:00",
            state="NY",
            city_pop=110000,
            distance_km=78.0,
            age=49,
            gender="M",
            merchant_label="Electronics Express Online",
        )
        result = explain_realistic_transaction(request)
        explanation = result["explanation"]

        self.assertEqual(len(explanation), 5)
        values = [float(row["shap_value"]) for row in explanation]
        sorted_values = sorted((abs(value) for value in values), reverse=True)
        self.assertEqual([abs(value) for value in values], sorted_values)
        for row in explanation:
            value = float(row["shap_value"])
            expected = (
                "Increases Fraud Risk"
                if value > 0
                else "Decreases Fraud Risk"
            )
            self.assertEqual(row["impact"], expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)

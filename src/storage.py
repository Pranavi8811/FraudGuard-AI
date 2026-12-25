"""SQLite persistence for FraudGuard AI analyzed transaction history and review workflow."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "transaction_history.db"


def get_db_path() -> Path:
    override = os.environ.get("FRAUDGUARD_DB_PATH")
    return Path(override) if override else DEFAULT_DB_PATH


def _connect() -> sqlite3.Connection:
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create analyzed_transactions table if it does not already exist."""
    with closing(_connect()) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyzed_transactions (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                transaction_datetime TEXT NOT NULL,
                amount REAL NOT NULL,
                category TEXT NOT NULL,
                category_label TEXT NOT NULL,
                payment_channel TEXT NOT NULL,
                merchant_label TEXT,
                state TEXT NOT NULL,
                city_pop INTEGER NOT NULL,
                distance_km REAL NOT NULL,
                age INTEGER NOT NULL,
                gender TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                result TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                fraud_probability REAL NOT NULL,
                threshold REAL NOT NULL,
                risk_signals_json TEXT NOT NULL,
                review_status TEXT NOT NULL,
                reviewer_notes TEXT NOT NULL DEFAULT '',
                reviewed_at TEXT
            )
            """
        )
        conn.commit()


def save_transaction(record: dict[str, Any]) -> None:
    """Insert an analyzed transaction record into SQLite."""
    init_db()
    with closing(_connect()) as conn:
        conn.execute(
            """
            INSERT INTO analyzed_transactions (
                id, created_at, transaction_datetime, amount, category,
                category_label, payment_channel, merchant_label, state,
                city_pop, distance_km, age, gender, prediction, result,
                risk_level, fraud_probability, threshold, risk_signals_json,
                review_status, reviewer_notes, reviewed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["id"],
                record["created_at"],
                record["transaction_datetime"],
                record["amount"],
                record["category"],
                record["category_label"],
                record["payment_channel"],
                record.get("merchant_label"),
                record["state"],
                record["city_pop"],
                record["distance_km"],
                record["age"],
                record["gender"],
                record["prediction"],
                record["result"],
                record["risk_level"],
                record["fraud_probability"],
                record["threshold"],
                json.dumps(record["risk_signals"]),
                record["review_status"],
                record.get("reviewer_notes", ""),
                record.get("reviewed_at"),
            ),
        )
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["risk_signals"] = json.loads(data.pop("risk_signals_json", "[]"))
    return data


def list_transactions(limit: int = 200) -> list[dict[str, Any]]:
    """Fetch recent analyzed transactions ordered newest first."""
    init_db()
    with closing(_connect()) as conn:
        rows = conn.execute(
            """
            SELECT * FROM analyzed_transactions
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_history_summary() -> dict[str, Any]:
    """Compute aggregate metrics over stored analyzed transactions."""
    init_db()
    with closing(_connect()) as conn:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_analyzed,
                COALESCE(SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END), 0) AS suspicious_count,
                COALESCE(SUM(CASE WHEN prediction = 0 THEN 1 ELSE 0 END), 0) AS legitimate_count,
                COALESCE(AVG(fraud_probability), 0.0) AS avg_probability,
                COALESCE(SUM(amount), 0.0) AS total_amount_analyzed,
                COALESCE(SUM(CASE WHEN review_status = 'Confirmed Fraud' THEN 1 ELSE 0 END), 0) AS confirmed_fraud_count,
                COALESCE(SUM(CASE WHEN review_status = 'Pending Review' THEN 1 ELSE 0 END), 0) AS pending_review_count
            FROM analyzed_transactions
            """
        ).fetchone()
    return {
        "total_analyzed": int(agg["total_analyzed"]),
        "suspicious_count": int(agg["suspicious_count"]),
        "legitimate_count": int(agg["legitimate_count"]),
        "avg_probability": round(float(agg["avg_probability"]), 4),
        "total_amount_analyzed": round(float(agg["total_amount_analyzed"]), 2),
        "confirmed_fraud_count": int(agg["confirmed_fraud_count"]),
        "pending_review_count": int(agg["pending_review_count"]),
    }


def update_review_status(
    transaction_id: str, review_status: str, reviewer_notes: str = ""
) -> dict[str, Any] | None:
    """Update analyst review disposition for a stored transaction."""
    init_db()
    reviewed_at = datetime.now(timezone.utc).isoformat()
    with closing(_connect()) as conn:
        cursor = conn.execute(
            """
            UPDATE analyzed_transactions
            SET review_status = ?, reviewer_notes = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (review_status, reviewer_notes, reviewed_at, transaction_id),
        )
        conn.commit()
        if cursor.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT * FROM analyzed_transactions WHERE id = ?",
            (transaction_id,),
        ).fetchone()
    return _row_to_dict(row) if row else None


def clear_history() -> int:
    """Delete all stored transaction history records and return count removed."""
    init_db()
    with closing(_connect()) as conn:
        cursor = conn.execute("DELETE FROM analyzed_transactions")
        conn.commit()
        return int(cursor.rowcount)

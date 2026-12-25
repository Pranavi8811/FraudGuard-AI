"""Live HTTP end-to-end smoke test for FastAPI + Streamlit."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def wait_until_up(url: str, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.4)
    raise RuntimeError(f"Service at {url} did not become ready within {timeout}s")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        env = os.environ.copy()
        env["FRAUDGUARD_DB_PATH"] = str(Path(tmpdir) / "e2e_history.db")
        env["FRAUDGUARD_API_URL"] = "http://127.0.0.1:8765"
        env["USERPROFILE"] = tmpdir
        env["HOME"] = tmpdir

        api_proc = subprocess.Popen(
            [PYTHON, "-m", "uvicorn", "src.main:app", "--host", "127.0.0.1", "--port", "8765"],
            cwd=str(BASE_DIR),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        ui_proc = subprocess.Popen(
            [
                PYTHON,
                "-m",
                "streamlit",
                "run",
                "app.py",
                "--server.port",
                "8502",
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
            ],
            cwd=str(BASE_DIR),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        try:
            wait_until_up("http://127.0.0.1:8765/health", timeout=25)
            wait_until_up("http://127.0.0.1:8502", timeout=25)

            # 1. Health & Metadata & Analytics
            assert requests.get("http://127.0.0.1:8765/health", timeout=5).json()["status"] == "healthy"
            assert requests.get("http://127.0.0.1:8765/model-info", timeout=5).status_code == 200
            assert requests.get("http://127.0.0.1:8765/analytics", timeout=5).status_code == 200

            # 2. Valid prediction (suspicious)
            r_pred = requests.post(
                "http://127.0.0.1:8765/predict",
                json={
                    "amount": 945.0,
                    "category": "shopping_net",
                    "transaction_datetime": "2024-06-15T23:40:00",
                    "state": "NY",
                    "city_pop": 110000,
                    "distance_km": 78.0,
                    "age": 49,
                    "gender": "M",
                    "merchant_label": "Electronics Express Online",
                },
                timeout=10,
            )
            assert r_pred.status_code == 200, r_pred.text
            pred_data = r_pred.json()
            assert pred_data["result"] == "Suspicious"
            txn_id = pred_data["transaction_id"]

            # 3. Invalid payload (extra sensitive field) -> 422
            r_bad = requests.post(
                "http://127.0.0.1:8765/predict",
                json={
                    "amount": 50.0,
                    "category": "grocery_pos",
                    "transaction_datetime": "2024-06-12T14:30:00",
                    "state": "TX",
                    "city_pop": 45000,
                    "distance_km": 5.0,
                    "age": 35,
                    "gender": "F",
                    "cc_num": "4111111111111111",
                },
                timeout=10,
            )
            assert r_bad.status_code == 422

            # 4. History & Review & Delete
            r_hist = requests.get("http://127.0.0.1:8765/history", timeout=5)
            assert r_hist.status_code == 200
            assert r_hist.json()["summary"]["total_analyzed"] == 1

            r_rev = requests.patch(
                f"http://127.0.0.1:8765/history/{txn_id}/review",
                json={"review_status": "Escalated for Investigation", "reviewer_notes": "Flagged in e2e"},
                timeout=5,
            )
            assert r_rev.status_code == 200
            assert r_rev.json()["transaction"]["review_status"] == "Escalated for Investigation"

            r_del = requests.delete("http://127.0.0.1:8765/history", timeout=5)
            assert r_del.status_code == 200

            # 5. Streamlit HTTP check
            r_ui = requests.get("http://127.0.0.1:8502", timeout=5)
            assert r_ui.status_code == 200
            print("E2E_SMOKE_TEST_PASSED: FastAPI + Streamlit verified live over HTTP.")
        except Exception:
            api_proc.terminate()
            ui_proc.terminate()
            api_out, api_err = api_proc.communicate(timeout=5)
            ui_out, ui_err = ui_proc.communicate(timeout=5)
            print("API STDERR:\n", api_err.decode(errors="replace"))
            print("UI STDERR:\n", ui_err.decode(errors="replace"))
            raise
        finally:
            if api_proc.poll() is None:
                api_proc.terminate()
                api_proc.wait(timeout=10)
            if ui_proc.poll() is None:
                ui_proc.terminate()
                ui_proc.wait(timeout=10)


if __name__ == "__main__":
    main()

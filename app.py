"""FraudGuard AI — Streamlit Fintech Dashboard.

Communicates exclusively with the FastAPI backend via HTTP REST endpoints.
Provides realistic transaction risk analysis, persistent transaction history &
analyst review workflow, dataset fraud analytics, and model evaluation metrics.
"""

from __future__ import annotations

import os
import textwrap
from datetime import date, datetime, time
from typing import Any

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("FRAUDGUARD_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="FraudGuard AI | Transaction Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# STYLING
# =============================================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: radial-gradient(circle at top right, #10203A 0%, #09111E 55%, #070D17 100%);
    color: #E2E8F0;
    font-family: 'Inter', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #0D1729;
    border-right: 1px solid #1E2F4A;
}

[data-testid="stSidebar"] * {
    color: #CBD5E1;
}

.block-container {
    max-width: 1440px;
    padding-top: 1.8rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

p, label {
    color: #94A3B8;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #132238, #0F1B2E);
    border: 1px solid #243957;
    padding: 16px 18px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
    font-size: 0.82rem !important;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
    font-weight: 800 !important;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #0D9488, #14B8A6);
    color: #FFFFFF;
    border: 1px solid #14B8A6;
    border-radius: 10px;
    min-height: 44px;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(90deg, #0F766E, #0D9488);
    border-color: #2DD4BF;
    color: #FFFFFF;
}

.hero-card {
    background: linear-gradient(120deg, #132540 0%, #0E1B30 65%, #10283B 100%);
    border: 1px solid #263E5E;
    border-radius: 18px;
    padding: 26px 30px;
    margin-bottom: 22px;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.25);
}

.hero-kicker {
    color: #2DD4BF;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 6px;
}

.hero-title {
    color: #F8FAFC;
    font-size: 28px;
    font-weight: 800;
    margin-bottom: 6px;
}

.hero-subtitle {
    color: #94A3B8;
    font-size: 14px;
    line-height: 1.5;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
    margin: 18px 0 24px 0;
}

.kpi-card {
    background: linear-gradient(145deg, #14243B, #0F1C2F);
    border: 1px solid #243957;
    border-radius: 16px;
    padding: 20px;
}

.kpi-label {
    color: #94A3B8;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.6px;
    text-transform: uppercase;
    margin-bottom: 10px;
}

.kpi-value {
    color: #F8FAFC;
    font-size: 26px;
    font-weight: 800;
    margin-bottom: 6px;
}

.kpi-note {
    color: #64748B;
    font-size: 12px;
}

.risk-card {
    border-radius: 16px;
    padding: 22px 24px;
    margin: 14px 0;
    border: 1px solid #263E5E;
    background: #111E33;
}

.risk-badge {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}

.badge-low {
    background: rgba(16, 185, 129, 0.16);
    color: #34D399;
    border: 1px solid rgba(52, 211, 153, 0.4);
}

.badge-medium {
    background: rgba(245, 158, 11, 0.16);
    color: #FBBF24;
    border: 1px solid rgba(251, 191, 36, 0.4);
}

.badge-high {
    background: rgba(244, 63, 94, 0.18);
    color: #FB7185;
    border: 1px solid rgba(251, 113, 133, 0.45);
}

.gauge-track {
    width: 100%;
    height: 14px;
    border-radius: 999px;
    background: #1E293B;
    overflow: hidden;
    margin: 12px 0 8px 0;
    border: 1px solid #334155;
}

.gauge-fill {
    height: 100%;
    border-radius: 999px;
}

.cm-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 12px;
    margin-top: 10px;
}

.cm-cell {
    border-radius: 14px;
    padding: 18px;
    text-align: center;
    border: 1px solid #243957;
    background: #122036;
}

.cm-num {
    font-size: 24px;
    font-weight: 800;
    color: #F8FAFC;
}

.cm-lbl {
    font-size: 12px;
    color: #94A3B8;
    margin-top: 4px;
}

@media (max-width: 900px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 520px) {
    .kpi-grid {
        grid-template-columns: 1fr;
    }
}
/* Modern Sidebar Navigation */
section[data-testid="stSidebar"] div[data-testid="stRadio"] > label {
    display: none;
}

section[data-testid="stSidebar"] div[data-testid="stRadio"] label {
    background: #14243B;
    border: 1px solid #243957;
    border-radius: 10px;
    padding: 12px 15px;
    margin-bottom: 8px;
    transition: all 0.2s ease;
}

section[data-testid="stSidebar"] div[data-testid="stRadio"] label:hover {
    background: #1D3552;
    border-color: #18A999;
}

section[data-testid="stSidebar"] div[data-testid="stRadio"] label:has(input:checked) {
    background: #123D3A;
    border: 1px solid #18A999;
    color: #18A999;
    font-weight: 700;
}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label p {
    color: #FFFFFF !important;
    font-weight: 600;
}
/* Sidebar Navigation Text Color */
section[data-testid="stSidebar"] [data-testid="stRadio"] label,
section[data-testid="stSidebar"] [data-testid="stRadio"] label span,
section[data-testid="stSidebar"] [data-testid="stRadio"] label p,
section[data-testid="stSidebar"] [data-testid="stRadio"] label div {
    color: #FFFFFF !important;
}
/* Quick Scenario Preset Button Text */
div.stButton > button {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}
div[data-testid="stButton"] button {
    color: #FFFFFF !important;
}
div[data-testid="stButton"] button[kind="secondary"] p,
div[data-testid="stButton"] button[kind="secondary"] span {
    color: #FFFFFF !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# =============================================================================
# CONSTANTS & CATEGORY MAPPING
# =============================================================================

CATEGORY_GROUPS: dict[str, dict[str, str | None]] = {
    "Shopping": {"Online": "shopping_net", "In-Store": "shopping_pos"},
    "Grocery": {"Online": "grocery_net", "In-Store": "grocery_pos"},
    "Miscellaneous": {"Online": "misc_net", "In-Store": "misc_pos"},
    "Gas & Transport": {"Online": None, "In-Store": "gas_transport"},
    "Food & Dining": {"Online": None, "In-Store": "food_dining"},
    "Travel": {"Online": None, "In-Store": "travel"},
    "Entertainment": {"Online": None, "In-Store": "entertainment"},
    "Home & Furnishings": {"Online": None, "In-Store": "home"},
    "Kids & Pets": {"Online": None, "In-Store": "kids_pets"},
    "Personal Care": {"Online": None, "In-Store": "personal_care"},
    "Health & Fitness": {"Online": None, "In-Store": "health_fitness"},
}

US_STATES = [
    "AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL",
    "GA", "HI", "IA", "ID", "IL", "IN", "KS", "KY", "LA", "MA",
    "MD", "ME", "MI", "MN", "MO", "MS", "MT", "NC", "ND", "NE",
    "NH", "NJ", "NM", "NV", "NY", "OH", "OK", "OR", "PA", "RI",
    "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA", "WI", "WV",
    "WY",
]

PRESET_SCENARIOS: dict[str, dict[str, Any]] = {
    "Typical Daytime Grocery": {
        "amount": 48.75,
        "group": "Grocery",
        "channel": "In-Store",
        "merchant_label": "Neighborhood Market",
        "date": date(2024, 6, 12),
        "time": time(14, 30),
        "state": "TX",
        "city_pop": 65000,
        "distance_km": 6.5,
        "age": 38,
        "gender": "F",
    },
    "Normal Evening Dining": {
        "amount": 72.40,
        "group": "Food & Dining",
        "channel": "In-Store",
        "merchant_label": "Bistro Downtown",
        "date": date(2024, 6, 14),
        "time": time(19, 45),
        "state": "CA",
        "city_pop": 240000,
        "distance_km": 11.0,
        "age": 41,
        "gender": "M",
    },
    "Late-Night High-Value Online": {
        "amount": 945.00,
        "group": "Shopping",
        "channel": "Online",
        "merchant_label": "Electronics Express Online",
        "date": date(2024, 6, 15),
        "time": time(23, 40),
        "state": "NY",
        "city_pop": 110000,
        "distance_km": 78.0,
        "age": 49,
        "gender": "M",
    },
    "After-Hours High-Ticket Grocery": {
        "amount": 365.00,
        "group": "Grocery",
        "channel": "In-Store",
        "merchant_label": "24h Supercenter",
        "date": date(2024, 6, 16),
        "time": time(1, 15),
        "state": "FL",
        "city_pop": 35000,
        "distance_km": 52.0,
        "age": 54,
        "gender": "F",
    },
}

# =============================================================================
# API CLIENT HELPERS
# =============================================================================


def api_get(path: str, params: dict[str, Any] | None = None) -> tuple[bool, Any]:
    try:
        resp = requests.get(f"{API_URL}{path}", params=params, timeout=8)
        if resp.status_code == 200:
            return True, resp.json()
        return False, f"HTTP {resp.status_code}: {resp.text}"
    except requests.exceptions.RequestException as exc:
        return False, str(exc)


def api_post(path: str, payload: dict[str, Any]) -> tuple[bool, Any]:
    try:
        resp = requests.post(f"{API_URL}{path}", json=payload, timeout=15)
        if resp.status_code == 200:
            return True, resp.json()
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        return False, f"HTTP {resp.status_code}: {detail}"
    except requests.exceptions.RequestException as exc:
        return False, str(exc)


def api_delete(path: str) -> tuple[bool, Any]:
    try:
        resp = requests.delete(f"{API_URL}{path}", timeout=8)
        if resp.status_code == 200:
            return True, resp.json()
        return False, f"HTTP {resp.status_code}: {resp.text}"
    except requests.exceptions.RequestException as exc:
        return False, str(exc)


# =============================================================================
# UI HELPERS
# =============================================================================


def render_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-kicker">FraudGuard AI &bull; Real-Time Risk Intelligence</div>
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
def render_kpi_grid(cards: list[tuple[str, str, str]]) -> None:
    html_cards = []

    for label, value, note in cards:
        html_cards.append(
            textwrap.dedent(f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-note">{note}</div>
                </div>
            """)
        )

    html = '<div class="kpi-grid">' + "".join(html_cards) + '</div>'
    st.markdown(html, unsafe_allow_html=True)

def backend_offline_banner(err_msg: str) -> None:
    st.error("FastAPI backend is unreachable.")
    st.info(
        "Start the backend server in a terminal:\n\n"
        "`uvicorn src.main:app --reload`\n\n"
        f"Configured API URL: `{API_URL}`\n\nDetails: `{err_msg}`"
    )


def initialize_form_state() -> None:
    defaults = PRESET_SCENARIOS["Typical Daytime Grocery"]
    mapping = {
        "form_amount": float(defaults["amount"]),
        "form_group": defaults["group"],
        "form_channel": defaults["channel"],
        "form_merchant": defaults["merchant_label"],
        "form_date": defaults["date"],
        "form_time": defaults["time"],
        "form_state": defaults["state"],
        "form_city_pop": int(defaults["city_pop"]),
        "form_distance": float(defaults["distance_km"]),
        "form_age": int(defaults["age"]),
        "form_gender": defaults["gender"],
    }
    for k, v in mapping.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(preset_name: str) -> None:
    preset = PRESET_SCENARIOS[preset_name]
    st.session_state["form_amount"] = float(preset["amount"])
    st.session_state["form_group"] = preset["group"]
    st.session_state["form_channel"] = preset["channel"]
    st.session_state["form_merchant"] = preset["merchant_label"]
    st.session_state["form_date"] = preset["date"]
    st.session_state["form_time"] = preset["time"]
    st.session_state["form_state"] = preset["state"]
    st.session_state["form_city_pop"] = int(preset["city_pop"])
    st.session_state["form_distance"] = float(preset["distance_km"])
    st.session_state["form_age"] = int(preset["age"])
    st.session_state["form_gender"] = preset["gender"]


initialize_form_state()

# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.markdown("## 🛡️ FraudGuard AI")
    st.caption("AI-Powered Credit Card Fraud Detection")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Transaction Analyzer",
            "Transaction History",
            "Fraud Analytics",
            "Model Performance",
        ],
        label_visibility="collapsed",
        key="fraudguard_page",
    )
    st.divider()
    st.caption("Privacy Notice: Card numbers, CVV, PIN, and OTP are never collected.")

# =============================================================================
# PAGE 1: OVERVIEW
# =============================================================================

if page == "Overview":
    st.markdown(
        """
        <style>
        .fg-home-hero {
            position: relative;
            overflow: hidden;
            padding: clamp(2rem, 5vw, 4.5rem);
            margin: 0 0 2rem;
            border: 1px solid rgba(45, 212, 191, 0.22);
            border-radius: 24px;
            background:
                radial-gradient(ellipse at 86% 16%, rgba(20, 184, 166, 0.20), transparent 34%),
                linear-gradient(125deg, #132943 0%, #0E1B30 58%, #0B2631 100%);
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.26);
        }
        .fg-home-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 9px;
            padding: 7px 12px;
            border: 1px solid rgba(45, 212, 191, 0.28);
            border-radius: 999px;
            background: rgba(15, 118, 110, 0.18);
            color: #5EEAD4;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.10em;
            text-transform: uppercase;
        }
        .fg-home-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #2DD4BF;
            box-shadow: 0 0 12px rgba(45, 212, 191, 0.8);
        }
        .fg-home-hero h1 {
            max-width: 850px;
            margin: 1.35rem 0 0.8rem;
            color: #F8FAFC;
            font-size: clamp(2.4rem, 5.3vw, 4.4rem);
            font-weight: 800;
            letter-spacing: -0.045em;
            line-height: 1.04;
        }
        .fg-home-hero h1 span {
            color: #5EEAD4;
        }
        .fg-home-hero p {
            max-width: 690px;
            margin: 0;
            color: #B6C5D8;
            font-size: clamp(1rem, 1.5vw, 1.16rem);
            line-height: 1.75;
        }
        .fg-home-section {
            margin: 2.8rem 0 1.2rem;
        }
        .fg-home-kicker {
            margin-bottom: 0.45rem;
            color: #2DD4BF;
            font-size: 0.74rem;
            font-weight: 800;
            letter-spacing: 0.14em;
            text-transform: uppercase;
        }
        .fg-home-section h2 {
            margin: 0;
            color: #F8FAFC;
            font-size: clamp(1.55rem, 2.5vw, 2rem);
            font-weight: 750;
            letter-spacing: -0.025em;
        }
        .fg-home-section p {
            max-width: 800px;
            margin: 0.65rem 0 0;
            color: #9FB0C5;
            line-height: 1.75;
        }
        .fg-home-stat-grid, .fg-home-feature-grid, .fg-home-step-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
        }
        .fg-home-stat-grid {
            margin: 1.6rem 0 2.5rem;
        }
        .fg-home-stat {
            min-width: 0;
            padding: 1.15rem;
            border: 1px solid #243957;
            border-radius: 15px;
            background: linear-gradient(145deg, #14243B, #0F1C2F);
        }
        .fg-home-stat-label {
            color: #94A3B8;
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }
        .fg-home-stat-value {
            margin: 0.45rem 0 0.3rem;
            color: #F8FAFC;
            font-size: clamp(1.25rem, 2vw, 1.8rem);
            font-weight: 800;
            overflow-wrap: anywhere;
        }
        .fg-home-stat-note {
            color: #7488A1;
            font-size: 0.78rem;
            line-height: 1.45;
        }
        .fg-home-feature-grid, .fg-home-step-grid {
            margin-bottom: 2rem;
        }
        .fg-home-card {
            height: 100%;
            min-height: 185px;
            padding: 1.35rem;
            border: 1px solid #253B57;
            border-radius: 17px;
            background: linear-gradient(145deg, rgba(20, 36, 59, 0.96), rgba(13, 27, 45, 0.96));
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.13);
            transition: transform 160ms ease, border-color 160ms ease;
        }
        .fg-home-card:hover {
            transform: translateY(-3px);
            border-color: rgba(45, 212, 191, 0.55);
        }
        .fg-home-icon {
            display: grid;
            width: 42px;
            height: 42px;
            margin-bottom: 1rem;
            place-items: center;
            border: 1px solid rgba(45, 212, 191, 0.22);
            border-radius: 13px;
            background: rgba(13, 148, 136, 0.16);
            color: #5EEAD4;
            font-size: 1.15rem;
        }
        .fg-home-card h3 {
            margin: 0 0 0.45rem;
            color: #F1F5F9;
            font-size: 1rem;
            font-weight: 700;
        }
        .fg-home-card p {
            margin: 0;
            color: #96A9BF;
            font-size: 0.88rem;
            line-height: 1.65;
        }
        .fg-home-step {
            position: relative;
            height: 100%;
            min-height: 155px;
            padding: 1.2rem;
            border: 1px solid #233A55;
            border-radius: 16px;
            background: rgba(16, 31, 51, 0.82);
        }
        .fg-home-step-number {
            margin-bottom: 0.9rem;
            color: #2DD4BF;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.12em;
        }
        .fg-home-step h3 {
            margin: 0 0 0.45rem;
            color: #F1F5F9;
            font-size: 0.98rem;
        }
        .fg-home-step p {
            margin: 0;
            color: #96A9BF;
            font-size: 0.86rem;
            line-height: 1.6;
        }
        .fg-home-tech {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 1.1rem;
        }
        .fg-home-tech span {
            padding: 9px 13px;
            border: 1px solid #29415D;
            border-radius: 999px;
            background: rgba(19, 37, 61, 0.8);
            color: #D6E2EF;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .fg-home-footer {
            margin-top: 3.2rem;
            padding: 1.25rem 1.4rem;
            border: 1px solid rgba(245, 158, 11, 0.20);
            border-radius: 15px;
            background: linear-gradient(100deg, rgba(120, 71, 13, 0.15), rgba(17, 30, 50, 0.78));
            color: #B8C6D7;
            font-size: 0.84rem;
            line-height: 1.7;
        }
        .fg-home-footer strong {
            color: #FCD34D;
        }
        @media (max-width: 1200px) {
            .fg-home-stat-grid, .fg-home-feature-grid, .fg-home-step-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 640px) {
            .fg-home-hero {
                padding: 1.7rem 1.3rem;
                border-radius: 18px;
            }
            .fg-home-stat-grid, .fg-home-feature-grid, .fg-home-step-grid {
                grid-template-columns: 1fr;
            }
            .fg-home-card, .fg-home-step {
                min-height: auto;
            }
        }
        </style>
        <section class="fg-home-hero">
            <div class="fg-home-eyebrow"><span class="fg-home-dot"></span> FraudGuard AI &nbsp;·&nbsp; Transaction Risk Intelligence</div>
            <h1>Smarter Fraud Detection.<br><span>Safer Transactions.</span></h1>
            <p>
                Make every transaction easier to understand. FraudGuard AI combines machine learning,
                real-time risk scoring, and transparent explanations to help teams identify suspicious
                activity and make informed review decisions.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    def navigate_to_transaction_analyzer() -> None:
        st.session_state["fraudguard_page"] = "Transaction Analyzer"

    st.button(
        "Get Started",
        type="primary",
        key="overview_get_started",
        on_click=navigate_to_transaction_analyzer,
    )

    ok_analytics, analytics_payload = api_get("/analytics")

    if not ok_analytics:
        backend_offline_banner(str(analytics_payload))
        st.stop()

    ds_stats = analytics_payload["dataset_analytics"]
    live_sum = analytics_payload["live_history_summary"]

    st.markdown(
        """
        <div class="fg-home-section">
            <div class="fg-home-kicker">About FraudGuard AI</div>
            <h2>Built for clearer, more confident fraud review</h2>
            <p>
                FraudGuard AI is a decision-support project for credit-card transaction risk.
                It transforms practical transaction details into a fraud probability, highlights
                the factors influencing that score, and keeps analysts in control of final decisions.
                Sensitive payment credentials are not requested.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    home_stats = [
        (
            "Transactions in Dataset",
            f"{ds_stats['total_transactions']:,}",
            "Sparkov model development data",
        ),
        (
            "Historical Fraud Rate",
            f"{ds_stats['fraud_rate_pct']:.3f}%",
            f"{ds_stats['fraud_transactions']:,} labeled fraud records",
        ),
        (
            "Transactions Analyzed",
            f"{live_sum['total_analyzed']:,}",
            f"${live_sum['total_amount_analyzed']:,.2f} total value",
        ),
        (
            "Flagged for Review",
            f"{live_sum['suspicious_count']:,}",
            f"{live_sum['pending_review_count']:,} awaiting analyst review",
        ),
    ]
    stats_markup = "".join(
        f'<article class="fg-home-stat"><div class="fg-home-stat-label">{label}</div>'
        f'<div class="fg-home-stat-value">{value}</div>'
        f'<div class="fg-home-stat-note">{note}</div></article>'
        for label, value, note in home_stats
    )
    st.markdown(
        f'<div class="fg-home-stat-grid">{stats_markup}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="fg-home-section">
            <div class="fg-home-kicker">What you can do</div>
            <h2>Tools for the full fraud-review workflow</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )
    feature_cards = [
        ("◈", "AI Fraud Detection", "Score realistic transaction details with a trained model and a clear risk tier."),
        ("✳", "SHAP Explainable AI", "See the top factors behind a prediction and whether they raise or lower risk."),
        ("↗", "Transaction Monitoring", "Review analyzed activity, retain an audit trail, and record analyst decisions."),
        ("▥", "Fraud Analytics", "Explore historical patterns, dataset statistics, and model evaluation metrics."),
    ]
    feature_markup = "".join(
        f'<article class="fg-home-card"><div class="fg-home-icon">{icon}</div>'
        f'<h3>{title}</h3><p>{description}</p></article>'
        for icon, title, description in feature_cards
    )
    st.markdown(
        f'<div class="fg-home-feature-grid">{feature_markup}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="fg-home-section">
            <div class="fg-home-kicker">How it works</div>
            <h2>From transaction details to informed review</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )
    steps = [
        ("01", "Enter details", "Provide the transaction amount, category, time, and relevant context."),
        ("02", "Build signals", "The backend validates the request and derives model-ready features."),
        ("03", "Score risk", "The trained XGBoost pipeline returns a fraud probability and risk tier."),
        ("04", "Explain & review", "SHAP highlights influential features; analysts decide what happens next."),
    ]
    steps_markup = "".join(
        f'<article class="fg-home-step"><div class="fg-home-step-number">STEP {number}</div>'
        f'<h3>{title}</h3><p>{description}</p></article>'
        for number, title, description in steps
    )
    st.markdown(
        f'<div class="fg-home-step-grid">{steps_markup}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="fg-home-section">
            <div class="fg-home-kicker">Technology</div>
            <h2>Modern tools, connected end to end</h2>
            <p>A lightweight web interface backed by typed APIs, machine learning, explainability, and persistent review data.</p>
            <div class="fg-home-tech">
                <span>Streamlit</span><span>FastAPI</span><span>Python</span>
                <span>XGBoost</span><span>Scikit-learn</span><span>SHAP</span>
                <span>Pandas</span><span>SQLite</span><span>Altair</span>
            </div>
        </div>
        <footer class="fg-home-footer">
            <strong>Important:</strong> FraudGuard AI provides probabilistic decision support, not a definitive fraud determination.
            A suspicious score is not proof of fraud. All alerts require appropriate human review, and SHAP values explain model
            behavior rather than real-world intent.
        </footer>
        """,
        unsafe_allow_html=True,
    )

# =============================================================================
# PAGE 2: TRANSACTION ANALYZER
# =============================================================================

elif page == "Transaction Analyzer":
    render_header(
        "Realistic Transaction Risk Analyzer",
        "Enter intuitive transaction details to compute real-time fraud probability using the trained XGBoost pipeline.",
    )

    st.info(
        "🔒 **Privacy & Feature Transparency:** FraudGuard AI never requests card numbers, CVV, PIN, or OTP. "
        "All inputs map directly to features supported by the Sparkov credit card dataset "
        "(device type and tap/chip payment method are intentionally omitted because they are absent from the dataset)."
    )

    st.markdown("#### Quick Scenario Presets")
    preset_cols = st.columns(len(PRESET_SCENARIOS))
    for col, preset_name in zip(preset_cols, PRESET_SCENARIOS.keys()):
        with col:
            if st.button(preset_name, width="stretch"):
                apply_preset(preset_name)
                st.rerun()

    st.divider()

    # Interactive category/channel controls outside form so channel options adapt dynamically
    col_cat, col_chan = st.columns(2)
    with col_cat:
        selected_group = st.selectbox(
            "Merchant Category",
            options=list(CATEGORY_GROUPS.keys()),
            key="form_group",
        )
    group_map = CATEGORY_GROUPS[selected_group]
    supports_online = group_map["Online"] is not None

    with col_chan:
        if supports_online:
            channel_options = ["Online", "In-Store"]
            if st.session_state.get("form_channel") not in channel_options:
                st.session_state["form_channel"] = "Online"
            selected_channel = st.radio(
                "Payment Channel",
                options=channel_options,
                horizontal=True,
                key="form_channel",
            )
            resolved_category = str(group_map[selected_channel])
        else:
            st.session_state["form_channel"] = "In-Store"
            selected_channel = "In-Store"
            resolved_category = str(group_map["In-Store"])
            st.text_input(
                "Payment Channel",
                value="In-Store / Physical (dataset category only)",
                disabled=True,
            )

    with st.form("realistic_prediction_form"):
        st.markdown("#### Transaction & Cardholder Context")
        c1, c2, c3 = st.columns(3)

        with c1:
            amount = st.number_input(
                "Transaction Amount (USD)",
                min_value=0.01,
                max_value=100000.0,
                step=5.0,
                format="%.2f",
                key="form_amount",
            )
            merchant_label = st.text_input(
                "Merchant Name (Optional)",
                placeholder="e.g., FreshMart Grocery",
                key="form_merchant",
            )
            gender = st.selectbox(
                "Cardholder Gender",
                options=["F", "M"],
                key="form_gender",
            )

        with c2:
            txn_date = st.date_input("Transaction Date", key="form_date")
            txn_time = st.time_input("Transaction Time", key="form_time")
            age = st.number_input(
                "Cardholder Age (Years)",
                min_value=18,
                max_value=100,
                step=1,
                key="form_age",
            )

        with c3:
            state = st.selectbox("Cardholder State", options=US_STATES, key="form_state")
            city_pop = st.number_input(
                "City Population",
                min_value=100,
                max_value=20000000,
                step=5000,
                key="form_city_pop",
            )
            distance_km = st.number_input(
                "Distance Between Cardholder & Merchant (km)",
                min_value=0.0,
                max_value=500.0,
                step=1.0,
                format="%.1f",
                key="form_distance",
                help="Estimated geographic distance between cardholder residence and merchant location.",
            )

        submitted = st.form_submit_button("🔍 Predict Fraud Risk", width="stretch")

    if submitted:
        txn_dt = datetime.combine(txn_date, txn_time).isoformat()
        payload = {
            "amount": float(amount),
            "category": resolved_category,
            "transaction_datetime": txn_dt,
            "state": state,
            "city_pop": int(city_pop),
            "distance_km": float(distance_km),
            "age": int(age),
            "gender": gender,
            "merchant_label": merchant_label or None,
        }

        with st.spinner("Scoring transaction with FraudGuard AI backend..."):
            ok_pred, pred_res = api_post("/predict", payload)

        if not ok_pred:
            st.error(f"Prediction failed: {pred_res}")
        else:
            prob = float(pred_res["fraud_probability"])
            pct = prob * 100.0
            risk_level = pred_res["risk_level"]
            result = pred_res["result"]
            threshold = float(pred_res["threshold"])

            if risk_level == "High Risk":
                badge_cls = "badge-high"
                bar_color = "linear-gradient(90deg, #F43F5E, #FB7185)"
            elif risk_level == "Medium Risk":
                badge_cls = "badge-medium"
                bar_color = "linear-gradient(90deg, #D97706, #FBBF24)"
            else:
                badge_cls = "badge-low"
                bar_color = "linear-gradient(90deg, #059669, #34D399)"

            st.divider()
            st.markdown("### Risk Assessment Result")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Model Prediction", result)
            m2.metric("Fraud Probability", f"{pct:.2f}%")
            m3.metric("Risk Tier", risk_level)
            m4.metric("Review Status", pred_res["review_status"])

            st.markdown(
                f"""
                <div class="risk-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                        <div>
                            <span style="font-size:15px; font-weight:700; color:#F8FAFC;">
                                Transaction ID: {pred_res['transaction_id']}
                            </span>
                        </div>
                        <span class="risk-badge {badge_cls}">{risk_level} &bull; {pct:.2f}%</span>
                    </div>
                    <div class="gauge-track">
                        <div class="gauge-fill" style="width:{max(1.5, min(100.0, pct)):.1f}%; background:{bar_color};"></div>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:12px; color:#94A3B8;">
                        <span>0% (Legitimate)</span>
                        <span>Model Alert Threshold: {threshold * 100:.0f}%</span>
                        <span>100% (Suspicious)</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if result == "Suspicious":
                st.warning(
                    "⚠️ **Suspicious Activity Flagged:** This transaction exceeds the model's alert threshold "
                    "and has been queued as **Pending Review**. It is NOT a confirmed fraud determination."
                )
            else:
                st.success(
                    "🛡️ **Classified as Legitimate:** Transaction features fall within expected normal behavior."
                )

            left_res, right_res = st.columns(2)
            with left_res:
                st.markdown("#### Observed Risk Signals")
                for sig in pred_res.get("risk_signals", []):
                    st.markdown(f"- {sig}")

            with right_res:
                st.markdown("#### Transaction Summary")
                summary = pred_res["transaction_summary"]
                summary_rows = pd.DataFrame(
                    [
                        ("Merchant", summary["merchant_label"]),
                        ("Category", summary["category_label"]),
                        ("Channel", summary["payment_channel"]),
                        ("Amount", f"${summary['amount']:,.2f}"),
                        ("Timestamp", summary["transaction_datetime"]),
                        ("Location", f"{summary['state']} (Pop: {summary['city_pop']:,})"),
                        ("Merchant Distance", f"{summary['distance_km']:.1f} km"),
                        ("Cardholder", f"Age {summary['age']} / {summary['gender']}"),
                    ],
                    columns=["Field", "Value"],
                )
                st.dataframe(summary_rows, width="stretch", hide_index=True)

            st.divider()
            st.markdown("### Top Fraud-Risk SHAP Features")

            with st.spinner("Computing transaction explanations..."):
                ok_explain, explain_res = api_post("/explain", payload)

            if not ok_explain:
                st.warning(f"SHAP explanation unavailable: {explain_res}")
            else:
                explanation_rows = explain_res.get("explanation", [])
                if not explanation_rows:
                    st.info("No SHAP feature explanations were returned.")
                else:
                    shap_df = pd.DataFrame(explanation_rows)
                    shap_df["shap_value"] = pd.to_numeric(
                        shap_df["shap_value"], errors="coerce"
                    )
                    shap_df = shap_df.dropna(subset=["shap_value"]).copy()
                    shap_df["impact"] = shap_df["shap_value"].apply(
                        lambda value: (
                            "Increases Fraud Risk"
                            if value > 0
                            else "Decreases Fraud Risk"
                        )
                    )
                    shap_df["absolute_impact"] = shap_df["shap_value"].abs()
                    shap_df = (
                        shap_df.sort_values("absolute_impact", ascending=False)
                        .head(5)
                        .reset_index(drop=True)
                    )

                    st.markdown(
                        "<div style='display:flex; gap:10px; margin-bottom:10px;'>"
                        "<span style='color:#FB7185; font-weight:700;'>&#9650; Increases Fraud Risk</span>"
                        "<span style='color:#34D399; font-weight:700;'>&#9660; Decreases Fraud Risk</span>"
                        "</div>",
                        unsafe_allow_html=True,
                    )

                    shap_chart = (
                        alt.Chart(shap_df)
                        .mark_bar()
                        .encode(
                            x=alt.X(
                                "shap_value:Q",
                                title="SHAP Contribution",
                                axis=alt.Axis(format="+.3f"),
                            ),
                            y=alt.Y(
                                "feature:N",
                                sort=shap_df["feature"].tolist(),
                                title=None,
                            ),
                            color=alt.Color(
                                "impact:N",
                                scale=alt.Scale(
                                    domain=[
                                        "Increases Fraud Risk",
                                        "Decreases Fraud Risk",
                                    ],
                                    range=["#FB7185", "#34D399"],
                                ),
                                legend=None,
                            ),
                            tooltip=[
                                alt.Tooltip("feature:N", title="Feature"),
                                alt.Tooltip(
                                    "shap_value:Q",
                                    title="SHAP Value",
                                    format="+.4f",
                                ),
                                alt.Tooltip("impact:N", title="Risk Impact"),
                            ],
                        )
                        .properties(height=250)
                    )
                    zero_rule = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(
                        color="#94A3B8",
                        strokeDash=[4, 4],
                    ).encode(x="zero:Q")

                    st.altair_chart(shap_chart + zero_rule, width="stretch")

                    shap_display = shap_df[
                        ["feature", "shap_value", "impact"]
                    ].copy()
                    shap_display["SHAP Value"] = shap_display["shap_value"].map(
                        lambda value: f"{value:+.4f}"
                    )
                    shap_display["Risk Impact"] = shap_display["impact"].apply(
                        lambda impact: (
                            "\u25b2 Increases Fraud Risk"
                            if impact == "Increases Fraud Risk"
                            else "\u25bc Decreases Fraud Risk"
                        )
                    )
                    shap_display = shap_display.rename(
                        columns={"feature": "Feature"}
                    )[["Feature", "SHAP Value", "Risk Impact"]]
                    st.dataframe(
                        shap_display,
                        width="stretch",
                        hide_index=True,
                    )

                    if explain_res.get("note"):
                        st.caption(explain_res["note"])

            st.caption(pred_res["disclaimer"])

# =============================================================================
# PAGE 3: TRANSACTION HISTORY & ANALYST REVIEW
# =============================================================================

elif page == "Transaction History":
    render_header(
        "Transaction History & Analyst Review",
        "Audit previously scored transactions, inspect risk trends, and update human review dispositions.",
    )

    ok_hist, hist_data = api_get("/history", params={"limit": 500})
    if not ok_hist:
        backend_offline_banner(str(hist_data))
        st.stop()

    summary = hist_data["summary"]
    txns = hist_data["transactions"]

    render_kpi_grid(
        [
            ("Total Analyzed", f"{summary['total_analyzed']:,}", "Persisted in SQLite audit log"),
            ("Classified Legitimate", f"{summary['legitimate_count']:,}", "Below alert threshold"),
            ("Flagged Suspicious", f"{summary['suspicious_count']:,}", "Requires verification"),
            (
                "Confirmed Fraud",
                f"{summary['confirmed_fraud_count']:,}",
                f"Only after analyst review ({summary['pending_review_count']} pending)",
            ),
        ]
    )

    if not txns:
        st.info("No analyzed transactions found yet. Submit a transaction in **Transaction Analyzer** to begin.")
        st.stop()

    df_hist = pd.DataFrame(txns)
    df_hist["fraud_probability_pct"] = (df_hist["fraud_probability"] * 100.0).round(2)

    # Filters
    f1, f2, f3 = st.columns(3)
    with f1:
        filter_result = st.multiselect(
            "Filter by Prediction",
            options=["Legitimate", "Suspicious"],
            default=["Legitimate", "Suspicious"],
        )
    with f2:
        filter_risk = st.multiselect(
            "Filter by Risk Tier",
            options=["Low Risk", "Medium Risk", "High Risk"],
            default=["Low Risk", "Medium Risk", "High Risk"],
        )
    with f3:
        all_statuses = sorted(df_hist["review_status"].unique().tolist())
        filter_status = st.multiselect(
            "Filter by Review Status",
            options=all_statuses,
            default=all_statuses,
        )

    filtered = df_hist[
        df_hist["result"].isin(filter_result)
        & df_hist["risk_level"].isin(filter_risk)
        & df_hist["review_status"].isin(filter_status)
    ].copy()

    c_trend, c_cat = st.columns(2)
    with c_trend:
        st.markdown("#### Fraud Risk Trend (Analyzed Sequence)")
        trend_df = filtered.iloc[::-1].reset_index(drop=True)
        trend_df["sequence"] = trend_df.index + 1
        trend_chart = (
            alt.Chart(trend_df)
            .mark_line(point=True, color="#38BDF8")
            .encode(
                x=alt.X("sequence:Q", title="Analyzed Transaction #"),
                y=alt.Y("fraud_probability_pct:Q", title="Fraud Probability (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=[
                    alt.Tooltip("id:N", title="ID"),
                    alt.Tooltip("merchant_label:N", title="Merchant"),
                    alt.Tooltip("amount:Q", title="Amount ($)", format=",.2f"),
                    alt.Tooltip("fraud_probability_pct:Q", title="Probability (%)"),
                    alt.Tooltip("result:N", title="Result"),
                ],
            )
            .properties(height=280)
        )
        st.altair_chart(trend_chart, width="stretch")

    with c_cat:
        st.markdown("#### Prediction Breakdown by Result")
        breakdown = (
            filtered.groupby(["result", "risk_level"])
            .size()
            .reset_index(name="count")
        )
        bar_chart = (
            alt.Chart(breakdown)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("risk_level:N", title="Risk Tier", sort=["Low Risk", "Medium Risk", "High Risk"]),
                y=alt.Y("count:Q", title="Transactions"),
                color=alt.Color(
                    "risk_level:N",
                    scale=alt.Scale(
                        domain=["Low Risk", "Medium Risk", "High Risk"],
                        range=["#34D399", "#FBBF24", "#FB7185"],
                    ),
                    legend=None,
                ),
                tooltip=["risk_level", "result", "count"],
            )
            .properties(height=280)
        )
        st.altair_chart(bar_chart, width="stretch")

    st.markdown("### Analyzed Transaction Log")
    show_cols = [
        "id",
        "transaction_datetime",
        "merchant_label",
        "category_label",
        "payment_channel",
        "amount",
        "state",
        "distance_km",
        "fraud_probability_pct",
        "risk_level",
        "result",
        "review_status",
    ]
    st.dataframe(
        filtered[show_cols].rename(
            columns={
                "id": "Transaction ID",
                "transaction_datetime": "Txn Time",
                "merchant_label": "Merchant",
                "category_label": "Category",
                "payment_channel": "Channel",
                "amount": "Amount ($)",
                "state": "State",
                "distance_km": "Distance (km)",
                "fraud_probability_pct": "Risk (%)",
                "risk_level": "Risk Tier",
                "result": "Prediction",
                "review_status": "Review Status",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.markdown("### Review & Update Transaction Disposition")
    selected_txn_id = st.selectbox(
        "Select Transaction ID to Review",
        options=df_hist["id"].tolist(),
    )
    selected_row = df_hist[df_hist["id"] == selected_txn_id].iloc[0]

    rev_col1, rev_col2 = st.columns([1.2, 1.0])
    with rev_col1:
        st.markdown(
            f"**Merchant:** {selected_row['merchant_label']} | "
            f"**Amount:** ${selected_row['amount']:,.2f} | "
            f"**Model Prediction:** {selected_row['result']} ({selected_row['fraud_probability_pct']:.2f}%)"
        )
        st.markdown("**Observed Risk Signals:**")
        for sig in selected_row["risk_signals"]:
            st.markdown(f"- {sig}")

    with rev_col2:
        with st.form("analyst_review_form"):
            status_options = [
                "Pending Review",
                "Auto-Cleared (Model)",
                "Cleared as Legitimate",
                "Escalated for Investigation",
                "Confirmed Fraud",
            ]
            cur_idx = (
                status_options.index(selected_row["review_status"])
                if selected_row["review_status"] in status_options
                else 0
            )
            new_status = st.selectbox("Analyst Disposition", options=status_options, index=cur_idx)
            notes = st.text_area(
                "Reviewer Notes",
                value=str(selected_row.get("reviewer_notes", "")),
                placeholder="Document customer verification or investigation notes...",
            )
            save_review = st.form_submit_button("Save Review Disposition", width="stretch")

        if save_review:
            ok_rev, rev_res = api_post(
                f"/history/{selected_txn_id}/review",
                {"review_status": new_status, "reviewer_notes": notes},
            )
            if ok_rev:
                st.success(f"Updated {selected_txn_id} to '{new_status}'.")
                st.rerun()
            else:
                st.error(f"Could not update review: {rev_res}")

    with st.expander("Danger Zone: Reset Transaction History"):
        st.caption("Clears all stored live predictions from the local SQLite history database.")
        if st.button("Clear All Stored History"):
            ok_del, del_res = api_delete("/history")
            if ok_del:
                st.success(f"Cleared {del_res.get('deleted_records', 0)} records.")
                st.rerun()
            else:
                st.error(f"Failed to clear history: {del_res}")

# =============================================================================
# PAGE 4: FRAUD ANALYTICS
# =============================================================================

elif page == "Fraud Analytics":
    render_header(
        "Historical Fraud Analytics",
        "Explore real transaction patterns computed across 1,296,675 Sparkov credit card transactions.",
    )

    ok_analytics, analytics_payload = api_get("/analytics")
    if not ok_analytics:
        backend_offline_banner(str(analytics_payload))
        st.stop()

    ds = analytics_payload["dataset_analytics"]
    amt_stats = ds["amount_stats"]

    render_kpi_grid(
        [
            ("Total Records", f"{ds['total_transactions']:,}", "Cleaned Sparkov dataset"),
            ("Fraud Cases", f"{ds['fraud_transactions']:,}", f"{ds['fraud_rate_pct']:.3f}% incidence"),
            ("Legitimate Median", f"${amt_stats['Legitimate']['median']:,.2f}", f"Mean: ${amt_stats['Legitimate']['mean']:,.2f}"),
            ("Fraud Median", f"${amt_stats['Fraud']['median']:,.2f}", f"Mean: ${amt_stats['Fraud']['mean']:,.2f}"),
        ]
    )

    st.markdown("### Fraud Rate by Merchant Category")
    cat_df = pd.DataFrame(ds["fraud_by_category"])
    cat_chart = (
        alt.Chart(cat_df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
        .encode(
            y=alt.Y("label:N", sort="-x", title="Merchant Category"),
            x=alt.X("fraud_rate_pct:Q", title="Fraud Rate (%)"),
            color=alt.Color(
                "channel:N",
                scale=alt.Scale(domain=["Online", "In-Store"], range=["#FB7185", "#14B8A6"]),
                title="Channel",
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Category"),
                alt.Tooltip("channel:N", title="Channel"),
                alt.Tooltip("fraud_rate_pct:Q", title="Fraud Rate (%)", format=".3f"),
                alt.Tooltip("avg_amount:Q", title="Avg Amount ($)", format=",.2f"),
                alt.Tooltip("total:Q", title="Transactions", format=","),
            ],
        )
        .properties(height=420)
    )
    st.altair_chart(cat_chart, width="stretch")

    col_dow, col_states = st.columns(2)
    with col_dow:
        st.markdown("### Fraud Rate by Day of Week")
        dow_df = pd.DataFrame(ds["fraud_by_day"])
        dow_chart = (
            alt.Chart(dow_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#38BDF8")
            .encode(
                x=alt.X(
                    "day_name:N",
                    sort=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
                    title="Day of Week",
                ),
                y=alt.Y("fraud_rate_pct:Q", title="Fraud Rate (%)"),
                tooltip=[
                    alt.Tooltip("day_name:N", title="Day"),
                    alt.Tooltip("fraud_rate_pct:Q", title="Fraud Rate (%)", format=".3f"),
                    alt.Tooltip("fraud:Q", title="Fraud Cases", format=","),
                ],
            )
            .properties(height=300)
        )
        st.altair_chart(dow_chart, width="stretch")

    with col_states:
        st.markdown("### Top States by Fraud Rate")
        st.caption("Filtered to states with at least 1,000 transactions to prevent tiny-sample outliers.")
        state_df = pd.DataFrame(ds["top_states"])
        state_chart = (
            alt.Chart(state_df)
            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#F59E0B")
            .encode(
                y=alt.Y("state:N", sort="-x", title="State"),
                x=alt.X("fraud_rate_pct:Q", title="Fraud Rate (%)"),
                tooltip=[
                    alt.Tooltip("state:N", title="State"),
                    alt.Tooltip("fraud_rate_pct:Q", title="Fraud Rate (%)", format=".3f"),
                    alt.Tooltip("fraud:Q", title="Fraud Cases", format=","),
                    alt.Tooltip("total:Q", title="Total Txns", format=","),
                ],
            )
            .properties(height=300)
        )
        st.altair_chart(state_chart, width="stretch")

    st.markdown("### Transaction Amount Distribution Summary")
    amt_table = pd.DataFrame(
        [
            {"Class": k, "Mean ($)": v["mean"], "Median ($)": v["median"], "75th Pct ($)": v["p75"], "95th Pct ($)": v["p95"], "Max ($)": v["max"]}
            for k, v in amt_stats.items()
        ]
    )
    st.dataframe(amt_table, width="stretch", hide_index=True)

# =============================================================================
# PAGE 5: MODEL PERFORMANCE
# =============================================================================

elif page == "Model Performance":
    render_header(
        "Model Evaluation & Comparison Dashboard",
        "Validation-set comparison across 5 classifiers, with final winning-model test metrics, confusion matrix, and ROC/PR curves"
    )

    ok_info, info_payload = api_get("/model-info")
    if not ok_info:
        backend_offline_banner(str(info_payload))
        st.stop()

    meta = info_payload["realistic_model"]
    baseline = info_payload["baseline_model"]
    sel = meta["selected_metrics"]

    render_kpi_grid(
        [
            ("Selected Model", meta["model_name"], f"Threshold: {meta['threshold']:.2f} (val F1-tuned)"),
            ("PR-AUC (Test)", f"{sel['pr_auc']:.4f}", "Primary imbalanced fraud metric"),
            ("ROC-AUC (Test)", f"{sel['roc_auc']:.4f}", f"Evaluated on {meta['test_rows']:,} rows"),
            ("F1 / Precision / Recall", f"{sel['f1_score']:.4f}", f"P={sel['precision']:.4f} | R={sel['recall']:.4f}"),
        ]
    )

    st.markdown("### Model Comparison (Validation Set)")
    comp_df = pd.DataFrame(meta["model_comparison"])[
        ["model_name", "pr_auc", "roc_auc", "f1_score", "precision", "recall", "threshold"]
    ].sort_values("pr_auc", ascending=False)
    st.dataframe(
        comp_df.rename(
            columns={
                "model_name": "Model",
                "pr_auc": "PR-AUC",
                "roc_auc": "ROC-AUC",
                "f1_score": "F1-Score",
                "precision": "Precision",
                "recall": "Recall",
                "threshold": "Threshold",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    melted = comp_df.melt(
        id_vars=["model_name"],
        value_vars=["pr_auc", "roc_auc", "f1_score", "precision", "recall"],
        var_name="Metric",
        value_name="Score",
    )
    comp_chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("model_name:N", title="Model", sort=comp_df["model_name"].tolist()),
            xOffset="Metric:N",
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.0])),
            color=alt.Color("Metric:N", scale=alt.Scale(scheme="tealblues")),
            tooltip=["model_name", "Metric", alt.Tooltip("Score:Q", format=".4f")],
        )
        .properties(height=320)
    )
    st.altair_chart(comp_chart, width="stretch")

    st.divider()

    col_roc, col_pr = st.columns(2)
    with col_roc:
       st.markdown("#### ROC Curves (Validation Set)")
       roc_rows = [
            {"Model": name, "FPR": pt["x"], "TPR": pt["y"]}
            for name, pts in meta["roc_curves"].items()
            for pt in pts
        ]
    roc_chart = (
            alt.Chart(pd.DataFrame(roc_rows))
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("FPR:Q", title="False Positive Rate"),
                y=alt.Y("TPR:Q", title="True Positive Rate"),
                color="Model:N",
                tooltip=["Model", "FPR", "TPR"],
            )
            .properties(height=300)
        )
    st.altair_chart(roc_chart, width="stretch")

    with col_pr:
        st.markdown("#### Precision-Recall Curves (Validation Set)")
        pr_rows = [
            {"Model": name, "Recall": pt["x"], "Precision": pt["y"]}
            for name, pts in meta["pr_curves"].items()
            for pt in pts
        ]
        pr_chart = (
            alt.Chart(pd.DataFrame(pr_rows))
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("Recall:Q", title="Recall"),
                y=alt.Y("Precision:Q", title="Precision"),
                color="Model:N",
                tooltip=["Model", "Recall", "Precision"],
            )
            .properties(height=300)
        )
        st.altair_chart(pr_chart, width="stretch")

    st.divider()
    col_cm, col_imp = st.columns([0.9, 1.1])

    with col_cm:
        st.markdown(f"#### Test Set Confusion Matrix ({meta['model_name']} @ t={sel['threshold']:.2f})")
        cm = sel["confusion_matrix"]
        st.markdown(
            f"""
            <div class="cm-grid">
                <div class="cm-cell">
                    <div class="cm-num" style="color:#34D399;">{cm['tn']:,}</div>
                    <div class="cm-lbl">True Negatives (Legitimate Correct)</div>
                </div>
                <div class="cm-cell">
                    <div class="cm-num" style="color:#FBBF24;">{cm['fp']:,}</div>
                    <div class="cm-lbl">False Positives (False Alerts)</div>
                </div>
                <div class="cm-cell">
                    <div class="cm-num" style="color:#FB7185;">{cm['fn']:,}</div>
                    <div class="cm-lbl">False Negatives (Missed Fraud)</div>
                </div>
                <div class="cm-cell">
                    <div class="cm-num" style="color:#38BDF8;">{cm['tp']:,}</div>
                    <div class="cm-lbl">True Positives (Fraud Caught)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_imp:
        st.markdown("#### Top Feature Importances")
        imp_df = pd.DataFrame(meta["feature_importances"])
        imp_chart = (
            alt.Chart(imp_df)
            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#2DD4BF")
            .encode(
                y=alt.Y("feature:N", sort="-x", title="Engineered Feature"),
                x=alt.X("importance:Q", title="Relative Importance"),
                tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")],
            )
            .properties(height=320)
        )
        st.altair_chart(imp_chart, width="stretch")

# =============================================================================
# FOOTER
# =============================================================================

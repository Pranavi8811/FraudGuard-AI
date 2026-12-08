
import streamlit as st
import requests
import json
import pandas as pd
from pathlib import Path
from datetime import datetime

# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_PATH = BASE_DIR / "datasets" / "creditcard.csv"
API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="FraudGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. PREMIUM FINTECH DESIGN
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #0B1120;
    color: #E5EDF7;
    font-family: 'Inter', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #101A2B;
    border-right: 1px solid #26364D;
}

[data-testid="stSidebar"] * {
    color: #DCE6F2;
}

.block-container {
    max-width: 1450px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

p, label {
    color: #AAB9CC;
}

[data-testid="stMetric"] {
    background: #15243A;
    border: 1px solid #293D56;
    padding: 18px 20px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #9EB0C6 !important;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
    font-weight: 750;
}

.stButton > button,
.stFormSubmitButton > button {
    background: #12A995;
    color: white;
    border: 1px solid #12A995;
    border-radius: 9px;
    min-height: 43px;
    font-weight: 650;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #0D8878;
    color: white;
    border-color: #0D8878;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

hr {
    border-color: #293D56;
}

input, textarea {
    border-radius: 8px !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid #293D56;
    border-radius: 12px;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
    margin: 25px 0;
}

.kpi-card {
    background: linear-gradient(145deg, #192B43, #132137);
    border: 1px solid #30445E;
    border-radius: 15px;
    padding: 21px;
    min-height: 145px;
}

.kpi-label {
    color: #9FB0C5;
    font-size: 13px;
    font-weight: 500;
    margin-bottom: 13px;
}

.kpi-value {
    color: #F8FAFC;
    font-size: 27px;
    font-weight: 800;
    margin-bottom: 8px;
}

.kpi-note {
    color: #8195AD;
    font-size: 11px;
}

.kpi-icon {
    font-size: 21px;
    margin-bottom: 12px;
}

.hero {
    background: linear-gradient(110deg, #172C46, #14243A);
    border: 1px solid #30445E;
    border-radius: 17px;
    padding: 27px 30px;
    margin-bottom: 25px;
}

.hero-title {
    color: #F8FAFC;
    font-size: 29px;
    font-weight: 800;
    margin-bottom: 7px;
}

.hero-subtitle {
    color: #AABBD0;
    font-size: 13px;
}

.section-label {
    color: #55D6BE;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 8px;
}

.status-pill {
    display: inline-block;
    padding: 6px 11px;
    border-radius: 20px;
    background: #123D39;
    color: #55D6BE;
    font-size: 11px;
    font-weight: 700;
}

@media (max-width: 850px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 500px) {
    .kpi-grid {
        grid-template-columns: 1fr;
    }
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. LOAD DATA AND MODEL METADATA
# =====================================================

try:
    with open(MODEL_DIR / "model_metadata.json", "r") as f:
        metadata = json.load(f)

    FEATURES = metadata["features"]

    @st.cache_data
    def load_dataset():
        data = pd.read_csv(DATA_PATH)
        return data.drop_duplicates()

    analytics_df = load_dataset()

    if "Class" not in analytics_df.columns:
        st.error("Class column is missing from the dataset.")
        st.stop()

    if not set(FEATURES).issubset(analytics_df.columns):
        st.error("Some model features are missing from the dataset.")
        st.stop()

    normal_rows = analytics_df[analytics_df["Class"] == 0]

    if normal_rows.empty:
        st.error("No normal transactions available.")
        st.stop()

    sample_transaction = normal_rows.iloc[0][FEATURES].to_dict()

except Exception as error:
    st.error(f"Loading error: {error}")
    st.stop()

# =====================================================
# 4. SESSION STATE
# =====================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# =====================================================
# 5. HELPER FUNCTIONS
# =====================================================

def page_header(title, subtitle):
    st.markdown(f"""
    <div class="hero">
        <div class="section-label">FRAUDGUARD AI / SECURITY CENTER</div>
        <div class="hero-title">{title}</div>
        <div class="hero-subtitle">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)



def render_kpis(total, fraud, normal, fraud_rate):
    cards = f"""
<div class="kpi-grid">
    <div class="kpi-card">
        <div class="kpi-icon">📊</div>
        <div class="kpi-label">TOTAL TRANSACTIONS</div>
        <div class="kpi-value">{total:,}</div>
        <div class="kpi-note">Transactions in dataset</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon">🚨</div>
        <div class="kpi-label">FRAUD TRANSACTIONS</div>
        <div class="kpi-value">{fraud:,}</div>
        <div class="kpi-note">Fraudulent transactions</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon">🛡️</div>
        <div class="kpi-label">NORMAL TRANSACTIONS</div>
        <div class="kpi-value">{normal:,}</div>
        <div class="kpi-note">Legitimate transactions</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon">⚠️</div>
        <div class="kpi-label">FRAUD RATE</div>
        <div class="kpi-value">{fraud_rate:.3f}%</div>
        <div class="kpi-note">Percentage of fraud cases</div>
    </div>
</div>
"""
    st.markdown(cards, unsafe_allow_html=True)

    st.markdown(cards, unsafe_allow_html=True)
def check_backend():
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


# =====================================================
# 6. COMMON DATA
# =====================================================

total = len(analytics_df)
fraud = int((analytics_df["Class"] == 1).sum())
normal = int((analytics_df["Class"] == 0).sum())
fraud_rate = fraud / total * 100 if total else 0

# =====================================================
# 7. SIDEBAR
# =====================================================





st.markdown("##### NAVIGATION")

page = st.radio(
        "Choose Page",
        [
            "Overview",
            "Transaction Analyzer",
            "Analytics",
            "Live Activity",
            "Model Information"
        ],
        label_visibility="collapsed",
        key="main_navigation"
    )

st.divider()

st.markdown("##### SYSTEM STATUS")

if check_backend():
        st.success("Backend Connected")
else:
        st.error("Backend Disconnected")

st.caption("FastAPI: " + API_URL)

st.divider()

st.caption("Credit Card Fraud Detection")
st.caption("Machine Learning Project")

# =====================================================
# 8. OVERVIEW
# =====================================================

if page == "Overview":

    page_header(
        "Dashboard Overview",
        "Monitor transactions, identify suspicious activity and track fraud patterns."
    )

    render_kpis(total, fraud, normal, fraud_rate)

    st.markdown("### Transaction Intelligence")
    st.caption("Historical dataset insights")

    left, right = st.columns(2)

    with left:
        st.markdown("#### Transaction Distribution")

        distribution = pd.DataFrame({
            "Transaction Type": ["Normal", "Fraud"],
            "Count": [normal, fraud]
        })

        st.bar_chart(
            distribution.set_index("Transaction Type"),
            color="#18A999"
        )

    with right:
        st.markdown("#### Average Transaction Amount")

        amounts = analytics_df.groupby("Class")["Amount"].mean()
        amounts.index = ["Normal", "Fraud"]

        st.bar_chart(amounts, color="#55D6BE")

    st.divider()

    st.markdown("### Recent Prediction Activity")

    if st.session_state.prediction_history:
        recent = pd.DataFrame(st.session_state.prediction_history)
        st.dataframe(
            recent.tail(5).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No new transactions analyzed in this session.")

# =====================================================
# 9. TRANSACTION ANALYZER
# =====================================================

elif page == "Transaction Analyzer":

    page_header(
        "Transaction Analyzer",
        "Submit transaction details and let the trained machine learning model evaluate risk."
    )

    st.info(
        "A sample normal transaction is preloaded. "
        "Modify the feature values and submit for prediction."
    )

    transaction = {}

    with st.form("fraudguard_prediction_form"):

        st.markdown("### Transaction Details")

        for start in range(0, len(FEATURES), 3):

            cols = st.columns(3)

            for col, feature in zip(cols, FEATURES[start:start + 3]):

                with col:
                    transaction[feature] = st.number_input(
                        feature,
                        value=float(sample_transaction[feature]),
                        format="%.6f",
                        key=f"input_{feature}"
                    )

        submitted = st.form_submit_button(
            "🔍 Analyze Transaction",
            use_container_width=True
        )

    if submitted:

        try:
            with st.spinner("Analyzing transaction with AI model..."):

                response = requests.post(
                    f"{API_URL}/predict",
                    json={"transaction": transaction},
                    timeout=30
                )

            if response.status_code == 200:

                result = response.json()

                probability = float(result["fraud_probability"])
                prediction = result["result"]

                st.divider()
                st.markdown("### Prediction Results")

                r1, r2 = st.columns(2)

                r1.metric("Prediction", prediction)
                r2.metric(
                    "Fraud Probability",
                    f"{probability * 100:.2f}%"
                )

                st.markdown("#### Fraud Risk Probability")
                st.progress(max(0.0, min(1.0, probability)))

                if prediction == "Fraud":
                    st.error("🚨 Potential fraudulent transaction detected!")
                else:
                    st.success("🛡️ Transaction classified as normal.")

                st.caption(
                    "This is an ML prediction, not a confirmed fraud determination."
                )

                st.session_state.prediction_history.append({
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Prediction": prediction,
                    "Fraud Probability": f"{probability * 100:.2f}%"
                })

            else:
                st.error(f"API Error: {response.text}")

        except requests.exceptions.ConnectionError:
            st.error("FastAPI is not running. Start your backend.")

        except requests.exceptions.RequestException as error:
            st.error(f"Request failed: {error}")

        except (KeyError, ValueError) as error:
            st.error(f"Unexpected API response: {error}")

# =====================================================
# 10. ANALYTICS
# =====================================================

elif page == "Analytics":

    page_header(
        "Fraud Analytics",
        "Explore historical transaction patterns and compare fraud activity."
    )

    render_kpis(total, fraud, normal, fraud_rate)

    st.markdown("### Fraud vs Normal Distribution")

    distribution = pd.DataFrame({
        "Transaction Type": ["Normal", "Fraud"],
        "Count": [normal, fraud]
    })

    st.bar_chart(
        distribution.set_index("Transaction Type"),
        color="#18A999"
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.markdown("### Average Transaction Amount")

        avg_amount = analytics_df.groupby("Class")["Amount"].mean()
        avg_amount.index = ["Normal", "Fraud"]

        st.bar_chart(avg_amount, color="#55D6BE")

    with right:
        st.markdown("### Median Transaction Amount")

        median_amount = analytics_df.groupby("Class")["Amount"].median()
        median_amount.index = ["Normal", "Fraud"]

        st.bar_chart(median_amount, color="#18A999")

    st.divider()

    st.markdown("### Transaction Comparison")

    comparison = pd.DataFrame({
        "Transaction Type": ["Normal", "Fraud"],
        "Count": [normal, fraud]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

# =====================================================
# 11. LIVE ACTIVITY
# =====================================================

elif page == "Live Activity":

    page_header(
        "Live Prediction Activity",
        "Monitor transactions analyzed during the current application session."
    )

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        total_predictions = len(history_df)
        fraud_predictions = int(
            (history_df["Prediction"] == "Fraud").sum()
        )
        normal_predictions = total_predictions - fraud_predictions

        a, b, c = st.columns(3)

        a.metric("Analyzed Transactions", total_predictions)
        b.metric("Fraud Predictions", fraud_predictions)
        c.metric("Normal Predictions", normal_predictions)

        st.divider()

        st.markdown("### Prediction History")

        st.dataframe(
            history_df.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Prediction Distribution")

        chart_data = pd.DataFrame({
            "Type": ["Normal", "Fraud"],
            "Count": [normal_predictions, fraud_predictions]
        })

        st.bar_chart(
            chart_data.set_index("Type"),
            color="#18A999"
        )

    else:
        st.info(
            "No prediction activity yet. "
            "Visit Transaction Analyzer to analyze a transaction."
        )

# =====================================================
# 12. MODEL INFORMATION
# =====================================================

elif page == "Model Information":

    page_header(
        "Model Information",
        "Explore the configuration of your trained fraud detection model."
    )

    st.markdown("### Model Overview")

    a, b, c = st.columns(3)

    a.metric("Selected Model", metadata["model_name"])
    b.metric("Number of Features", len(FEATURES))
    c.metric(
        "Classification Threshold",
        f'{metadata["threshold"]:.2f}'
    )

    st.divider()

    st.markdown("### Model Configuration")

    st.write("**Model Name:**", metadata["model_name"])
    st.write("**Requires Scaling:**", metadata.get("requires_scaling", "Not specified"))
    st.write("**Threshold:**", metadata["threshold"])

    st.divider()

    st.markdown("### Input Features")

    st.dataframe(
        pd.DataFrame({"Feature": FEATURES}),
        use_container_width=True,
        hide_index=True
    )

# =====================================================
# 13. FOOTER
# =====================================================

# 13. FOOTER

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:15px; color:#94A3B8;">
        <b>🛡️ FraudGuard AI</b><br>
        Credit Card Fraud Detection Using Machine Learning<br>
        Intelligent Monitoring | Risk Analysis | Fraud Prevention
    </div>
    """,
    unsafe_allow_html=True
)
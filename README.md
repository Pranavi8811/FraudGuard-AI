# FraudGuard AI

**FraudGuard AI** is a full-stack credit card fraud detection application that combines machine learning, explainable AI, REST APIs, and an interactive analyst dashboard.

It converts realistic transaction details into fraud-risk probabilities, highlights the most influential features for each decision, stores analyzed transactions, and supports analyst review workflows.

---

## Problem Statement

Credit card fraud is rare, costly, and time-sensitive. Traditional rule-based systems may miss complex patterns, while opaque machine learning predictions can be difficult for analysts to trust or act on.

FraudGuard AI addresses these challenges by:

- Supporting realistic transaction inputs instead of requiring PCA-only fields
- Handling severe class imbalance with scale-pos-weighted XGBoost
- Using an explicit alert threshold for suspicious-transaction classification
- Providing SHAP explanations for individual predictions
- Separating automated alerts from confirmed fraud determinations
- Persisting transaction history and analyst decisions

> The application is an automated decision-support system. A "Suspicious" result requires human verification and is not a confirmed fraud finding.

---

## Key Features

### Transaction Analysis

- Real-time fraud probability scoring
- Low, Medium, and High risk tiers
- Quick scenario presets
- Online and in-store payment contexts
- Human-readable risk signals
- Privacy-conscious input validation

### Explainable AI

- Top-five SHAP feature contributions
- Red indicators for features that increase fraud risk
- Green indicators for features that decrease fraud risk
- Positive and negative SHAP values
- Clear visual and tabular explanations in the Streamlit UI

### Transaction Review

- SQLite-backed transaction history
- Unique transaction IDs
- Analyst review statuses
- Reviewer notes and timestamps
- Filtering and review actions

### Analytics and Reporting

- Executive fraud overview
- Dataset transaction and fraud-rate metrics
- Fraud-rate charts
- Transaction history trends
- Model comparison metrics
- Preserved original PCA baseline model

---

## Technologies

| Area | Technology |
| --- | --- |
| Frontend | Streamlit, Altair |
| Backend | FastAPI, Uvicorn |
| Machine Learning | XGBoost, Scikit-Learn |
| Explainability | SHAP |
| Data Processing | Pandas, NumPy, PyArrow |
| Persistence | SQLite |
| Validation | Pydantic v2 |
| Model Serialization | Joblib |
| HTTP Client | Requests |

---

## Dataset

FraudGuard AI uses the **Sparkov Credit Card Transactions** dataset from the [alenc123/credit-card-fraud Hugging Face dataset](https://huggingface.co/datasets/alenc123/credit-card-fraud).

The primary realistic dataset is stored locally at:

```text
datasets/credit_card_transactions.parquet
```

The original PCA dataset remains available for the preserved baseline model:

```text
datasets/creditcard.csv
```

### Dataset Summary

| Item | Value |
| --- | --- |
| Realistic dataset | Sparkov credit card transactions |
| Total transactions | 1,296,675 |
| Fraudulent transactions | 7,506 |
| Fraud rate | 0.579% |
| Training split | 829,872 rows |
| Validation split | 207,468 rows |
| Test split | 259,335 rows |

### Engineered Features

The feature pipeline builds the following inputs:

| Category | Features |
| --- | --- |
| Monetary | `amt`, `log_amt` |
| Temporal | `hour`, `day_of_week`, `month`, `is_weekend`, `is_late_night`, `hour_sin`, `hour_cos` |
| Channel | `is_online` |
| Transaction | `category` |
| Cardholder and location | `age`, `gender`, `state`, `log_city_pop`, `distance_km` |

Sensitive payment credentials such as card numbers, CVV, PIN, and OTP are never collected.

---

## Algorithms

The realistic model was benchmarked across five approaches:

1. Class-weighted or balanced Logistic Regression
2. SMOTE Logistic Regression
3. Random Forest
4. HistGradientBoosting
5. Scale-pos-weighted XGBoost

XGBoost was selected because it produced the strongest fraud-ranking and held-out-test performance. The pipeline preprocesses numeric and categorical features and uses the selected XGBoost classifier for prediction.

The preserved baseline model continues to support the original PCA fields:

- `Time`
- `V1` through `V28`
- `Amount`

---

## Evaluation Metrics

The selected XGBoost model was evaluated on the held-out test set.

| Metric | Result |
| --- | ---: |
| PR-AUC | 0.9345 |
| ROC-AUC | 0.9987 |
| F1-Score | 0.8703 |
| Precision | 0.8780 |
| Recall | 0.8628 |
| Alert threshold | 0.95 |

### Confusion Matrix

|  | Predicted Legitimate | Predicted Suspicious |
| --- | ---: | ---: |
| **Actual Legitimate** | 257,654 | 180 |
| **Actual Fraud** | 206 | 1,295 |

The high threshold prioritizes precision and limits false alerts, while Recall shows how many real fraud cases are detected. PR-AUC is especially relevant because fraudulent transactions are rare.

The complete comparison includes Logistic Regression, SMOTE Logistic Regression, Random Forest, HistGradientBoosting, and XGBoost in `models/realistic/model_metadata.json`.

---

## SHAP Explainability

FraudGuard AI uses SHAP TreeExplainer to explain predictions made by the XGBoost classifier.

The `/explain` endpoint:

1. Validates the transaction payload
2. Builds the same inference features used for prediction
3. Computes SHAP values for the transformed features
4. Selects the fraud-class contribution
5. Sorts values by absolute impact
6. Returns the top five features
7. Assigns a clear risk direction:

| SHAP Value | Impact |
| --- | --- |
| Positive | Increases Fraud Risk |
| Negative | Decreases Fraud Risk |

SHAP explanations indicate feature influence for a model prediction. They do not establish fraud or replace analyst review.

---

## Architecture

```text
Streamlit UI
app.py
    |
    | HTTP JSON
    v
FastAPI Application
src/main.py
    |
    +--> Pydantic schemas and input validation
    |
    +--> src/features.py
    |       Deterministic feature engineering
    |
    +--> XGBoost pipeline
    |       models/realistic/realistic_fraud_pipeline.joblib
    |
    +--> SHAP TreeExplainer
    |       src/shap_explainer.py
    |
    +--> SQLite persistence
            src/storage.py
            data/transaction_history.db
```

The Streamlit dashboard communicates with the backend only through HTTP REST endpoints.

---

## Project Structure

```text
credit-card-fraud-detection/
├── app.py                         # Streamlit application
├── requirements.txt               # Python dependencies
├── README.md
├── datasets/
│   ├── creditcard.csv             # Original baseline dataset
│   └── credit_card_transactions.parquet
├── models/
│   ├── best_fraud_model.joblib    # Preserved PCA XGBoost baseline
│   ├── scaler.joblib
│   ├── model_metadata.json
│   └── realistic/
│       ├── realistic_fraud_pipeline.joblib
│       ├── model_metadata.json
│       └── dataset_analytics.json
├── src/
│   ├── features.py                # Feature engineering
│   ├── main.py                    # FastAPI application
│   ├── schemas.py                 # Pydantic models
│   ├── shap_explainer.py          # SHAP explanations
│   ├── storage.py                 # SQLite persistence
│   └── train_realistic_model.py   # Training and evaluation
└── tests/
    ├── test_fraudguard.py
    └── e2e_smoke.py
```

---

## API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Application status and endpoint summary |
| `GET` | `/health` | Health and model availability |
| `GET` | `/model-info` | Realistic and baseline model metadata |
| `GET` | `/analytics` | Dataset and live-history analytics |
| `POST` | `/predict` | Score a realistic transaction |
| `POST` | `/explain` | Return the top five SHAP features |
| `POST` | `/predict/baseline` | Score a legacy PCA transaction |
| `GET` | `/history` | Retrieve transaction history |
| `POST` or `PATCH` | `/history/{transaction_id}/review` | Update analyst review status |
| `DELETE` | `/history` | Clear the transaction history |

Interactive API documentation is available at `http://127.0.0.1:8000/docs` after the backend starts.

---

## Installation

### Prerequisites

- Python 3.10 or newer
- `pip`
- A virtual environment is recommended

### 1. Clone the Repository

```bash
git clone https://github.com/Pranavi8811/FraudGuard-AI.git
cd FraudGuard-AI
```

### 2. Create a Virtual Environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Start the Backend

```bash
python -m uvicorn src.main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

### 5. Start the Streamlit Dashboard

Open another terminal, activate the virtual environment, and run:

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in a browser.

---

## Optional Model Retraining

The repository includes pre-trained artifacts, so retraining is not required for normal use.

To retrain the realistic model and regenerate metadata and analytics:

1. Place `credit_card_transactions.parquet` in `datasets/`
2. Run:

```bash
python src/train_realistic_model.py
```

The generated artifacts will be written to `models/realistic/`.

---

## Testing

Run the unit and integration suite:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Run the live FastAPI and Streamlit smoke test:

```bash
python tests/e2e_smoke.py
```

The smoke test starts temporary API and UI services, verifies HTTP responses, transaction persistence, analyst review behavior, invalid payload handling, and the Streamlit endpoint.

---

## Configuration

### API URL

Set a custom FastAPI URL for the Streamlit application:

**Windows PowerShell**

```powershell
$env:FRAUDGUARD_API_URL="http://127.0.0.1:8000"
python -m streamlit run app.py
```

**macOS or Linux**

```bash
export FRAUDGUARD_API_URL="http://127.0.0.1:8000"
python -m streamlit run app.py
```

### Database Path

Set a custom SQLite database location:

```bash
export FRAUDGUARD_DB_PATH="/tmp/fraudguard.db"
```

The default database is `data/transaction_history.db`.

---

## Safety and Limitations

- Fraud detection outputs are probabilistic
- Model performance depends on data quality and representative transactions
- A positive prediction does not confirm fraud
- SHAP values explain the model, not underlying real-world intent
- The system should be audited for fairness and performance before production use
- Cardholder and merchant data should be handled according to applicable privacy policies

---

## License

Add an appropriate software license before distributing or deploying this project publicly.

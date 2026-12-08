# 🚀 FraudGuard AI – Credit Card Fraud Detection

FraudGuard AI is a machine learning-based application that detects potentially fraudulent credit card transactions. It uses an XGBoost classification model and provides an interactive dashboard for transaction analysis and prediction.

## 🎯 Project Overview

Credit card fraud is a major challenge in digital financial transactions. This project aims to identify suspicious transactions using machine learning techniques and provide predictions through a user-friendly web interface.

## ✨ Features

- Machine learning-based credit card fraud detection.
- Interactive dashboard built using Streamlit.
- FastAPI backend for model predictions.
- Transaction analysis with fraud probability output.
- Model performance information and analytics.
- Integration of the trained model with the web application.

## 🧠 Machine Learning Models

The following algorithms were implemented and compared:

- Logistic Regression
- SMOTE Logistic Regression
- Random Forest
- XGBoost

**Selected Model:** XGBoost

Models were evaluated using:
- Precision
- Recall
- F1-score
- Precision-Recall AUC (PR-AUC)

XGBoost was selected based on its PR-AUC performance.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Imbalanced Data Handling | SMOTE |
| Frontend | Streamlit |
| Backend | FastAPI |
| Model Storage | Joblib |

## 📂 Project Structure

```text
FraudGuard-AI/
│
├── app.py
│
├── src/
│   └── main.py
│
├── models/
│   ├── best_fraud_model.joblib
│   ├── scaler.joblib
│   └── model_metadata.json
│
├── notebooks/
│   └── 01_data_analysis.ipynb
│
├── datasets/
│   └── creditcard.csv (not included)
│
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Pranavi8811/FraudGuard-AI.git
```

### 2. Navigate to the project folder

```bash
cd FraudGuard-AI
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn fastapi uvicorn streamlit joblib
```

### 6. Start the FastAPI backend

```bash
python -m uvicorn src.main:app --reload --host 127.0.0.1 --port 8000
```

### 7. Start the Streamlit frontend

Open another terminal and run:

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

## 📊 Dataset

The project uses the Credit Card Fraud Detection dataset containing anonymized transaction features.

- Time
- Amount
- V1–V28
- Class (Target variable)

The original dataset is not included in this GitHub repository because of its large file size.

## 🔮 Future Improvements

- More realistic transaction input options.
- Improved user experience.
- Enhanced transaction analysis.
- Model explainability.
- Cloud deployment.

## 👩‍💻 Developer

**K. Pranavi**

B.Tech – Computer Science and Engineering (AI & ML)

Bharat Institute of Engineering and Technology

---

⭐ If you find this project interesting, feel free to explore the repository!

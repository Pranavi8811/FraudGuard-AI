
from src.features import build_inference_frame
import joblib
import shap
import pandas as pd
import numpy as np
from pathlib import Path

# Load trained pipeline
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "realistic" / "realistic_fraud_pipeline.joblib"

pipeline = joblib.load(MODEL_PATH)

preprocessor = pipeline.named_steps["preprocessor"]
classifier = pipeline.named_steps["classifier"]

# Initialize SHAP Tree Explainer
explainer = shap.TreeExplainer(classifier)


def explain_transaction(transaction: dict, top_n: int = 5):
    """
    Explain an individual transaction using SHAP.
    """

    input_df = build_inference_frame(transaction)

    # Apply the same preprocessing used during model training
    transformed_data = preprocessor.transform(input_df)

    feature_names = preprocessor.get_feature_names_out()

    transformed_df = pd.DataFrame(
        transformed_data,
        columns=feature_names
    )

    # Calculate SHAP values
    shap_values = explainer(transformed_df)

    # Fraud class = 1
    shap_value_array = np.asarray(shap_values.values)
    if shap_value_array.ndim == 3:
        fraud_class_index = 1 if shap_value_array.shape[-1] > 1 else 0
        fraud_shap_values = shap_value_array[0, :, fraud_class_index]
    else:
        fraud_shap_values = shap_value_array[0, :]

    explanation = pd.DataFrame({
        "feature": feature_names,
        "shap_value": fraud_shap_values
    })

    explanation["impact"] = explanation["shap_value"].apply(
        lambda x: "Increases Fraud Risk" if x > 0 else "Decreases Fraud Risk"
    )

    explanation["absolute_impact"] = explanation["shap_value"].abs()

    explanation = explanation.sort_values(
        by="absolute_impact",
        ascending=False
    ).head(max(0, top_n))

    return explanation[["feature", "shap_value", "impact"]]


if __name__ == "__main__":
    sample_transaction = {
        "amount": 950.0,
        "category": "shopping_net",
        "transaction_datetime": "2024-06-15T02:00:00",
        "state": "TX",
        "city_pop": 65000,
        "distance_km": 150.0,
        "age": 25,
        "gender": "M",
        "merchant_label": "Online Store",
    }
    result = explain_transaction(sample_transaction)

    print("\nSHAP EXPLANATION:")
    print(result.to_string(index=False))
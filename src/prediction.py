
"""Prediction utilities for the Financial Liquidity Stress project."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_contract import validate_input_data
from src.feature_engineering import engineer_financial_features


# Frozen decision threshold selected during model evaluation.
DEFAULT_THRESHOLD = 0.45


def load_model(model_path):
    """Load the saved, trained model pipeline."""

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}"
        )

    model = joblib.load(model_path)

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "Loaded model does not support probability predictions."
        )

    if not hasattr(model, "feature_names_in_"):
        raise AttributeError(
            "Model does not contain its expected input feature names."
        )

    return model


def predict_customers(
    data: pd.DataFrame,
    model,
    threshold: float = DEFAULT_THRESHOLD
) -> pd.DataFrame:
    """
    Validate raw customer data and generate financial stress predictions.

    The saved pipeline performs its own fitted preprocessing.
    This function does not retrain or refit any model component.
    """

    # Validate input arguments.
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Input dataset is empty.")

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    # 1. Validate the incoming raw customer dataset.
    validated_data = validate_input_data(data.copy())

    # Preserve customer IDs and original row order.
    customer_ids = validated_data["ID"].reset_index(drop=True)

    # 2. Apply the project's engineered feature transformations.
    engineered_data = engineer_financial_features(
        validated_data
    )

    # 3. Retrieve the exact feature schema expected by the model.
    expected_features = list(model.feature_names_in_)

    missing_features = [
        feature for feature in expected_features
        if feature not in engineered_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model input features: {missing_features}"
        )

    # Select the model features in their original training order.
    X = engineered_data.loc[:, expected_features].copy()

    # 4. Generate stress probabilities through the fitted pipeline.
    probabilities = model.predict_proba(X)[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Prediction probabilities contain invalid values."
        )

    # 5. Apply the frozen classification threshold.
    predictions = (
        probabilities >= threshold
    ).astype("int64")

    # 6. Assemble customer-level prediction results.
    results = pd.DataFrame({
        "ID": customer_ids,
        "stress_probability": probabilities,
        "predicted_stress": predictions
    })

    return results

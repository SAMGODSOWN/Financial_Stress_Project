# Automated tests for the Financial Liquidity Stress Prediction project.

import numpy as np
import pandas as pd
import pytest

from src.prediction import load_model, predict_customers


PROJECT_PATH = __import__("pathlib").Path(__file__).resolve().parents[1]

RAW_TEST_PATH = PROJECT_PATH / "data" / "raw" / "Test.csv"
MODEL_PATH = (
    PROJECT_PATH / "outputs" / "models"
    / "final_hist_gradient_boosting_model.joblib"
)
REFERENCE_PATH = (
    PROJECT_PATH / "outputs" / "reports"
    / "final_test_predictions.csv"
)

FINAL_THRESHOLD = 0.45


@pytest.fixture(scope="module")
def deployment_data():
    """Load actual project artifacts and run the deployment pipeline."""

    for path in [RAW_TEST_PATH, MODEL_PATH, REFERENCE_PATH]:
        assert path.is_file(), f"Required artifact is missing: {path}"

    raw_data = pd.read_csv(RAW_TEST_PATH)
    model = load_model(MODEL_PATH)
    reference = pd.read_csv(REFERENCE_PATH)

    predictions = predict_customers(
        data=raw_data,
        model=model,
        threshold=FINAL_THRESHOLD
    )

    return {
        "raw_data": raw_data,
        "model": model,
        "reference": reference,
        "predictions": predictions
    }


def test_real_project_artifacts_exist():
    assert RAW_TEST_PATH.is_file()
    assert MODEL_PATH.is_file()
    assert REFERENCE_PATH.is_file()


def test_saved_model_has_expected_input_schema(deployment_data):
    model = deployment_data["model"]

    assert hasattr(model, "feature_names_in_")
    assert len(model.feature_names_in_) == 232
    assert len(set(model.feature_names_in_)) == 232


def test_real_test_dataset_has_expected_row_count(deployment_data):
    raw_data = deployment_data["raw_data"]

    assert raw_data.shape[0] == 30000
    assert "ID" in raw_data.columns
    assert "liquidity_stress_next_30d" not in raw_data.columns


def test_deployment_predictions_have_expected_structure(deployment_data):
    predictions = deployment_data["predictions"]

    assert list(predictions.columns) == [
        "ID",
        "stress_probability",
        "predicted_stress"
    ]
    assert len(predictions) == 30000


def test_customer_ids_and_order_are_preserved(deployment_data):
    raw_data = deployment_data["raw_data"]
    predictions = deployment_data["predictions"]

    np.testing.assert_array_equal(
        predictions["ID"].to_numpy(),
        raw_data["ID"].to_numpy()
    )


def test_prediction_probabilities_are_valid(deployment_data):
    probabilities = deployment_data["predictions"]["stress_probability"]

    assert np.isfinite(probabilities).all()
    assert probabilities.between(0, 1).all()


def test_class_predictions_follow_final_threshold(deployment_data):
    predictions = deployment_data["predictions"]

    expected_classes = (
        predictions["stress_probability"] >= FINAL_THRESHOLD
    ).astype("int64")

    np.testing.assert_array_equal(
        predictions["predicted_stress"].to_numpy(),
        expected_classes.to_numpy()
    )


def test_prediction_classes_are_binary(deployment_data):
    classes = set(
        deployment_data["predictions"]["predicted_stress"].unique()
    )

    assert classes.issubset({0, 1})


def test_deployment_predictions_match_saved_reference(deployment_data):
    predictions = deployment_data["predictions"]
    reference = deployment_data["reference"]

    assert len(reference) == 30000
    assert list(reference.columns) == [
        "ID",
        "stress_probability",
        "predicted_stress"
    ]

    np.testing.assert_array_equal(
        predictions["ID"].to_numpy(),
        reference["ID"].to_numpy()
    )

    np.testing.assert_allclose(
        predictions["stress_probability"].to_numpy(),
        reference["stress_probability"].to_numpy(),
        rtol=0,
        atol=1e-12
    )

    np.testing.assert_array_equal(
        predictions["predicted_stress"].to_numpy(),
        reference["predicted_stress"].to_numpy()
    )


import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_contract import get_expected_predictor_columns
from src.feature_engineering import engineer_financial_features
from src.prediction import (
    DEFAULT_THRESHOLD,
    load_model,
    predict_customers,
)


# ---------------------------------------------------------
# Controlled dummy model for isolated prediction tests
# ---------------------------------------------------------

class DummyProbabilityModel:
    """
    Minimal model substitute.

    It exposes the interfaces used by the deployment function:
    feature_names_in_, classes_, and predict_proba().
    """

    def __init__(self, feature_names, probabilities, classes=(0, 1)):
        self.feature_names_in_ = np.array(feature_names)
        self.classes_ = np.array(classes)
        self.probabilities = np.array(probabilities, dtype=float)

    def predict_proba(self, X):
        probabilities = np.resize(
            self.probabilities,
            len(X)
        )

        probability_columns = [
            probabilities if class_label == 1 else 1 - probabilities
            for class_label in self.classes_
        ]

        return np.column_stack(probability_columns)

class ModelWithoutProbability:
    """Object deliberately lacking predict_proba()."""
    pass


class ModelWithoutFeatureNames:
    """Object with predict_proba() but no feature_names_in_."""

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------

@pytest.fixture
def raw_customer_data():
    """Create two valid raw customer records."""

    columns = get_expected_predictor_columns()

    data = pd.DataFrame(
        0.0,
        index=range(2),
        columns=columns
    )

    data["ID"] = [101, 102]

    return data


@pytest.fixture
def dummy_model(raw_customer_data):
    """Create a dummy model with the correct engineered schema."""

    engineered = engineer_financial_features(
        raw_customer_data
    )

    model_features = [
        column
        for column in engineered.columns
        if column != "ID"
    ]

    return DummyProbabilityModel(
        feature_names=model_features,
        probabilities=[0.44, 0.45]
    )


# ---------------------------------------------------------
# Test 1: Model loading
# ---------------------------------------------------------

def test_missing_model_file_raises_error(tmp_path):

    missing_path = tmp_path / "missing_model.joblib"

    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_model(missing_path)


def test_loaded_object_without_predict_proba_is_rejected(tmp_path):

    model_path = tmp_path / "invalid_model.joblib"

    joblib.dump(ModelWithoutProbability(), model_path)

    with pytest.raises(TypeError, match="probability predictions"):
        load_model(model_path)


def test_loaded_object_without_feature_names_is_rejected(tmp_path):

    model_path = tmp_path / "incomplete_model.joblib"

    joblib.dump(ModelWithoutFeatureNames(), model_path)

    with pytest.raises(AttributeError, match="feature names"):
        load_model(model_path)


def test_loaded_object_without_class_labels_is_rejected(tmp_path):
    model = DummyProbabilityModel(
        feature_names=["feature"],
        probabilities=[0.5]
    )

    del model.classes_

    model_path = tmp_path / "model_without_classes.joblib"
    joblib.dump(model, model_path)

    with pytest.raises(AttributeError, match="class labels"):
        load_model(model_path)

# ---------------------------------------------------------
# Test 2: Successful prediction generation
# ---------------------------------------------------------

def test_prediction_returns_expected_dataframe(
    raw_customer_data,
    dummy_model
):

    result = predict_customers(
        raw_customer_data,
        dummy_model
    )

    assert isinstance(result, pd.DataFrame)

    assert result.columns.tolist() == [
        "ID",
        "stress_probability",
        "predicted_stress",
    ]

    assert len(result) == len(raw_customer_data)


def test_customer_ids_and_order_are_preserved(
    raw_customer_data,
    dummy_model
):

    result = predict_customers(
        raw_customer_data,
        dummy_model
    )

    assert result["ID"].tolist() == [101, 102]


def test_probabilities_match_model_output(
    raw_customer_data,
    dummy_model
):

    result = predict_customers(
        raw_customer_data,
        dummy_model
    )

    np.testing.assert_allclose(
        result["stress_probability"].to_numpy(),
        [0.44, 0.45]
    )

def test_positive_class_probability_is_selected_when_class_order_is_reversed(
    raw_customer_data,
    dummy_model
):

    reversed_model = DummyProbabilityModel(
        feature_names=dummy_model.feature_names_in_,
        probabilities=[0.44, 0.45],
        classes=(1, 0)
    )

    result = predict_customers(
        raw_customer_data,
        reversed_model
    )

    np.testing.assert_allclose(
        result["stress_probability"].to_numpy(),
        [0.44, 0.45]
    )

def test_default_threshold_is_045():

    assert DEFAULT_THRESHOLD == pytest.approx(0.45)


def test_threshold_boundary_is_inclusive(
    raw_customer_data,
    dummy_model
):

    result = predict_customers(
        raw_customer_data,
        dummy_model,
        threshold=0.45
    )

    # A probability equal to the threshold is classified as stress.
    assert result["predicted_stress"].tolist() == [0, 1]


def test_custom_threshold_changes_classification(
    raw_customer_data,
    dummy_model
):

    result = predict_customers(
        raw_customer_data,
        dummy_model,
        threshold=0.40
    )

    assert result["predicted_stress"].tolist() == [1, 1]


# ---------------------------------------------------------
# Test 3: Input validation
# ---------------------------------------------------------

def test_non_dataframe_input_is_rejected(dummy_model):

    with pytest.raises(TypeError, match="pandas DataFrame"):
        predict_customers([1, 2, 3], dummy_model)


def test_empty_input_is_rejected(dummy_model):

    empty_data = pd.DataFrame(
        columns=get_expected_predictor_columns()
    )

    with pytest.raises(ValueError, match="empty"):
        predict_customers(empty_data, dummy_model)

@pytest.mark.parametrize(
    "invalid_threshold",
    [
        -0.01,
        1.01,
        -1,
        2,
        np.nan,
        np.inf,
        -np.inf,
        "0.45",
        True,
    ]
)

def test_threshold_outside_valid_range_is_rejected(
    raw_customer_data,
    dummy_model,
    invalid_threshold
):

    with pytest.raises(ValueError, match="between 0 and 1"):
        predict_customers(
            raw_customer_data,
            dummy_model,
            threshold=invalid_threshold
        )


def test_missing_model_feature_is_rejected(raw_customer_data):

    incomplete_model = DummyProbabilityModel(
        feature_names=["nonexistent_model_feature"],
        probabilities=[0.5]
    )

    with pytest.raises(ValueError, match="Missing model input features"):
        predict_customers(
            raw_customer_data,
            incomplete_model
        )


def test_non_finite_probabilities_are_rejected(raw_customer_data):

    engineered = engineer_financial_features(
        raw_customer_data
    )

    model_features = [
        column for column in engineered.columns
        if column != "ID"
    ]

    invalid_probability_model = DummyProbabilityModel(
        feature_names=model_features,
        probabilities=[np.nan, 0.5]
    )

    with pytest.raises(
        ValueError,
        match="invalid values"
    ):
        predict_customers(
            raw_customer_data,
            invalid_probability_model
        )
def test_model_without_positive_class_is_rejected(
    raw_customer_data,
    dummy_model
):

    invalid_class_model = DummyProbabilityModel(
        feature_names=dummy_model.feature_names_in_,
        probabilities=[0.44, 0.45],
        classes=(0, 2)
    )

    with pytest.raises(
        ValueError,
        match="positive class labelled 1"
    ):
        predict_customers(
            raw_customer_data,
            invalid_class_model
        )


def test_invalid_probability_matrix_shape_is_rejected(
    raw_customer_data,
    dummy_model
):

    class InvalidShapeModel(DummyProbabilityModel):

        def predict_proba(self, X):
            return np.array([0.5, 0.5])

    invalid_model = InvalidShapeModel(
        feature_names=dummy_model.feature_names_in_,
        probabilities=[0.5, 0.5]
    )

    with pytest.raises(
        ValueError,
        match="invalid probability matrix shape"
    ):
        predict_customers(
            raw_customer_data,
            invalid_model
        )


def test_probabilities_outside_valid_range_are_rejected(
    raw_customer_data,
    dummy_model
):

    class OutOfRangeModel(DummyProbabilityModel):

        def predict_proba(self, X):
            return np.array([
                [0.2, 1.2],
                [0.5, 0.5]
            ])

    invalid_model = OutOfRangeModel(
        feature_names=dummy_model.feature_names_in_,
        probabilities=[0.5, 0.5]
    )

    with pytest.raises(
        ValueError,
        match="between 0 and 1"
    ):
        predict_customers(
            raw_customer_data,
            invalid_model
        )

# ---------------------------------------------------------
# Test 4: Output validity
# ---------------------------------------------------------

def test_output_probabilities_are_within_zero_and_one(
    raw_customer_data,
    dummy_model
):

    result = predict_customers(
        raw_customer_data,
        dummy_model
    )

    assert result["stress_probability"].between(0, 1).all()


def test_class_predictions_are_binary(
    raw_customer_data,
    dummy_model
):

    result = predict_customers(
        raw_customer_data,
        dummy_model
    )

    assert set(result["predicted_stress"].unique()).issubset({0, 1})


def test_original_input_is_not_modified(
    raw_customer_data,
    dummy_model
):

    original_data = raw_customer_data.copy(deep=True)

    predict_customers(
        raw_customer_data,
        dummy_model
    )

    pd.testing.assert_frame_equal(
        raw_customer_data,
        original_data
    )

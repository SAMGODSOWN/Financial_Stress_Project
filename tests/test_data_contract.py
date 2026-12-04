
import pandas as pd
import pytest

from src.data_contract import (
    get_behaviour_columns,
    get_expected_predictor_columns,
    validate_input_data,
)

# ---------------------------------------------------------
# Shared test data
# ---------------------------------------------------------

@pytest.fixture
def valid_customer_data():
    """Create a valid dataset with all 183 expected predictors."""

    expected_columns = get_expected_predictor_columns()

    data = pd.DataFrame({
        column: range(5)
        for column in expected_columns
    })

    return data

# ---------------------------------------------------------
# Test 1: Expected schema structure
# ---------------------------------------------------------

def test_expected_predictor_count():
    """The deployment contract must contain exactly 183 predictors."""

    columns = get_expected_predictor_columns()

    assert len(columns) == 183
    assert len(set(columns)) == 183

def test_behaviour_column_count():
    """The seven transaction categories must produce 168 columns."""

    assert len(get_behaviour_columns()) == 168

# ---------------------------------------------------------
# Test 2: Valid input and column ordering
# ---------------------------------------------------------

def test_valid_data_is_accepted(valid_customer_data):

    result = validate_input_data(valid_customer_data)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (5, 183)

def test_columns_are_reordered_canonically(valid_customer_data):

    # Deliberately shuffle the uploaded columns
    shuffled_data = valid_customer_data.sample(
        frac=1,
        axis=1,
        random_state=42
    )

    result = validate_input_data(shuffled_data)

    assert result.columns.tolist() == (
        get_expected_predictor_columns()
    )

# ---------------------------------------------------------
# Test 3: Target column handling
# ---------------------------------------------------------

def test_target_column_is_removed(valid_customer_data):

    data_with_target = valid_customer_data.copy()

    data_with_target["liquidity_stress_next_30d"] = [0, 1, 0, 1, 0]

    result = validate_input_data(data_with_target)

    assert "liquidity_stress_next_30d" not in result.columns
    assert result.shape == (5, 183)

# ---------------------------------------------------------
# Test 4: Invalid input rejection
# ---------------------------------------------------------

def test_non_dataframe_input_is_rejected():

    with pytest.raises(TypeError, match="pandas DataFrame"):
        validate_input_data([1, 2, 3])

def test_empty_dataframe_is_rejected():

    empty_data = pd.DataFrame(
        columns=get_expected_predictor_columns()
    )

    with pytest.raises(ValueError, match="empty"):
        validate_input_data(empty_data)

def test_missing_column_is_rejected(valid_customer_data):

    invalid_data = valid_customer_data.drop(
        columns=["arpu"]
    )

    with pytest.raises(ValueError, match="Missing columns"):
        validate_input_data(invalid_data)

def test_unexpected_column_is_rejected(valid_customer_data):

    invalid_data = valid_customer_data.copy()
    invalid_data["unexpected_extra_feature"] = 1

    with pytest.raises(ValueError, match="Unexpected columns"):
        validate_input_data(invalid_data)

def test_duplicate_column_names_are_rejected(valid_customer_data):

    invalid_data = pd.concat(
        [
            valid_customer_data,
            valid_customer_data[["arpu"]]
        ],
        axis=1
    )

    with pytest.raises(ValueError, match="Duplicate column names"):
        validate_input_data(invalid_data)

def test_missing_and_unexpected_columns_are_both_reported(
    valid_customer_data
):

    invalid_data = valid_customer_data.drop(
        columns=["arpu"]
    ).copy()

    invalid_data["unexpected_extra_feature"] = 1

    with pytest.raises(ValueError) as error:
        validate_input_data(invalid_data)

    assert "Missing columns" in str(error.value)
    assert "Unexpected columns" in str(error.value)

# ---------------------------------------------------------
# Test 5: Input data should not be modified
# ---------------------------------------------------------

def test_original_input_is_not_modified(valid_customer_data):

    original_data = valid_customer_data.copy(deep=True)

    validate_input_data(valid_customer_data)

    pd.testing.assert_frame_equal(
        valid_customer_data,
        original_data
    )
# ---------------------------------------------------------
# Test 6: Customer identifier integrity
# ---------------------------------------------------------

def test_missing_customer_ids_are_rejected(valid_customer_data):

    invalid_data = valid_customer_data.copy()
    invalid_data.loc[0, "ID"] = pd.NA

    with pytest.raises(
        ValueError,
        match="Customer IDs must not contain missing values"
    ):
        validate_input_data(invalid_data)


def test_duplicate_customer_ids_are_rejected(valid_customer_data):

    invalid_data = valid_customer_data.copy()
    invalid_data.loc[1, "ID"] = invalid_data.loc[0, "ID"]

    with pytest.raises(
        ValueError,
        match="Duplicate customer IDs"
    ):
        validate_input_data(invalid_data)
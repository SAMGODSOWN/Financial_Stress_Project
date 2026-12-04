"""
Financial Liquidity Stress Prediction
Deployment Data Contract

Validates raw customer data before feature engineering
and model inference.
"""

import pandas as pd


# ---------------------------------------------------------
# 1. Identifier and customer profile
# ---------------------------------------------------------

IDENTIFIER_COLUMNS = ["ID"]

CUSTOMER_PROFILE_COLUMNS = [
    "arpu",
    "age",
    "gender",
    "region",
    "smartphone",
    "segment",
    "earning_pattern",
]

ACTIVITY_COLUMNS = [
    "x_90_d_activity_rate"
]


# ---------------------------------------------------------
# 2. Transaction categories
# ---------------------------------------------------------

TRANSACTION_CATEGORIES = {
    "paybill": "companies",
    "merchantpay": "merchants",
    "transfer_from_bank": "banks",
    "mm_send": "recipients",
    "received": "senders",
    "deposit": "agents",
    "withdraw": "agents",
}

MONTHS = ["m1", "m2", "m3", "m4", "m5", "m6"]


# ---------------------------------------------------------
# 3. Generate behavioural columns
# ---------------------------------------------------------

def get_behaviour_columns():

    columns = []

    for month in MONTHS:

        for category, counterparty in TRANSACTION_CATEGORIES.items():

            columns.extend([
                f"{month}_{category}_volume",
                f"{month}_{category}_total_value",
                f"{month}_{category}_highest_amount",
                f"{month}_{category}_{counterparty}",
            ])

    return columns


# ---------------------------------------------------------
# 4. Monthly balance columns
# ---------------------------------------------------------

BALANCE_COLUMNS = [
    f"{month}_daily_avg_bal"
    for month in MONTHS
]


# ---------------------------------------------------------
# 5. Complete expected raw input schema
# ---------------------------------------------------------

def get_expected_predictor_columns():

    return (
        IDENTIFIER_COLUMNS
        + CUSTOMER_PROFILE_COLUMNS
        + ACTIVITY_COLUMNS
        + get_behaviour_columns()
        + BALANCE_COLUMNS
    )


# ---------------------------------------------------------
# 6. Validate uploaded data
# ---------------------------------------------------------

def validate_input_data(data):

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if data.empty:
        raise ValueError(
            "The uploaded dataset is empty."
        )

    if data.columns.duplicated().any():
        raise ValueError(
            "Duplicate column names were detected."
        )

    expected_columns = set(
        get_expected_predictor_columns()
    )

    uploaded_columns = set(data.columns)

    # Target is not a predictor and must never reach the model.
    target_column = "liquidity_stress_next_30d"

    if target_column in uploaded_columns:
        data = data.drop(columns=[target_column])
        uploaded_columns = set(data.columns)

    missing_columns = sorted(
        expected_columns - uploaded_columns
    )

    unexpected_columns = sorted(
        uploaded_columns - expected_columns
    )

    if missing_columns or unexpected_columns:

        messages = [
            "Uploaded dataset schema validation failed."
        ]

        if missing_columns:
            messages.append(
                f"Missing columns: {missing_columns}"
            )

        if unexpected_columns:
            messages.append(
                f"Unexpected columns: {unexpected_columns}"
            )

        raise ValueError("\n".join(messages))

    # Return data in the defined canonical column order.
    validated_data = data[
        get_expected_predictor_columns()
    ].copy()

    # Customer identifiers must be present.
    if validated_data["ID"].isna().any():
        raise ValueError(
            "Customer IDs must not contain missing values."
        )

    # Each customer must appear only once in an upload.
    if validated_data["ID"].duplicated().any():
        raise ValueError(
            "Duplicate customer IDs were detected."
        )

    return validated_data
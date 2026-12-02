"""
Financial Liquidity Stress Prediction
Feature Engineering Module

Contains the original feature engineering logic used
during model development.

Total engineered features: 50
"""

import pandas as pd


# ---------------------------------------------------------
# 1. Transaction category definitions
# ---------------------------------------------------------

transaction_categories = [
    "paybill",
    "merchantpay",
    "transfer_from_bank",
    "mm_send",
    "received",
    "deposit",
    "withdraw"
]


# ---------------------------------------------------------
# 2. Original feature engineering function
# ---------------------------------------------------------

def engineer_financial_features(data):

    engineered = data.copy()

    # Define transaction categories
    inflow_categories = [
        "received",
        "deposit",
        "transfer_from_bank"
    ]

    outflow_categories = [
        "paybill",
        "merchantpay",
        "mm_send",
        "withdraw"
    ]

    # 1. Monthly total transaction volume and value
    for month in range(1, 7):

        volume_columns = [
            f"m{month}_{category}_volume"
            for category in transaction_categories
        ]

        value_columns = [
            f"m{month}_{category}_total_value"
            for category in transaction_categories
        ]

        engineered[f"m{month}_total_volume"] = (
            engineered[volume_columns].sum(axis=1)
        )

        engineered[f"m{month}_total_value"] = (
            engineered[value_columns].sum(axis=1)
        )

        # 2. Monthly inflows and outflows
        monthly_inflow_columns = [
            f"m{month}_{category}_total_value"
            for category in inflow_categories
        ]

        monthly_outflow_columns = [
            f"m{month}_{category}_total_value"
            for category in outflow_categories
        ]

        engineered[f"m{month}_total_inflows"] = (
            engineered[monthly_inflow_columns].sum(axis=1)
        )

        engineered[f"m{month}_total_outflows"] = (
            engineered[monthly_outflow_columns].sum(axis=1)
        )

        engineered[f"m{month}_net_flow"] = (
            engineered[f"m{month}_total_inflows"]
            - engineered[f"m{month}_total_outflows"]
        )

    # 3. Six-month transaction category activity and persistence
    for category in transaction_categories:

        monthly_volume_columns = [
            f"m{month}_{category}_volume"
            for month in range(1, 7)
        ]

        engineered[f"{category}_active_months"] = (
            engineered[monthly_volume_columns].gt(0).sum(axis=1)
        )

        engineered[f"{category}_participation_rate"] = (
            engineered[f"{category}_active_months"] / 6
        )

    # 4. Six-month customer-level balance features
    # Chronological order: M6 (oldest) to M1 (most recent)
    balance_columns = [
        f"m{month}_daily_avg_bal"
        for month in range(6, 0, -1)
    ]

    balance_values = engineered[balance_columns].to_numpy()

    engineered["balance_mean_6m"] = balance_values.mean(axis=1)

    engineered["balance_std_6m"] = balance_values.std(
        axis=1, ddof=1
    )

    engineered["balance_range_6m"] = (
        balance_values.max(axis=1)
        - balance_values.min(axis=1)
    )

    # 5. Six-month cash-flow summaries
    # Chronological order: M6 (oldest) to M1 (most recent)
    net_flow_columns = [
        f"m{month}_net_flow"
        for month in range(6, 0, -1)
    ]

    net_flow_values = engineered[net_flow_columns].to_numpy()

    engineered["net_flow_mean_6m"] = net_flow_values.mean(axis=1)

    engineered["net_flow_std_6m"] = net_flow_values.std(
        axis=1, ddof=1
    )

    engineered["negative_net_flow_months"] = (
        engineered[net_flow_columns].lt(0).sum(axis=1)
    )

    return engineered

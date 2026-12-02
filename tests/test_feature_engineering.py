
import numpy as np
import pandas as pd
import pytest

from src.data_contract import get_expected_predictor_columns
from src.feature_engineering import (
    engineer_financial_features,
    transaction_categories,
)


@pytest.fixture
def sample_customer_data():
    """
    Build two synthetic customers with controlled transaction
    and balance values for independently verifiable tests.
    """

    columns = get_expected_predictor_columns()

    data = pd.DataFrame(
        0.0,
        index=range(2),
        columns=columns
    )

    data["ID"] = [101, 102]

    # Customer 101: transaction volumes in all seven categories
    for category_number, category in enumerate(
        transaction_categories, start=1
    ):
        data.loc[0, f"m1_{category}_volume"] = category_number

    # Additional paybill activity in M2 and M5.
    data.loc[0, "m2_paybill_volume"] = 1
    data.loc[0, "m5_paybill_volume"] = 1

    # Construct six known monthly net flows.
    # M1=6, M2=-1, M3=2, M4=3, M5=-4, M6=-5.
    desired_net_flows = {
        1: 6,
        2: -1,
        3: 2,
        4: 3,
        5: -4,
        6: -5,
    }

    for month, net_flow in desired_net_flows.items():

        # Keep inflow and outflow values non-negative.
        # A base of 10 ensures both sides are represented.
        inflow = 10 + max(net_flow, 0)
        outflow = 10 + max(-net_flow, 0)

        data.loc[0, f"m{month}_received_total_value"] = inflow
        data.loc[0, f"m{month}_paybill_total_value"] = outflow

    # Known six-month balances, M6 oldest through M1 newest.
    chronological_balances = [10, 20, 30, 40, 50, 60]

    for month, balance in zip(
        [6, 5, 4, 3, 2, 1],
        chronological_balances
    ):
        data.loc[0, f"m{month}_daily_avg_bal"] = balance

    # Customer 102 remains an all-zero numerical control record.
    return data


def test_feature_engineering_returns_dataframe(sample_customer_data):

    result = engineer_financial_features(sample_customer_data)

    assert isinstance(result, pd.DataFrame)


def test_exactly_50_features_are_added(sample_customer_data):

    result = engineer_financial_features(sample_customer_data)

    assert result.shape[1] - sample_customer_data.shape[1] == 50


def test_all_expected_engineered_features_exist(sample_customer_data):

    result = engineer_financial_features(sample_customer_data)

    expected_new_features = []

    # 30 monthly aggregate features
    for month in range(1, 7):
        expected_new_features.extend([
            f"m{month}_total_volume",
            f"m{month}_total_value",
            f"m{month}_total_inflows",
            f"m{month}_total_outflows",
            f"m{month}_net_flow",
        ])

    # 14 category activity and participation features
    for category in transaction_categories:
        expected_new_features.extend([
            f"{category}_active_months",
            f"{category}_participation_rate",
        ])

    # Three balance summaries
    expected_new_features.extend([
        "balance_mean_6m",
        "balance_std_6m",
        "balance_range_6m",
    ])

    # Three cash-flow summaries
    expected_new_features.extend([
        "net_flow_mean_6m",
        "net_flow_std_6m",
        "negative_net_flow_months",
    ])

    assert len(expected_new_features) == 50
    assert set(expected_new_features).issubset(result.columns)


def test_monthly_transaction_volume_and_value(sample_customer_data):

    result = engineer_financial_features(sample_customer_data)

    # M1 category volumes are 1+2+3+4+5+6+7 = 28.
    assert result.loc[0, "m1_total_volume"] == 28

    # M1 received value is 16 and paybill value is 10.
    assert result.loc[0, "m1_total_value"] == 26


def test_monthly_inflows_outflows_and_net_flow(sample_customer_data):

    result = engineer_financial_features(sample_customer_data)

    assert result.loc[0, "m1_total_inflows"] == 16
    assert result.loc[0, "m1_total_outflows"] == 10
    assert result.loc[0, "m1_net_flow"] == 6

    assert result.loc[0, "m2_net_flow"] == -1


def test_category_active_months(sample_customer_data):

    result = engineer_financial_features(sample_customer_data)

    # Paybill has positive transaction volume in M1, M2 and M5.
    assert result.loc[0, "paybill_active_months"] == 3


def test_category_participation_rate(sample_customer_data):

    result = engineer_financial_features(sample_customer_data)

    assert result.loc[0, "paybill_participation_rate"] == pytest.approx(
        3 / 6
    )


def test_six_month_balance_statistics(sample_customer_data):

    result = engineer_financial_features(sample_customer_data)

    expected_balances = np.array([10, 20, 30, 40, 50, 60])

    assert result.loc[0, "balance_mean_6m"] == pytest.approx(
        expected_balances.mean()
    )

    # The implementation uses sample standard deviation (ddof=1).
    assert result.loc[0, "balance_std_6m"] == pytest.approx(
        expected_balances.std(ddof=1)
    )

    assert result.loc[0, "balance_range_6m"] == 50


def test_six_month_cash_flow_statistics(sample_customer_data):

    result = engineer_financial_features(sample_customer_data)

    expected_flows = np.array([6, -1, 2, 3, -4, -5])

    assert result.loc[0, "net_flow_mean_6m"] == pytest.approx(
        expected_flows.mean()
    )

    assert result.loc[0, "net_flow_std_6m"] == pytest.approx(
        expected_flows.std(ddof=1)
    )

    assert result.loc[0, "negative_net_flow_months"] == 3


def test_original_columns_and_values_are_preserved(sample_customer_data):

    result = engineer_financial_features(sample_customer_data)

    pd.testing.assert_frame_equal(
        result[sample_customer_data.columns],
        sample_customer_data
    )


def test_input_dataframe_is_not_modified(sample_customer_data):

    original_data = sample_customer_data.copy(deep=True)

    engineer_financial_features(sample_customer_data)

    pd.testing.assert_frame_equal(
        sample_customer_data,
        original_data
    )


def test_customer_rows_are_preserved(sample_customer_data):

    result = engineer_financial_features(sample_customer_data)

    assert len(result) == len(sample_customer_data)
    assert result["ID"].tolist() == [101, 102]


def test_feature_schema_is_consistent_across_datasets(
    sample_customer_data
):

    # Simulate separate training and test datasets with the same
    # raw input schema, but different customer records.
    training_result = engineer_financial_features(
        sample_customer_data
    )

    test_result = engineer_financial_features(
        sample_customer_data.iloc[[1]].copy()
    )

    assert training_result.columns.tolist() == (
        test_result.columns.tolist()
    )

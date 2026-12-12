import numpy as np
import pandas as pd
import pytest

from fraud_detection.data import generate_transactions_v2


def test_v2_is_reproducible_and_chronological():
    first = generate_transactions_v2(500, 50, random_state=7)
    second = generate_transactions_v2(500, 50, random_state=7)

    pd.testing.assert_frame_equal(first, second)
    assert first["timestamp"].is_monotonic_increasing
    assert (first["hour"] == first["timestamp"].dt.hour).all()


def test_v2_customer_baseline_uses_only_prior_transactions():
    data = generate_transactions_v2(500, 20, random_state=11)

    for _, group in data.groupby("customer_id", sort=False):
        group = group.sort_values("timestamp")
        if len(group) > 1:
            expected = group["amount"].shift().expanding().mean()
            actual = group["customer_avg_amount"].iloc[1:].reset_index(drop=True)
            pd.testing.assert_series_equal(
                actual,
                expected.iloc[1:].reset_index(drop=True),
                check_names=False,
                check_dtype=False,
                rtol=1e-10,
                atol=1e-10,
            )


def test_v2_first_customer_transaction_uses_fixed_prior():
    data = generate_transactions_v2(200, 20, random_state=3)
    first_rows = data.drop_duplicates("customer_id", keep="first")
    assert (first_rows["customer_history_count"] == 0).all()
    assert np.allclose(first_rows["customer_avg_amount"], np.exp(4.0))


def test_v2_has_no_missing_values_and_binary_target():
    data = generate_transactions_v2(500, 50)
    assert not data.isna().any().any()
    assert set(data["is_fraud"].unique()).issubset({0, 1})
    assert set(data["is_new_device"].unique()).issubset({0, 1})
    assert set(data["is_night"].unique()).issubset({0, 1})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_transactions": 0},
        {"n_customers": 0},
        {"n_transactions": 10, "n_customers": 11},
        {"fraud_rate": 0},
        {"fraud_rate": 1},
    ],
)
def test_v2_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        generate_transactions_v2(**kwargs)

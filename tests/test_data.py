import pandas as pd
import pytest

from fraud_detection.data import generate_transactions


def test_generator_returns_expected_shape_and_columns():
    data = generate_transactions(
        n_transactions=1000,
        n_customers=100,
        random_state=42,
    )

    assert len(data) == 1000
    assert "is_fraud" in data.columns
    assert "amount" in data.columns
    assert data["transaction_id"].is_unique


def test_generator_is_reproducible():
    first = generate_transactions(500, 50, random_state=10)
    second = generate_transactions(500, 50, random_state=10)

    pd.testing.assert_frame_equal(first, second)


def test_fraud_label_is_binary():
    data = generate_transactions(1000, 100)

    assert set(data["is_fraud"].unique()).issubset({0, 1})


def test_amounts_are_positive():
    data = generate_transactions(1000, 100)

    assert (data["amount"] > 0).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_transactions": 0},
        {"n_customers": 0},
        {"n_transactions": 10, "n_customers": 20},
        {"fraud_rate": 0},
        {"fraud_rate": 1},
    ],
)
def test_invalid_parameters_raise_error(kwargs):
    with pytest.raises(ValueError):
        generate_transactions(**kwargs)

"""Synthetic financial transaction generator for fraud detection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_transactions(
    n_transactions: int = 50_000,
    n_customers: int = 5_000,
    fraud_rate: float = 0.01,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate reproducible synthetic transactions.

    Fraud labels are simulated and must not be interpreted as real-world
    fraud behavior or production performance.
    """
    if n_transactions < 1:
        raise ValueError("n_transactions must be positive.")
    if n_customers < 1:
        raise ValueError("n_customers must be positive.")
    if n_customers > n_transactions:
        raise ValueError("n_customers cannot exceed n_transactions.")
    if not 0 < fraud_rate < 1:
        raise ValueError("fraud_rate must be between 0 and 1.")

    rng = np.random.default_rng(random_state)

    customer_ids = rng.integers(1, n_customers + 1, n_transactions)
    amounts = rng.lognormal(mean=3.5, sigma=1.0, size=n_transactions)
    days = rng.integers(0, 30, n_transactions)
    hours = rng.integers(0, 24, n_transactions)

    channels = rng.choice(
        ["web", "mobile", "pos"],
        size=n_transactions,
        p=[0.25, 0.50, 0.25],
    )
    devices = rng.choice(
        ["known", "new", "unknown"],
        size=n_transactions,
        p=[0.80, 0.15, 0.05],
    )

    customer_avg_amount = rng.lognormal(
        mean=3.4, sigma=0.55, size=n_customers + 1
    )
    customer_baseline = customer_avg_amount[customer_ids]

    amount_ratio = amounts / customer_baseline
    is_night = ((hours <= 5) | (hours >= 23)).astype(int)
    is_new_device = (devices != "known").astype(int)

    # Synthetic fraud propensity: deliberately constructed for experimentation.
    log_odds = (
        -5.0
        + 0.65 * np.log1p(amount_ratio)
        + 0.85 * is_night
        + 1.00 * is_new_device
        + 0.25 * (channels == "web").astype(int)
        + 0.15 * (amounts > np.quantile(amounts, 0.95)).astype(int)
    )

    probabilities = 1 / (1 + np.exp(-log_odds))

    # Calibrate the intercept to obtain approximately the requested
    # expected fraud prevalence, without forcing an exact label count.
    low, high = -15.0, 5.0
    for _ in range(60):
        midpoint = (low + high) / 2
        adjusted = 1 / (1 + np.exp(-(log_odds + midpoint + 5.0)))
        if adjusted.mean() < fraud_rate:
            low = midpoint
        else:
            high = midpoint

    calibrated_probabilities = 1 / (
        1 + np.exp(-(log_odds + (low + high) / 2 + 5.0))
    )
    fraud = rng.binomial(1, calibrated_probabilities)

    timestamps = (
        pd.Timestamp("2025-01-01")
        + pd.to_timedelta(days, unit="D")
        + pd.to_timedelta(hours, unit="h")
        + pd.to_timedelta(
            rng.integers(0, 60, n_transactions), unit="m"
        )
    )

    return pd.DataFrame(
        {
            "transaction_id": [
                f"txn_{i:08d}" for i in range(n_transactions)
            ],
            "customer_id": [f"customer_{i:06d}" for i in customer_ids],
            "timestamp": timestamps,
            "amount": amounts.round(2),
            "channel": channels,
            "device": devices,
            "day": days,
            "customer_avg_amount": customer_baseline.round(2),
            "amount_ratio": amount_ratio.round(4),
            "is_night": is_night,
            "is_new_device": is_new_device,
            "fraud_probability": calibrated_probabilities.round(6),
            "is_fraud": fraud,
        }
    )


def generate_transactions_v2(
    n_transactions: int = 50_000,
    n_customers: int = 5_000,
    fraud_rate: float = 0.01,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate time-ordered synthetic transactions with strictly prior history.

    Unlike ``generate_transactions``, customer baselines are computed from
    earlier transactions only. The first transaction for a customer uses a
    fixed population prior (the theoretical mean of the configured lognormal
    amount distribution), and ``customer_history_count`` makes cold-start
    status explicit.

    ``fraud_probability`` is retained as simulation metadata for auditing.
    It must not be used as a model feature: it is the probability from which
    ``is_fraud`` is sampled.
    """
    if n_transactions < 1:
        raise ValueError("n_transactions must be positive.")
    if n_customers < 1:
        raise ValueError("n_customers must be positive.")
    if n_customers > n_transactions:
        raise ValueError("n_customers cannot exceed n_transactions.")
    if not 0 < fraud_rate < 1:
        raise ValueError("fraud_rate must be between 0 and 1.")

    rng = np.random.default_rng(random_state)

    # Latent transaction attributes are generated independently. Timestamps
    # are then sorted so every historical feature can be computed causally.
    customer_ids = rng.integers(1, n_customers + 1, n_transactions)
    amounts = rng.lognormal(mean=3.5, sigma=1.0, size=n_transactions)
    channels = rng.choice(
        ["web", "mobile", "pos"],
        size=n_transactions,
        p=[0.25, 0.50, 0.25],
    )
    devices = rng.choice(
        ["known", "new", "unknown"],
        size=n_transactions,
        p=[0.80, 0.15, 0.05],
    )

    timestamps = (
        pd.Timestamp("2025-01-01")
        + pd.to_timedelta(rng.integers(0, 30 * 24 * 60, n_transactions), unit="m")
    )

    data = pd.DataFrame(
        {
            "customer_id": [f"customer_{i:06d}" for i in customer_ids],
            "timestamp": timestamps,
            "amount": amounts.round(2),
            "channel": channels,
            "device": devices,
        }
    ).sort_values(["timestamp", "customer_id"], kind="mergesort").reset_index(drop=True)

    
# Build strictly prior customer history.
# Transactions sharing the same timestamp cannot influence each other.

    timestamp_history = (
        data.groupby(
            ["customer_id", "timestamp"],
            sort=False
        )["amount"]
        .agg(
            timestamp_amount_sum="sum",
            timestamp_transaction_count="size"
        )
        .reset_index()
        .sort_values(
            ["customer_id", "timestamp"],
            kind="mergesort"
        )
    )

    history_group = timestamp_history.groupby(
        "customer_id",
        sort=False
    )

    cumulative_sum = history_group["timestamp_amount_sum"].cumsum()
    cumulative_count = history_group["timestamp_transaction_count"].cumsum()

    timestamp_history["prior_amount_sum"] = (
        cumulative_sum.groupby(timestamp_history["customer_id"], sort=False)
        .shift(1)
        .fillna(0)
    )

    timestamp_history["customer_history_count"] = (
        cumulative_count.groupby(timestamp_history["customer_id"], sort=False)
        .shift(1)
        .fillna(0)
        .astype(int)
    )

    population_prior_mean = float(np.exp(4.0))

    timestamp_history["customer_avg_amount"] = np.where(
        timestamp_history["customer_history_count"] > 0,
        timestamp_history["prior_amount_sum"]
        / timestamp_history["customer_history_count"],
        population_prior_mean
    )

    # Attach the same strictly prior history to all transactions
    # belonging to the same customer and timestamp.
    data = data.merge(
        timestamp_history[
            [
                "customer_id",
                "timestamp",
                "customer_history_count",
                "customer_avg_amount"
            ]
        ],
        on=["customer_id", "timestamp"],
        how="left",
        validate="many_to_one",
        sort=False
    )

    data["amount_ratio"] = (
        data["amount"] / data["customer_avg_amount"]
    )


    data["hour"] = data["timestamp"].dt.hour
    data["day"] = data["timestamp"].dt.day
    data["is_night"] = ((data["hour"] <= 5) | (data["hour"] >= 23)).astype(int)
    data["is_new_device"] = (data["device"] != "known").astype(int)

    # Fixed threshold avoids using a full-dataset quantile that would depend
    # on future transactions. This is still a deliberately synthetic rule.
    high_amount = (data["amount"] > 200.0).astype(int)
    log_odds = (
        -5.0
        + 0.65 * np.log1p(data["amount_ratio"].to_numpy())
        + 0.85 * data["is_night"].to_numpy()
        + 1.00 * data["is_new_device"].to_numpy()
        + 0.25 * (data["channel"].to_numpy() == "web").astype(int)
        + 0.15 * high_amount.to_numpy()
    )

    # Calibrate only the synthetic label-generating process to the requested
    # expected prevalence. This scalar is not exposed as a predictive feature.
    low, high = -20.0, 20.0
    for _ in range(80):
        midpoint = (low + high) / 2
        mean_probability = (1 / (1 + np.exp(-(log_odds + midpoint)))).mean()
        if mean_probability < fraud_rate:
            low = midpoint
        else:
            high = midpoint

    calibrated_probabilities = 1 / (
        1 + np.exp(-(log_odds + (low + high) / 2))
    )
    data["fraud_probability"] = calibrated_probabilities.round(6)
    data["is_fraud"] = rng.binomial(1, calibrated_probabilities)

    data.insert(
        0,
        "transaction_id",
        [f"txn_{i:08d}" for i in range(n_transactions)],
    )
    return data


from pathlib import Path

import pandas as pd


# Part B prediction window
CUTOFF_DATE = pd.Timestamp("2026-03-31")
START_DATE = pd.Timestamp("2025-10-01")


def build_recharge_features(
    subscribers: pd.DataFrame,
    recharges: pd.DataFrame,
    start_date: pd.Timestamp = START_DATE,
    cutoff_date: pd.Timestamp = CUTOFF_DATE,
) -> pd.DataFrame:
    """
    Build the three six-month recharge features used by Part B.

    Features:
        n_success_6m
        n_failed_6m
        recency_days

    The input subscriber rows are preserved, including missing values.
    """

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    # Parse recharge dates.
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    # Keep recharge records inside the six-month window.
    recharges_6m = recharges[
        (recharges["recharge_date"] >= start_date)
        & (recharges["recharge_date"] <= cutoff_date)
    ].copy()

    # Calculate successful and failed recharge counts.
    recharge_counts = (
        recharges_6m
        .groupby("subscriber_id")
        .agg(
            n_success_6m=("status", lambda x: (x == "success").sum()),
            n_failed_6m=("status", lambda x: (x == "failed").sum())
        )
        .reset_index()
    )

    # Find each subscriber's latest successful recharge.
    last_success = (
        recharges_6m[
            recharges_6m["status"] == "success"
        ]
        .groupby("subscriber_id")["recharge_date"]
        .max()
        .reset_index()
        .rename(columns={"recharge_date": "last_success_date"})
    )

    # Merge engineered features with subscriber information.
    result = subscribers.merge(
        recharge_counts,
        on="subscriber_id",
        how="left"
    )

    result = result.merge(
        last_success,
        on="subscriber_id",
        how="left"
    )

    # Subscribers without recharge rows receive zero counts.
    result["n_success_6m"] = (
        result["n_success_6m"].fillna(0).astype(int)
    )

    result["n_failed_6m"] = (
        result["n_failed_6m"].fillna(0).astype(int)
    )

    # Calculate recency from the latest successful recharge.
    result["recency_days"] = (
        cutoff_date - result["last_success_date"]
    ).dt.days

    # Remove the intermediate date column.
    result = result.drop(columns=["last_success_date"])

    return result

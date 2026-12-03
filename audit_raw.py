from pathlib import Path
import pandas as pd

print("AUDIT PROGRAM STARTED")

# Project data directory
RAW = Path("data/raw")

# Load original datasets
subscribers = pd.read_csv(RAW / "subscribers.csv")
recharges = pd.read_csv(RAW / "recharges.csv")


def audit_dataset(df, name):
    print(f"\n{'=' * 50}")
    print(f"{name} AUDIT")
    print(f"{'=' * 50}")

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn data types:")
    print(df.dtypes)

    print("\nMissing values:")
    audit = pd.DataFrame({
        "Missing Count": df.isna().sum(),
        "Missing Percentage": (
            df.isna().mean() * 100
        ).round(2)
    })
    print(audit)

    print("\nExact duplicate rows:")
    print(df.duplicated().sum())


# 1. Audit subscribers
audit_dataset(subscribers, "SUBSCRIBERS")

print("\nDistinct subscriber IDs:",
      subscribers["subscriber_id"].nunique())

print("Distinct raw city spellings:",
      subscribers["city"].nunique())

print("Distinct auto-renew spellings:",
      subscribers["auto_renew"].nunique())

print("Age outside 10-100:",
      ((subscribers["age"] < 10) |
       (subscribers["age"] > 100)).sum())


# 2. Audit recharges
audit_dataset(recharges, "RECHARGES")

print("\nDistinct recharge IDs:",
      recharges["recharge_id"].nunique())

# Identify non-numeric recharge amounts
numeric_amount = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

invalid_amounts = (
    recharges["amount_inr"].notna() &
    numeric_amount.isna()
)

print("Non-numeric recharge amounts:",
      invalid_amounts.sum())

print("Distinct raw status spellings:",
      recharges["status"].nunique())

# Find recharge records with unknown subscriber IDs
valid_ids = set(subscribers["subscriber_id"])

orphan_rows = ~recharges["subscriber_id"].isin(valid_ids)

print("Unknown subscriber IDs in recharges:",
      orphan_rows.sum())

print("\nAUDIT COMPLETED SUCCESSFULLY")

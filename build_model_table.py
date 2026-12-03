
from pathlib import Path
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent

SUBSCRIBERS_FILE = BASE_DIR / "data" / "clean" / "subscribers.csv"
RECHARGES_FILE = BASE_DIR / "data" / "clean" / "recharges.csv"
OUTPUT_FILE = BASE_DIR / "data" / "clean" / "modeling_table.csv"

# Prediction cutoff
CUTOFF_DATE = pd.Timestamp("2026-03-31")
START_DATE = pd.Timestamp("2025-10-01")

print("BUILDING CHURN MODELLING TABLE")

# 1. Load cleaned datasets
subscribers = pd.read_csv(SUBSCRIBERS_FILE)
recharges = pd.read_csv(RECHARGES_FILE)

# 2. Convert recharge dates to datetime
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

# 3. Keep only recharge records within the six-month window
recharges_6m = recharges[
    (recharges["recharge_date"] >= START_DATE)
    & (recharges["recharge_date"] <= CUTOFF_DATE)
].copy()

# 4. Calculate successful and failed recharge counts
recharge_counts = (
    recharges_6m
    .groupby("subscriber_id")
    .agg(
        n_success_6m=("status", lambda x: (x == "success").sum()),
        n_failed_6m=("status", lambda x: (x == "failed").sum())
    )
    .reset_index()
)

# 5. Find each subscriber's most recent successful recharge
last_success = (
    recharges_6m[
        recharges_6m["status"] == "success"
    ]
    .groupby("subscriber_id")["recharge_date"]
    .max()
    .reset_index()
    .rename(columns={"recharge_date": "last_success_date"})
)

# 6. Merge recharge features with subscriber data
modeling_table = subscribers.merge(
    recharge_counts,
    on="subscriber_id",
    how="left"
)

modeling_table = modeling_table.merge(
    last_success,
    on="subscriber_id",
    how="left"
)

# 7. Subscribers without recharge rows get zero counts
modeling_table["n_success_6m"] = (
    modeling_table["n_success_6m"].fillna(0).astype(int)
)

modeling_table["n_failed_6m"] = (
    modeling_table["n_failed_6m"].fillna(0).astype(int)
)

# 8. Calculate recency in days
modeling_table["recency_days"] = (
    CUTOFF_DATE - modeling_table["last_success_date"]
).dt.days

# 9. Remove helper date column
modeling_table = modeling_table.drop(
    columns=["last_success_date"]
)

# 10. Save modelling table
modeling_table.to_csv(OUTPUT_FILE, index=False)

# 11. Validation report
print("\nMODELLING TABLE CREATED")
print("Rows:", len(modeling_table))
print("Columns:", len(modeling_table.columns))

print("\nNEW FEATURE SUMMARY:")
print(
    modeling_table[
        ["n_success_6m", "n_failed_6m", "recency_days"]
    ].describe()
)

print(
    "\nMissing recency_days:",
    modeling_table["recency_days"].isna().sum()
)

print(
    "Subscribers with zero successful recharges:",
    (modeling_table["n_success_6m"] == 0).sum()
)

print("\nOUTPUT FILE:")
print(OUTPUT_FILE)

print("\nMODELLING TABLE BUILD COMPLETED")

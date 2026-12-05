
from pathlib import Path
import pandas as pd

from features import build_recharge_features


BASE_DIR = Path(__file__).resolve().parent

SUBSCRIBERS_FILE = BASE_DIR / "data" / "clean" / "subscribers.csv"
RECHARGES_FILE = BASE_DIR / "data" / "clean" / "recharges.csv"
OUTPUT_FILE = BASE_DIR / "data" / "clean" / "modeling_table.csv"


print("BUILDING CHURN MODELLING TABLE")

subscribers = pd.read_csv(SUBSCRIBERS_FILE)
recharges = pd.read_csv(RECHARGES_FILE)

# Use the shared Part B / Part D feature-engineering function.
modeling_table = build_recharge_features(subscribers, recharges)

modeling_table.to_csv(OUTPUT_FILE, index=False)

print("\nMODELLING TABLE CREATED")
print("Rows:", len(modeling_table))
print("Columns:", len(modeling_table.columns))

print("\nNEW FEATURE SUMMARY:")
print(
    modeling_table[
        ["n_success_6m", "n_failed_6m", "recency_days"]
    ].describe()
)

print("\nMissing recency_days:", modeling_table["recency_days"].isna().sum())

print(
    "Subscribers with zero successful recharges:",
    (modeling_table["n_success_6m"] == 0).sum()
)

print("\nOUTPUT FILE:")
print(OUTPUT_FILE)

print("\nMODELLING TABLE BUILD COMPLETED")

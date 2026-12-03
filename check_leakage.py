
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data" / "clean" / "train_data.csv"

df = pd.read_csv(INPUT_FILE)

leakage_columns = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

print("LEAKAGE CHECK")
print("\nColumns identified as leakage:")
for column in leakage_columns:
    print(f"{column}: {'PRESENT' if column in df.columns else 'NOT FOUND'}")

print("\nWhy these columns are leakage:")
print(
    "closure_request_logged: Records a closure request, "
    "which may occur after the prediction date."
)
print(
    "next_cycle_recharge_inr: Refers to the next billing cycle "
    "and is not available at the prediction date."
)

print("\nThese columns must be excluded from model features.")

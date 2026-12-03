
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "clean"

train_df = pd.read_csv(DATA_DIR / "train_data.csv")

LEAKAGE_COLUMNS = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

X_train = train_df.drop(
    columns=["churned"] + LEAKAGE_COLUMNS
)

# Keep subscriber_id for tracking, but do not train on it
X_train = X_train.drop(columns=["subscriber_id"])

print("FEATURE DATA TYPES")
print(X_train.dtypes)

print("\nMISSING VALUES PER FEATURE")
print(X_train.isnull().sum())

print("\nTOTAL MISSING VALUES")
print(X_train.isnull().sum().sum())

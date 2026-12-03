
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "clean"

LEAKAGE_COLUMNS = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

TARGET_COLUMN = "churned"

train_df = pd.read_csv(DATA_DIR / "train_data.csv")
validation_df = pd.read_csv(DATA_DIR / "validation_data.csv")
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

def prepare_xy(df):
    X = df.drop(columns=[TARGET_COLUMN] + LEAKAGE_COLUMNS)
    y = df[TARGET_COLUMN]
    return X, y

X_train, y_train = prepare_xy(train_df)
X_val, y_val = prepare_xy(validation_df)
X_test, y_test = prepare_xy(test_df)

print("SAFE FEATURE SET CREATED")
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Test shape:", X_test.shape)

print("\nLeakage columns remaining:")
print(
    set(LEAKAGE_COLUMNS).intersection(X_train.columns)
)

print("\nTarget column included in features:", TARGET_COLUMN in X_train.columns)

print("\nFeature columns:")
print(X_train.columns.tolist())

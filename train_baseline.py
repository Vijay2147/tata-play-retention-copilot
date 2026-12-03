
from pathlib import Path
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "clean"

LEAKAGE_COLUMNS = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

def prepare_xy(df):
    X = df.drop(
        columns=["churned"] + LEAKAGE_COLUMNS + ["subscriber_id"]
    )
    y = df["churned"]
    return X, y

train_df = pd.read_csv(DATA_DIR / "train_data.csv")
val_df = pd.read_csv(DATA_DIR / "validation_data.csv")

X_train, y_train = prepare_xy(train_df)
X_val, y_val = prepare_xy(val_df)

# Baseline: always predict the majority class
baseline = DummyClassifier(strategy="most_frequent")

baseline.fit(X_train, y_train)

y_pred = baseline.predict(X_val)

print("DUMMY CLASSIFIER — VALIDATION RESULTS")
print("Accuracy:", round(accuracy_score(y_val, y_pred), 4))
print("Precision:", round(precision_score(y_val, y_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_val, y_pred, zero_division=0), 4))
print("F1-score:", round(f1_score(y_val, y_pred, zero_division=0), 4))

print("\nClassification Report:")
print(classification_report(y_val, y_pred, zero_division=0))

# A constant classifier still has a defined probability output,
# but ROC-AUC is not informative when it predicts one class only.
print("ROC-AUC: Not meaningful for this constant prediction baseline")

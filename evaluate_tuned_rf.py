
from pathlib import Path
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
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

numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ]), numerical_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

tuned_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

tuned_model.fit(X_train, y_train)

def evaluate(name, X, y):
    predictions = tuned_model.predict(X)
    probabilities = tuned_model.predict_proba(X)[:, 1]

    print(f"\n{name} RESULTS")
    print("Accuracy:", round(accuracy_score(y, predictions), 4))
    print("Precision:", round(precision_score(y, predictions, zero_division=0), 4))
    print("Recall:", round(recall_score(y, predictions, zero_division=0), 4))
    print("F1-score:", round(f1_score(y, predictions, zero_division=0), 4))
    print("ROC-AUC:", round(roc_auc_score(y, probabilities), 4))

print("TUNED RANDOM FOREST — EVALUATION")

evaluate("TRAINING", X_train, y_train)
evaluate("VALIDATION", X_val, y_val)

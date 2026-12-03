
from pathlib import Path
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "clean"

LEAKAGE_COLUMNS = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

FALSE_NEGATIVE_COST = 1200
FALSE_POSITIVE_COST = 300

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

model = Pipeline(steps=[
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

model.fit(X_train, y_train)

# Churn probabilities for validation subscribers
y_prob = model.predict_proba(X_val)[:, 1]

thresholds = [
    0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65, 0.70
]

results = []

for threshold in thresholds:
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val, y_pred, labels=[0, 1]
    ).ravel()

    total_cost = (
        fn * FALSE_NEGATIVE_COST
        + fp * FALSE_POSITIVE_COST
    )

    results.append({
        "threshold": threshold,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "total_cost_inr": total_cost
    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "total_cost_inr"
)

print("BUSINESS COST — VALIDATION RESULTS")
print(results_df.to_string(index=False))

best_result = results_df.iloc[0]

print("\nBEST THRESHOLD:")
print(best_result["threshold"])

print("MINIMUM VALIDATION COST:")
print("₹", int(best_result["total_cost_inr"]))

print("\nTHRESHOLD ANALYSIS COMPLETED")


import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

# 1. Load datasets
train = pd.read_csv("data/clean/train_data.csv")
test = pd.read_csv("data/clean/test_data.csv")

# 2. Separate target and features
target = "churned"

drop_columns = [
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr",
    "subscriber_id"
]

X_train = train.drop(columns=drop_columns)
y_train = train[target]

X_test = test.drop(columns=drop_columns)
y_test = test[target]

# 3. Identify numerical and categorical columns
numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["str"]
).columns.tolist()

# 4. Build preprocessing pipelines
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 5. Build tuned Random Forest
model = Pipeline([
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

# 6. Train using training data only
model.fit(X_train, y_train)

# 7. Predict churn probabilities on untouched test data
y_probability = model.predict_proba(X_test)[:, 1]

# 8. Apply selected validation threshold
selected_threshold = 0.50
y_pred = (y_probability >= selected_threshold).astype(int)

# 9. Evaluate test performance
tn, fp, fn, tp = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
).ravel()

print("FINAL TEST SET EVALUATION")
print("-------------------------")
print("Selected threshold:", selected_threshold)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_test, y_pred, zero_division=0), 4))
print("F1-score:", round(f1_score(y_test, y_pred, zero_division=0), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, y_probability), 4))

print("\nCONFUSION MATRIX")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

# 10. Calculate business cost
false_negative_cost = 1200
false_positive_cost = 300

total_cost = (
    fn * false_negative_cost
    + fp * false_positive_cost
)

print("\nBUSINESS COST")
print("Missed churner cost:", fn * false_negative_cost)
print("Unnecessary offer cost:", fp * false_positive_cost)
print("Total test business cost: ₹", total_cost)

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred, zero_division=0))

print("FINAL TEST EVALUATION COMPLETED")

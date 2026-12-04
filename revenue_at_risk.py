import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge


# --------------------------------------------------
# 1. Define the seven spend-model features
# --------------------------------------------------

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"


# --------------------------------------------------
# 2. Rebuild the best Ridge model from Task 3
# --------------------------------------------------

df = pd.read_csv("data/clean/subscribers.csv")

# Spend model is trained only on non-churned subscribers
df = df[df["churned"] == 0].copy()

model_data = df[features + [target]].dropna()

X = model_data[features]
y = model_data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

ridge_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=0.01))
])

ridge_model.fit(X_train, y_train)

print("Ridge spend model trained.")
print("Training rows:", len(X_train))


# --------------------------------------------------
# 3. Load the 480 Part B test subscribers
# --------------------------------------------------

test_df = pd.read_csv("data/clean/test_data.csv")

print("\nPart B test subscribers:", len(test_df))


# --------------------------------------------------
# 4. Predict next-cycle recharge for all 480
# --------------------------------------------------

if test_df[features].isnull().any().any():
    raise ValueError(
        "Missing values found in test features. "
        "Check the seven spend-model feature columns."
    )

test_df["predicted_next_recharge_inr"] = ridge_model.predict(
    test_df[features]
)

# Recharge cannot be negative
test_df["predicted_next_recharge_inr"] = (
    test_df["predicted_next_recharge_inr"].clip(lower=0)
)


# --------------------------------------------------
# 5. Load churn probabilities from Part B
# --------------------------------------------------

churn_predictions = pd.read_csv(
    "data/clean/subscriber_churn_predictions.csv"
)

test_df = test_df.merge(
    churn_predictions[["subscriber_id", "churn_probability"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

if test_df["churn_probability"].isnull().any():
    raise ValueError("Some test subscribers have no churn probability.")


# --------------------------------------------------
# 6. Calculate revenue at risk
# --------------------------------------------------

test_df["revenue_at_risk_inr"] = (
    test_df["churn_probability"]
    * test_df["predicted_next_recharge_inr"]
)


# --------------------------------------------------
# 7. Add segment names
# --------------------------------------------------

segments = pd.read_csv("outputs/segments.csv")

test_df = test_df.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)


# --------------------------------------------------
# 8. Select the top 15 subscribers
# --------------------------------------------------

priority = test_df.sort_values(
    by="revenue_at_risk_inr",
    ascending=False
).head(15).copy()

priority = priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)


# --------------------------------------------------
# 9. Report business results
# --------------------------------------------------

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print("-------------------------------------")

print(
    priority.round(2).to_string(index=False)
)

total_revenue_at_risk = priority["revenue_at_risk_inr"].sum()

actual_churned = priority["churned"].sum()

print("\nSUMMARY")
print("-------")
print("Priority subscribers:", len(priority))
print("Total revenue at risk: INR", round(total_revenue_at_risk, 2))
print("Actually churned:", int(actual_churned), "out of 15")

print("\nSaved: outputs/retention_priority.csv")
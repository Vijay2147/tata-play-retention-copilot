import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge


# --------------------------------------------------
# 1. Load and prepare data
# --------------------------------------------------

df = pd.read_csv("data/clean/subscribers.csv")

# Keep only non-churned subscribers
df = df[df["churned"] == 0].copy()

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

model_data = df[features + [target]].dropna()

X = model_data[features]
y = model_data[target]


# --------------------------------------------------
# 2. Recreate the original training split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# --------------------------------------------------
# 3. Define two pipelines
# --------------------------------------------------

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=30))
])


# --------------------------------------------------
# 4. Run five random 80% subsample experiments
# --------------------------------------------------

linear_coefficients = []
ridge_coefficients = []

feature_index = features.index("hours_watched_per_week")

for k in range(5):

    # Select 80% of training rows
    X_sample = X_train.sample(
        frac=0.8,
        random_state=k
    )

    y_sample = y_train.loc[X_sample.index]

    # Fit Linear Regression
    linear_pipeline.fit(X_sample, y_sample)

    linear_coefficient = (
        linear_pipeline.named_steps["model"].coef_[feature_index]
    )

    linear_coefficients.append(linear_coefficient)

    # Fit Ridge Regression
    ridge_pipeline.fit(X_sample, y_sample)

    ridge_coefficient = (
        ridge_pipeline.named_steps["model"].coef_[feature_index]
    )

    ridge_coefficients.append(ridge_coefficient)

    print(f"\nExperiment {k}")
    print("Linear coefficient:", round(linear_coefficient, 4))
    print("Ridge coefficient:", round(ridge_coefficient, 4))


# --------------------------------------------------
# 5. Calculate population standard deviation
# --------------------------------------------------

linear_std = np.std(linear_coefficients, ddof=0)
ridge_std = np.std(ridge_coefficients, ddof=0)

print("\nSTABILITY COMPARISON")
print("--------------------")

print(
    "Linear Regression coefficient standard deviation:",
    round(linear_std, 4)
)

print(
    "Ridge coefficient standard deviation:",
    round(ridge_std, 4)
)


# --------------------------------------------------
# 6. Save results
# --------------------------------------------------

results = pd.DataFrame({
    "experiment": range(5),
    "linear_coefficient": linear_coefficients,
    "ridge_coefficient": ridge_coefficients
})

results.to_csv(
    "outputs/stability_experiment.csv",
    index=False
)

print("\nSaved: outputs/stability_experiment.csv")
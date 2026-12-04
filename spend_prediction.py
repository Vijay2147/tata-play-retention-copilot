import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# --------------------------------------------------
# 1. Load and prepare data
# --------------------------------------------------

df = pd.read_csv("data/clean/subscribers.csv")

# Use only subscribers who did not churn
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

# Keep only required columns and remove missing values
model_data = df[features + [target]].dropna()

X = model_data[features]
y = model_data[target]

print("DATASET INFORMATION")
print("-------------------")
print("Total rows:", len(model_data))
print("Number of features:", len(features))
print("Target:", target)


# --------------------------------------------------
# 2. Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAIN-TEST SPLIT")
print("----------------")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# --------------------------------------------------
# 3. Define alpha values
# --------------------------------------------------

alpha_values = {
    "model__alpha": [
        0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100
    ]
}


# --------------------------------------------------
# 4. Linear Regression
# --------------------------------------------------

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

linear_predictions = linear_pipeline.predict(X_test)


# --------------------------------------------------
# 5. Ridge Regression with GridSearchCV
# --------------------------------------------------

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_grid = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid=alpha_values,
    scoring="r2",
    cv=5,
    n_jobs=-1
)

ridge_grid.fit(X_train, y_train)

best_ridge = ridge_grid.best_estimator_
ridge_predictions = best_ridge.predict(X_test)


# --------------------------------------------------
# 6. Lasso Regression with GridSearchCV
# --------------------------------------------------

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_grid = GridSearchCV(
    estimator=lasso_pipeline,
    param_grid=alpha_values,
    scoring="r2",
    cv=5,
    n_jobs=-1
)

lasso_grid.fit(X_train, y_train)

best_lasso = lasso_grid.best_estimator_
lasso_predictions = best_lasso.predict(X_test)


# --------------------------------------------------
# 7. Evaluate all three models
# --------------------------------------------------

models = {
    "Linear Regression": linear_predictions,
    "Ridge": ridge_predictions,
    "Lasso": lasso_predictions
}

print("\nMODEL PERFORMANCE")
print("-----------------")

for name, predictions in models.items():

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print(f"\n{name}")
    print("Test R2:", round(r2, 4))
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))


# --------------------------------------------------
# 8. Best alpha and cross-validated R2
# --------------------------------------------------

print("\nHYPERPARAMETER TUNING")
print("--------------------")

print("Ridge best alpha:", ridge_grid.best_params_["model__alpha"])
print("Ridge CV R2:", round(ridge_grid.best_score_, 4))

print("Lasso best alpha:", lasso_grid.best_params_["model__alpha"])
print("Lasso CV R2:", round(lasso_grid.best_score_, 4))


# --------------------------------------------------
# 9. Inspect Lasso coefficients
# --------------------------------------------------

lasso_coefficients = best_lasso.named_steps["model"].coef_

coefficient_table = pd.DataFrame({
    "feature": features,
    "lasso_coefficient": lasso_coefficients
})

print("\nLASSO COEFFICIENTS")
print("------------------")
print(coefficient_table.to_string(index=False))

print("\nFeatures with exactly zero Lasso coefficients:")
print(
    coefficient_table.loc[
        coefficient_table["lasso_coefficient"] == 0,
        "feature"
    ].tolist()
)


# --------------------------------------------------
# 10. Save results
# --------------------------------------------------

import os

os.makedirs("outputs", exist_ok=True)

results = []

for name, predictions in models.items():
    results.append({
        "model": name,
        "test_r2": r2_score(y_test, predictions),
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": np.sqrt(mean_squared_error(y_test, predictions))
    })

pd.DataFrame(results).to_csv(
    "outputs/spend_model_results.csv",
    index=False
)

coefficient_table.to_csv(
    "outputs/lasso_coefficients.csv",
    index=False
)

print("\nSaved:")
print("outputs/spend_model_results.csv")
print("outputs/lasso_coefficients.csv")
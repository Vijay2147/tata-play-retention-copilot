
import pandas as pd
import joblib

# 1. Load saved model
model = joblib.load("data/tata_play_churn_model.joblib")

# 2. Load subscriber data
subscribers = pd.read_csv("data/clean/modeling_table.csv")

# 3. Preserve subscriber IDs
subscriber_ids = subscribers["subscriber_id"]

# 4. Remove ID, target and leakage columns
drop_columns = [
    "subscriber_id",
    "churned",
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

X = subscribers.drop(columns=drop_columns, errors="ignore")

# 5. Predict churn probabilities
churn_probabilities = model.predict_proba(X)[:, 1]

# 6. Apply selected threshold
threshold = 0.50

predictions = (churn_probabilities >= threshold).astype(int)

# 7. Create risk categories
risk_categories = [
    "High Risk" if probability >= threshold else "Low Risk"
    for probability in churn_probabilities
]

# 8. Create output dataframe
results = pd.DataFrame({
    "subscriber_id": subscriber_ids,
    "churn_probability": churn_probabilities.round(4),
    "predicted_churn": predictions,
    "risk_category": risk_categories
})

# 9. Sort by highest churn probability
results = results.sort_values(
    by="churn_probability",
    ascending=False
)

# 10. Save predictions
results.to_csv(
    "data/clean/subscriber_churn_predictions.csv",
    index=False
)

print("SUBSCRIBER SCORING COMPLETED")
print("Total subscribers scored:", len(results))
print("\nRisk category counts:")
print(results["risk_category"].value_counts())

print("\nTOP 10 HIGH-RISK SUBSCRIBERS")
print(results.head(10).to_string(index=False))

print("\nPredictions saved to:")
print("data/clean/subscriber_churn_predictions.csv")
